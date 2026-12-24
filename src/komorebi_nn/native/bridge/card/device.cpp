#include "bridge/card/device.hpp"

#include <algorithm>
#include <optional>
#include <utility>

#include "bridge/bridge.hpp"
#include "bridge/card/pages.hpp"
#include "kernels/plan/map.hpp"
#include "kernels/plan/move.hpp"
#include "kernels/plan/reduce.hpp"

namespace knn {

    namespace plan = nn::plan;

    namespace {

        [[noreturn]] void missing(const char* call) {
            throw Error(std::string("the cards have no kernel for `") + call + "` yet");
        }

        std::vector<int64_t> list(const Dims& dims) {
            return {dims.begin(), dims.end()};
        }

        // Card `card`'s part of an operand, as the planners take it.
        plan::View view_of(const Operand& operand, int card) {
            const Tensor& base = operand.base;
            if (base.dtype == DType::bfp8 || base.dtype == DType::bfp4) {
                throw Error(
                    std::string("a view of a ") + name(base.dtype) +
                    " tensor: a block float is moved whole"
                );
            }
            const View& view = operand.views[card];
            const int cards = static_cast<int>(operand.views.size());
            plan::View out;
            out.store.address = address(base, card);
            out.store.type = static_cast<uint8_t>(base.dtype);
            out.store.tiles = base.layout == Layout::tile;
            out.store.shape = list(base.local(cards, card));
            out.sizes = list(view.sizes);
            out.strides = list(view.strides);
            out.offset = view.offset;
            return out;
        }

        static_assert(
            static_cast<int>(plan::Op::count_) == static_cast<int>(Op::count_) &&
            nn::kScalarBit == kScalar
        );

        plan::Program program_of(const Program& from) {
            plan::Program to;
            for (const Step& s : from.steps) {
                const auto op = static_cast<plan::Op>(s.op);
                to.steps.push_back({op, s.kind == Kind::i, s.dst, s.a, s.b, s.c});
            }
            to.outputs = from.outputs;
            for (const Kind kind : from.output_kinds) {
                to.integer.push_back(kind == Kind::i);
            }
            to.scalars = from.scalars;
            return to;
        }

    }  // namespace

    CardDevice::CardDevice(
        std::shared_ptr<Queue> queue, uint32_t exchange, std::vector<uint32_t> kernels
    ) :
        CardMemory(std::move(queue), exchange), kernels_(std::move(kernels)) {
    }

    void CardDevice::run(
        const char* name, std::vector<Tensor> operands, const Planner& plan
    ) {
        count(name);
        const int n = cards();
        std::vector<Commands> planned(n);
        size_t most = 0;
        for (int c = 0; c < n; ++c) {
            const auto scratch = [&](int64_t pages, uint32_t page_bytes) {
                std::vector<uint64_t> bytes(n, 0);
                bytes[c] = (pages + queue_->banks() - 1) / queue_->banks() * page_bytes;
                Tensor between;  // seen by its address alone
                between.shape = {pages * kPageElements};
                between.storage = queue_->allocate(bytes);
                operands.push_back(between);
                return address(between, c);
            };
            plan(c, {queue_->cores(c), queue_->banks(), scratch}, planned[c]);
            for (plan::Command& command : planned[c]) {  // a block is sent as words
                command.block.resize((command.block.size() + 3) / 4 * 4);
            }
            most = std::max(most, planned[c].size());
        }
        // the storages a command names by their bank addresses on its card
        const auto name_all = [&](
            const std::vector<uint32_t>& at, int card, std::vector<Tensor>& found
        ) {
            for (const uint32_t bank : at) {
                const auto holds = [&](const Tensor& t) {
                    const auto& held = static_cast<const CardStorage&>(*t.storage);
                    return held.parts[card].bytes != 0 && address(t, card) == bank;
                };
                const auto tensor = (
                    std::find_if(operands.begin(), operands.end(), holds)
                );
                if (tensor == operands.end()) {
                    throw Error(std::string(name) + ": a plan names no storage of it");
                }
                const auto same = [&](const Tensor& t) {
                    return t.storage == tensor->storage;
                };
                if (std::none_of(found.begin(), found.end(), same)) {
                    found.push_back(*tensor);
                }
            }
        };
        std::vector<Tensor> reads, writes;
        std::vector<std::optional<Command>> commands(n);
        for (size_t i = 0; i < most; ++i) {
            reads.clear();
            writes.clear();
            for (int c = 0; c < n; ++c) {
                commands[c].reset();
                if (i >= planned[c].size()) {
                    continue;
                }
                const plan::Command& from = planned[c][i];
                const uint32_t kernel = kernels_.at(static_cast<size_t>(from.kernel));
                Command command;
                command.handler = kernel & 0xFF;
                command.program = kernel >> 8;
                command.cores = from.cores;
                command.block = {
                    reinterpret_cast<const uint32_t*>(from.block.data()),
                    from.block.size() / 4
                };
                commands[c] = command;
                name_all(from.reads, c, reads);
                name_all(from.writes, c, writes);
            }
            queue_->call(name, reads, writes, commands);
        }
    }

    // Measured but for `multiplies`, an estimate: tests/queue/on_cards.py --rates.
    Rates CardDevice::rates() const {
        return {2.7e10, 2e12, 8.6e9, 3e-5};
    }

    bool CardDevice::takes(Call call, int, const Operand& operand) const {
        plan::Use use;
        switch (call) {
            case Call::write:
            case Call::concat:
            case Call::gather:
                use = plan::Use::move;
                break;
            case Call::map:
                use = plan::Use::map;
                break;
            case Call::map_output:
                use = plan::Use::map_output;
                break;
            case Call::reduce:
                use = plan::Use::reduce;
                break;
            default:
                return false;
        }
        for (int c = 0; c < cards(); ++c) {
            if (operand.local(c).count() && !plan::takes(use, view_of(operand, c))) {
                return false;
            }
        }
        return true;
    }

    // ---- moves ----

    void CardDevice::move(const Operand& in, const Tensor& out) {
        write(WriteOp::put, Operand(out, cards()), in);
    }

    void CardDevice::write(WriteOp op, const Operand& target, const Operand& value) {
        if (op == WriteOp::add) {
            Expr sum;
            const Value there = sum.input(target.dtype());
            sum.output(there + sum.input(value.dtype()));
            const Operand from[] = {target, value};
            map(sum.lower(), from, {&target, 1});
            return;
        }
        run("write",
            {target.base, value.base},
            [&](int c, const plan::Card& at, Commands& commands) {
                const plan::View to = view_of(target, c), from = view_of(value, c);
                plan::plan_move(from.sizes, from, to, at, commands);
            });
    }

    void CardDevice::concat(Operands inputs, int dim, const Tensor& out) {
        std::vector<Tensor> operands{out};
        for (const Operand& in : inputs) {
            operands.push_back(in.base);
        }
        const Operand whole(out, cards());
        run("concat",
            std::move(operands),
            [&](int c, const plan::Card& at, Commands& commands) {
                std::vector<plan::View> parts;
                for (const Operand& in : inputs) {
                    parts.push_back(view_of(in, c));
                }
                plan::plan_concat(parts, dim, view_of(whole, c), at, commands);
            });
    }

    void CardDevice::gather(
        const Operand& in, const Operand& index, int dim, const Tensor& out
    ) {
        const Operand whole(out, cards());
        run("gather",
            {out, in.base, index.base},
            [&](int c, const plan::Card& at, Commands& commands) {
                plan::plan_gather(
                    view_of(in, c),
                    dim,
                    view_of(index, c),
                    view_of(whole, c),
                    at,
                    commands
                );
            });
    }

    void CardDevice::map(const Program& program, Operands inputs, Operands outputs) {
        std::vector<Tensor> operands;
        for (const Operands list : {inputs, outputs}) {
            for (const Operand& operand : list) {
                operands.push_back(operand.base);
            }
        }
        const plan::Program steps = program_of(program);
        run("map",
            std::move(operands),
            [&](int c, const plan::Card& at, Commands& commands) {
                std::vector<plan::View> from, to;
                for (const Operand& in : inputs) {
                    from.push_back(view_of(in, c));
                }
                for (const Operand& out : outputs) {
                    to.push_back(view_of(out, c));
                }
                plan::plan_map(
                    steps, from, to, list(outputs[0].start(c)), at, commands
                );
            });
    }

    // Made by the host reference and uploaded: no kernel draws yet.
    void CardDevice::random(
        RandomKind kind, uint64_t seed, uint64_t offset, const Tensor& out
    ) {
        count("random");
        const auto host = host_device(1, int64_t(1) << 40);
        const Tensor made = host->empty(out.dtype, out.shape, Placement::same());
        host->random(kind, seed, offset, made);
        std::vector<uint8_t> data(out.count() * 4);  // an element is 4 bytes or fewer
        host->download(made, data.data());
        upload(data.data(), out);
    }

    // ---- reductions ----

    static_assert(
        static_cast<int>(plan::ReduceOp::var) == static_cast<int>(ReduceOp::var)
    );

    void CardDevice::reduce(
        ReduceOp op,
        const Operand& in,
        uint32_t dims,
        double correction,
        const Tensor& out
    ) {
        // integers stay integers unless the result is a fraction
        const bool places = op == ReduceOp::argmax || op == ReduceOp::argmin;
        Expr values;
        const Value value = values.input(in.dtype());
        values.output(is_float(out.dtype) && !places ? to_f(value) : value);
        const plan::Program steps = program_of(values.lower());
        Expr none;  // of a card that holds no elements: what changes no other's term
        const bool most = op == ReduceOp::max, least = op == ReduceOp::min;
        none.output(
            is_float(out.dtype)
                ? none.scalar(most        ? -INFINITY : least ? INFINITY : 0.0)
                : none.scalar(most        ? INT32_MIN : least ? INT32_MAX : 0, Kind::i)
        );
        const plan::Program neutral = program_of(none.lower());
        const Operand whole(out, cards());
        double count = 1;  // reduced to one, over all cards
        for (int i = 0; i < in.shape.size(); ++i) {
            count *= dims >> i & 1 ? static_cast<double>(in.shape[i]) : 1;
        }
        const plan::Reduction how{
            static_cast<plan::ReduceOp>(op), dims, correction, count
        };
        run("reduce",
            {out, in.base},
            [&](int c, const plan::Card& at, Commands& commands) {
                const plan::View from = view_of(in, c), to = view_of(whole, c);
                if (in.local(c).count() == 0) {
                    plan::plan_map(neutral, {}, {to}, {}, at, commands);
                } else {
                    plan::plan_reduce(
                        how, steps, {from}, from.sizes, {to}, at, commands
                    );
                }
            });
    }

    // ---- no kernels yet ----

    void CardDevice::softmax(const Operand&, int, bool, const Tensor&) {
        missing("softmax");
    }

    void CardDevice::normalize(
        const Operand&,
        const Operand&,
        const Operand&,
        uint32_t,
        double,
        const Tensor&,
        const Tensor&,
        const Tensor&
    ) {
        missing("normalize");
    }

    void CardDevice::normalize_backward(
        const Operand&,
        const Operand&,
        const Operand&,
        const Operand&,
        const Operand&,
        uint32_t,
        double,
        const Tensor&,
        const Tensor&,
        const Tensor&
    ) {
        missing("normalize_backward");
    }

    void CardDevice::matmul(
        const Operand&, const Operand&, const Operand&, const Tensor&
    ) {
        missing("matmul");
    }

    void CardDevice::conv(
        const Operand&, const Operand&, const Operand&, const Window&, const Operand&
    ) {
        missing("conv");
    }

    void CardDevice::conv_input_grad(
        const Operand&, const Operand&, const Window&, const Operand&
    ) {
        missing("conv_input_grad");
    }

    void CardDevice::conv_weight_grad(
        const Operand&, const Operand&, const Window&, const Tensor&
    ) {
        missing("conv_weight_grad");
    }

    void CardDevice::attention(
        const Operand&,
        const Operand&,
        const Operand&,
        const Attention&,
        const Operand&,
        const Tensor&
    ) {
        missing("attention");
    }

    void CardDevice::attention_backward(
        const Operand&,
        const Operand&,
        const Operand&,
        const Operand&,
        const Operand&,
        const Operand&,
        const Attention&,
        const Operand&,
        const Operand&,
        const Operand&
    ) {
        missing("attention_backward");
    }

    void CardDevice::max_pool(
        const Operand&, const Dims&, const Window&, const Operand&, const Operand&
    ) {
        missing("max_pool");
    }

    void CardDevice::scatter(
        ScatterOp, const Tensor&, const Operand&, const Operand&, int
    ) {
        missing("scatter");
    }

    void CardDevice::scan(ScanOp, const Operand&, int, const Tensor&, const Tensor&) {
        missing("scan");
    }

    void CardDevice::sort(const Operand&, int, bool, const Tensor&, const Tensor&) {
        missing("sort");
    }

    Tensor CardDevice::nonzero(const Operand&) {
        missing("nonzero");
    }

}  // namespace knn
