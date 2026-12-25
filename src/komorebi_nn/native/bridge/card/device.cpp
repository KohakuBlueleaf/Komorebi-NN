#include "bridge/card/device.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <deque>
#include <optional>
#include <utility>

#include "bridge/bridge.hpp"
#include "bridge/card/pages.hpp"
#include "kernels/plan/attention.hpp"
#include "kernels/plan/contract.hpp"
#include "kernels/plan/map.hpp"
#include "kernels/plan/move.hpp"
#include "kernels/plan/nonzero.hpp"
#include "kernels/plan/norm.hpp"
#include "kernels/plan/pool.hpp"
#include "kernels/plan/reduce.hpp"
#include "kernels/plan/scan.hpp"
#include "kernels/plan/scatter.hpp"
#include "kernels/plan/sort.hpp"
#include "komorebi/abi/km_abi.h"

namespace knn {

    namespace plan = nn::plan;

    namespace {

        [[noreturn]] void missing(const char* call) {
            throw Unsupported(
                std::string("the cards have no kernel for `") + call + "` yet"
            );
        }

        std::vector<int64_t> list(const Dims& dims) {
            return {dims.begin(), dims.end()};
        }

        bool block_float(const Operand& operand) {
            return (
                operand.base.dtype == DType::bfp8 || operand.base.dtype == DType::bfp4
            );
        }

        // Card `card`'s part of an operand, as the planners take it.
        plan::View view_of(const Operand& operand, int card, bool factor = false) {
            const Tensor& base = operand.base;
            if (block_float(operand) && !factor) {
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
            nn::kScalarBit == kScalar && nn::kOutsideAt == KNQ_OUTSIDE_AT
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
            for (const Draw& draw : from.draws) {
                to.draws.push_back({
                    draw.seed,
                    draw.offset,
                    draw.halves,
                    list(draw.steps)
                });
            }
            return to;
        }

        plan::Window window_of(const Window& window) {
            return {list(window.stride), list(window.pad_low), list(window.dilation)};
        }

        // The views a plan takes for one card; one that is not there is null.
        struct CardViews {
            int cards, card;
            std::deque<plan::View> views;

            const plan::View* operator()(const Operand& operand) {
                if (!operand) {
                    return nullptr;
                }
                views.push_back(view_of(operand, card));
                return &views.back();
            }

            const plan::View* operator()(const Tensor& tensor) {
                return (*this)(tensor ? Operand(tensor, cards) : Operand{});
            }
        };

        std::vector<Tensor> given(std::initializer_list<Tensor> tensors) {
            std::vector<Tensor> some;
            for (const Tensor& tensor : tensors) {
                if (tensor) {
                    some.push_back(tensor);
                }
            }
            return some;
        }

        // `value` in every element, of a card's term that it has no elements for.
        void fill(
            const plan::View& to,
            double value,
            const plan::Card& at,
            std::vector<plan::Command>& commands
        ) {
            const bool integer = (
                to.store.type != static_cast<uint8_t>(DType::fp32) &&
                to.store.type != static_cast<uint8_t>(DType::bf16)
            );
            plan::Program program;
            program.outputs = {kScalar};
            program.integer = {integer};
            program.scalars = {value};
            plan::plan_map(program, {}, {to}, {}, at, commands);
        }

    }  // namespace

    CardDevice::CardDevice(
        std::shared_ptr<Queue> queue, uint32_t send, std::vector<uint32_t> kernels
    ) :
        CardMemory(std::move(queue), send),
        kernels_(std::move(kernels)),
        tables_(cards()) {
        for (int c = 0; c < cards(); ++c) {
            products_.emplace_back([this, c](const std::vector<uint32_t>& words) {
                return keep(words, c);
            });
        }
    }

    // A table of a plan, whole pages of bf16's size, in card `card`'s memory.
    uint32_t CardDevice::keep(const std::vector<uint32_t>& words, int card) {
        constexpr uint64_t kPage = nn::kTablePage;
        const uint64_t pages = words.size() * 4 / kPage, banks = queue_->banks();
        std::vector<uint64_t> bytes(cards(), 0);
        bytes[card] = (pages + banks - 1) / banks * kPage;
        Tensor table;
        table.dtype = DType::bf16;
        table.shape = {static_cast<int64_t>(pages) * kPageElements};
        table.storage = queue_->allocate(bytes);
        queue_->pull(table, card, pages, [&](uint8_t* to, uint64_t first, uint64_t n) {
            std::memcpy(to, words.data() + first * kPage / 4, n * kPage);
        });
        const uint32_t at = address(table, card);
        tables_[card].emplace(at, table);
        return at;
    }

    void CardDevice::poison(std::optional<uint32_t> word, std::optional<int64_t> only) {
        poison_only_ = only.value_or(-1);
        poisonable_ = 0;
        poison_ = word ? static_cast<int64_t>(*word) : -1;
    }

    void CardDevice::fill_arenas(const std::vector<std::optional<Command>>& commands) {
        const uint32_t kernel = kernels_.at(static_cast<size_t>(plan::Kernel::poison));
        std::vector<std::optional<Command>> fills(commands.size());
        for (size_t c = 0; c < commands.size(); ++c) {
            if (commands[c]) {
                Command& fill = fills[c].emplace();
                fill.handler = kernel & 0xFF;
                fill.program = kernel >> 8;
                fill.cores = commands[c]->cores;
                fill.args[0] = static_cast<uint32_t>(poison_.load());
            }
        }
        queue_->wait(queue_->last());
        const int64_t number = poisonable_++, only = poison_only_;
        if (only < 0 || only == number) {
            queue_->wait(queue_->call("poison", {}, {}, fills));
        }
    }

    // The first of the commands that use the scratch.
    void CardDevice::fill_scratch(
        uint32_t address, uint64_t bytes, uint32_t page_bytes, Commands& commands
    ) {
        const auto word = static_cast<uint32_t>(poison_.load());
        const DType type = (
            page_bytes == bytes_of(DType::fp32, kPageElements)
                ? DType::fp32
                : page_bytes == bytes_of(DType::bf16, kPageElements)
                    ? DType::bf16
                    : DType::u8
        );
        const plan::Store store{
            address,
            static_cast<uint8_t>(type),
            false,
            {static_cast<int64_t>(bytes / page_bytes) * kPageElements}
        };
        const plan::Card at{workers(0), queue_->banks(), {}, 0, {}};
        const double value = type == DType::u8 ? 127 : std::bit_cast<float>(word);
        fill(plan::View::whole(store), value, at, commands);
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
                const uint32_t to = address(between, c);
                if (poison_ >= 0 && poison_only_ < 0) {
                    fill_scratch(
                        to, bytes[c] * queue_->banks(), page_bytes, planned[c]
                    );
                }
                return to;
            };
            const CardSpec& spec = queue_->spec(c);
            const plan::Card at{
                workers(c), queue_->banks(), scratch, spec.columns, spec.panels
            };
            plan(c, at, planned[c]);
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
                auto tensor = std::find_if(operands.begin(), operands.end(), holds);
                if (tensor == operands.end()) {
                    const auto table = tables_[card].find(bank);
                    if (table == tables_[card].end()) {
                        throw Error(
                            std::string(name) + ": a plan names no storage of it"
                        );
                    }
                    tensor = operands.insert(operands.end(), table->second);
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
                command.flags = from.exclusive ? KM_FLAG_EXCLUSIVE : 0;
                command.indexed = from.indexed;
                command.block = {
                    reinterpret_cast<const uint32_t*>(from.block.data()),
                    from.block.size() / 4
                };
                commands[c] = command;
                name_all(from.reads, c, reads);
                name_all(from.writes, c, writes);
            }
            if (poison_ >= 0) {
                fill_arenas(commands);
            }
            queue_->call(name, reads, writes, commands);
        }
    }

    // Measured but for `multiplies`, an estimate: tests/queue/on_cards.py --rates.
    Rates CardDevice::rates() const {
        return {2.7e10, 5e13, 1.0e11, 3e-5};
    }

    bool CardDevice::takes(Call call, int, const Operand& operand) const {
        plan::Use use;
        switch (call) {
            case Call::write:
            case Call::concat:
            case Call::gather:
            case Call::scatter:
            case Call::sort:
            case Call::scan:
            case Call::nonzero:
            case Call::max_pool:
                use = plan::Use::move;
                break;
            case Call::map:
                use = plan::Use::map;
                break;
            case Call::map_output:
                use = plan::Use::map_output;
                break;
            case Call::matmul:
            case Call::conv:
            case Call::attention:
            case Call::attention_backward:
                return true;  // the planner copies what its movers cannot read as it
                              // lies
            case Call::reduce:
            case Call::softmax:
            case Call::normalize:
            case Call::normalize_backward:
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

    void CardDevice::concat(Operands inputs, int dim, const Operand& out) {
        std::vector<Tensor> operands{out.base};
        for (const Operand& in : inputs) {
            operands.push_back(in.base);
        }
        run("concat",
            std::move(operands),
            [&](int c, const plan::Card& at, Commands& commands) {
                std::vector<plan::View> parts;
                for (const Operand& in : inputs) {
                    parts.push_back(view_of(in, c));
                }
                plan::plan_concat(parts, dim, view_of(out, c), at, commands);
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

    // ---- products ----

    void CardDevice::product(
        const char* name,
        std::initializer_list<const Operand*> inputs,
        const Tensor& out,
        const ProductPlanner& plan
    ) {
        constexpr size_t kMostPlans = 1024;
        const std::lock_guard lock(products_lock_);  // until the calls hold the tables
        for (int c = 0; c < cards(); ++c) {
            if (products_[c].count() >= kMostPlans) {
                products_[c].clear();
                tables_[c].clear();
            }
        }
        const Operand whole(out, cards());
        std::vector<Tensor> operands{out};
        for (const Operand* in : inputs) {
            if (in->base) {
                operands.push_back(in->base);
            }
        }
        run(name,
            std::move(operands),
            [&](int c, const plan::Card& at, Commands& commands) {
                std::vector<plan::View> views;
                for (const Operand* in : inputs) {
                    views.push_back(in->base ? view_of(*in, c, true) : plan::View{});
                }
                const plan::View to = view_of(whole, c);
                plan::into_tiles(to.store, at, commands, [&](const plan::Store& tiles) {
                    return (
                        plan(c, views, tiles, fidelity(), at, products_[c], commands)
                    );
                });
            });
    }

    void CardDevice::matmul(
        const Operand& a, const Operand& b, const Operand& bias, const Tensor& out
    ) {
        product(
            "matmul",
            {&a, &b, &bias},
            out,
            [&](int, const auto& in, const auto& to, auto fidelity, auto&... at) {
                const plan::View* plus = bias.base ? &in[2] : nullptr;
                return plan::plan_matmul(in[0], in[1], plus, to, fidelity, at...);
            }
        );
    }

    void CardDevice::conv(
        const Operand& x,
        const Operand& w,
        const Operand& bias,
        const Window& window,
        const Operand& out
    ) {
        const plan::Window how = window_of(window);
        product(
            "conv",
            {&x, &w, &bias},
            out.base,
            [&](int c, const auto& in, const auto& to, auto fidelity, auto&... at) {
                const plan::View* plus = bias.base ? &in[2] : nullptr;
                const std::vector<int64_t> sizes = list(out.views[c].sizes);
                return (
                    plan::plan_conv(in[0], in[1], plus, how, sizes, to, fidelity, at...)
                );
            }
        );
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
        // of a card that holds no elements: what changes no other's term
        const bool most = op == ReduceOp::max, least = op == ReduceOp::min;
        const double big = is_float(out.dtype) ? INFINITY : INT32_MAX;
        const double neutral = most ? -big : least ? big : 0;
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
                    fill(to, neutral, at, commands);
                } else {
                    plan::plan_reduce(
                        how, steps, {from}, from.sizes, {to}, at, commands
                    );
                }
            });
    }

    void CardDevice::softmax(const Operand& in, int dim, bool log, const Tensor& out) {
        run("softmax",
            {out, in.base},
            [&](int c, const plan::Card& at, Commands& commands) {
                CardViews seen{cards(), c};
                if (in.local(c).count() != 0) {
                    plan::plan_softmax(*seen(in), dim, log, *seen(out), at, commands);
                }
            });
    }

    void CardDevice::normalize(
        const Operand& x,
        const Operand& weight,
        const Operand& bias,
        uint32_t dims,
        double eps,
        const Operand& y,
        const Operand& mean,
        const Operand& rstd
    ) {
        run("normalize",
            given({y.base, mean.base, rstd.base, x.base, weight.base, bias.base}),
            [&](int c, const plan::Card& at, Commands& commands) {
                CardViews seen{cards(), c};
                if (x.local(c).count() != 0) {
                    plan::plan_normalize(
                        *seen(x),
                        seen(weight),
                        seen(bias),
                        dims,
                        eps,
                        *seen(y),
                        seen(mean),
                        *seen(rstd),
                        at,
                        commands
                    );
                }
            });
    }

    void CardDevice::normalize_backward(
        const Operand& grad,
        const Operand& x,
        const Operand& mean,
        const Operand& rstd,
        const Operand& weight,
        uint32_t dims,
        const Operand& dx,
        const Tensor& dweight,
        const Tensor& dbias
    ) {
        run("normalize_backward",
            given({
                dx.base,
                dweight,
                dbias,
                grad.base,
                x.base,
                mean.base,
                rstd.base,
                weight.base
            }),
            [&](int c, const plan::Card& at, Commands& commands) {
                CardViews seen{cards(), c};
                if (x.local(c).count() != 0) {
                    plan::plan_normalize_backward(
                        *seen(grad),
                        *seen(x),
                        seen(mean),
                        *seen(rstd),
                        seen(weight),
                        dims,
                        seen(dx),
                        seen(dweight),
                        seen(dbias),
                        at,
                        commands
                    );
                } else {
                    for (const Tensor* sum : {&dweight, &dbias}) {
                        if (*sum && sum->local(cards(), c).count() != 0) {
                            fill(*seen(*sum), 0, at, commands);
                        }
                    }
                }
            });
    }

    // ---- no kernels yet ----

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

    namespace {

        void plain_attention(const Attention& how, const Operand& q, const Operand& k) {
            const bool plain = !(how.mask && how.causal) && how.offsets_q.empty();
            if (!plain || q.shape[1] % k.shape[1] != 0 || how.scale < kLeastScale) {
                throw Error(
                    "attention: a mask with causal, packed sequences and a scale below "
                    "0.01 do not run on the cards yet; compose it under "
                    "torch.nn.attention.sdpa_kernel(SDPBackend.MATH)"
                );
            }
        }

        // Card `card`'s part of what a call asks of the weights; `mask` is kept there.
        plan::Weighing weighing(
            const Attention& how, const Operand& q, int card, plan::View& mask
        ) {
            plan::Weighing out;
            if (how.mask) {
                mask = view_of(how.mask, card);
                out.mask = &mask;
            }
            out.causal = how.causal;
            out.dropout = how.dropout;
            out.draw = {how.draw.seed, how.draw.offset, false, list(how.draw.steps)};
            const Dims first = q.start(card);
            for (int i = 0; i < 3; ++i) {
                out.draw.offset += static_cast<uint64_t>(first[i] * how.draw.steps[i]);
            }
            return out;
        }

        std::vector<Tensor> with_mask(
            std::vector<Tensor> operands, const Operand& mask
        ) {
            if (mask) {
                operands.push_back(mask.base);
            }
            return operands;
        }

    }  // namespace

    bool CardDevice::attends(
        DType dtype, const Dims& q, const Dims& v, bool plain
    ) const {
        return plain && dtype == DType::bf16 && plan::fits_attention(q[1], v[1]);
    }

    bool CardDevice::attends_backward(
        DType dtype, const Dims& q, const Dims& v, bool plain
    ) const {
        return (
            attends(dtype, q, v, plain) && plan::fits_backward(q[0], v[0], q[1], v[1])
        );
    }

    nn::Fidelity CardDevice::fidelity() const {
        return precision == Precision::fast ? nn::kHiFi2 : nn::kHiFi3;
    }

    void CardDevice::attention(
        const Operand& q,
        const Operand& k,
        const Operand& v,
        const Attention& how,
        const Operand& out,
        const Tensor& lse
    ) {
        plain_attention(how, q, k);
        std::vector<Tensor> operands{q.base, k.base, v.base, out.base};
        if (lse) {
            operands.push_back(lse);
        }
        run("attention",
            with_mask(operands, how.mask),
            [&](int c, const plan::Card& at, Commands& commands) {
                if (q.local(c).count() == 0) {
                    return;
                }
                const plan::View sums = lse ? view_of(Operand(lse, cards()), c)
                                            : plan::View{};
                plan::View mask;
                plan::plan_attention(
                    view_of(q, c),
                    view_of(k, c),
                    view_of(v, c),
                    view_of(out, c),
                    lse ? &sums : nullptr,
                    how.scale,
                    weighing(how, q, c, mask),
                    fidelity(),
                    at,
                    commands
                );
            });
    }

    void CardDevice::attention_backward(
        const Operand& grad,
        const Operand& q,
        const Operand& k,
        const Operand& v,
        const Operand& out,
        const Operand& lse,
        const Attention& how,
        const Operand& dq,
        const Operand& dk,
        const Operand& dv
    ) {
        plain_attention(how, q, k);
        run("attention_backward",
            with_mask(
                {
                    grad.base,
                    q.base,
                    k.base,
                    v.base,
                    out.base,
                    lse.base,
                    dq.base,
                    dk.base,
                    dv.base
                },
                how.mask
            ),
            [&](int c, const plan::Card& at, Commands& commands) {
                if (q.local(c).count() == 0) {
                    return;
                }
                plan::View mask;
                plan::plan_attention_backward(
                    view_of(grad, c),
                    view_of(q, c),
                    view_of(k, c),
                    view_of(v, c),
                    view_of(out, c),
                    view_of(lse, c),
                    how.scale,
                    weighing(how, q, c, mask),
                    fidelity(),
                    view_of(dq, c),
                    view_of(dk, c),
                    view_of(dv, c),
                    at,
                    commands
                );
            });
    }

    void CardDevice::max_pool(
        const Operand& x,
        const Dims& kernel,
        const Window& window,
        const Operand& out,
        const Operand& indices
    ) {
        run("max_pool", {x.base, out.base, indices.base}, [&](int c, auto&... at) {
            plan::plan_pool(
                view_of(x, c),
                list(kernel),
                window_of(window),
                view_of(out, c),
                view_of(indices, c),
                at...
            );
        });
    }

    static_assert(
        static_cast<int>(nn::ScatterOp::kSmallest) == static_cast<int>(ScatterOp::min)
    );

    void CardDevice::scatter(
        ScatterOp op,
        const Tensor& target,
        const Operand& index,
        const Operand& source,
        int dim
    ) {
        const Operand whole(target, cards());
        run("scatter",
            {target, index.base, source.base},
            [&](int c, const plan::Card& at, Commands& commands) {
                plan::plan_scatter(
                    static_cast<nn::ScatterOp>(op),
                    view_of(whole, c).store,
                    dim,
                    view_of(index, c),
                    view_of(source, c),
                    at,
                    commands
                );
            });
    }

    static_assert(
        static_cast<int>(nn::ScanOp::kRunLeast) == static_cast<int>(ScanOp::min)
    );

    void CardDevice::scan(
        ScanOp op, const Operand& in, int dim, const Tensor& out, const Tensor& indices
    ) {
        run("scan", given({in.base, out, indices}), [&](int c, auto&... at) {
            CardViews seen{cards(), c};
            const plan::View* const places = seen(indices);
            plan::plan_scan(
                static_cast<nn::ScanOp>(op),
                view_of(in, c),
                dim,
                *seen(out),
                places,
                at...
            );
        });
    }

    void CardDevice::sort(
        const Operand& in,
        int dim,
        bool descending,
        const Tensor& out,
        const Tensor& indices
    ) {
        const Operand values(out, cards()), places(indices, cards());
        run("sort",
            {in.base, out, indices},
            [&](int c, const plan::Card& at, Commands& commands) {
                plan::plan_sort(
                    view_of(in, c),
                    dim,
                    descending,
                    view_of(values, c),
                    view_of(places, c),
                    at,
                    commands
                );
            });
    }

    Tensor CardDevice::nonzero(const Operand& in) {
        const Placement same = Placement::same();
        const auto rows = [&](const Dims& shape) {
            return empty(DType::i32, shape, same, true);
        };
        const Tensor counts = rows({plan::counts_of(in.shape.count())});
        Tensor out;
        const auto find = [&](std::vector<Tensor> operands) {
            run("nonzero", std::move(operands), [&](int c, auto&... at) {
                CardViews seen{cards(), c};
                const plan::View* const places = seen(out);
                plan::plan_nonzero(
                    view_of(in, c),
                    seen(counts)->store,
                    places ? &places->store : nullptr,
                    at...
                );
            });
        };
        find({in.base, counts});
        const Tensor sum = rows({1});
        reduce(ReduceOp::sum, Operand(counts, cards()), 1, 0, sum);
        int32_t found = 0;
        download(sum, &found);
        out = rows({found, in.shape.size()});
        if (out.count() != 0) {
            find({in.base, counts, out});
        }
        return out;
    }

}  // namespace knn
