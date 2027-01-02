#include "bridge/card/device.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>

#include "bridge/bridge.hpp"
#include "bridge/card/pages.hpp"
#include "bridge/numerics.hpp"
#include "bridge/placing.hpp"
#include "bridge/recorder.hpp"
#include "kernels/plan/attention.hpp"
#include "kernels/plan/contract.hpp"
#include "kernels/plan/ends.hpp"
#include "kernels/plan/lookup.hpp"
#include "kernels/plan/map.hpp"
#include "kernels/plan/move.hpp"
#include "kernels/plan/nms.hpp"
#include "kernels/plan/nonzero.hpp"
#include "kernels/plan/norm.hpp"
#include "kernels/plan/pool.hpp"
#include "kernels/plan/recode.hpp"
#include "kernels/plan/reduce.hpp"
#include "kernels/plan/scan.hpp"
#include "kernels/plan/solve.hpp"
#include "kernels/plan/scatter.hpp"
#include "kernels/plan/search.hpp"
#include "kernels/plan/sort.hpp"
#include "kernels/plan/window.hpp"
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

        static_assert(
            static_cast<int>(plan::Op::count_) == static_cast<int>(Op::count_) &&
            nn::kScalarBit == kScalar && nn::kOutsideAt == KNQ_OUTSIDE_AT
        );

        plan::Program program_of(const Program& from, const Views& see) {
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
            for (size_t j = 0; j < from.draws.size(); ++j) {
                const Draw draw = see.draw(from.draws[j], j);
                to.draws.push_back({
                    draw.seed,
                    draw.offset,
                    draw.halves,
                    list(draw.steps),
                    draw.shares
                });
            }
            for (const Program::Changing& one : from.changing) {
                const Draw pair{from.pairs[one.pair], 0};
                const uint64_t bits = see.draw(pair, from.draws.size() + one.pair).seed;
                to.changing.push_back({
                    one.scalar,
                    static_cast<uint32_t>(one.high ? bits >> 32 : bits)
                });
            }
            return to;
        }

        plan::Window window_of(const Window& window) {
            return {
                list(window.stride),
                list(window.pad_low),
                list(window.dilation),
                window.adjoint
            };
        }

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

        // Four bytes of elements that are all `value`.
        uint32_t word_of(DType type, double value) {
            if (type == DType::i32) {
                return static_cast<uint32_t>(static_cast<int64_t>(value));
            }
            if (type == DType::u8) {
                return static_cast<uint8_t>(value) * 0x01010101u;
            }
            const auto bits = std::bit_cast<uint32_t>(static_cast<float>(value));
            if (type == DType::fp32) {
                return bits;
            }
            const uint32_t even = bits >> 16 & 1;
            return (
                std::isnan(value)
                    ? 0x7FC07FC0u
                    : ((bits + 0x7FFF + even) >> 16) * 0x10001u
            );
        }

    }  // namespace

    CardDevice::CardDevice(
        std::shared_ptr<Queue> queue, uint32_t send, std::vector<uint32_t> kernels
    ) :
        CardMemory(std::move(queue), send),
        kernels_(std::move(kernels)),
        check_plans_(std::getenv("KOMOREBI_NN_CHECK_PLANS") != nullptr),
        tables_(cards()) {
        for (int c = 0; c < cards(); ++c) {
            if (queue_->spec(c).core_arena < nn::kArenaLeast) {
                throw std::runtime_error("the kernels' arena is below kArenaLeast");
            }
            const auto keeps = [this, c](const std::vector<uint32_t>& words) {
                return keep(words, c);
            };
            products_.emplace_back(keeps);
            windows_.emplace_back(keeps);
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

    // `pages` pages of scratch in card `card`'s memory, seen by its address alone.
    Tensor CardDevice::scratch(int card, int64_t pages, uint32_t page_bytes) {
        std::vector<uint64_t> bytes(cards(), 0);
        bytes[card] = (pages + queue_->banks() - 1) / queue_->banks() * page_bytes;
        Tensor between;
        between.shape = {pages * kPageElements};
        between.storage = queue_->allocate(bytes);
        return between;
    }

    CardCommands CardDevice::plan_all(
        std::span<const Tensor> operands,
        const Planner& plan,
        bool apart,
        const std::function<uint32_t(int, int64_t, uint32_t)>& scratch
    ) {
        const std::vector<Tensor> given(operands.begin(), operands.end());
        CardCommands planned(cards());
        for (int c = 0; c < cards(); ++c) {
            const auto between = [&](int64_t pages, uint32_t page_bytes) {
                const uint32_t to = scratch(c, pages, page_bytes);
                if (poison_ >= 0 && poison_only_ < 0) {
                    const uint64_t banks = queue_->banks();
                    const uint64_t rows = (pages + banks - 1) / banks;
                    fill_scratch(to, rows * page_bytes * banks, page_bytes, planned[c]);
                }
                return to;
            };
            const CardSpec& spec = queue_->spec(c);
            const plan::Card at{
                workers(c),
                queue_->banks(),
                between,
                spec.columns,
                spec.panels,
                spec.core_arena,
                asking()
            };
            Views see(cards(), c, given, apart);
            plan(see, at, planned[c]);
            for (plan::Command& command : planned[c]) {  // a block is sent as words
                command.block.resize((command.block.size() + 3) / 4 * 4);
            }
        }
        return planned;
    }

    Command CardDevice::command_of(
        const plan::Command& from, std::span<const uint32_t> block
    ) const {
        const uint32_t kernel = kernels_.at(static_cast<size_t>(from.kernel));
        Command command;
        command.handler = kernel & 0xFF;
        command.program = kernel >> 8;
        command.cores = from.cores;
        command.flags = from.exclusive ? KM_FLAG_EXCLUSIVE : 0;
        command.indexed = from.indexed;
        command.wide = from.wide;
        command.high = from.high;
        command.anywhere = from.anywhere;
        static_assert(nn::kFlowOpen == KNQ_FLOWS);
        command.flows = from.kernel == plan::Kernel::attention;
        command.args[0] = from.room;
        command.args[1] = from.kernel == plan::Kernel::move_pages;
        command.chained = true;
        command.block = block;
        return command;
    }

    std::shared_ptr<KeptPlan> CardDevice::learned(
        std::span<const Tensor> operands,
        const CardCommands& planned,
        const std::vector<Scratch>& made,
        const Planner& plan,
        bool tabled,
        std::span<const Draw> draws
    ) {
        size_t asked = 0;
        bool alike = true;
        const CardCommands moved = plan_all(
            operands, plan, true, [&](int c, int64_t pages, uint32_t page_bytes) {
                const size_t k = asked++;
                alike = (
                    alike && k < made.size() && made[k].card == c &&
                    made[k].pages == pages && made[k].page_bytes == page_bytes
                );
                return alike ? made[k].address + Views::shift(operands.size() + k) : 0;
            }
        );
        alike = alike && asked == made.size();
        const std::vector<std::map<uint32_t, Tensor>> none(tabled ? 0 : cards());
        const auto kept = (
            alike
                ? learn(planned, moved, operands, made, tabled ? tables_ : none, draws)
                : nullptr
        );
        if (check_plans_) {
            count(kept ? "plans.learned" : "plans.not learned");
            count("plans.bytes", kept ? kept->bytes() : 0);
        }
        return kept;
    }

    void CardDevice::repeat(
        const char* name,
        std::vector<Tensor> operands,
        const KeptPlan& kept,
        const Planner& plan,
        std::span<const Draw> draws
    ) {
        const size_t given = operands.size();
        for (const Scratch& some : kept.scratch) {
            operands.push_back(scratch(some.card, some.pages, some.page_bytes));
        }
        const int n = cards();
        CardCommands fresh;
        if (check_plans_) {
            size_t k = given;
            fresh = plan_all(
                std::span(operands).first(given),
                plan,
                false,
                [&](int c, int64_t, uint32_t) {
                    return address(operands.at(k++), c);
                }
            );
        }
        if (Recorder::current() != nullptr) {
            record(name, operands, given, kept, draws);
        }
        std::vector<std::vector<uint32_t>> blocks(n);
        std::vector<std::optional<Command>> commands(n);
        std::vector<Tensor> reads, writes;
        const auto take = [&](
            const std::vector<uint32_t>& storages, std::vector<Tensor>& named
        ) {
            named.clear();
            for (const uint32_t k : storages) {
                named.push_back(operands[k]);
            }
        };
        for (size_t i = 0; i < kept.steps.size(); ++i) {
            const KeptPlan::Step& step = kept.steps[i];
            for (int c = 0; c < n; ++c) {
                commands[c].reset();
                if (!step.parts[c]) {
                    continue;
                }
                const KeptPlan::Part& part = *step.parts[c];
                blocks[c] = part.block;
                for (const KeptPlan::Place& place : part.places) {
                    blocks[c][place.word] += address(operands[place.storage], c);
                }
                for (const KeptPlan::Place& one : part.numbers) {
                    const Draw& draw = draws[one.storage / kDrawWords];
                    blocks[c][one.word] += word_of(draw, one.storage % kDrawWords);
                }
                commands[c] = command_of(part.command, blocks[c]);
                commands[c]->early = part.early;
                if (check_plans_) {
                    check_plan(name, fresh[c], i, part.command, blocks[c]);
                }
            }
            take(step.reads, reads);
            take(step.writes, writes);
            queue_->call(name, reads, writes, commands);
        }
    }

    void CardDevice::record(
        const char* name,
        std::span<const Tensor> operands,
        size_t given,
        const KeptPlan& kept,
        std::span<const Draw> draws
    ) const {
        Recorder& recorder = *Recorder::current();
        std::vector<int> drawn;  // which of the list's each is
        for (const Draw& draw : draws) {
            drawn.push_back(recorder.number_of(draw));
            if (drawn.back() < 0) {
                Recorder::breaks("random numbers");
                return;
            }
        }
        for (const KeptPlan::Step& from : kept.steps) {
            for (const uint32_t k : from.writes) {
                if (recorder.held != nullptr) {
                    recorder.held->give_readers(operands[k]);
                }
            }
        }
        for (const KeptPlan::Step& from : kept.steps) {
            Recording::Step step;
            step.name = name;
            const auto name_all = [&](
                const std::vector<uint32_t>& storages,
                std::vector<Recording::Named>& named,
                bool written
            ) {
                for (const uint32_t k : storages) {
                    if (k >= operands.size()) {
                        const Tensor& table = kept.tables[k - operands.size()];
                        named.push_back({
                            recorder.slot_of_table(table),
                            table.dtype,
                            table.shape
                        });
                        continue;
                    }
                    const Tensor& t = operands[k];
                    if (!written && k < given && !recorder.knows(t)) {
                        Recorder::breaks("a value from outside the graph");
                    }
                    if (written && !recorder.may_write(t)) {
                        Recorder::breaks("a call that writes what the graph is given");
                    }
                    named.push_back({recorder.slot_of(t), t.dtype, t.shape});
                }
            };
            name_all(from.reads, step.reads, false);
            name_all(from.writes, step.writes, true);
            for (const auto& one : from.parts) {
                auto& part = step.parts.emplace_back();
                if (!one) {
                    continue;
                }
                part.emplace();
                part->command = command_of(one->command, {});
                part->command.early = one->early;
                part->block = one->block;
                for (const KeptPlan::Place& place : one->places) {
                    const Tensor& t = operands[place.storage];
                    part->block[place.word] += static_cast<uint32_t>(t.offset);
                    part->places.push_back({place.word, recorder.slot_of(t)});
                }
                for (const KeptPlan::Place& number : one->numbers) {
                    const uint32_t which = number.storage % kDrawWords;
                    const auto draw = (
                        static_cast<uint32_t>(drawn[number.storage / kDrawWords])
                    );
                    part->given.push_back({number.word, draw * kDrawWords + which});
                }
            }
            recorder.add(std::move(step));
        }
    }

    Tensor CardDevice::made_of(
        const Tensor& from,
        std::span<const uint64_t> key,
        const std::function<Tensor()>& make
    ) {
        if (Recorder::current() != nullptr || !keeps_calls()) {
            return make();
        }
        CallKey all = CallKey::of(from, from.offset, numerics::current().fidelity);
        for (const uint64_t word : key) {
            all.add(word);
        }
        std::shared_ptr<const KeptMaking> kept;
        bool seen = false;
        {
            std::vector<Makings::Generation> dropped;  // freed after the lock is
            const std::lock_guard hold(makings_lock_);
            const auto* const at = makings_.find(all.words());
            seen = at != nullptr;
            if (seen) {
                kept = *at;
            } else {
                makings_.put(all.words(), nullptr, {held_by(all.words())});
            }
            dropped = makings_.dropped();
        }
        if (!seen) {  // many come once
            return make();
        }
        if (kept == nullptr) {
            return keep_making(from, all, make);
        }
        if (kept->list.steps.empty()) {
            return make();
        }
        before_reading({&from, 1});
        Tensor made = kept->made;
        made.storage = queue_->allocate(kept->bytes);
        const std::shared_ptr<Storage> outside[] = {from.storage, made.storage};
        queue_->replay(kept->list, outside, {});
        return made;
    }

    Tensor CardDevice::keep_making(
        const Tensor& from, const CallKey& key, const std::function<Tensor()>& make
    ) {
        Recorder recorder;
        recorder.eager = true;
        const auto& given = static_cast<const CardStorage&>(*from.storage);
        recorder.know(given);
        const Tensor made = [&] {
            struct Ends {
                ~Ends() {
                    Recorder::current() = nullptr;
                }
            } const ends;
            Recorder::current() = &recorder;
            return make();
        }();
        auto kept = std::make_shared<KeptMaking>();
        const auto& storage = static_cast<const CardStorage&>(*made.storage);
        const bool keeps = (
            recorder.broken().empty() && recorder.steps() != 0 &&
            recorder.has_written(made) && !recorder.is_given(made) &&
            recorder.copies().empty() && recorder.looked.empty() &&
            recorder.drawn.empty()
        );
        if (keeps) {
            const uint64_t outside[] = {given.id, storage.id};
            kept->list = recorder.list(outside);
            kept->made = made;
            kept->made.storage.reset();
            for (const auto& part : storage.parts) {
                kept->bytes.push_back(part.bytes);
            }
        }
        const size_t bytes = (
            held_by(key.words()) + sizeof(KeptMaking) + kept->list.bytes()
        );
        std::vector<Makings::Generation> dropped;
        const std::lock_guard hold(makings_lock_);
        makings_.put(key.words(), std::move(kept), {bytes});
        dropped = makings_.dropped();
        return made;
    }

    void CardDevice::check_plan(
        const char* name,
        const Commands& fresh,
        size_t i,
        const plan::Command& kept,
        std::span<const uint32_t> block
    ) const {
        const bool same = (
            i < fresh.size() && fresh[i].kernel == kept.kernel &&
            fresh[i].cores == kept.cores && fresh[i].exclusive == kept.exclusive &&
            fresh[i].indexed == kept.indexed && fresh[i].room == kept.room &&
            fresh[i].wide == kept.wide && fresh[i].high == kept.high &&
            fresh[i].anywhere == kept.anywhere && fresh[i].early == kept.early &&
            fresh[i].block.size() == block.size_bytes() &&
            std::memcmp(fresh[i].block.data(), block.data(), block.size_bytes()) == 0
        );
        if (!same) {
            throw Error(
                std::string(name) + ": command " + std::to_string(i) +
                " of its kept plan is not what the planner gives"
            );
        }
    }

    void CardDevice::run(
        const char* name,
        std::vector<Tensor> operands,
        CallKey key,
        const Planner& plan,
        std::span<const Draw> draws
    ) {
        count(name);
        before_reading(operands);
        const int n = cards();
        const bool tabled = !key.keeps();  // a product: CallKey::none()
        bool keeps = !tabled && poison_ < 0;
        if (keeps) {
            const int asked = int(numerics::current().fidelity);
            key.add(std::string_view(name)).add(asked).alike(operands);
            keeps = key.keeps();
        }
        std::shared_ptr<const KeptPlan> kept;
        if (keeps) {
            kept = plans_.find(key);
            if (kept && kept->learned) {
                count("kept_plans");
                return repeat(name, std::move(operands), *kept, plan, draws);
            }
        }
        std::vector<Scratch> made;
        const CardCommands planned = plan_all(
            operands, plan, false, [&](int c, int64_t pages, uint32_t page_bytes) {
                operands.push_back(scratch(c, pages, page_bytes));
                made.push_back({c, pages, page_bytes, address(operands.back(), c)});
                return made.back().address;
            }
        );
        size_t most = 0;
        for (const Commands& commands : planned) {
            most = std::max(most, commands.size());
        }
        if (check_plans_) {
            count(
                !keeps
                    ? "plans.no key"
                    : kept
                        ? "plans.cannot be learned"
                        : "plans.new"
            );
        }
        const bool records = Recorder::current() != nullptr;
        if (records || (keeps && !kept && plans_.again(key))) {
            const size_t given = operands.size() - made.size();
            const auto fresh = (
                learned(
                    std::span(operands).first(given), planned, made, plan, tabled, draws
                )
            );
            if (records && fresh) {
                record(name, operands, given, *fresh, draws);
            } else if (records) {
                Recorder::breaks("a call that its operands' addresses change");
            }
            if (keeps && !kept) {
                plans_.add(fresh, key);
            }
        }
        // the storages a command names by their bank addresses on its card; where the
        // `which`-th of them is among those found (-1: none)
        const auto name_all = [&](
            const std::vector<uint32_t>& at,
            int card,
            std::vector<Tensor>& found,
            int which = -1
        ) {
            int place = -1;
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
                auto held = std::find_if(found.begin(), found.end(), same);
                if (held == found.end()) {
                    held = found.insert(found.end(), *tensor);
                }
                if (which-- == 0) {
                    place = static_cast<int>(held - found.begin());
                }
            }
            return place;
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
                commands[c] = command_of(
                    from,
                    {
                        reinterpret_cast<const uint32_t*>(from.block.data()),
                        from.block.size() / 4
                    }
                );
                commands[c]->early = name_all(from.reads, c, reads, from.early);
                name_all(from.writes, c, writes);
            }
            if (poison_ >= 0) {
                fill_arenas(commands);
            }
            queue_->call(name, reads, writes, commands);
        }
    }

    // Fitted to the calls of whole training steps; docs/internals/bridge.md says how
    // near they are.
    Rates CardDevice::rates() const {
        return {3.0e11, 5e13, 7.0e10, 7e-5};
    }

    // The planners copy what their movers cannot read as it lies.
    bool CardDevice::takes(Call call, int, const Operand&) const {
        switch (call) {
            case Call::write:
            case Call::concat:
            case Call::gather:
            case Call::scatter:
            case Call::sort:
            case Call::scan:
            case Call::nonzero:
            case Call::search:
            case Call::nms:
            case Call::solve:
            case Call::max_pool:
            case Call::weigh:
            case Call::map:
            case Call::map_output:
            case Call::matmul:
            case Call::conv:
            case Call::conv_weight_grad:
            case Call::attention:
            case Call::attention_backward:
            case Call::reduce:
            case Call::softmax:
            case Call::softmax_backward:
            case Call::normalize:
            case Call::normalize_backward:
                return true;
            default:
                return false;
        }
    }

    // Rows of a table in tiles, one an index. Measured: a smaller table takes as long
    // either way.
    bool CardDevice::gains_in_rows(
        const Operand& in, const Operand& index, int dim
    ) const {
        constexpr int64_t kLeastRows = 256;
        const DType dtype = in.dtype();
        bool rows = (
            in.base.layout == Layout::tile && in.shape.size() == 2 && dim == 0 &&
            in.shape[0] >= kLeastRows && in.shape[1] > 1 &&
            (dtype == DType::bf16 || dtype == DType::fp32)
        );
        for (int c = 0; rows && c < cards(); ++c) {
            const View &from = in.views[c], &by = index.views[c];
            rows = (
                from.strides[1] == 1 && from.strides[0] > 0 &&
                (by.sizes[1] == 1 || by.strides[1] == 0) &&
                (by.sizes[0] == 1 || by.strides[0] == 1)
            );
        }
        return rows;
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
            CallKey::of(target, value),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                const plan::View to = see(target), from = see(value);
                plan::plan_move(from.sizes, from, to, at, commands);
            });
    }

    void CardDevice::concat(Operands inputs, int dim, const Operand& out) {
        std::vector<Tensor> operands{out.base};
        CallKey key = CallKey::of(dim, inputs, out);
        for (const Operand& in : inputs) {
            operands.push_back(in.base);
        }
        run("concat",
            std::move(operands),
            std::move(key),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                std::vector<plan::View> parts;
                for (const Operand& in : inputs) {
                    parts.push_back(see(in));
                }
                plan::plan_concat(parts, dim, see(out), at, commands);
            });
    }

    void CardDevice::pad(
        const Operand& in, const Dims& before, double value, const Tensor& out
    ) {
        const Operand whole(out, cards());
        run("pad",
            {out, in.base},
            CallKey::of(before, value, in, out),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                const plan::View from = see(in), to = see(whole);
                const std::vector<int64_t> place(before.begin(), before.end());
                if (!plan::plan_pad(
                    from, place, to, word_of(out.dtype, value), at, commands
                )) {
                    fill(to, value, at, commands);
                    plan::View inner = to;
                    inner.sizes = from.sizes;
                    for (size_t d = 0; d < place.size(); ++d) {
                        inner.offset += place[d] * to.strides[d];
                    }
                    plan::plan_move(from.sizes, from, inner, at, commands);
                }
            });
    }

    void CardDevice::gather(
        const Operand& in, const Operand& index, int dim, const Tensor& out
    ) {
        const Operand whole(out, cards());
        run("gather",
            {out, in.base, index.base},
            CallKey::of(dim, in, index, out),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                // a card that has the moves' kernels alone walks the index
                const bool all = (
                    kernels_.at(static_cast<size_t>(plan::Kernel::lookup)) != 0
                );
                const auto plan = all ? plan::plan_lookup : plan::plan_gather;
                plan(see(in), dim, see(index), see(whole), at, commands);
            });
    }

    namespace {

        // `call`, whose steps are those of several operators.
        void as(const Whose& whose, const std::function<void()>& call) {
            Recorder& to = *Recorder::current();
            const size_t first = to.steps();
            const std::string where = std::exchange(to.where, {});
            const char* const before = std::exchange(current_op(), lasting(whose.op));
            call();
            current_op() = before;
            to.where = where;
            if (to.steps() != first) {
                to.together.push_back({first, to.steps(), whose.nodes});
            }
        }

        // For a kept call: what its command is made of.
        void tell(const std::function<Piece(std::string op)>& piece) {
            Recorder* const recorder = Recorder::current();
            if (recorder != nullptr && recorder->eager) {
                const char* const op = current_op();
                recorder->pieces.push_back(piece(op != nullptr ? op : "call"));
            }
        }

    }  // namespace

    void CardDevice::map(const Program& program, Operands inputs, Operands outputs) {
        if (!put_off(program, inputs, outputs)) {
            tell([&](std::string op) {
                return HeldMap{
                    program,
                    {inputs.begin(), inputs.end()},
                    {outputs.begin(), outputs.end()},
                    std::move(op),
                    -1,
                    {}
                };
            });
            map_now(program, inputs, outputs);
        }
    }

    // What the thread's graph holds back.
    HeldMaps& CardDevice::held_of(Recorder& recorder) {
        if (recorder.held != nullptr) {
            return *recorder.held;
        }
        recorder.held = std::make_unique<HeldMaps>(
            [this](const Joint& map, const Whose& whose) {
                as(whose, [&] {
                    if (map.fold) {
                        reduce_now(*map.fold, map.program, map.inputs, map.outputs[0]);
                    } else {
                        map_now(map.program, map.inputs, map.outputs);
                    }
                });
            },
            [this](const HeldProduct& one, const Whose& whose) {
                as(whose, [&] {
                    matmul_now(one.a, one.b, one.bias, {}, {}, {}, one.out);
                });
            },
            [this](
                std::span<const HeldProduct* const> products,
                const Joint& map,
                const Whose& whose
            ) {
                bool made = false;
                as(whose, [&] {
                    made = end_products(products, map);
                });
                return made;
            }
        );
        return *recorder.held;
    }

    bool CardDevice::put_off(
        const Program& program,
        Operands inputs,
        Operands outputs,
        const std::optional<Fold>& fold
    ) {
        Recorder* const recorder = Recorder::current();
        if (recorder == nullptr || !recorder->joins) {
            return false;
        }
        if (fold && (!recorder->held || !recorder->held->has_maker(inputs[0].base))) {
            return false;
        }
        HeldMaps& held = held_of(*recorder);
        const bool fresh = std::all_of(
            outputs.begin(), outputs.end(), [&](const Operand& out) {
                bool whole = true;  // all its memory, an image's pixels as rows too
                for (int c = 0; c < cards(); ++c) {
                    whole = whole && in_order(out.views[c], out.base.local(cards(), c));
                }
                return (
                    whole && !recorder->knows(out.base) &&
                    !held.has_maker(out.base)
                );
            }
        );
        if (!fresh) {
            return false;
        }
        const char *const op = current_op(), *const call = fold ? "reduce" : "map";
        held.hold(HeldMap{
            program,
            {inputs.begin(), inputs.end()},
            {outputs.begin(), outputs.end()},
            (op != nullptr ? op : call) + recorder->where,
            recorder->node,
            fold
        });
        return true;
    }

    void CardDevice::map_now(
        const Program& program, Operands inputs, Operands outputs
    ) {
        std::vector<Tensor> operands;
        for (const Operands list : {inputs, outputs}) {
            for (const Operand& operand : list) {
                operands.push_back(operand.base);
            }
        }
        run(
            "map",
            std::move(operands),
            CallKey::of(program, inputs, outputs),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                std::vector<plan::View> from, to;
                for (const Operand& in : inputs) {
                    from.push_back(see(in));
                }
                for (const Operand& out : outputs) {
                    to.push_back(see(out));
                }
                const plan::Program steps = program_of(program, see);
                plan::plan_map(
                    steps, from, to, list(outputs[0].start(see.card)), at, commands
                );
            },
            program.drawn()
        );
    }

    // The products and windows that a card has planned, and their tables.
    void CardDevice::free_tables(int card) {
        for (
            const auto& dropped : {products_[card].dropped(), windows_[card].dropped()}
        ) {
            for (const uint32_t at : dropped) {
                tables_[card].erase(at);
            }
        }
    }

    bool CardDevice::forget_plans() {
        const auto lock = planning();
        bool any = false;
        for (int c = 0; c < cards(); ++c) {
            any = products_[c].clear() || any;
            any = windows_[c].clear() || any;
            free_tables(c);
        }
        return any;
    }

    // ---- products ----

    // Before a call that locks the plans: what is held may be products, which do too.
    void CardDevice::give_held(std::span<const Tensor> operands, const Tensor& out) {
        before_reading(operands);
        Recorder* const recorder = Recorder::current();
        if (recorder != nullptr && recorder->held != nullptr) {
            recorder->held->give_readers(out);
        }
    }

    void CardDevice::product(
        const char* name,
        std::initializer_list<const Operand*> inputs,
        const Tensor& out,
        const ProductPlanner& plan,
        bool together
    ) {
        const Operand whole(out, cards());
        std::vector<Tensor> operands{out};
        for (const Operand* in : inputs) {
            if (in->base) {
                operands.push_back(in->base);
            }
        }
        give_held(operands, out);
        const auto lock = planning();  // until the calls hold the tables
        for (int c = 0; c < cards(); ++c) {
            free_tables(c);
        }
        run(name,
            std::move(operands),
            CallKey::none(),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                const int c = see.card;
                std::vector<plan::View> views;
                for (const Operand* in : inputs) {
                    views.push_back(in->base ? see(*in, true) : plan::View{});
                }
                plan::View to = see(whole);
                if (together && to.store.count() != 0) {
                    const int64_t n = to.store.width();
                    to.store.shape = {to.store.count() / n, n};
                }
                plan::into_tiles(to.store, at, commands, [&](const plan::Store& tiles) {
                    return plan(c, views, tiles, phases(), at, products_[c], commands);
                });
            });
    }

    // A card to plan for alone: it gives no memory.
    plan::Card CardDevice::estimated() const {
        const CardSpec& spec = queue_->spec(0);
        return {
            workers(0),
            queue_->banks(),
            {},
            spec.columns,
            spec.panels,
            spec.core_arena,
            asking()
        };
    }

    // For one plan: lets an interrupt end it once it has gone on for so long, and
    // again after as long.
    std::function<void()> CardDevice::asking() const {
        using Clock = std::chrono::steady_clock;
        return [queue = queue_.get(), since = Clock::now()]() mutable {
            if (Clock::now() - since > std::chrono::milliseconds(50)) {
                queue->look();
                since = Clock::now();
            }
        };
    }

    // What is planned and kept is one thread's at a time. Its look() may need what a
    // thread that waits here holds, so that one waits without it.
    std::unique_lock<std::mutex> CardDevice::planning() {
        std::unique_lock lock(products_lock_, std::try_to_lock);
        if (!lock) {
            queue_->aside([&] {
                lock.lock();
            });
        }
        return lock;
    }

    bool CardDevice::scales_sooner(
        const Operand& a, DType b, int64_t n, DType out, bool biased, bool copied
    ) {
        return ends_sooner(a, b, n, out, biased, nullptr, 0, copied ? 2 : 1);
    }

    bool CardDevice::ends_sooner(
        const Operand& a,
        DType b,
        int64_t n,
        DType out,
        bool biased,
        const plan::Formula* formula,
        int gates,
        int scaled
    ) {
        const Dims& sizes = a.local(0);
        std::vector<int64_t> key(sizes.begin(), sizes.end());
        for (
            const int64_t more :
            {
                n,
                int64_t(a.dtype()),
                int64_t(b),
                int64_t(out),
                int64_t(biased),
                int64_t(formula ? formula->cost : 0),
                int64_t(formula ? formula->spares : 0),
                int64_t(gates),
                int64_t(scaled),
                int64_t(phases())
            }
        ) {
            key.push_back(more);
        }
        const auto lock = planning();
        const auto found = ends_.find(key);
        if (found != ends_.end()) {
            return found->second;
        }
        const bool sooner = plan::ends_sooner(
            {sizes.begin(), sizes.end() - 1},
            sizes.back(),
            n,
            static_cast<uint8_t>(a.dtype()),
            static_cast<uint8_t>(b),
            static_cast<uint8_t>(out),
            biased,
            formula,
            gates,
            scaled,
            phases(),
            estimated(),
            products_[0]
        );
        ends_.emplace(std::move(key), sooner);
        return sooner;
    }

    bool CardDevice::totals_sooner(const Operand& a, const Operand& b, DType out) {
        const Dims &as = a.local(0), &bs = b.local(0);
        const int64_t m = as[as.size() - 2], n = bs.back(), k = as.count() / m;
        const std::vector<int64_t> key{
            m, k, n, int64_t(a.dtype()), int64_t(out), int64_t(phases())
        };
        const auto lock = planning();
        const auto found = totals_.find(key);
        if (found != totals_.end()) {
            return found->second;
        }
        const bool sooner = (
            plan::totals_sooner(
                m,
                k,
                n,
                static_cast<uint8_t>(a.dtype()),
                static_cast<uint8_t>(out),
                phases(),
                estimated(),
                products_[0]
            )
        );
        totals_.emplace(key, sooner);
        return sooner;
    }

    void CardDevice::matmul(
        const Operand& a,
        const Operand& b,
        const Operand& bias,
        const Operand& plus,
        const Ending& end,
        const Tensor& out
    ) {
        if (!put_off(a, b, bias, plus, end, out)) {
            if (!plus && !end.scale) {
                tell([&](std::string op) {
                    return HeldProduct{
                        a, b, bias, out, std::move(op), -1, {}, end.totals
                    };
                });
            }
            matmul_now(a, b, bias, plus, end, {}, out);
        }
    }

    namespace {

        // The rows [.., m, k] of a view as one matrix, by a copy where they do not lie so.
        plan::View rows_together(
            const plan::View& view,
            const plan::Card& at,
            std::vector<plan::Command>& commands
        ) {
            const size_t last = view.sizes.size() - 1;
            int64_t rows = 1, step = view.sizes[last];  // of a copy
            bool even = true;
            int64_t each = step;  // the stride of what is joined, the innermost first
            std::vector<int64_t> strides(last + 1, 1);
            for (size_t i = last; i-- > 0;) {
                strides[i] = step;
                step *= view.sizes[i];
                if (view.sizes[i] != 1) {
                    each = rows == 1 ? view.strides[i] : each;
                    even = even && view.strides[i] == each * rows;
                    rows *= view.sizes[i];
                }
            }
            const std::vector<int64_t> sizes{rows, view.sizes[last]};
            if (even) {
                return {view.store, sizes, {each, view.strides[last]}, view.offset};
            }
            plan::Store store{0, view.store.type, true, sizes};
            store.address = plan::scratch_of(store, at);
            const plan::View to{store, view.sizes, strides, 0};
            plan::plan_move(view.sizes, view, to, at, commands);
            return plan::View::whole(store);
        }

    }  // namespace

    void CardDevice::matmul_now(
        const Operand& a,
        const Operand& b,
        const Operand& bias,
        const Operand& plus,
        const Ending& end,
        const Formed& formed,
        const Tensor& out
    ) {
        const Operand totals(end.totals, cards());
        const Operand &two = formed.gate, &two_bias = formed.gate_bias;
        // What the bridge folds where a card has all rows, each card's part of them: by
        // one b a dense result's rows are one matrix.
        const bool together = (
            b.shape.size() == 2 && out.layout == Layout::row && out.shape.size() > 2 &&
            (!end.scale || end.scale.shape.count() == end.scale.shape.back())
        );
        product(
            "matmul",
            {&a, &b, &bias, &plus, &two, &two_bias, &totals, &end.scale},
            out,
            [&](
                int,
                const auto& in,
                const auto& to,
                auto fidelity,
                const auto& at,
                auto& products,
                auto& commands
            ) {
                plan::View from = in[0], more = in[3];
                if (together) {
                    from = rows_together(from, at, commands);
                    more = plus.base ? rows_together(more, at, commands) : more;
                }
                const plan::View* row = bias.base ? &in[2] : nullptr;
                const plan::View* sum = plus.base ? &more : nullptr;
                const plan::Gate gate{
                    two.base ? &in[4] : nullptr, two_bias.base ? &in[5] : nullptr
                };
                const plan::Store* line = totals.base ? &in[6].store : nullptr;
                const plan::View* scale = end.scale.base ? &in[7] : nullptr;
                return (
                    plan::plan_matmul(
                        from,
                        in[1],
                        row,
                        sum,
                        formed.formula,
                        gate,
                        to,
                        line,
                        scale,
                        fidelity,
                        at,
                        products,
                        commands
                    )
                );
            },
            together
        );
    }

    bool CardDevice::put_off(
        const Operand& a,
        const Operand& b,
        const Operand& bias,
        const Operand& plus,
        const Ending& end,
        const Tensor& out
    ) {
        Recorder* const recorder = Recorder::current();
        if (
            recorder == nullptr || !recorder->joins || plus || end.totals ||
            end.scale || b.shape.size() != 2 || a.shape.size() != out.shape.size() ||
            out.dtype != DType::bf16 || out.layout != Layout::tile ||
            out.placement.kind == Placement::kPartial || recorder->knows(out)
        ) {
            return false;
        }
        const Tensor read[] = {a.base, b.base, bias.base};
        before_reading({read, bias ? 3u : 2u});
        const char* const op = current_op();
        held_of(*recorder).hold(HeldProduct{
            a,
            b,
            bias,
            out,
            (op != nullptr ? op : "matmul") + recorder->where,
            recorder->node
        });
        return true;
    }

    namespace {

        // The program as the planner takes it, if it is of inputs and numbers alone.
        std::optional<plan::Program> plain(const Program& from) {
            if (!from.draws.empty() || !from.changing.empty() || from.halves()) {
                return std::nullopt;
            }
            plan::Program to;
            for (const Step& s : from.steps) {
                const auto op = static_cast<plan::Op>(s.op);
                if (s.kind == Kind::i || op == plan::Op::index) {
                    return std::nullopt;
                }
                to.steps.push_back({op, false, s.dst, s.a, s.b, s.c});
            }
            to.outputs = from.outputs;
            to.integer = {false};
            to.scalars = from.scalars;
            return to;
        }

        // Which half of a product's result an operand is, or 2: the whole; else -1.
        int place_of(const Operand& in, const Tensor& out, int cards) {
            const int last = out.shape.size() - 1;
            const int64_t all = out.shape[last], n = in.shape.back();
            const bool half = n * 2 == all;
            if (
                in.base.storage != out.storage || in.base.offset != out.offset ||
                in.dtype() != out.dtype || in.shape.size() != out.shape.size() ||
                !(in.placement == out.placement) || (n != all && !half) ||
                (half && (n % 32 != 0 || out.placement == Placement::split(last)))
            ) {
                return -1;
            }
            for (const int part : {2, 0, 1}) {
                bool is = half == (part != 2);
                for (int c = 0; c < cards && is; ++c) {
                    View view = View::whole(out.local(cards, c));
                    if (half) {
                        view.sizes[last] = n;
                        view.offset += part * n * view.strides[last];
                    }
                    is = in.views[c] == view;
                }
                if (is) {
                    return part;
                }
            }
            return -1;
        }

        // Half of the last dim of a matrix or of its bias.
        Operand half_of(const Operand& whole, int part) {
            if (!whole) {
                return {};
            }
            Operand out = whole;
            const int last = out.shape.size() - 1;
            const int64_t n = out.shape[last] / 2;
            out.shape[last] = n;
            for (View& view : out.views) {
                view.sizes[last] = n;
                view.offset += part * n * view.strides[last];
            }
            return out;
        }

        // Whether two products are of the same a, by matrices that lie alike.
        bool twins(const HeldProduct& x, const HeldProduct& y) {
            const auto alike = [](const Operand& one, const Operand& two) {
                if (!one || !two) {
                    return !one && !two;
                }
                bool is = (
                    one.dtype() == two.dtype() && one.shape == two.shape &&
                    one.placement == two.placement && one.base.shape == two.base.shape
                );
                for (size_t c = 0; c < one.views.size() && is; ++c) {
                    View there = two.views[c];
                    there.offset = one.views[c].offset;
                    is = one.views[c] == there;
                }
                return is;
            };
            return (
                same(x.a, y.a) && alike(x.b, y.b) && alike(x.bias, y.bias) &&
                x.out.shape == y.out.shape && x.out.placement == y.out.placement
            );
        }

    }  // namespace

    bool CardDevice::end_products(
        std::span<const HeldProduct* const> products, const Joint& map
    ) {
        const size_t count = map.inputs.size();
        const auto program = plain(map.program);
        const Operand& to = map.outputs[0];
        const HeldProduct& one = *products[0];
        Dims shape = one.out.shape;
        shape[shape.size() - 1] = to.shape.back();
        if (
            !program || count > 2 || to.dtype() != DType::bf16 ||
            to.base.layout != Layout::tile || to.base.shape != shape ||
            to.shape != shape || !(to.placement == one.out.placement) ||
            (products.size() == 2 && !twins(one, *products[1]))
        ) {
            return false;
        }
        // Each input's matrix and bias.
        std::vector<std::pair<Operand, Operand>> of;
        std::vector<int> parts;
        for (const Operand& in : map.inputs) {
            const bool second = in.base.storage != one.out.storage;
            const HeldProduct& from = *products[second ? products.size() - 1 : 0];
            const int part = place_of(in, from.out, cards());
            if (part < 0 || (part != 2) != (count == 2 && products.size() == 1)) {
                return false;
            }
            parts.push_back(part);
            of.push_back(
                part == 2 ? std::pair(from.b, from.bias)
                          : std::pair(half_of(from.b, part), half_of(from.bias, part))
            );
        }
        auto formula = plan::formula_of(*program, false);
        if (count == 2) {
            const auto turned = plan::formula_of(*program, true);
            const auto worth = [](const std::optional<plan::Formula>& f) {
                return f ? f->spares * 1000 + f->cost : 1 << 20;
            };
            if (worth(turned) < worth(formula)) {
                formula = turned;
                std::swap(of[0], of[1]);
            }
        }
        const int64_t n = to.local(0).back();
        const int gates = count == 1 ? 0 : products.size();
        if (
            !formula ||
            !ends_sooner(
                one.a,
                one.b.dtype(),
                n,
                DType::bf16,
                static_cast<bool>(one.bias),
                &*formula,
                gates,
                0
            )
        ) {
            return false;
        }
        Formed formed{&*formula};
        if (count == 2) {
            formed.gate = of[1].first;
            formed.gate_bias = of[1].second;
        }
        matmul_now(one.a, of[0].first, of[0].second, {}, {}, formed, to.base);
        return true;
    }

    namespace {

        // Whether a map is x + y of two tensors of its result's shape.
        bool is_sum(const HeldMap& map) {
            const std::vector<Step>& steps = map.program.steps;
            return (
                steps.size() == 3 && steps[0].op == Op::input &&
                steps[1].op == Op::input && steps[2].op == Op::add &&
                map.inputs.size() == 2 && map.outputs.size() == 1 &&
                map.program.outputs.size() == 1 && !map.fold &&
                steps[0].a != steps[1].a &&
                std::ranges::all_of(map.inputs, [&](const Operand& in) {
                    const DType type = in.dtype();
                    return in.shape == map.outputs[0].shape &&
                        in.placement == map.outputs[0].placement &&
                        (type == DType::bf16 || type == DType::fp32);
                })
            );
        }

        // `one` with its dims in another order: the same elements.
        Operand turned(Operand one, const Dims& order) {
            one.shape = permuted(one.shape, order);
            for (View& view : one.views) {
                view.sizes = permuted(view.sizes, order);
                view.strides = permuted(view.strides, order);
            }
            return one;
        }

        // The order of its dims in which a sum reads what `made` is; empty: none. A
        // map goes through an image as it lies, a convolution's result is by channels.
        Dims order_of(const Operand& term, const Operand& made) {
            const View &from = term.views[0], &to = made.views[0];
            Dims order;
            if (!(term.placement == Placement::same())) {
                return order;
            }
            for (int d = 0; d < to.sizes.size(); ++d) {
                int at = 0;
                while (
                    at < from.sizes.size() &&
                    (from.sizes[at] != to.sizes[d] || from.strides[at] != to.strides[d])
                ) {
                    ++at;
                }
                if (at == from.sizes.size()) {
                    return {};
                }
                order.push_back(at);
            }
            return order;
        }

        // Whether a map makes, of `made` whole, a tensor with each element in the place
        // it had.
        bool in_place(const HeldMap& map, const Operand& made) {
            if (map.inputs.size() != 1 || map.outputs.size() != 1 || map.fold) {
                return false;
            }
            const Operand &in = map.inputs[0], &out = map.outputs[0];
            const Tensor &from = in.base, &to = out.base;
            return (
                from.storage == made.base.storage && from.dtype == made.base.dtype &&
                from.offset == made.base.offset && to.offset == made.base.offset &&
                from.shape == made.base.shape && to.shape == from.shape &&
                from.layout == made.base.layout && to.layout == from.layout &&
                from.placement == to.placement && in.placement == out.placement &&
                in.placement.kind != Placement::kPartial && in.views == out.views &&
                in.shape.count() == from.shape.count()
            );
        }

        // Whether it is a cast between the floats that products are made in.
        bool is_cast(const HeldMap& map) {
            const auto real = [](const Operand& one) {
                return one.dtype() == DType::bf16 || one.dtype() == DType::fp32;
            };
            return (
                map.program.steps.size() == 1 &&
                map.program.steps[0].op == Op::input && map.inputs.size() == 1 &&
                map.outputs.size() == 1 && real(map.inputs[0]) && real(map.outputs[0])
            );
        }

        int readers_of(std::vector<Piece>& pieces, const Tensor& out) {
            int count = 0;
            for (Piece& piece : pieces) {
                each_tensor(
                    piece,
                    [&](const Tensor& t) {
                        count += t.storage == out.storage;
                    },
                    [](const Tensor&) {
                    }
                );
            }
            return count;
        }

        // Makes a product, a convolution or a norm of rows in the type that a cast
        // which alone reads it gives it, where it stands. A product and the sums
        // beside it have one type: both are cast, or none.
        void casts_in_makers(
            std::vector<Piece>& pieces,
            const std::function<bool(const Tensor& out)>& wanted
        ) {
            for (size_t i = 0; i < pieces.size(); ++i) {
                std::vector<Operand> made;
                bool to_half = false;  // the one type it can be made in
                if (const auto* const one = std::get_if<HeldProduct>(&pieces[i])) {
                    made.emplace_back(one->out, one->a.views.size());
                    if (one->totals) {
                        made.emplace_back(one->totals, one->a.views.size());
                    }
                } else if (
                    const auto* const window = std::get_if<HeldWindow>(&pieces[i])
                ) {
                    made.push_back(window->out);
                } else if (const auto* const norm = std::get_if<HeldNorm>(&pieces[i])) {
                    to_half = true;
                    if (norm->dims == 1u << (norm->x.shape.size() - 1)) {
                        made.push_back(norm->y);
                    }
                }
                std::vector<size_t> casts;
                for (const Operand& one : made) {
                    for (size_t k = i + 1; k < pieces.size(); ++k) {
                        const auto* const map = std::get_if<HeldMap>(&pieces[k]);
                        if (
                            map != nullptr && is_cast(*map) && in_place(*map, one) &&
                            (!to_half || map->outputs[0].dtype() == DType::bf16) &&
                            !wanted(one.base) && readers_of(pieces, one.base) == 1
                        ) {
                            casts.push_back(k);
                            break;
                        }
                    }
                }
                const auto to = [&](size_t which) -> const Tensor& {
                    return std::get<HeldMap>(pieces[casts[which]]).outputs[0].base;
                };
                if (
                    made.empty() || casts.size() != made.size() ||
                    to(0).dtype != to(casts.size() - 1).dtype
                ) {
                    continue;
                }
                if (auto* const one = std::get_if<HeldProduct>(&pieces[i])) {
                    one->out = to(0);
                    if (one->totals) {
                        one->totals = to(1);
                    }
                } else if (auto* const window = std::get_if<HeldWindow>(&pieces[i])) {
                    window->out.base = to(0);
                } else {
                    std::get<HeldNorm>(pieces[i]).y.base = to(0);
                }
                std::visit(
                    [&](auto& one) {
                        if constexpr (requires { one.also; }) {
                            for (const size_t k : casts) {
                                const auto& map = std::get<HeldMap>(pieces[k]);
                                one.op += "+" + map.op;
                                one.also.push_back(map.node);
                            }
                        }
                    },
                    pieces[i]
                );
                std::ranges::sort(casts, std::greater<>());
                for (const size_t k : casts) {
                    pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(k));
                }
            }
        }

        // Makes the sum that alone reads a product or a convolution a part of it, in
        // the sum's place: what it adds is there.
        void sums_in_products(
            std::vector<Piece>& pieces,
            const std::function<bool(const Tensor& out)>& wanted
        ) {
            for (size_t k = 1; k < pieces.size(); ++k) {
                const auto* const map = std::get_if<HeldMap>(&pieces[k]);
                if (map == nullptr || !is_sum(*map)) {
                    continue;
                }
                for (size_t i = k; i-- > 0;) {  // the later of two first
                    auto* const product = std::get_if<HeldProduct>(&pieces[i]);
                    auto* const window = std::get_if<HeldWindow>(&pieces[i]);
                    if (product == nullptr && window == nullptr) {
                        continue;
                    }
                    Operand to = map->outputs[0];
                    Operand terms[] = {map->inputs[0], map->inputs[1]};
                    const Operand made = (
                        product != nullptr
                            ? Operand(product->out, to.views.size())
                            : window->out
                    );
                    const size_t term = terms[0].base.storage == made.base.storage
                        ? 0 : 1;
                    if (window != nullptr && !same(terms[term], made)) {
                        const Dims order = order_of(terms[term], made);
                        if (order.size() != to.shape.size()) {
                            continue;
                        }
                        for (Operand* const one : {&to, &terms[0], &terms[1]}) {
                            *one = turned(std::move(*one), order);
                        }
                    }
                    if (
                        !same(terms[term], made) ||
                        (product != nullptr ? product->plus : window->plus) ||
                        (product != nullptr && product->totals) ||
                        made.base.layout != to.base.layout ||
                        !(made.base.shape == to.base.shape) ||
                        (product != nullptr ? !to.whole() : to.views != made.views) ||
                        to.placement.kind == Placement::kPartial ||
                        wanted(made.base) || readers_of(pieces, made.base) != 1
                    ) {
                        continue;
                    }
                    Piece whole = pieces[i];
                    std::visit(
                        [&](auto& one) {
                            if constexpr (requires { one.plus; }) {
                                one.plus = terms[1 - term];
                                one.op += "+" + map->op;
                                one.also.push_back(map->node);
                                if constexpr (requires { one.out.base; }) {
                                    one.out = to;
                                } else {
                                    one.out = to.base;
                                }
                            }
                        },
                        whole
                    );
                    pieces[k] = std::move(whole);
                    pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(i));
                    --k;
                    break;
                }
            }
        }

    }  // namespace

    void CardDevice::join(
        std::vector<Piece> pieces,
        const std::function<bool(const Tensor& out)>& wanted
    ) {
        casts_in_makers(pieces, wanted);
        sums_in_products(pieces, wanted);
        HeldMaps& held = held_of(*Recorder::current());
        const auto whose = [](const auto& one) {
            Whose of{one.op, {one.node}};
            if constexpr (requires { one.also; }) {
                of.nodes.insert(of.nodes.end(), one.also.begin(), one.also.end());
            }
            return of;
        };
        for (Piece& piece : pieces) {
            if (auto* const map = std::get_if<HeldMap>(&piece)) {
                if (map->fold && !held.has_maker(map->inputs[0].base)) {
                    held.give_maker(map->inputs[0].base);  // a product
                    as(whose(*map), [&] {
                        reduce_now(
                            *map->fold, map->program, map->inputs, map->outputs[0]
                        );
                    });
                    continue;
                }
                held.hold(std::move(*map));
            } else if (auto* const product = std::get_if<HeldProduct>(&piece)) {
                const Tensor& out = product->out;
                if (
                    !product->plus && !product->totals &&
                    product->b.shape.size() == 2 &&
                    product->a.shape.size() == out.shape.size() &&
                    out.dtype == DType::bf16 && out.layout == Layout::tile &&
                    out.placement.kind != Placement::kPartial
                ) {
                    for (const Operand* in : {&product->a, &product->b, &product->bias}) {
                        if (*in) {
                            held.give_maker(in->base);
                        }
                    }
                    held.hold(std::move(*product));
                    continue;
                }
                as(whose(*product), [&] {
                    matmul_now(
                        product->a,
                        product->b,
                        product->bias,
                        product->plus,
                        {product->totals, {}},
                        {},
                        out
                    );
                });
            } else if (const auto* const norm = std::get_if<HeldNorm>(&piece)) {
                held.give_maker(norm->x.base);
                as(whose(*norm), [&] {
                    normalize_now(*norm);
                });
            } else {
                const HeldWindow& window = std::get<HeldWindow>(piece);
                as(whose(window), [&] {
                    conv_now(window);
                });
            }
        }
        held.give_all();
    }

    void CardDevice::conv(
        const Operand& x,
        const Operand& w,
        const Operand& bias,
        const Operand& plus,
        const Window& window,
        const Operand& out
    ) {
        const HeldWindow one{x, w, bias, plus, out, window, {}};
        if (!plus) {
            tell([&](std::string op) {
                HeldWindow told = one;
                told.op = std::move(op);
                return told;
            });
        }
        conv_now(one);
    }

    void CardDevice::conv_now(const HeldWindow& one) {
        const auto& [x, w, bias, plus, out, window, op, node, also] = one;
        const plan::Window how = window_of(window);
        product(
            "conv",
            {&x, &w, &bias, &plus},
            out.base,
            [&](int c, const auto& in, const auto& to, auto fidelity, auto&... at) {
                const plan::View* line = bias.base ? &in[2] : nullptr;
                const plan::View* sum = plus.base ? &in[3] : nullptr;
                const std::vector<int64_t> sizes = list(out.views[c].sizes);
                return (
                    plan::plan_conv(
                        in[0], in[1], line, sum, how, sizes, to, fidelity, at...
                    )
                );
            }
        );
    }

    void CardDevice::conv_weight_grad(
        const Operand& grad, const Operand& x, const Window& window, const Operand& dw
    ) {
        const plan::Window how = window_of(window);
        product(
            "conv_weight_grad",
            {&grad, &x},
            dw.base,
            [&](int c, const auto& in, const auto& to, auto fidelity, auto&... at) {
                const View& seen = dw.views[c];
                const plan::View out{
                    to, list(seen.sizes), list(seen.strides), seen.offset
                };
                return (
                    plan::plan_conv_weight_grad(in[0], in[1], how, out, fidelity, at...)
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
        Fold how{op, dims, correction, 1, {}};
        for (int i = 0; i < in.shape.size(); ++i) {
            how.count *= dims >> i & 1 ? static_cast<double>(in.shape[i]) : 1;
        }
        for (const View& view : in.views) {
            how.sizes.push_back(view.sizes);
        }
        const Program program = values.lower();
        const Operand whole(out, cards());
        // which of two equal values comes first hangs on how they are rounded
        const bool sums = op == ReduceOp::sum || op == ReduceOp::mean;
        if (!sums || !put_off(program, {&in, 1}, {&whole, 1}, how)) {
            if (sums) {
                tell([&](std::string op) {
                    return HeldMap{program, {in}, {whole}, std::move(op), -1, how};
                });
            }
            reduce_now(how, program, {&in, 1}, whole);
        }
    }

    void CardDevice::reduce_now(
        const Fold& how, const Program& program, Operands inputs, const Operand& out
    ) {
        // of a card that holds no elements: what changes no other's term
        const bool most = how.op == ReduceOp::max, least = how.op == ReduceOp::min;
        const double big = is_float(out.dtype()) ? INFINITY : INT32_MAX;
        const double neutral = most ? -big : least ? big : 0;
        const plan::Reduction as{
            static_cast<plan::ReduceOp>(how.op), how.dims, how.correction, how.count
        };
        std::vector<Tensor> operands{out.base};
        for (const Operand& in : inputs) {
            operands.push_back(in.base);
        }
        CallKey key = (
            CallKey::of(
                how.op, how.dims, how.correction, how.count, program, inputs, out
            )
        );
        for (const Dims& sizes : how.sizes) {
            key.add(sizes);
        }
        run("reduce",
            std::move(operands),
            std::move(key),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                const Dims& sizes = how.sizes[see.card];
                const plan::View to = see(out);
                if (sizes.count() == 0) {
                    fill(to, neutral, at, commands);
                    return;
                }
                std::vector<plan::View> from;
                for (const Operand& in : inputs) {
                    from.push_back(see(in));
                }
                const plan::Program steps = program_of(program, see);
                plan::plan_reduce(as, steps, from, list(sizes), {to}, at, commands);
            });
    }

    static_assert(Device::kMostNorms == plan::kMostTensors);

    // Its program's turn on every worker (Queue::own).
    void CardDevice::own(
        std::span<const OwnCall> each,
        std::span<const Tensor> inputs,
        std::span<const Tensor> outs
    ) {
        count("own");
        Turn::Commands runs;
        for (int c = 0; c < cards(); ++c) {
            const OwnCall& call = each[c];
            Command run;
            run.handler = call.handler;
            run.program = call.own.field;
            run.cores = call.cores;
            run.chained = run.bare = true;
            for (size_t i = 0; i < call.arguments.size(); ++i) {
                const int64_t given = call.arguments[i];
                if (given >= 0) {
                    run.args.at(i) = static_cast<uint32_t>(given);
                    continue;
                }
                const size_t tensor = -1 - given, first = inputs.size();
                run.args.at(i) =
                    address(tensor < first ? inputs[tensor] : outs[tensor - first], c);
            }
            runs.push_back(run);
        }
        const auto turn = [&] {
            Turn made;
            for (int c = 0; c < cards(); ++c) {
                const OwnCall& call = each[c];
                const auto of = [&](uint32_t handler, const OwnCall::Loaded& program) {
                    Command command;
                    command.handler = handler;
                    command.program = program.field;
                    command.cores = workers(c);
                    command.chained = true;
                    if (handler == KM_HANDLER_LOAD) {
                        command.bare = true;
                        command.args[0] = program.record;
                    }
                    return command;
                };
                Command settle = of(call.settle, call.device);
                settle.flags = KM_FLAG_EXCLUSIVE;  // it waits for all before it
                made.settle.push_back(settle);
                made.load.push_back(of(KM_HANDLER_LOAD, call.own));
                made.back.push_back(of(KM_HANDLER_LOAD, call.device));
                if (call.clear != 0) {  // on every card: the class is the same
                    made.clear.push_back(of(call.clear, call.device));
                }
            }
            return made;
        };
        Recorder::breaks("a class of one's own");
        before_reading(inputs);
        queue_->own("own", inputs, outs, std::move(runs), turn);
    }

    void CardDevice::norms(NormTerm term, Operands inputs, const Tensor& out) {
        std::vector<Tensor> all{out};
        for (const Operand& in : inputs) {
            all.push_back(in.base);
        }
        run("reduce",
            all,
            CallKey::of(term, inputs, out),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                std::vector<plan::View> from;
                for (const Operand& in : inputs) {
                    from.push_back(see(in));
                }
                plan::plan_tensors(
                    static_cast<plan::NormTerm>(term), from, see(out), at, commands
                );
            });
    }

    void CardDevice::softmax(const Operand& in, int dim, bool log, const Tensor& out) {
        run("softmax",
            {out, in.base},
            CallKey::of(dim, log, in, out),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                if (in.local(see.card).count() != 0) {
                    plan::plan_softmax(see(in), dim, log, see(out), at, commands);
                }
            });
    }

    void CardDevice::softmax_backward(
        const Operand& g, const Operand& y, int dim, bool log, const Tensor& dx
    ) {
        run("softmax_backward",
            {dx, g.base, y.base},
            CallKey::of(dim, log, g, y, dx),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                if (y.local(see.card).count() != 0) {
                    plan::plan_softmax_backward(
                        see(g), see(y), dim, log, see(dx), at, commands
                    );
                }
            });
    }

    void CardDevice::normalize(
        const Operand& x,
        const Operand& weight,
        const Operand& bias,
        uint32_t dims,
        bool centred,
        double eps,
        const Operand& y,
        const Operand& mean,
        const Operand& rstd,
        nn::Tail tail,
        bool ones
    ) {
        HeldNorm one{x, weight, bias, dims, centred, eps, y, mean, rstd, tail, ones, {}};
        tell([&](std::string op) {
            HeldNorm told = one;
            told.op = std::move(op);
            return told;
        });
        normalize_now(one);
    }

    void CardDevice::normalize_now(const HeldNorm& one) {
        const auto& [
            x, weight, bias, dims, centred, eps, y, mean, rstd, tail, ones, op, node, also
        ] = one;
        run("normalize",
            given({y.base, mean.base, rstd.base, x.base, weight.base, bias.base}),
            CallKey::of(dims, centred, eps, x, weight, bias, y, mean, rstd, tail, ones),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                if (x.local(see.card).count() != 0) {
                    plan::plan_normalize(
                        see(x),
                        see.maybe(weight),
                        see.maybe(bias),
                        dims,
                        centred,
                        eps,
                        see(y),
                        see.maybe(mean),
                        see.maybe(rstd),
                        tail,
                        ones,
                        at,
                        commands
                    );
                }
            });
    }

    void CardDevice::statistics(
        const Operand& x, uint32_t dims, const Operand& mean, const Operand& var
    ) {
        run("statistics",
            {mean.base, var.base, x.base},
            CallKey::of(dims, x, mean, var),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                if (x.local(see.card).count() != 0) {
                    plan::plan_statistics(
                        see(x), dims, see(mean), see(var), at, commands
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
            CallKey::of(dims, grad, x, mean, rstd, weight, dx, dweight, dbias),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                if (x.local(see.card).count() != 0) {
                    plan::plan_normalize_backward(
                        see(grad),
                        see(x),
                        see.maybe(mean),
                        see(rstd),
                        see.maybe(weight),
                        dims,
                        see.maybe(dx),
                        see.maybe(dweight),
                        see.maybe(dbias),
                        at,
                        commands
                    );
                } else {
                    for (const Tensor* sum : {&dweight, &dbias}) {
                        if (*sum && sum->local(cards(), see.card).count() != 0) {
                            fill(see(*sum), 0, at, commands);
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

    namespace {

        // `rows`: a mask and causal together, where the forward reads its rows.
        void plain_attention(
            const Attention& how, const Operand& q, const Operand& k, bool rows = false
        ) {
            const bool plain = (
                !(how.mask && how.causal && !rows) && how.offsets_q.empty()
            );
            if (!plain || q.shape[1] % k.shape[1] != 0 || how.scale < kLeastScale) {
                throw Error(
                    "attention: a mask with causal, packed sequences and a scale below "
                    "0.01 do not run on the cards yet; compose it under "
                    "torch.nn.attention.sdpa_kernel(SDPBackend.MATH)"
                );
            }
        }

        CallKey key_of(const Attention& how) {
            return CallKey::of(how.mask, how.causal, how.scale, how.dropout, how.draw);
        }

        // One card's part of what a call asks of the weights; `mask` is kept there.
        plan::Weighing weighing(
            const Attention& how, const Operand& q, const Views& see, plan::View& mask
        ) {
            plan::Weighing out;
            if (how.mask) {
                mask = see(how.mask);
                out.mask = &mask;
            }
            out.causal = how.causal;
            out.dropout = how.dropout;
            const Draw draw = see.draw(how.draw, 0);
            out.draw = {draw.seed, draw.offset, false, list(draw.steps)};
            const Dims first = q.start(see.card);
            for (int i = 0; i < 3; ++i) {
                out.draw.offset += static_cast<uint64_t>(first[i] * how.draw.steps[i]);
            }
            return out;
        }

        std::span<const Draw> draws_of(const Attention& how) {
            return {&how.draw, how.dropout > 0 ? size_t{1} : size_t{0}};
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
        return (attends(dtype, q, v, plain) && plan::fits_backward(q[1], v[1]));
    }

    int CardDevice::weight_bits() const {
        return phases() == nn::kHiFi2 ? 7 : 0;  // nn::Product, `flipped`
    }

    nn::Fidelity CardDevice::phases() {
        switch (numerics::current().fidelity) {
            case Fidelity::lofi:
                return nn::kLoFi;
            case Fidelity::hifi3:
                return nn::kHiFi3;
            case Fidelity::hifi4:
                return nn::kHiFi4;
            default:
                return nn::kHiFi2;
        }
    }

    void CardDevice::attention(
        const Operand& q,
        const Operand& k,
        const Operand& v,
        const Attention& how,
        const Operand& out,
        const Tensor& lse
    ) {
        const Dims kept = how.mask ? how.mask.shape : Dims{};
        const bool rows = (
            kept.size() == 4 && kept[2] == 1 && kept[3] == k.shape[2] && k.shape[2] > 1
        );
        plain_attention(how, q, k, rows);
        std::vector<Tensor> operands{q.base, k.base, v.base, out.base};
        if (lse) {
            operands.push_back(lse);
        }
        run(
            "attention",
            with_mask(operands, how.mask),
            CallKey::of(key_of(how), q, k, v, out, lse),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                if (q.local(see.card).count() == 0) {
                    return;
                }
                const plan::View sums = lse ? see(lse) : plan::View{};
                plan::View mask;
                plan::plan_attention(
                    see(q),
                    see(k),
                    see(v),
                    see(out),
                    lse ? &sums : nullptr,
                    how.scale,
                    weighing(how, q, see, mask),
                    phases(),
                    at,
                    commands
                );
            },
            draws_of(how)
        );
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
        const Operand& dv,
        const Operand& dscores
    ) {
        const Dims kept = how.mask ? how.mask.shape : Dims{};
        const bool rows = (
            kept.size() == 4 && kept[2] == 1 && kept[3] == k.shape[2] && k.shape[2] > 1
        );
        plain_attention(how, q, k, rows && !dscores);
        std::vector<Tensor> operands{
            grad.base,
            q.base,
            k.base,
            v.base,
            out.base,
            lse.base,
            dq.base,
            dk.base,
            dv.base
        };
        if (dscores) {
            operands.push_back(dscores.base);
        }
        run(
            "attention_backward",
            with_mask(operands, how.mask),
            CallKey::of(key_of(how), grad, q, k, v, out, lse, dq, dk, dv, dscores),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                if (q.local(see.card).count() == 0) {
                    return;
                }
                plan::View mask;
                const plan::View scores = dscores ? see(dscores) : plan::View{};
                plan::plan_attention_backward(
                    see(grad),
                    see(q),
                    see(k),
                    see(v),
                    see(out),
                    see(lse),
                    how.scale,
                    weighing(how, q, see, mask),
                    phases(),
                    see(dq),
                    see(dk),
                    see(dv),
                    dscores ? &scores : nullptr,
                    at,
                    commands
                );
            },
            draws_of(how)
        );
    }

    namespace {
        // The table of a max pooling with places, over the last dims of images.
        struct Pooling {
            std::vector<int64_t> in, out, kernel;
            plan::Window how;

            plan::Windows::Key key() const {
                plan::Windows::Key all{-1, int64_t(kernel.size())};
                for (
                    const auto& part :
                    {in, out, kernel, how.stride, how.before, how.dilation}
                ) {
                    all.insert(all.end(), part.begin(), part.end());
                }
                return all;
            }

            plan::WindowTable make(const plan::Card& card) const {
                const auto axes = plan::pool_axes(in, out, kernel, how);
                return plan::WindowMaker(axes, nn::kMoves, &how, card).make();
            }
        };
    }  // namespace

    bool CardDevice::pools(
        DType dtype,
        const Dims& in,
        const Dims& kernel,
        const Window& window,
        const Dims& out
    ) {
        if (dtype != DType::bf16) {
            return true;  // the kernel of dense rows takes any
        }
        const Pooling pool{list(in), list(out), list(kernel), window_of(window)};
        const auto lock = planning();
        const plan::WindowTable& table = windows_[0].of(pool.key(), [&] {
            return pool.make(estimated());
        });
        return plan::holds(table, queue_->spec(0).core_arena);
    }

    void CardDevice::max_pool(
        const Operand& x,
        const Dims& kernel,
        const Window& window,
        const Operand& out,
        const Operand& indices
    ) {
        if (x.base.dtype == DType::bf16) {
            const auto spatial = [](const Dims& all) {
                return std::vector<int64_t>(all.begin() + 2, all.end());
            };
            const Pooling pool{
                spatial(x.local(0)),
                spatial(out.local(0)),
                list(kernel),
                window_of(window)
            };
            const bool done = windowed("max_pool", x, out, indices, pool.key(), [&] {
                return pool.make(estimated());
            });
            if (!done) {
                throw std::runtime_error(
                    "max_pool: not one of those that pools() says"
                );
            }
            return;
        }
        run("max_pool",
            {x.base, out.base, indices.base},
            CallKey::of(
                kernel, window.stride, window.pad_low, window.dilation, x, out, indices
            ),
            [&](Views& see, auto&... at) {
                const plan::View places = see(indices);
                plan::plan_pool(
                    see(x), list(kernel), window_of(window), see(out), places, at...
                );
            });
    }

    // Runs the window of `key`, whose table `make` makes; false: no core holds what it
    // needs, and nothing is done.
    bool CardDevice::windowed(
        const char* name,
        const Operand& x,
        const Operand& out,
        const Operand& places,
        const plan::Windows::Key& key,
        const std::function<plan::WindowTable()>& make,
        int64_t each
    ) {
        std::vector<Tensor> operands{x.base, out.base};
        if (places.base) {
            operands.push_back(places.base);
        }
        give_held(operands, out.base);
        const auto lock = planning();  // until the call holds the table
        for (int c = 0; c < cards(); ++c) {
            free_tables(c);
            if (!plan::holds(windows_[c].of(key, make), queue_->spec(c).core_arena)) {
                return false;
            }
        }
        run(name,
            std::move(operands),
            CallKey::none(),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                plan::Windows& windows = windows_[see.card];
                const plan::View to = places.base ? see(places) : plan::View{};
                plan::plan_window(
                    see(x),
                    see(out),
                    places.base ? &to : nullptr,
                    each,
                    windows.of(key, make),
                    windows,
                    at,
                    commands
                );
            });
        return true;
    }

    namespace {
        plan::WindowTable table_of(const Weighing& how, const plan::Card& card) {
            plan::WindowAxes axes;
            const size_t missing = 3 - how.axes.size();
            const bool as_they_are = how.axes[0].weight.empty();
            for (size_t d = 0; d < how.axes.size(); ++d) {
                const Weighing::Axis& a = how.axes[d];
                axes[missing + d] = {
                    a.in, a.out, a.taps, a.from, a.weight, a.in_planes, a.out_planes
                };
            }
            const auto way = as_they_are ? nn::kMoves : nn::kWeighs;
            if (!how.located()) {
                return plan::WindowMaker(axes, way, nullptr, card).make();
            }
            plan::Window pool;
            pool.stride = {1};
            pool.before = {0};
            pool.dilation = {how.step};
            return plan::WindowMaker(axes, way, &pool, card, &how.first).make();
        }
    }  // namespace

    bool CardDevice::weighs(DType dtype, const Weighing& how) {
        if (dtype != DType::bf16) {
            return false;
        }
        const auto lock = planning();
        const plan::WindowTable& table = windows_[0].of({how.id}, [&] {
            return table_of(how, estimated());
        });
        return plan::holds(table, queue_->spec(0).core_arena);
    }

    void CardDevice::weigh(
        const Operand& x, const Weighing& how, const Operand& out, const Operand& places
    ) {
        const bool done = windowed(
            "weigh",
            x,
            out,
            places,
            {how.id},
            [&] {
                return table_of(how, estimated());
            },
            how.each
        );
        if (!done) {
            throw std::runtime_error("weigh: a card's cores have less memory");
        }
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
            CallKey::of(op, dim, target, index, source),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                plan::plan_scatter(
                    static_cast<nn::ScatterOp>(op),
                    see(whole).store,
                    dim,
                    see(index),
                    see(source),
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
        const CallKey key = CallKey::of(op, dim, in, out, indices);
        run("scan", given({in.base, out, indices}), key, [&](Views& see, auto&... at) {
            const plan::View* const places = see.maybe(indices);
            plan::plan_scan(
                static_cast<nn::ScanOp>(op), see(in), dim, see(out), places, at...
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
            CallKey::of(dim, descending, in, out, indices),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                plan::plan_sort(
                    see(in), dim, descending, see(values), see(places), at, commands
                );
            });
    }

    void CardDevice::solve(
        const Operand& a, const Operand& b, bool upper, bool unit, const Tensor& out
    ) {
        static_assert(kSolveRows == nn::kSolveMost);
        run("solve",
            {a.base, b.base, out},
            CallKey::of(upper, unit, a, b, out),
            [&](Views& see, auto&... at) {
                plan::plan_solve(
                    see(a), see(b), upper, unit, see(out), at...
                );
            });
    }

    void CardDevice::search(
        const Operand& sorted,
        const Operand& in,
        bool right,
        bool hits,
        const Tensor& out
    ) {
        run("search",
            {sorted.base, in.base, out},
            CallKey::of(right, hits, sorted, in, out),
            [&](Views& see, auto&... at) {
                plan::plan_search(see(sorted), see(in), right, hits, see(out), at...);
            });
    }

    Tensor CardDevice::nonzero(const Operand& in) {
        Recorder::breaks("a shape that the values decide");
        const Placement same = Placement::same();
        const auto rows = [&](const Dims& shape) {
            return empty(DType::i32, shape, same, true);
        };
        const Tensor counts = rows({plan::counts_of(in.shape.count())});
        Tensor out;
        const auto find = [&](std::vector<Tensor> operands) {
            const CallKey key = CallKey::of(in, counts, out);
            run("nonzero", std::move(operands), key, [&](Views& see, auto&... at) {
                const plan::View* const places = see.maybe(out);
                plan::plan_nonzero(
                    see(in),
                    see.maybe(counts)->store,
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

    void CardDevice::nms(const Operand& boxes, double threshold, const Tensor& flags) {
        const CallKey key = CallKey::of(threshold, boxes, flags);
        run("nms", {boxes.base, flags}, key, [&](Views& see, auto&... at) {
            plan::plan_nms(see(boxes), threshold, see.maybe(flags)->store, at...);
        });
    }

    void CardDevice::recode(const Tensor& in, const Tensor& out) {
        run("recode",
            {in, out},
            CallKey::of(Operand(in, cards()), Operand(out, cards())),
            [&](Views& see, const plan::Card& at, Commands& commands) {
                const plan::Store from = see(Operand(in, cards()), true).store;
                const plan::Store to = see(Operand(out, cards()), true).store;
                plan::plan_recode(from, to, at, commands);
            });
    }

}  // namespace knn
