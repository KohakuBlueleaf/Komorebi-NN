#include "bridge/card/plans.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <string>
#include <utility>

#include "queue/queue.hpp"
#include "queue/recording.hpp"

namespace knn {

    namespace {

        uint64_t mixed(uint64_t x) {
            x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9u;
            x = (x ^ x >> 27) * 0x94D049BB133111EBu;
            return x ^ x >> 31;
        }

        bool same_place(const Tensor& a, const Tensor& b) {
            return a.storage == b.storage && a.offset == b.offset;
        }

        uint64_t placed(const Placement& p) {
            const auto at = static_cast<uint64_t>(static_cast<uint32_t>(p.at));
            return uint64_t(p.kind) | uint64_t(p.combine) << 8 | at << 32;
        }

        // The first of `operands` that is `tensor`'s memory; their number: none.
        size_t number_of(const Tensor& tensor, std::span<const Tensor> operands) {
            size_t k = 0;
            while (k < operands.size() && !same_place(operands[k], tensor)) {
                ++k;
            }
            return k;
        }

    }  // namespace

    // ---- a call's key ----

    CallKey& CallKey::add(double value) {
        return add(std::bit_cast<uint64_t>(value));
    }

    CallKey& CallKey::add(std::string_view text) {
        add(text.size());
        for (size_t at = 0; at < text.size(); at += 8) {
            uint64_t word = 0;
            std::memcpy(&word, text.data() + at, std::min<size_t>(8, text.size() - at));
            add(word);
        }
        return *this;
    }

    CallKey& CallKey::add(const Dims& dims) {
        add(dims.size());
        for (const int64_t size : dims) {
            add(size);
        }
        return *this;
    }

    CallKey& CallKey::add(const Tensor& tensor) {
        if (!tensor) {
            return add(~uint64_t{0});
        }
        add(uint64_t(tensor.dtype) | uint64_t(tensor.layout) << 8);
        return add(placed(tensor.placement)).add(tensor.shape);
    }

    CallKey& CallKey::add(const Operand& operand) {
        add(operand.base);
        if (operand) {
            add(placed(operand.placement)).add(operand.shape);
            for (const View& view : operand.views) {
                add(view.sizes).add(view.strides).add(view.offset);
            }
        }
        return *this;
    }

    CallKey& CallKey::add(Operands operands) {
        add(operands.size());
        for (const Operand& operand : operands) {
            add(operand);
        }
        return *this;
    }

    CallKey& CallKey::add(const Draw& draw) {
        return add(draw.halves).add(draw.shares).add(draw.steps);
    }

    CallKey& CallKey::add(const Program& program) {
        add(program.steps.size());
        for (const Step& s : program.steps) {
            const uint64_t what = uint64_t(s.op) | uint64_t(s.kind) << 16;
            const uint64_t from = s.a | uint64_t{s.b} << 8 | uint64_t{s.c} << 16;
            add(what | uint64_t{s.dst} << 24 | from << 32);
        }
        add(program.outputs.size());
        for (size_t i = 0; i < program.outputs.size(); ++i) {
            add(program.outputs[i] | uint64_t(program.output_kinds[i]) << 8);
        }
        add(program.scalars.size());
        std::vector<double> scalars = program.scalars;
        add(program.changing.size());
        for (const Program::Changing& one : program.changing) {
            scalars[one.scalar] = 0;  // which it is, not what
            add(one.scalar | uint64_t{one.pair} << 8 | uint64_t{one.high} << 16);
        }
        for (const double value : scalars) {
            add(value);
        }
        add(program.draws.size());
        for (const Draw& draw : program.draws) {
            add(draw);
        }
        return *this;
    }

    CallKey& CallKey::alike(std::span<const Tensor> operands) {
        add(operands.size());
        for (size_t k = 0; k < operands.size(); ++k) {
            for (size_t other = 0; other < k; ++other) {
                const Tensor &a = operands[other], &b = operands[k];
                keeps_ = keeps_ && (a.storage != b.storage || a.offset == b.offset);
            }
            const size_t first = number_of(operands[k], operands);
            if (first != k) {
                add(k << 32 | first);
            }
        }
        return *this;
    }

    uint64_t CallKey::hash() const {
        uint64_t made = words_.size();
        for (const uint64_t word : words_) {
            made = (std::rotl(made, 23) ^ word) * 0x9E3779B97F4A7C15u;
        }
        return mixed(made);
    }

    // ---- operands ----

    uint32_t Views::shift(size_t storage) {
        constexpr uint32_t kLargestPage = kPageElements * 4;
        return static_cast<uint32_t>(mixed(storage + 1)) / kLargestPage * kLargestPage;
    }

    nn::plan::View Views::operator()(const Operand& operand, bool blocks) const {
        const Tensor& base = operand.base;
        if (is_block_float(base.dtype) && !blocks) {
            throw Error(
                std::string(name(base.dtype)) +
                " is read by products alone: this call takes a copy in bf16"
            );
        }
        const auto list = [](const Dims& dims) {
            return std::vector<int64_t>(dims.begin(), dims.end());
        };
        const View& view = operand.views[card];
        nn::plan::View out;
        out.store.address = address(base, card);
        if (apart_) {
            out.store.address += shift(number_of(base, operands_));
        }
        out.store.type = static_cast<uint8_t>(base.dtype);
        out.store.tiles = base.layout == Layout::tile;
        out.store.shape = list(base.local(cards_, card));
        out.sizes = list(view.sizes);
        out.strides = list(view.strides);
        out.offset = view.offset;
        return out;
    }

    uint32_t word_of(const Draw& draw, int which) {
        const uint64_t counter = draw.offset >> 1;
        const auto low = static_cast<uint32_t>(draw.seed);
        const auto high = static_cast<uint32_t>(draw.seed >> 32);
        switch (which) {
            case 0:
                return static_cast<uint32_t>(counter) + low;
            case 1:
                return static_cast<uint32_t>(counter >> 32) + high;
            default:
                return which == 2 ? low : high;
        }
    }

    // Words 0 to 3 of draw j go on by kDrawn + 8 j + 3, 7, 1 and 5, as no other word
    // does. Up, so that the counter's low word borrows nothing.
    constexpr uint32_t kDrawn = 0x2B6D4E00;

    Draw Views::draw(const Draw& given, size_t j) const {
        Draw out = given;
        if (apart_) {
            const auto by = static_cast<uint32_t>(kDrawn + 8 * j);
            const uint32_t low = word_of(given, 2) + by + 1;
            const uint32_t high = word_of(given, 3) + by + 5;
            out.seed = uint64_t{high} << 32 | low;
            // both counters' words by 2 more than the key's
            out.offset += (uint64_t{2} << 1) + (uint64_t{2} << 33);
        }
        return out;
    }

    // ---- what is kept ----

    size_t KeptPlan::bytes() const {
        size_t all = (
            sizeof(*this) + held_by(key) + held_by(scratch) + held_by(tables) +
            held_by(steps)
        );
        for (const Step& step : steps) {
            all += held_by(step.parts) + held_by(step.reads) + held_by(step.writes);
            for (const auto& part : step.parts) {
                if (part) {
                    all += (
                        held_by(part->block) + held_by(part->places) +
                        held_by(part->numbers)
                    );
                }
            }
        }
        return all;
    }

    std::shared_ptr<KeptPlan> learn(
        const CardCommands& made,
        const CardCommands& moved,
        std::span<const Tensor> operands,
        std::vector<Scratch> scratch,
        const std::vector<std::map<uint32_t, Tensor>>& tables,
        std::span<const Draw> draws
    ) {
        const size_t storages = operands.size() + scratch.size();
        const auto address_of = [&](size_t storage, int card) {
            return (
                storage < operands.size()
                    ? address(operands[storage], card)
                    : scratch[storage - operands.size()].address
            );
        };
        // the storage whose address `now` is, planned again as `then`; none: `storages`
        const auto storage_at = [&](uint32_t now, uint32_t then) {
            size_t k = 0;
            while (k < storages && Views::shift(k) != then - now) {
                ++k;
            }
            return k;
        };
        auto plan = std::make_shared<KeptPlan>();
        size_t most = 0;
        for (size_t c = 0; c < made.size(); ++c) {
            if (made[c].size() != moved[c].size()) {
                return nullptr;
            }
            most = std::max(most, made[c].size());
        }
        plan->steps.resize(most);
        for (size_t i = 0; i < most; ++i) {
            KeptPlan::Step& step = plan->steps[i];
            step.parts.resize(made.size());
            for (size_t c = 0; c < made.size(); ++c) {
                if (i >= made[c].size()) {
                    continue;
                }
                const nn::plan::Command &now = made[c][i], &then = moved[c][i];
                const bool alike = (
                    now.kernel == then.kernel && now.cores == then.cores &&
                    now.exclusive == then.exclusive && now.indexed == then.indexed &&
                    now.room == then.room && now.wide == then.wide &&
                    now.high == then.high && now.anywhere == then.anywhere &&
                    now.early == then.early && now.block.size() == then.block.size() &&
                    now.reads.size() == then.reads.size() &&
                    now.writes.size() == then.writes.size()
                );
                if (!alike) {
                    return nullptr;
                }
                KeptPlan::Part& part = step.parts[c].emplace();
                part.command.kernel = now.kernel;
                part.command.cores = now.cores;
                part.command.exclusive = now.exclusive;
                part.command.indexed = now.indexed;
                part.command.room = now.room;
                part.command.wide = now.wide;
                part.command.high = now.high;
                part.command.anywhere = now.anywhere;
                part.command.early = now.early;
                part.block.resize(now.block.size() / 4);
                std::memcpy(part.block.data(), now.block.data(), now.block.size());
                for (uint32_t w = 0; w < part.block.size(); ++w) {
                    uint32_t other = 0;
                    std::memcpy(&other, then.block.data() + 4 * w, 4);
                    if (other == part.block[w]) {
                        continue;
                    }
                    const uint32_t by = other - part.block[w] - kDrawn;
                    if (by % 2 == 1 && by / 8 < draws.size()) {
                        constexpr int kWhich[] = {2, 0, 3, 1};
                        const int which = kWhich[by % 8 / 2];
                        part.block[w] -= word_of(draws[by / 8], which);
                        part.numbers.push_back({w, by / 8 * kDrawWords + which});
                        continue;
                    }
                    const size_t k = storage_at(part.block[w], other);
                    if (k == storages) {
                        return nullptr;
                    }
                    part.block[w] -= address_of(k, static_cast<int>(c));
                    part.places.push_back({w, static_cast<uint32_t>(k)});
                }
                const auto name_all = [&](
                    const std::vector<uint32_t>& at,
                    const std::vector<uint32_t>& then_at,
                    std::vector<uint32_t>& found,
                    int& which
                ) {
                    int place = -1;
                    for (size_t r = 0; r < at.size(); ++r) {
                        const bool wanted = which == static_cast<int>(r);
                        const size_t k = storage_at(at[r], then_at[r]);
                        const auto table = tables[c].find(at[r]);
                        if (at[r] == then_at[r] && table != tables[c].end()) {
                            place = wanted ? static_cast<int>(found.size()) : place;
                            found.push_back(storages + plan->tables.size());
                            plan->tables.push_back(table->second);
                            continue;
                        }
                        if (k == storages || at[r] != address_of(k, int(c))) {
                            return false;
                        }
                        const auto same = [&](uint32_t other) {
                            return (
                                other == k ||
                                (
                                    k < operands.size() && other < operands.size() &&
                                    operands[other].storage == operands[k].storage
                                )
                            );
                        };
                        auto held = std::find_if(found.begin(), found.end(), same);
                        if (held == found.end()) {
                            held = found.insert(found.end(), static_cast<uint32_t>(k));
                        }
                        place = wanted ? static_cast<int>(held - found.begin()) : place;
                    }
                    which = place;
                    return true;
                };
                part.early = now.early;  // from its own reads to the step's
                int none = -1;
                if (
                    !name_all(now.reads, then.reads, step.reads, part.early) ||
                    !name_all(now.writes, then.writes, step.writes, none)
                ) {
                    return nullptr;
                }
            }
        }
        plan->scratch = std::move(scratch);
        return plan;
    }

    std::shared_ptr<const KeptPlan> KeptPlans::find(const CallKey& key) {
        const uint64_t hash = key.hash();
        std::vector<Plans::Generation> dropped;  // freed after the lock is
        const std::lock_guard hold(lock_);
        const auto* const found = plans_.find(hash);
        dropped = plans_.dropped();
        return found != nullptr && (*found)->key == key.words() ? *found : nullptr;
    }

    bool KeptPlans::again(const CallKey& key) {
        const uint64_t hash = key.hash();
        decltype(seen_.dropped()) dropped;
        const std::lock_guard hold(lock_);
        const bool seen = seen_.find(hash) != nullptr;
        if (!seen) {
            seen_.put(hash, {}, {1});
        }
        dropped = seen_.dropped();
        return seen;
    }

    void KeptPlans::add(std::shared_ptr<KeptPlan> plan, const CallKey& key) {
        if (!plan) {
            plan = std::make_shared<KeptPlan>();
            plan->learned = false;
        }
        plan->key = key.words();
        const size_t bytes = plan->bytes();
        std::vector<Plans::Generation> dropped;
        const std::lock_guard hold(lock_);
        plans_.put(key.hash(), std::move(plan), {bytes});
        dropped = plans_.dropped();
    }

}  // namespace knn
