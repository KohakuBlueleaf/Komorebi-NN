#include "bridge/recorder.hpp"

#include <algorithm>
#include <mutex>
#include <set>

#include "bridge/bridge.hpp"

namespace knn {

    Recorder*& Recorder::current() {
        thread_local Recorder* mine = nullptr;
        return mine;
    }

    void Recorder::breaks(const char* why) {
        if (Recorder* mine = current(); mine != nullptr && mine->broken_.empty()) {
            mine->broken_ = why;
        }
    }

    uint32_t Recorder::slot_of(const Tensor& tensor) {
        const auto& storage = static_cast<const CardStorage&>(*tensor.storage);
        const auto next = static_cast<uint32_t>(slots_.size());
        const auto [at, fresh] = slot_.try_emplace(storage.id, next);
        if (fresh) {
            Recording::Slot slot;
            for (const auto& part : storage.parts) {
                slot.bytes.push_back(part.bytes);
            }
            slots_.push_back(std::move(slot));
        }
        return at->second;
    }

    uint32_t Recorder::slot_of_table(const Tensor& table) {
        const uint32_t slot = slot_of(table);
        slots_[slot].fixed = table.storage;
        return slot;
    }

    void Recorder::constant(const Tensor& tensor) {
        slot_of_table(tensor);
    }

    bool Recorder::is_constant(const Tensor& tensor) const {
        const auto at = slot_.find(static_cast<const CardStorage&>(*tensor.storage).id);
        return at != slot_.end() && slots_[at->second].fixed != nullptr;
    }

    void Recorder::copied(
        const Tensor& base,
        Placement at,
        const Dims& order,
        int bits,
        const Phases& by,
        const Tensor& copy
    ) {
        const auto& to = static_cast<const CardStorage&>(*copy.storage);
        if (is_given(copy)) {
            return;
        }
        know(to);
        const uint64_t of = static_cast<const CardStorage&>(*base.storage).id;
        copies_.push_back({to.id, of, base, at, order, bits, by});
        copies_.back().base.storage.reset();
    }

    std::vector<Recorder::Copy> Recorder::copies() const {
        std::unordered_set<uint32_t> used;
        for (const Recording::Step& step : steps_) {
            for (const Recording::Named& one : step.reads) {
                used.insert(one.slot);
            }
        }
        std::vector<Copy> found;
        for (const Copy& copy : copies_) {
            if (used.contains(slot_.at(copy.id))) {
                found.push_back(copy);
            }
        }
        return found;
    }

    bool Recorder::looks_up(const Tensor& table, bool now, float share) {
        const uint64_t id = static_cast<const CardStorage&>(*table.storage).id;
        Looked& all = looked.emplace(id, Looked{now, 0}).first->second;
        all.share += share;
        return all.rows;
    }

    void Recorder::draws(const Drawn& fresh) {
        const int same = number_of(fresh.numbers);
        if (same < 0) {
            drawn.push_back(fresh);
        } else if (
            fresh.count != 0 || drawn[same].seed != fresh.seed ||
            drawn[same].offset != fresh.offset
        ) {
            breaks("random numbers");  // equal now, perhaps not at the next run
        }
    }

    int Recorder::number_of(const Draw& draw) const {
        for (size_t k = 0; k < drawn.size(); ++k) {
            const Draw& one = drawn[k].numbers;
            if (one.seed == draw.seed && one.offset == draw.offset) {
                return static_cast<int>(k);
            }
        }
        return -1;
    }

    void Recorder::know(const CardStorage& storage) {
        Tensor tensor;
        // only looked at: the storage outlives the call
        tensor.storage = (
            std::shared_ptr<Storage>(
                std::shared_ptr<void>(), const_cast<CardStorage*>(&storage)
            )
        );
        given_.insert(slot_of(tensor));
    }

    bool Recorder::knows(const Tensor& tensor) const {
        return slot_.contains(static_cast<const CardStorage&>(*tensor.storage).id);
    }

    bool Recorder::holds(const Tensor& tensor) const {
        const auto at = slot_.find(static_cast<const CardStorage&>(*tensor.storage).id);
        if (at == slot_.end() || given_.contains(at->second)) {
            return at != slot_.end();
        }
        return slots_[at->second].fixed != nullptr || is_written(at->second);
    }

    bool Recorder::is_given(const Tensor& tensor) const {
        const auto at = slot_.find(static_cast<const CardStorage&>(*tensor.storage).id);
        return at != slot_.end() && given_.contains(at->second);
    }

    void Recorder::writes_to(const CardStorage& storage) {
        know(storage);
        outputs_.insert(slot_.at(storage.id));
    }

    bool Recorder::may_write(const Tensor& tensor) const {
        const auto at = slot_.find(static_cast<const CardStorage&>(*tensor.storage).id);
        return (
            at == slot_.end() || !given_.contains(at->second) ||
            outputs_.contains(at->second)
        );
    }

    bool Recorder::has_written(const Tensor& tensor) const {
        const auto at = slot_.find(static_cast<const CardStorage&>(*tensor.storage).id);
        return at != slot_.end() && is_written(at->second);
    }

    bool Recorder::is_written(uint32_t slot) const {
        return std::any_of(steps_.begin(), steps_.end(), [&](const auto& step) {
            return std::any_of(
                step.writes.begin(), step.writes.end(), [&](const auto& one) {
                    return one.slot == slot;
                }
            );
        });
    }

    void Recorder::add(Recording::Step step) {
        const char* op = current_op();
        step.op = lasting((op != nullptr ? op : step.name) + where);
        steps_.push_back(std::move(step));
    }

    Recording Recorder::list(std::span<const uint64_t> outside) const {
        Recording list;
        std::unordered_map<uint32_t, uint32_t> number;  // by the slot here
        const auto numbered = [&](uint32_t slot) {
            const auto next = static_cast<uint32_t>(list.slots.size());
            const auto [at, fresh] = number.try_emplace(slot, next);
            if (fresh) {
                list.slots.push_back(slots_[slot]);
            }
            return at->second;
        };
        for (size_t k = 0; k < outside.size(); ++k) {
            const auto at = slot_.find(outside[k]);
            if (at == slot_.end()) {
                continue;  // no call names it
            }
            Recording::Slot& slot = list.slots[numbered(at->second)];
            slot.outside = slot.outside < 0 ? static_cast<int32_t>(k) : slot.outside;
        }
        list.steps = steps_;
        for (Recording::Step& step : list.steps) {
            for (auto* named : {&step.reads, &step.writes}) {
                for (Recording::Named& one : *named) {
                    if (given_.contains(one.slot) && !number.contains(one.slot)) {
                        throw Error("a list reads a value that it is not given");
                    }
                    one.slot = numbered(one.slot);
                }
            }
            for (auto& part : step.parts) {
                if (!part) {
                    continue;
                }
                for (Recording::Place& place : part->places) {
                    place.slot = numbered(place.slot);
                }
            }
        }
        list.lay_out();
        return list;
    }

    const char* lasting(const std::string& text) {
        static std::mutex lock;
        static std::set<std::string> texts;
        const std::lock_guard hold(lock);
        return texts.insert(text).first->c_str();
    }

}  // namespace knn
