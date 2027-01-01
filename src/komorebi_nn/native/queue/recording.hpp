// A list of calls kept to be given again: each command with the places of its
// addresses, which calls it waits for, and where in one storage the values inside the
// list lie.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "bridge/tensor.hpp"
#include "queue/queue.hpp"

namespace knn {

    // What a list takes of the host's memory beside itself.
    template <class T>
    size_t held_by(const std::vector<T>& list) {
        constexpr size_t kBeside = 16;  // of an allocation
        return list.empty() ? 0 : list.size() * sizeof(T) + kBeside;
    }

    struct Recording {
        // A word of a block that is a storage's address and what it holds already.
        struct Place {
            uint32_t word = 0, slot = 0;
        };

        struct Part {
            Command command;  // its block is `block`
            std::vector<uint32_t> block;
            std::vector<Place> places;
            // Words that are others at each replay: `slot` is its place in those given.
            std::vector<Place> given;
            // With Command::early: that operand waits for the steps so many before.
            std::vector<uint8_t> early;
        };

        struct Named {
            uint32_t slot = 0;
            DType dtype = DType::fp32;
            Dims shape;
        };

        // A call: a command on each card, or none there.
        struct Step {
            const char* name = nullptr;
            const char* op = nullptr;
            std::vector<std::optional<Part>> parts;
            std::vector<Named> reads, writes;
            std::vector<uint8_t> after;  // it waits for the step so many before it
        };

        // A storage: the `outside`-th given to replay(), a fixed one, or inside the
        // list.
        struct Slot {
            int32_t outside = -1;
            std::shared_ptr<Storage> fixed;
            std::vector<uint64_t> bytes;   // in every bank, of each card
            std::vector<uint64_t> offset;  // inside: in the storage of them all

            bool inside() const {
                return outside < 0 && fixed == nullptr;
            }
        };

        std::vector<Slot> slots;
        std::vector<Step> steps;
        std::vector<uint64_t> inside;  // bytes of that storage

        // Sets `offset`, `inside`, `after` and `early`: a value's room is used again
        // once its last reader is given, by a call that waits for it.
        void lay_out();

        // Of the host's memory, with what an allocation takes beside its bytes.
        size_t bytes() const;
    };

}  // namespace knn
