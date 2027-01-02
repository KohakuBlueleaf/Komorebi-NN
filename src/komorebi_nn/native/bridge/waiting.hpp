// Calls that the face holds back to give them together with the next (face/line.hpp):
// whoever gives the device anything else, or asks it, has them given first.
#pragma once

#include <atomic>
#include <cstdint>

namespace knn::waiting {

    // Whether there are any.
    inline std::atomic<bool> any{false};

    // How often a result's address was asked for before its call was given: whoever
    // asks is to have it given first, so it stays 0.
    inline std::atomic<int64_t> late{0};

    // The face's. records: a list may be made for them, which takes the planners' lock.
    inline void (*giver)(bool records) = nullptr;
    // Gives what can be given and forgets the rest: the device closes.
    inline void (*ender)() = nullptr;

    inline void give(bool records = true) {
        if (any.load(std::memory_order_acquire)) {
            giver(records);
        }
    }

}  // namespace knn::waiting
