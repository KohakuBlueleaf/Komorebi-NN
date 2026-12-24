// The allocator of one card's memory: ranges of bank bytes, the same in every bank.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <tuple>

#include "queue/uses.hpp"

namespace knn {

    class Arena {
    public:
        static constexpr uint64_t kAlign = 64;

        // `bytes` of every bank from bank address `base`, both multiples of 64.
        Arena(uint64_t base, uint64_t bytes);

        // The bank address of `bytes` (rounded up to 64) free bytes, or nothing when no
        // free range is that long. Adds to `uses` the calls that used them before.
        std::optional<uint64_t> take(uint64_t bytes, Uses& uses);
        // Gives back what take() gave, with the calls that used it.
        void give(uint64_t address, uint64_t bytes, const Uses& uses);

        uint64_t free() const {
            return free_;
        }

        uint64_t largest() const;

        static uint64_t rounded(uint64_t bytes) {
            return (bytes + kAlign - 1) / kAlign * kAlign;
        }

    private:
        struct Range {
            uint64_t bytes;
            Uses uses;
        };

        using Ranges = std::map<uint64_t, Range>;

        void insert(uint64_t address, const Range& range);
        void remove(Ranges::iterator at);

        // From this size on, a range is cut from its high end: small tensors gather at
        // low addresses and do not split the large ones' room.
        static constexpr uint64_t kLarge = 128 * 1024;

        Ranges ranges_;  // the free ranges by address, no two touching
        // by size, then the one whose memory was used longest ago
        std::set<std::tuple<uint64_t, uint64_t, uint64_t>> by_size_;
        uint64_t free_ = 0;
    };

}  // namespace knn
