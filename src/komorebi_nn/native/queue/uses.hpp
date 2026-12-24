// Which calls used a piece of memory: what a later call on it has to wait for.
#pragma once

#include <algorithm>
#include <cstdint>

#include "queue/abi.h"

namespace knn {

    // Calls are numbered from 1. A card takes call n only when call n - 32 is done, so
    // only the 31 before n need naming.
    struct Uses {
        uint64_t last = 0;     // the last call (0: none)
        uint32_t bits = 0;     // bit i: call last - i
        uint64_t crossed = 0;  // the last one that worked on another card's memory

        void add(uint64_t call, bool crosses) {
            shift_to(call);
            bits |= 1;
            if (crosses) {
                crossed = std::max(crossed, call);
            }
        }

        void merge(const Uses& other) {
            if (other.last == 0) {
                return;
            }
            Uses theirs = other;
            const uint64_t top = std::max(last, theirs.last);
            shift_to(top);
            theirs.shift_to(top);
            bits |= theirs.bits;
            crossed = std::max(crossed, theirs.crossed);
        }

        // Bit k % 32 for each of these calls among the 31 before `call`.
        uint32_t before(uint64_t call) const {
            uint32_t mask = 0;
            for (uint32_t left = bits; left != 0; left &= left - 1) {
                const uint64_t used = last - static_cast<uint32_t>(__builtin_ctz(left));
                if (used + KNQ_WINDOW > call) {
                    mask |= 1u << (used % KNQ_WINDOW);
                }
            }
            return mask;
        }

    private:
        void shift_to(uint64_t call) {
            const uint64_t by = call - last;
            bits = by < 32 ? bits << by : 0;
            last = call;
        }
    };

}  // namespace knn
