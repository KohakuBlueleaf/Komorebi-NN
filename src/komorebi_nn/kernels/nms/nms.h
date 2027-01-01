// Which boxes of a list no earlier one that stays overlaps too much, in two commands:
// for each box the earlier ones that do, a bit each, then a flag a box, on one core.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    constexpr uint32_t kNmsBlock = 1;       // in the first token, the arena's place
    constexpr uint32_t kMostBoxes = 32768;  // whose bits fill a page

    // The block.
    struct Nms {
        uint32_t decides;       // the second command
        uint32_t boxes, count;  // fp32 from a page's start: all x1, all y1, x2, y2
        uint32_t bits, words;   // a row of `words` words a box, whole rows in a page
        uint32_t flags;         // written: an i32 a box, 1: it stays
        float above;            // the least fp32 over the threshold,
        float half;             // and half its distance from the one before it
    };

    inline uint32_t bit_pages(const Nms& call) {
        const uint32_t rows = kPageItems / call.words;
        return (call.count + rows - 1) / rows;
    }

    // The arena, in bytes.
    constexpr uint32_t kNmsSlotsAt = 256;
    constexpr uint32_t kNmsMadeAt = 4096;  // two pages of bits
    constexpr uint32_t kNmsBoxesAt = kNmsMadeAt + 2 * 4096;
    constexpr uint32_t kNmsAreasAt = kNmsBoxesAt + kMostBoxes * 16;
    // the second command's
    constexpr uint32_t kNmsKeptAt = 4096;  // a bit a box that stays
    constexpr uint32_t kNmsFlagsAt = kNmsKeptAt + 4096;
    constexpr uint32_t kNmsReadAt = kNmsFlagsAt + kMostBoxes * 4;
    constexpr uint32_t kNmsReadPages = 32;  // at a time, two such halves

    static_assert(sizeof(Nms) <= kNmsSlotsAt);
    static_assert(kNmsAreasAt + kMostBoxes * 4 <= kArenaLeast);
    static_assert(kNmsReadAt + 2 * kNmsReadPages * 4096 <= kArenaLeast);

}  // namespace nn
