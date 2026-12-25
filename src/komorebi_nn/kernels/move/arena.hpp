// The parts of a move's arena in L1.
#pragma once

#include <stdint.h>

#include "../common/lists.hpp"

namespace nn {

    // The target's pages in L1: two halves, one composed while the other is written.
    constexpr uint32_t kHalfPages = 32;
    constexpr uint32_t kSlots = 2 * kHalfPages;

    // The arena of a move, in bytes from its start.
    constexpr uint32_t kSlotsAt = 0;
    constexpr uint32_t kPagesAt = kSlotsAt + kSlots * sizeof(Slot);
    constexpr uint32_t kRunsAt = kPagesAt + kSlots * 4096;
    constexpr uint32_t kPicksAt = kRunsAt + 4096;
    constexpr uint32_t kPickLines = 32;  // of an index, held by the reader
    constexpr uint32_t kPickLineBytes = 512;
    constexpr uint32_t kTableAt = kPicksAt + kPickLines * kPickLineBytes;
    constexpr Room kMoveRoom{
        kRunsAt, kTableAt, 12, kTableAt + 8192, 2048, kTableAt + 24576, 40960, 163840
    };
    constexpr uint32_t kMoveBytes = kMoveRoom.end();

    static_assert(kMoveBytes <= kOutsideMade);

}  // namespace nn
