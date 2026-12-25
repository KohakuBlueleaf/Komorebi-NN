// The places of the elements that are not 0, in two commands: how many each page of the
// source has, then the places, a core for a range of their pages.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    constexpr uint32_t kPlaceDims = 8;
    constexpr uint32_t kCountedPages = 16;  // counted together: 64 bytes of counts

    // The block.
    struct Nonzero {
        uint8_t type;  // of the source
        uint8_t rank;  // words of a place
        uint8_t counts_only;
        uint8_t pad;
        uint32_t source, first;  // dense rows from the start of page `first` on
        uint32_t count, pages;   // its elements, and the pages they fill
        uint32_t counts;  // an i32 a page of the source, rounded up to whole 64 bytes
        uint32_t places, found;  // written: `found` places side by side, i32
        uint32_t shape[kPlaceDims];
    };

    // What pack does for mover A's token. Counting: `pages` pages from `first` on.
    // Placing: pages of these numbers, the first `skip` found elements passed over.
    struct NonzeroTask {
        uint32_t half, pages, skip;
        uint32_t numbers[kCountedPages];
    };

    // The arena, in bytes; two halves of what is read and made.
    constexpr uint32_t kNonzeroTasksAt = 256;
    constexpr uint32_t kNonzeroSlotsAt = 512;
    constexpr uint32_t kNonzeroListAt = 1024;  // elements found in a page
    constexpr uint32_t kNonzeroCountsAt = kNonzeroListAt + 4096;
    constexpr uint32_t kNonzeroReadAt = kNonzeroCountsAt + 4096;
    constexpr uint32_t kNonzeroReadBytes = kCountedPages * 4096;
    constexpr uint32_t kNonzeroMadeAt = kNonzeroReadAt + 2 * kNonzeroReadBytes;
    constexpr uint32_t kMadeWords = 8 * kPageItems;  // of places a task makes at most
    // with what the task before left of a page
    constexpr uint32_t kNonzeroMadeBytes = kMadeWords * 4 + 4096;

    static_assert(sizeof(Nonzero) <= kNonzeroTasksAt);
    static_assert(2 * sizeof(NonzeroTask) <= kNonzeroSlotsAt - kNonzeroTasksAt);
    static_assert(kNonzeroMadeAt + 2 * kNonzeroMadeBytes <= kArenaBytes);

}  // namespace nn
