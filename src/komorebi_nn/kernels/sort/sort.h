// A sort: runs of each line sorted by a core each, then merged two and two. A value
// travels as a key, 32 bits whose order as unsigned numbers is the order asked for.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    constexpr uint32_t kRunItems = 24576;  // the most a core sorts at once

    // The block. Lines of n elements; the first `keep` of each are wanted.
    struct Sort {
        uint8_t merge;  // 0: sorts runs; 1: merges pairs of them
        uint8_t type;   // of the values
        uint8_t descending;
        uint8_t last;     // 1: writes values, else keys
        uint32_t source;  // dense values; merge: keys, in pages of each run's own
        uint32_t first;   // the source's first element
        uint32_t source_places;   // merge: the elements' places in their lines
        uint32_t values, places;  // written, in pages of each run's own
        uint32_t lines, n, keep;
        uint32_t span;  // elements of a line that a run (of the source) is made of
        uint32_t from_pages, to_pages;  // of a run in the source and in what is written
        uint32_t group;                 // lines a core sorts together (one run each)
        uint32_t
            stride;  // elements from one of them to the next where they are written
    };

    // What pack does for mover A's token. Sort: `count` lines of n elements from L1
    // `a`, the first of place `b`. Merge: of the rings, na elements from a on and nb
    // from b.
    struct SortTask {
        uint32_t a, na, b, nb;
        uint32_t page;   // the first page written
        uint32_t count;  // lines
        uint32_t half;   // the output's place in L1
    };

    // The arena, in bytes: the block, tasks and slots, then either stage's own.
    constexpr uint32_t kSortTasksAt = 256;
    constexpr uint32_t kSortSlotsAt = 512;
    constexpr uint32_t kSortDataAt = 1024;
    constexpr uint32_t kSortRunBytes = kRunItems * 4;
    constexpr uint32_t kSortOutAt = kSortDataAt + kSortRunBytes +
        4096;  // and the skew's page
    constexpr uint32_t kSortWorkAt = kSortOutAt + 2 * kSortRunBytes;
    constexpr uint32_t kSortBytes = kSortWorkAt + 4 * kSortRunBytes;

    // A merge: for each side a ring of keys and one of places; two output pages of
    // each, one on its way while the other is made.
    constexpr uint32_t kRingItems = 4096;
    constexpr uint32_t kRingBytes = kRingItems * 4;
    constexpr uint32_t kMergeHalves = 2;
    constexpr uint32_t kProbeAt = kSortDataAt;
    constexpr uint32_t kRingsAt = kProbeAt + 1024;
    constexpr uint32_t kMergeOutAt = kRingsAt + 4 * kRingBytes;

    static_assert(sizeof(Sort) <= kSortTasksAt);
    static_assert(kSortTasksAt + kMergeHalves * sizeof(SortTask) <= kSortSlotsAt);
    static_assert(kSortSlotsAt + 2 * kMergeHalves * 64 <= kSortDataAt);
    static_assert(kSortBytes <= kArenaBytes);

    // Elements of a run that starts at place `at` of its line.
    inline uint32_t run_items(const Sort& call, uint32_t at) {
        const uint32_t left = at < call.n ? call.n - at : 0;
        const uint32_t held = left < call.span ? left : call.span;
        return held < call.keep ? held : call.keep;
    }

}  // namespace nn
