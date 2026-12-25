// A running sum, product, maximum or minimum of each line of dense rows: a core makes a
// range of the result's pages, from what the elements before it in its line come to.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    enum ScanOp : uint8_t { kRunSum, kRunProduct, kRunMost, kRunLeast };

    // The block. Lines of n elements side by side, `count` in all.
    struct Scan {
        uint8_t op, type, made;  // `type`: of the source, `made`: of the values
        uint8_t totals;  // 1: only what each core's last line comes to, into `states`
        uint32_t source, first;   // dense, and its first element
        uint32_t values, places;  // written; no places: 0
        uint32_t states;  // a page of 64 bytes a core; 0: a core reads its first
                          // line from the line's start on
        uint32_t n, count, pages;
    };

    // What the elements of a line up to one come to; `place`: of a most or least.
    struct Running {
        uint32_t value, place, any;
        uint32_t pad[13];
    };

    static_assert(sizeof(Running) == 64);

    // What pack does for mover A's token. kCarry: joins `items` Runnings from L1 `from`
    // on. The others run over `items` elements, the first of them `element` of all, and
    // write nothing, their pages, or what they come to.
    enum ScanKind : uint32_t { kCarry, kPass, kWritten, kTotal };

    struct ScanTask {
        uint32_t kind, from, items, element;
        uint32_t page;  // written
        uint32_t half;
    };

    // The arena, in bytes; two halves of what is read, made and told.
    constexpr uint32_t kScanPages = 8;  // of a task
    constexpr uint32_t kScanTasksAt = 256;
    constexpr uint32_t kScanSlotsAt = 512;
    constexpr uint32_t kScanTotalAt = 768;
    constexpr uint32_t kScanStatesAt = 1024;
    constexpr uint32_t kMostStates = 256;
    constexpr uint32_t kScanReadAt = kScanStatesAt + kMostStates * sizeof(Running);
    constexpr uint32_t kScanReadBytes = (kScanPages + 1) * 4096;
    constexpr uint32_t kScanMadeAt = kScanReadAt + 2 * kScanReadBytes;
    constexpr uint32_t kScanMadeBytes = 2 * kScanPages * 4096;  // values, places

    static_assert(sizeof(Scan) <= kScanTasksAt);
    static_assert(kScanMadeAt + 2 * kScanMadeBytes <= kArenaBytes);

}  // namespace nn
