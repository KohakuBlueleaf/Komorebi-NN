// The largest element of each window and its place, channels last: a core makes a range
// of the result's pages.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    // The block. Of the three dimensions the last is the width; missing ones are 1.
    struct Pool {
        uint8_t type;
        uint8_t pad[3];
        uint32_t source, first;   // dense rows, and their first element
        uint32_t values, places;  // written, dense rows
        uint32_t count, pages;    // of the result
        uint32_t channels;
        uint32_t in[3], out[3];
        uint32_t kernel[3], stride[3], before[3], dilation[3];
    };

    constexpr uint32_t kPoolRows = 64;  // of the source, a task's most
    constexpr uint32_t kPoolPages = 8;  // of the result, made together

    // Pixels of a row of the source in L1, and the place of the row's pixel 0.
    struct PoolRow {
        uint32_t at, place;
    };

    // What pack does for mover A's token: folds rows into elements side by side in a
    // row of the result. A window's rows may come in several tasks.
    struct PoolTask {
        uint32_t made;          // the half of what is made
        uint32_t begins, ends;  // the elements; the pages made together
        uint32_t from, items;   // the first element in the result's row
        uint32_t to;            // and among those made together
        uint32_t pixel, end;    // of the source's rows, those here
        uint32_t place;         // of the windows' first row inside; kNoPlace: none
        uint32_t page, pages;   // written
        uint32_t rows;
        PoolRow row[kPoolRows];
    };

    constexpr uint32_t kNoPlace = 0xFFFFFFFF;

    // The arena, in bytes; two halves of tasks, of what is read and of what is made.
    constexpr uint32_t kPoolTasksAt = 256;
    constexpr uint32_t kPoolDraftAt = kPoolTasksAt + 2 * sizeof(PoolTask);  // mover A's
    constexpr uint32_t kPoolSlotsAt = 2048;
    constexpr uint32_t kPoolMadeAt = 4096;
    constexpr uint32_t kPoolMadeBytes = 2 * kPoolPages * 4096;  // values, places
    constexpr uint32_t kPoolReadAt = kPoolMadeAt + 2 * kPoolMadeBytes;
    constexpr uint32_t kPoolReadBytes = (kArenaBytes - kPoolReadAt) / 2 / 4096 * 4096;

    static_assert(sizeof(Pool) <= kPoolTasksAt);
    static_assert(kPoolDraftAt + sizeof(PoolTask) <= kPoolSlotsAt);

}  // namespace nn
