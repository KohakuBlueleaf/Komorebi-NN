// A storage of tiles written to another of the same shape, one of the two in block
// floats: a page of one is a page of the other.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    // The block.
    struct Recode {
        uint32_t source, result;
        uint32_t pages;
        uint32_t width, height;  // of a matrix, in elements
        uint8_t from, to;        // types
        uint8_t pad[2];
    };

    constexpr uint32_t kRecodedAtOnce = 8;  // pages of a task

    // What mover A hands pack: `count` pages from `page` on.
    struct RecodeTask {
        uint32_t page, count, half;
        uint32_t pad[13];
    };

    // The arena, in bytes; two halves of what is read and made.
    constexpr uint32_t kRecodeTasksAt = 256;
    constexpr uint32_t kRecodeSlotsAt = 512;  // common/lists.hpp's Slot, one a half
    constexpr uint32_t kRecodeReadAt = 1024;
    constexpr uint32_t kRecodeHalf = kRecodedAtOnce * 4096;
    constexpr uint32_t kRecodeMadeAt = kRecodeReadAt + 2 * kRecodeHalf;

    static_assert(sizeof(Recode) <= kRecodeTasksAt);
    static_assert(kRecodeTasksAt + 2 * sizeof(RecodeTask) <= kRecodeSlotsAt);
    static_assert(kRecodeMadeAt + 2 * kRecodeHalf <= kArenaLeast);

}  // namespace nn
