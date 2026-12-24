// What the CPUs of a move share in L1: the arena's parts, a page's slot and the lists
// of blocks mover A leaves for pack.
#pragma once

#include <stdint.h>

namespace nn {

    // The most pages on their way through a core, and the lists' two generations: one
    // is read while the other is copied.
    constexpr uint32_t kSlots = 32;
    constexpr uint32_t kGenerations = 2;

    // Where a target page is composed and where it goes.
    struct Slot {
        uint32_t data;     // its bytes in L1
        uint32_t page;     // its page of the target
        uint32_t address;  // the target's bank address
        uint32_t bytes;    // of a page
        uint32_t pad[12];
    };

    static_assert(sizeof(Slot) == 64);

    // A block of a page: t rows of n elements, strides in bytes.
    struct Piece {
        uint32_t from, to;
        uint16_t n, t;
        int16_t from_along, to_along;
        int16_t from_across, to_across;
    };

    static_assert(sizeof(Piece) == 20);

    // Pieces of one page, side by side after this head.
    struct List {
        uint32_t count;
        uint32_t slot;    // the Slot's address
        uint8_t last;     // the page is whole after these
        uint8_t drained;  // the generation's last list
        uint8_t item;     // log2 of an element's bytes
        uint8_t pad;
    };

    // The arena of a move, in bytes from its start.
    constexpr uint32_t kSlotsAt = 0;
    constexpr uint32_t kPagesAt = kSlotsAt + kSlots * sizeof(Slot);
    constexpr uint32_t kRunsAt = kPagesAt + kSlots * 4096;
    constexpr uint32_t kPicksAt = kRunsAt + 4096;
    constexpr uint32_t kPickLines = 32;  // of an index, held by the reader
    constexpr uint32_t kPickLineBytes = 512;
    constexpr uint32_t kTableAt = kPicksAt + kPickLines * kPickLineBytes;
    constexpr uint32_t kTableShift = 12;
    constexpr uint32_t kMostLines = 2048;  // of one generation
    constexpr uint32_t kKeysAt = kTableAt + (2u << kTableShift);
    constexpr uint32_t kGenerationAt = kKeysAt + kMostLines * 8;
    constexpr uint32_t kListBytes = 40960;
    constexpr uint32_t kLineBytes = 155648;
    constexpr uint32_t kGenerationBytes = kListBytes + kLineBytes;
    constexpr uint32_t kMoveBytes = kGenerationAt + kGenerations * kGenerationBytes;

}  // namespace nn
