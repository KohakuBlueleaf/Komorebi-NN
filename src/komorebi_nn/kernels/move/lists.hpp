// What the CPUs of a move share in L1: the arena's parts, a page's slot and the lists
// of blocks mover A leaves for pack.
#pragma once

#include <stdint.h>

namespace nn {

    // The target's pages in L1: two halves, one composed while the other is written.
    constexpr uint32_t kHalfPages = 32;
    constexpr uint32_t kSlots = 2 * kHalfPages;
    // The lists and the source's lines too: one generation read, the other copied.
    constexpr uint32_t kGenerations = 2;

    // Neighbouring pages of the target, side by side in L1, and where they go.
    struct Slot {
        uint32_t data;     // their bytes in L1
        uint32_t page;     // the first one's number in the target
        uint32_t count;    // pages
        uint32_t address;  // the target's bank address
        uint32_t bytes;    // of a page
        uint32_t pad[11];
    };

    static_assert(sizeof(Slot) == 64);

    // A block of t rows of n elements, from a line to a slot's pages; strides in
    // elements.
    struct Piece {
        uint32_t from, to;
        uint16_t n, t;
        int16_t from_along, to_along;
        int16_t from_across, to_across;
    };

    static_assert(sizeof(Piece) == 20);

    // Pieces of one slot, side by side after this head.
    struct List {
        uint32_t count;
        uint32_t slot;    // the Slot's address
        uint8_t last;     // the slot's pages are whole after these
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
    constexpr uint32_t kLineBytes = 163840;
    constexpr uint32_t kGenerationBytes = kListBytes + kLineBytes;
    constexpr uint32_t kMoveBytes = kGenerationAt + kGenerations * kGenerationBytes;

}  // namespace nn
