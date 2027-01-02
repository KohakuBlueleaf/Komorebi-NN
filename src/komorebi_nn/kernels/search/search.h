// How many of a sorted line's elements lie before each of many elements, or whether it
// is among them. An element stays with its core: each halves over the line's keys in its
// own L1, all of them or every stride-th, whose block is then read from DRAM; or, for
// few elements, over the line where it lies.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    // The block. A key is a value's 32 bits in an order of unsigned numbers (to_keys()).
    struct Search {
        uint8_t turn;  // 1: writes the lines' keys and samples of them, no search
        uint8_t type;  // of the lines and the elements
        uint8_t right;  // counts the equal ones too
        uint8_t hits;   // writes whether it is there, a byte, not the count
        uint8_t walk;   // 1: halves over the line in DRAM, a read a step
        uint8_t turned;  // 1: the lines lie as keys, each from a page's start
        uint8_t shift;   // log2 of the elements between two samples; 0: none
        uint8_t pad;
        uint32_t elements, elements_first;
        uint32_t source, source_first;  // the lines
        uint32_t keys, samples;         // as keys, and the samples of them
        uint32_t lines, n, m;           // elements of a line, and searched in each
        uint32_t group;                 // short lines held at once
        uint32_t batch;                 // elements a batch
        uint32_t out;                   // dense, from a page's start
    };

    constexpr uint32_t kHeldKeys = 131072;  // the most of a line in L1
    constexpr uint32_t kBlockKeys = 16384;  // of a batch's blocks
    constexpr uint32_t kSearchBatches = 3;
    constexpr uint32_t kLineSlots = 4;  // groups of lines held
    constexpr uint32_t kTopKeys = 256;  // of a line's keys on a CPU's stack
    constexpr uint32_t kGroupKeys = 16384;  // of lines held together
    constexpr uint32_t kLeastStride = 4, kMostStride = 10;

    inline uint32_t pages_for(uint32_t items) {
        return (items + kPageItems - 1) / kPageItems;
    }

    // Keys of a line that are held.
    inline uint32_t held_of(const Search& call) {
        return (call.n + (1u << call.shift) - 1) >> call.shift;
    }

    // Keys between two of those on the stack, a power of two; 0: none lie there.
    inline uint32_t top_step(uint32_t held) {
        if (held <= 2 * kTopKeys) {
            return 0;
        }
        uint32_t step = 2;
        while (step * kTopKeys < held) {
            step *= 2;
        }
        return step;
    }

    // What compute does for a token: its kind << 8 | the batch, or the slot of kLoad.
    enum SearchStep : uint32_t {
        kTurnPage = 1,
        kLoadKeys,
        kFindBlocks,
        kEndBlocks,
        kFindPlaces,
        kWalkBegin,
        kWalkStep,
        kWalkEnd
    };

    // And what mover B does, and says that it did.
    enum SearchMove : uint32_t { kReadBlocks = 1, kWriteOut };

    struct SearchTask {
        uint32_t n;      // elements
        uint32_t first;  // of them, among all; kTurnPage: the page
        uint32_t raw;    // where the first lies in L1
        uint32_t slot;   // of its lines' keys
        uint32_t line;   // the first line of that slot
        uint32_t half;   // kWalkStep: what a place may move by
        uint32_t pad[2];
    };

    // The keys of a slot: `n` values at `raw`, or keys in their place where raw is 0.
    struct LoadTask {
        uint32_t n, raw;
    };

    // The arena, in bytes.
    constexpr uint32_t kSearchTasksAt = 256;
    constexpr uint32_t kSearchLoadsAt = 512;
    constexpr uint32_t kSearchKeysAt = 1024;
    // behind a slot's keys: up to a whole step of the top, and room for the raw values
    // to lie behind what is made of them
    constexpr uint32_t kSlotSlack = 1536;
    constexpr uint32_t kSearchKeysBytes = (kHeldKeys + 512) * 4 + kSlotSlack;
    constexpr uint32_t kSearchBatchAt = (kSearchKeysAt + kSearchKeysBytes + 63) & ~63u;
    constexpr uint32_t kBatchRawBytes = (kPageItems + 64) * 4;
    constexpr uint32_t kBatchKeysAt = kBatchRawBytes;
    constexpr uint32_t kBatchPlacesAt = kBatchKeysAt + kPageItems * 4;
    constexpr uint32_t kBatchOutAt = kBatchPlacesAt + kPageItems * 4;
    constexpr uint32_t kBatchBlocksAt = kBatchOutAt + kPageItems * 4 + 64;
    constexpr uint32_t kSoughtBytes = kBatchBlocksAt + kBlockKeys * 4;

    inline uint32_t slot_bytes(const Search& call) {
        const uint32_t held = held_of(call) * call.group, step = top_step(held);
        const uint32_t keys = step == 0 ? held : (held + step - 1) / step * step;
        return (keys * 4 + kSlotSlack + 63) & ~63u;
    }

    inline uint32_t slots_of(const Search& call) {
        const uint32_t n = kSearchKeysBytes / slot_bytes(call);
        return n < kLineSlots ? n : kLineSlots;
    }

    inline uint32_t slot_at(const Search& call, uint32_t arena, uint32_t slot) {
        return arena + kSearchKeysAt + slot * slot_bytes(call);
    }

    inline uint32_t batch_at(uint32_t arena, uint32_t batch) {
        return arena + kSearchBatchAt + batch * kSoughtBytes;
    }

    inline uint32_t out_shift(const Search& call) {
        return call.hits ? 0 : 2;
    }

    // Where a batch's results lie: as their place in DRAM modulo 16.
    inline uint32_t out_at(const Search& call, uint32_t batch, uint32_t first) {
        return batch + kBatchOutAt + ((first << out_shift(call)) & 15);
    }

    // Of a page `in` its line: which of the line's samples is its first, and where they
    // lie in L1, as in DRAM modulo 16 too.
    inline uint32_t sample_of(const Search& call, uint32_t in) {
        return in * kPageItems >> call.shift;
    }

    inline uint32_t samples_at(const Search& call, uint32_t batch, uint32_t in) {
        return batch + kBatchPlacesAt + (sample_of(call, in) * 4 & 15);
    }

    // A word of `places` between the two halvings: the block, and
    constexpr uint32_t kBeforeAll = 1u << 30;  // none of the line is before it
    constexpr uint32_t kIsNext = 1u << 31;     // it equals the block after's first
    constexpr uint32_t kBlockMask = kBeforeAll - 1;

    static_assert(sizeof(Search) <= kSearchTasksAt);
    static_assert(kSearchTasksAt + kSearchBatches * sizeof(SearchTask) <= kSearchLoadsAt);
    static_assert(kSearchLoadsAt + kLineSlots * sizeof(LoadTask) <= kSearchKeysAt);
    static_assert(kSearchBatchAt % 64 == 0 && kSoughtBytes % 64 == 0);
    static_assert(kBatchBlocksAt % 64 == 0);
    static_assert(
        kSearchBatchAt + kSearchBatches * kSoughtBytes <= kArenaLeast - 256
    );

}  // namespace nn
