// A move by blocks: the least set of source pages that makes whole pages of the target
// and nothing else, brought once, rearranged in one core's L1 and written.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    constexpr uint32_t kMostSpans = 6;
    constexpr uint32_t kMostRings = 15;  // blocks a side holds: a read's tag for each
    constexpr uint32_t kMostParts = 16;
    constexpr uint32_t kMostNests = 12;
    constexpr uint32_t kMostRuns = 2048;
    constexpr uint32_t kMostRows = 1024;
    constexpr uint32_t kMostOffsets = 2048;

    // What makes a block's target pages of its source pages: runs of elements copied,
    // tiles turned, one after the other through a stage, or nothing: they are the same.
    enum BlockWay : uint8_t {
        kCopyRuns,
        kTurnTiles,
        kTurnThenCopy,
        kCopyThenTurn,
        kWholePages
    };

    enum BlockAxis : uint8_t { kAxisM, kAxisR, kAxisC };

    // One turn of a loop on a side: places along an axis. slots: the turns of a block
    // lie in pages of their own, so far apart in L1; 0: inside the axis' run of pages.
    struct BlockStep {
        uint32_t step;
        uint16_t slots;
        uint8_t axis;
        uint8_t pad;
    };

    // Loops of one group share an axis of a side's tiles; the runs' loop is of group 0.
    struct BlockLoop {
        uint32_t turns;
        uint32_t blocks;  // turns / each, rounded up
        uint16_t each;    // turns in a block
        uint8_t group;
        uint8_t pad;
        BlockStep from, to;
    };

    // Pages of a block, `pages` apart in the storage and `slots` in L1.
    struct PageSpan {
        uint32_t pages;
        uint16_t count;
        uint16_t last;  // in the last block along `loop`
        uint16_t slots;
        uint8_t loop;
        uint8_t pad;
    };

    struct BlockSide {
        Side side;
        uint16_t slots;             // pages of a block
        uint16_t slots_r, slots_c;  // slots from a tile row, a tile column to the next
        uint16_t bytes;             // of a slot
        uint32_t rings;             // blocks in L1
        uint32_t at;                // the first one's place in the arena
        uint16_t spans;
        uint16_t
            part;  // what a slot holds: rows of a tile, or elements of a dense page
        PageSpan span[kMostSpans];
    };

    // One of several moves alike but for their places: its source's bank address, and
    // the pages from there and from the target's first.
    struct BlockPart {
        uint32_t address;
        uint32_t from, to;
    };

    // n turns of a copy, so many bytes apart in the block's pages on each side.
    struct Nest {
        int32_t from, to;
        uint32_t n;
    };

    struct Blocks {
        BlockSide from, to;
        uint32_t count;      // blocks, of all parts together
        uint32_t at_tables;  // in the arena, Runs' three
        uint32_t at_stage;
        uint32_t stage_bytes;
        uint8_t stages;
        uint8_t way;
        uint8_t loops, groups;
        uint8_t run_loop;  // the one whose turns are neighbours in L1 on both sides
        uint8_t parts;
        uint8_t nests;      // the copies as loops around a run; 0: by Runs' tables
        uint8_t run_bytes;  // of that run
        uint32_t run_from;  // the first one's place in a block's source pages
        uint32_t keep;      // 1: pages are made on top of what the target holds
        Nest nest[kMostNests];
        BlockPart part[kMostParts];
        BlockLoop loop[kMostLoops];  // last: of a bound known, its walks are unrolled
    };

    // What a command's block holds of `p`: of each array the entries in use alone, its
    // count in a part before it. Calls part(offset, bytes) in their order.
    template <typename Part>
    inline void each_part(const Blocks& p, const Part& part) {
        constexpr uint32_t kSpans = offsetof(BlockSide, span);
        constexpr uint32_t kRest = offsetof(Blocks, count);
        part(0, kSpans);
        part(kSpans, p.from.spans * sizeof(PageSpan));
        part(sizeof(BlockSide), kSpans);
        part(sizeof(BlockSide) + kSpans, p.to.spans * sizeof(PageSpan));
        part(kRest, offsetof(Blocks, nest) - kRest);
        part(offsetof(Blocks, nest), p.nests * sizeof(Nest));
        part(offsetof(Blocks, part), p.parts * sizeof(BlockPart));
        part(offsetof(Blocks, loop), p.loops * sizeof(BlockLoop));
    }

    // The blocks of core `rank` of `size`, side by side. The plan and the kernel both
    // ask here: who makes what is never found out while the command runs.
    struct BlockShare {
        uint32_t first, count;
        uint32_t start;  // of them the one it begins with: else all meet in one bank

        BlockShare(const Blocks& p, uint32_t rank, uint32_t size) :
            first(p.count * rank / size),
            count(p.count * (rank + 1) / size - first),
            start(count != 0 ? rank % count : 0) {
        }

        // The number of the block it makes as its `index`-th.
        uint32_t number(uint32_t index) const {
            const uint32_t at = start + index;
            return first + (at < count ? at : at - count);
        }
    };

    constexpr uint32_t kBlocksRoomAt = (sizeof(Blocks) + 63) / 64 * 64;

    constexpr uint32_t kFaceItems = 16;  // of a face's row

    // t rows of n elements, in bytes from the block's start.
    struct Rows {
        uint32_t from, to;
        uint16_t n, t;
        int32_t from_across, to_across;
    };

    struct Offset {
        uint32_t from, to;
    };

    constexpr uint32_t kTableBytes = (
        (kMostRuns + kMostRows) * sizeof(Rows) + kMostOffsets * sizeof(Offset)
    );

    static_assert(sizeof(Blocks) <= kBlockBytes);
    static_assert(offsetof(Blocks, count) == 2 * sizeof(BlockSide));

}  // namespace nn
