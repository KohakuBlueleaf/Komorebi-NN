// The words a call's kernels are given: the descriptor a planner on the host fills
// (plan/) and the cores read as the command's block. Plain data, no tt-metal.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace nn {

    // A core's arena is of the load's size (local.py's arena_bytes, a planner's
    // Card::arena), and never less than this, which is all the kernels count on.
    constexpr uint32_t kArenaLeast = 802816;
    constexpr uint32_t kPageItems = 1024;  // a page holds 1024 elements in both layouts
    constexpr uint32_t kPageShift = 10;
    constexpr uint32_t kMostLoops = 14;
    constexpr uint32_t kBlockBytes = 1024;  // the runtime's most for a command's block
    // Where a command tells an index outside its dim: behind its block, wherever that
    // ends, KNQ_OUTSIDE_AT of queue/abi.h; the words are made here in the arena.
    constexpr uint32_t kOutsideAt = 1024;
    constexpr uint32_t kOutsideMade = kArenaLeast - 64;

    // An element's type on the card, numbered as the bridge's DType.
    enum Type : uint8_t { kBf16, kFp32, kI32, kU8, kBfp8, kBfp4 };

    constexpr uint32_t item_shift(uint8_t type) {
        return type == kFp32 || type == kI32 ? 2 : type == kBf16 ? 1 : 0;
    }

    constexpr bool is_block_float(uint8_t type) {
        return type == kBfp8 || type == kBfp4;
    }

    // Of a page that is a tile.
    constexpr uint32_t tile_bytes(uint8_t type) {
        return (
            type == kBfp8
                ? 1088
                : type == kBfp4
                    ? 576
                    : kPageItems << item_shift(type)
        );
    }

    // A place in a storage. Tiles: matrix m, row r, column c. Dense rows: c alone, the
    // element's number in row-major order.
    struct Place {
        int32_t m, r, c;
    };

    // A storage as the kernels address it, and where a view of it begins.
    struct Side {
        uint32_t address;  // its bank address
        uint32_t matrix;   // tiles of one matrix (tiles)
        uint32_t wide;     // tiles of one tile row (tiles)
        uint8_t tiles;     // 1: 32 x 32 tiles; 0: dense rows
        uint8_t item;      // log2 of an element's bytes
        uint8_t line;      // log2 of the elements read at once, 64 bytes to 8 pages
        uint8_t divided;   // 1: a place is c alone, divided by the shape below
        uint32_t width;    // columns of a row, where divided
        uint32_t height;   // rows of a matrix, where divided
        uint32_t pages;    // of the storage
        Place at;          // the view's first element
    };

    // A loop of a call: `size` turns, each a step in the source, along one axis of the
    // target and in the elements of a gather's index.
    struct Loop {
        uint32_t size;
        Place from;
        int32_t to;
        int32_t pick;
    };

    // What one element of a gather's index picks, where that is more than a piece:
    // whole rows of a tiled target's pages, or whole pages.
    enum PickWay : uint32_t { kPickPieces, kPickRows, kPickPages };

    // A strided copy: loops in target order (m, then r, then c), each axis' outer loop
    // first and longer than what the loops inside it reach.
    struct Move {
        Side from, to;
        uint8_t loops_m, loops_r, loops_c;
        uint8_t keep;                 // 1: elements the loops do not reach stay
        uint32_t first_m, count_m;    // the target's pages: matrices,
        uint32_t first_tr, count_tr;  // tile rows,
        uint32_t first_tc, count_tc;  // tile columns (dense rows: pages)
        uint32_t gather;              // 0, or the index's values lie in 0 .. gather - 1
        Side pick;                    // the index, i32, a place its element's number
        Place pick_step;              // the source's step for one more in the index
        uint32_t pick_way;
        uint32_t cut;  // log2 of the parts of a dense page, which cores make apart
        Loop loops[kMostLoops];
    };

    static_assert(sizeof(Move) <= kBlockBytes);

    // The bytes of a move without the loops it does not have: a command's block.
    inline uint32_t used_bytes(const Move& move) {
        const uint32_t loops = move.loops_m + move.loops_r + move.loops_c;
        return offsetof(Move, loops) + loops * sizeof(Loop);
    }

}  // namespace nn
