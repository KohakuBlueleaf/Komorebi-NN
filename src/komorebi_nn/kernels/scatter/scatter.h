// A scatter: updates of rows of a target, in the order of their numbers. A core owns
// windows of the target's pages and applies the updates that land in them, in 32 bits.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    enum ScatterOp : uint8_t { kPut, kSum, kProduct, kLargest, kSmallest };

    // The block. Update i of line l writes a run of `run` elements of the source, from
    // element (l per + i) run on, at place x = index[l per + i] (or [i]) of the line's
    // `size` places: row l size + x of the target where `within` is 0, else column x of
    // its row l.
    struct Scatter {
        uint32_t target, index, source;      // bank addresses
        uint32_t index_first, source_first;  // the first elements; both dense
        uint32_t lines, per, size, run;
        uint32_t wide;           // tiles of a tile row; dense rows: pages of a window
        uint32_t height;         // rows of a matrix of tiles
        uint32_t rows, columns;  // of a window, in pages
        uint32_t windows;        // of all cores
        uint8_t type, op;
        uint8_t tiles;
        uint8_t within;
        uint8_t shared;    // one index for every line
        uint8_t constant;  // the source is one element
    };

    // What pack does with an update: `n` elements from L1 `from` to L1 `to`. kTileRow:
    // a row of tiles side by side, from its first column on. kWidenPage: the page at
    // `to` as it came, made 32 bits an element.
    enum TaskKind : uint16_t { kOneRun, kTileRow, kWidenPage };

    struct Task {
        uint32_t from, to;
        uint16_t n, kind;
    };

    // Tasks side by side after this head.
    struct Tasks {
        uint32_t count;
        uint32_t window;  // the ScatterWindow that ends with these; 0: none
    };

    constexpr uint32_t kWindowPages = 64;

    struct ScatterWindow {
        uint32_t data;   // its pages, 4096 bytes each
        uint32_t page;   // the first one's number
        uint32_t slots;  // a Slot a page
        uint32_t touched[kWindowPages / 32];
        uint32_t pad[3];
    };

    // The arena, in bytes from its start.
    constexpr uint32_t kScatterWindowsAt = 256;
    constexpr uint32_t kScatterSlotsAt = 512;
    constexpr uint32_t kIndexAt = 12288;
    constexpr uint32_t kIndexItems = 16384;
    constexpr uint32_t kTasksAt = kIndexAt + kIndexItems * 4;
    constexpr uint32_t kMostTasks = 1200;
    constexpr uint32_t kTaskBytes = 16384;
    constexpr uint32_t kBroughtBytes = 65536;
    constexpr uint32_t kWindowsAt = kTasksAt + 2 * (kTaskBytes + kBroughtBytes);
    constexpr uint32_t kHitsAt = kWindowsAt + 2 * kWindowPages * 4096;
    constexpr uint32_t kMostHits = 6144;
    constexpr uint32_t kScatterBytes = kHitsAt + kMostHits * 8;

    static_assert(sizeof(Scatter) <= kScatterWindowsAt);
    static_assert(kScatterSlotsAt + 2 * kWindowPages * 64 <= kIndexAt);
    static_assert(sizeof(Tasks) + kMostTasks * sizeof(Task) <= kTaskBytes);
    static_assert(kScatterBytes <= kOutsideMade);

}  // namespace nn
