// The block of a map: this head, then its inputs, its outputs, the scalars' bits, the
// sources of its composed inputs (a Side, a Loops and its loops each) and the steps.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
#include "codes.h"

namespace nn {

    constexpr uint32_t kMapInputs = 8;
    constexpr uint32_t kMapOutputs = 4;
    constexpr uint32_t kMapRegisters = 8;
    constexpr uint32_t kMostBatch = 16;
    constexpr uint32_t kFewBatch = 4;               // where no core has 16 pages
    constexpr uint32_t kBatches = 3;                // read, computed, written
    constexpr uint32_t kMostKept = 256;             // composed pages kept
    constexpr uint32_t kKeptBytes = kMostKept * 8;  // their numbers
    constexpr uint32_t kBatchBytes = 44 * 4096;     // the pages of one in L1

    // of a reduction, which has pages of its own beside its batches
    constexpr uint32_t kFoldBatchBytes = kBatchBytes - 21 * 4096;

    // What a program asks for beside its operands.
    enum Ask : uint8_t {
        kOneBank = 1,      // more than four registers: they are one bank, not two
        kRareCode = 2,     // a rare_step: its code loaded first
        kSpecialCode = 4,  // and it is a special_step's
        kPlaces = 8,       // an element's place
    };

    // Which overlay after the first of a map's rare steps such a program has.
    constexpr uint32_t rare_overlay(uint8_t asks) {
        return asks & kSpecialCode ? 1 : 0;
    }

    struct MapHead {
        uint8_t inputs, outputs, steps, scalars;
        uint8_t asks;   // Ask, each a bit
        uint8_t batch;  // pages that go through L1 together
        uint8_t tiles;  // the outputs' layout
        // pages that go together in a batch and to a core: 1, or a row's
        uint8_t row = 1;
        uint32_t pages;  // of each output
        uint32_t wide;   // tiles of one tile row (tiles)
        uint32_t high;   // tile rows of one matrix (tiles)
        uint32_t band;   // pages a core takes of each tile row; 0: whole rows
        uint32_t made;   // bytes of L1 for an output of each page; 0: all its elements
    };

    // How an input's elements come to the outputs' places.
    enum Reading : uint8_t {
        kDirect,  // page p + first of the storage is page p of the outputs
        kPaged,   // whole pages too, with jumps: Jumps at scalar number `item`
        // one element, number `item` of page `first`, for all: mover A reads it and
        // leaves its bits, as a register has them, in `address`
        kHeld,
        kComposed,  // through a walk over its view
        // one line for all lines of a matrix, whose 32 elements for a tile lie side by
        // side; or in two faces of a tile, 16 in each
        kRowBeside,
        kRowFaces,
    };

    constexpr uint32_t kJumpLevels = 3;

    // Page p of the outputs is the storage's page first + p % run, and for each level
    // step times the level's digit of p / run, the finest first.
    struct Jumps {
        uint32_t run;

        struct Level {
            uint32_t count, step;
        } levels[kJumpLevels];
    };

    // Goes over a view's pages in order: the storage's page that is the next one, and
    // how many lie side by side from there on.
    class PageWalk {
    public:
        // From the view's page `at` on; its first is the storage's page `first`.
        __attribute__((noinline)) void begin(
            const Jumps& jumps, uint32_t first, uint32_t at
        ) {
            jumps_ = &jumps;
            // a division takes as long as a dozen other steps, and most give 0
            uint32_t turn = at < jumps.run ? 0 : at / jumps.run;
            const uint32_t inside = at - turn * jumps.run;
            page = first + inside;
            side_by_side = jumps.run - inside;
#pragma GCC unroll 1
            for (uint32_t i = 0; i < kJumpLevels; ++i) {
                const Jumps::Level& level = jumps.levels[i];
                const uint32_t next = turn < level.count ? 0 : turn / level.count;
                at_[i] = turn - next * level.count;
                page += at_[i] * level.step;
                turn = next;
            }
        }

        // n pages on, `side_by_side` at most.
        void go(uint32_t n) {
            page += n;
            side_by_side -= n;
            if (side_by_side == 0) {
                jump();
            }
        }

        uint32_t page, side_by_side;

    private:
        __attribute__((noinline)) void jump() {
            side_by_side = jumps_->run;
            page -= side_by_side;
#pragma GCC unroll 1
            for (uint32_t i = 0; i < kJumpLevels; ++i) {
                const Jumps::Level& level = jumps_->levels[i];
                page += level.step;
                if (++at_[i] != level.count) {
                    return;
                }
                page -= level.count * level.step;
                at_[i] = 0;
            }
        }

        const Jumps* jumps_;
        uint32_t at_[kJumpLevels];
    };

    // Whole pages from storage to storage: a MapHead of no outputs, then `inputs`
    // parts like this one; `pages` are those of all, `made` the bytes of one.
    struct PagePart {
        uint32_t from, to;              // bank addresses, or `from` a page's every word
        uint32_t first_from, first_to;  // the first page's numbers in the storages
        uint32_t pages;
        Jumps source, target;
    };

    constexpr uint32_t kValuePage = ~1u;  // PagePart.first_from: `from` is a value

    constexpr uint32_t kMostMoveParts = (
        (kBlockBytes - sizeof(MapHead)) / sizeof(PagePart)
    );

    // Whether an input's source is in the block, and its pages' places in the batch.
    constexpr bool walked(uint8_t reading) {
        return reading >= kComposed;
    }

    // What core `rank` of `size` makes of each output: `runs` runs of `count` pages.
    struct MapShare {
        uint32_t first, count, runs, step;
    };

    inline MapShare share_of(const MapHead& head, uint32_t rank, uint32_t size) {
        if (head.band == 0) {
            const uint32_t rows = head.pages / head.row, first = rows * rank / size;
            const uint32_t count = rows * (rank + 1) / size - first;
            return {first * head.row, count * head.row, 1, 0};
        }
        // the cores of one band share its tile rows
        const uint32_t bands = (head.wide + head.band - 1) / head.band;
        const uint32_t part = rank / bands, parts = size / bands;
        const uint32_t from = (rank - part * bands) * head.band;
        const uint32_t left = head.wide - from, rows = head.pages / head.wide;
        const uint32_t row = rows * part / parts;
        return {
            row * head.wide + from,
            left < head.band ? left : head.band,
            rows * (part + 1) / parts - row,
            head.wide
        };
    }

    struct MapInput {
        uint32_t address, first;
        uint16_t item;
        uint8_t reading, type;
    };

    struct MapOutput {
        uint32_t address, first;  // as a direct input's
        uint8_t type, from;       // `from`: the register
        uint16_t pad;
    };

    struct MapLoops {
        uint8_t m, r, c;
        uint8_t repeats;  // 1: a Repeat follows the loops
    };

    // Composed pages that come again: page p begins at `units` p, and holds what its
    // block of `turn` units and its place modulo `period` say.
    struct Repeat {
        uint32_t turn;
        uint16_t period, units;
        uint32_t wraps;  // 1: pages run from one turn into the next
        uint32_t slots;  // pages of it that are kept in L1
    };

}  // namespace nn
