// The end of a reduction's block, after a map's (map/map_abi.h): how the pages the
// program makes are gathered into groups, one group a page of the result.
#pragma once

#include <stdint.h>

#include "../map/map_abi.h"

namespace nn {

    // How values gather. kFoldMost: integers that order as the values do; kFoldPlace:
    // with the first one's place; kFoldSpread: mean, and squared differences from it.
    enum FoldOp : uint8_t {
        kFoldAdd,
        kFoldMul,
        kFoldAddI,
        kFoldMulI,
        kFoldMost,
        kFoldPlace,
        kFoldSpread,
    };

    // How a page folds: each element apart; a tile down, across or to one; a dense page
    // to one, in runs of 16; as FoldPeriod says, a dense page or a tile's columns.
    enum FoldShape : uint8_t { kEach, kDown, kAcross, kAll, kRuns, kPeriod, kColumns };

    constexpr bool periodic(uint8_t shape) {
        return shape == kPeriod || shape == kColumns;
    }

    // What an output is made of, in MapOutput::from: the value times the scale; the
    // place, or the mean of a spread.
    enum FoldResult : uint8_t { kValue, kSecond };

    // Where line n of 32 results goes: elements 32 n and on of the pages as they lie;
    // tile n of a matrix's rows, one row of it; the first column of tile n.
    enum FoldTo : uint8_t { kLines, kTileRows, kTileColumns };

    // How an output takes the lines: kTileRows has `wide` tiles to a row, and `rows`
    // rows to a matrix.
    struct FoldHome {
        uint32_t to, wide, rows;
    };

    // What kFoldMost and kFoldPlace find the largest of: integers, or their complements
    // for the least; floats, or their negatives. NaN is the largest.
    enum FoldKey : uint8_t { kPlain, kPlainLeast, kFloatMost, kFloatLeast };

    // One value a group.
    constexpr bool single(uint8_t shape) {
        return shape == kAll || shape == kRuns;
    }

    // Pages of a storage, `stride` from each other; `place`: how far their first
    // elements are apart among those reduced.
    struct FoldLoop {
        uint32_t size, stride, place;
    };

    // Pages of a group of which `lanes` of the `lines` lines from `top` on count. Lines
    // are rows for kDown and kAll, columns for kAcross.
    struct FoldZone {
        uint32_t pages, first, place;
        uint32_t rows, columns;  // tiles; the reduced loops go round them
        uint8_t top, lines, lanes, pad;
    };

    // A group is `turn` elements: a `step` again and again, `rounds` times `values`
    // times `inner` neighbours that make one value. Pages begin at `phases` places.
    struct FoldPeriod {
        uint32_t turn, step, inner, values, rounds, phases;
    };

    constexpr uint32_t kMostStep = 4096;
    constexpr uint32_t kMostFolded = 256;  // values, where several make one

    struct FoldHead {
        uint8_t op, shape, key;
        uint8_t value;  // the register the program leaves
        uint8_t zones, kept, reduced, pad;
        uint32_t groups;
        uint32_t pages;     // of a group
        uint32_t bundle;    // neighbouring groups whose values make whole lines
        uint32_t values;    // of a bundle
        FoldHome homes[2];  // of the outputs
        uint32_t scale;                    // an fp32's bits
        uint32_t line_place, lane_place;   // between two lines, two lanes
        uint32_t row_place, column_place;  // between two tiles
        // then the zones, the kept loops, the reduced loops, a FoldPeriod where
        // periodic()

        const FoldPeriod& period() const {
            const auto* zone = reinterpret_cast<const FoldZone*>(this + 1);
            const auto* loop = reinterpret_cast<const FoldLoop*>(zone + zones);
            return *reinterpret_cast<const FoldPeriod*>(loop + kept + reduced);
        }
    };

    // The pages of L1 the chunk and its totals take, before those of a period.
    constexpr uint32_t kFoldPages = 7;

    // The flags of a batch's page: a chunk begins, ends, its group ends; the next
    // page's elements are others of the step; the core's part of a bundle ends, and
    // other cores have parts of it.
    enum FoldFlag : uint8_t {
        kChunkBegins = 1,
        kChunkEnds = 2,
        kGroupEnds = 4,
        kPhaseEnds = 8,
        kBundleEnds = 16,
        kBundleParted = 32,
    };

    constexpr uint32_t kChunk = kMostBatch;  // the most pages gathered in registers
    constexpr uint32_t kLineBytes = 128;     // of 32 values in a core's part

    // What a part has of each value: the value, the second one, the count.
    constexpr uint32_t fields_of(uint8_t op) {
        return op == kFoldSpread ? 3 : op == kFoldPlace ? 2 : 1;
    }

    // Who folds what: the pages of all groups in order, an even share for each of
    // `size` cores. A bundle that several cores have pages of is joined by the same
    // cores, each for some of its lines.
    struct FoldShares {
        uint32_t pages, each, lines, size;  // all pages; of a bundle its pages, lines

        FoldShares(const FoldHead& fold, uint32_t size) :
            pages(fold.groups * fold.pages),
            each(fold.bundle * fold.pages),
            lines((fold.values + 31) / 32),
            size(size) {
        }

        uint32_t first(uint32_t rank) const {
            return pages * rank / size;
        }

        uint32_t end_of(uint32_t bundle) const {
            const uint32_t end = (bundle + 1) * each;
            return end < pages ? end : pages;
        }

        uint32_t holder(uint32_t page) const {
            return ((page + 1) * size - 1) / pages;
        }

        // The cores with pages of a bundle.
        void holders(uint32_t bundle, uint32_t& from, uint32_t& count) const {
            from = holder(bundle * each);
            count = holder(end_of(bundle) - 1) + 1 - from;
        }

        // The first line that core number i of a bundle's `count` ones joins.
        uint32_t line(uint32_t i, uint32_t count) const {
            return lines * i / count;
        }

        // Whether a bundle is the first a core has pages of (0) or the last (1): the
        // two that others may have a part in.
        uint32_t side(uint32_t rank, uint32_t bundle) const {
            return first(rank) / each == bundle ? 0 : 1;
        }
    };

    // What pack tells mover B: lines of the outputs to write, or a part of a bundle
    // for the cores that join it.
    struct FoldNote {
        uint32_t first, count;  // lines
        uint32_t data[2];       // of the outputs, or [0]: of the part's fields
        uint32_t part;          // 1: a part, of bundle `first`
        uint32_t frees;         // tokens for mover A, for the batch it came from
        uint32_t pad[2];
    };

}  // namespace nn
