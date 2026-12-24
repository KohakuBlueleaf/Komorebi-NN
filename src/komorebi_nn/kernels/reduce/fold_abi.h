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

    // From pages to the result; to a core's part of it; from the parts to the result;
    // from some of the parts to one that stands for them.
    enum FoldMode : uint8_t { kFoldWhole, kFoldPart, kFoldMerge, kFoldJoin };

    constexpr bool from_parts(uint8_t mode) {
        return mode == kFoldMerge || mode == kFoldJoin;
    }

    constexpr bool to_parts(uint8_t mode) {
        return mode == kFoldPart || mode == kFoldJoin;
    }

    // What an output is made of, in MapOutput::from: the value times the scale; the
    // place, or the mean of a spread; a field of a part.
    enum FoldResult : uint8_t { kValue, kSecond, kField };

    // What kFoldMost and kFoldPlace find the largest of: integers, or their complements
    // for the least; floats, or their negatives. NaN is the largest.
    enum FoldKey : uint8_t { kPlain, kPlainLeast, kFloatMost, kFloatLeast };

    // Results of one value a group lie side by side, dense; others a page a group.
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
        uint8_t op, shape, mode, key;
        uint8_t value;  // the register the program leaves
        uint8_t zones, kept, reduced;
        uint32_t groups;
        uint32_t pages;                    // of a group
        uint32_t shares;                   // cores that share a group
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
    // page's elements are others of the step.
    enum FoldFlag : uint8_t {
        kChunkBegins = 1,
        kChunkEnds = 2,
        kGroupEnds = 4,
        kPhaseEnds = 8,
    };

    constexpr uint32_t kChunk = kMostBatch;  // the most pages gathered in registers
    constexpr uint32_t kPartBytes = 128;     // of 32 values of a core's part
    constexpr uint32_t kFoldFields = 3;      // value, second, count

}  // namespace nn
