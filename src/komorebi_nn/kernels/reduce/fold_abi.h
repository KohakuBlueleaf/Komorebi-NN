// The end of a reduction's block, after a map's (map/map_abi.h): how the pages the
// program makes are gathered into groups, one group a page of the result.
#pragma once

#include <stdint.h>

#include "../map/map_abi.h"

namespace nn {

    // How values gather. kFoldMost: 32-bit integers that order as the values do;
    // kFoldPlace: the same with the place of the first; kFoldSpread: mean and sum of
    // the squared differences from it.
    enum FoldOp : uint8_t {
        kFoldAdd,
        kFoldMul,
        kFoldAddI,
        kFoldMulI,
        kFoldMost,
        kFoldPlace,
        kFoldSpread,
    };

    // How a page folds: each element is a value of the result; a tile down its rows, to
    // a value a column; across its columns, to a value a row; all of a tile to one
    // value; a dense page, taken in runs of 16, to one.
    enum FoldShape : uint8_t { kEach, kDown, kAcross, kAll, kRuns };

    // From pages to the result; to a core's part of it; from the parts to the result.
    enum FoldMode : uint8_t { kFoldWhole, kFoldPart, kFoldMerge };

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

    // Pages of a group of which the same elements count: `lines` lines from `top` on
    // and `lanes` of each. Lines run along the reduced axis: rows for kDown and
    // kAll, columns for kAcross.
    struct FoldZone {
        uint32_t pages, first, place;
        uint32_t rows, columns;  // tiles; the reduced loops go round them
        uint8_t top, lines, lanes, pad;
    };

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
        // then the zones, the kept loops, the reduced loops
    };

    // The flags of a batch's page: a chunk begins, ends, its group ends.
    enum FoldFlag : uint8_t { kChunkBegins = 1, kChunkEnds = 2, kGroupEnds = 4 };

    constexpr uint32_t kChunk = kMostBatch;  // the most pages gathered in registers
    constexpr uint32_t kPartBytes = 128;     // of 32 values of a core's part
    constexpr uint32_t kFoldFields = 3;      // value, second, count

}  // namespace nn
