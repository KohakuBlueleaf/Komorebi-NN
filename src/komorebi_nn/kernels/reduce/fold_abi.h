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
    enum FoldShape : uint8_t {
        kEach,
        kDown,
        kAcross,
        kAll,
        kRuns,
        kPeriod,
        kColumns,
        kTensors,  // each group a tensor of its own (FoldTensor), to one
    };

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
        return shape == kAll || shape == kRuns || shape == kTensors;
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

    // A group of kTensors, all of whose elements count: the pages of a storage. The
    // table follows the head, with one more entry whose `start` is the end.
    struct FoldTensor {
        uint32_t address;
        uint32_t start;                 // its first page among those of all groups
        uint32_t wide : 11, high : 11;  // tiles of a matrix; dense: 0, and elements - 1
        uint32_t lines : 5, lanes : 5;  // of its last tile row and column, less 1
    };

    struct FoldHead {
        uint8_t op, shape, key;
        uint8_t value;  // the register the program leaves
        uint8_t zones, kept, reduced;
        uint8_t whole;  // 1: the cores' shares end between bundles
        uint32_t groups;
        uint32_t pages;     // of a group
        uint32_t bundle;    // neighbouring groups whose values make whole lines
        uint32_t values;    // of a bundle
        uint32_t lines;     // of results in all; a last bundle may have more
        FoldHome homes[2];  // of the outputs
        uint32_t scale;     // an fp32's bits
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

    // The flags of a batch's page.
    enum FoldFlag : uint8_t {
        kChunkBegins = 1,
        kChunkEnds = 2,
        kGroupEnds = 4,
        kPhaseEnds = 8,      // the next page's elements are others of the step
        kBundleEnds = 16,    // the core's part of its bundle ends
        kBundleParted = 32,  // other cores have parts of the bundle
        kPageRuns = 64,      // the page is dense, whatever the shape says
    };

    constexpr uint32_t kChunk = kMostBatch;  // the most pages gathered in registers
    constexpr uint32_t kFoldLine = 128;      // of 32 values in a core's part

    // What a part has of each value: the value, the second one, the count.
    constexpr uint32_t fields_of(uint8_t op) {
        return op == kFoldSpread ? 3 : op == kFoldPlace ? 2 : 1;
    }

    // Who folds what: an even share of the pages, or with `whole` of the bundles, for
    // each of `size` cores. Those with pages of one bundle join it, each some lines.
    struct FoldShares {
        uint32_t pages, each, lines, size;  // all pages; of a bundle its pages, lines

        const FoldTensor* tensors;  // kTensors
        uint32_t bundle, groups;
        uint32_t unit, units;  // what is dealt: a page or a bundle

        FoldShares(const FoldHead& fold, uint32_t size) :
            FoldShares(
                fold,
                size,
                fold.shape == kTensors
                    ? reinterpret_cast<const FoldTensor*>(&fold + 1)
                    : nullptr
            ) {
        }

        FoldShares(const FoldHead& fold, uint32_t size, const FoldTensor* tensors) :
            pages(tensors ? tensors[fold.groups].start : fold.groups * fold.pages),
            each(fold.bundle * fold.pages),
            lines((fold.values + 31) / 32),
            size(size),
            tensors(tensors),
            bundle(fold.bundle),
            groups(fold.groups),
            unit(fold.whole ? each : 1),
            units((pages + unit - 1) / unit) {
        }

        uint32_t first(uint32_t rank) const {
            const uint32_t first = units * rank / size * unit;
            return first < pages ? first : pages;
        }

        // The first page of a bundle, or the end.
        __attribute__((noinline)) uint32_t start_of(uint32_t number) const {
            if (tensors != nullptr) {
                const uint32_t group = number * bundle;
                return tensors[group < groups ? group : groups].start;
            }
            const uint32_t start = number * each;
            return start < pages ? start : pages;
        }

        // The group a page of kTensors is of.
        uint32_t tensor_of(uint32_t page) const {
            uint32_t group = 0;
            while (tensors[group + 1].start <= page) {
                ++group;
            }
            return group;
        }

        __attribute__((noinline)) uint32_t bundle_of(uint32_t page) const {
            return tensors != nullptr ? tensor_of(page) / bundle : page / each;
        }

        uint32_t holder(uint32_t page) const {
            return ((page / unit + 1) * size - 1) / units;
        }

        // The cores with pages of a bundle.
        __attribute__((noinline)) void holders(
            uint32_t number, uint32_t& from, uint32_t& count
        ) const {
            from = holder(start_of(number));
            count = holder(start_of(number + 1) - 1) + 1 - from;
        }

        // The first line that core number i of a bundle's `count` ones joins.
        uint32_t line(uint32_t i, uint32_t count) const {
            return lines * i / count;
        }

        // Whether a bundle is the first a core has pages of (0) or the last (1): the
        // two that others may have a part in.
        uint32_t side(uint32_t rank, uint32_t number) const {
            return bundle_of(first(rank)) == number ? 0 : 1;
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
