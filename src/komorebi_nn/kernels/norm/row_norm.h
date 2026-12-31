// y = (x - mean) rstd weight + bias over the last dimension of tiles: a core holds a
// tile row in L1, and its statistics in a register, until y is made. Few rows are dealt
// over several cores each: a core has some of the row's tiles, and tells the others of
// it what it added up.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
#include "../common/place.h"
#include "../contract/product.h"

namespace nn {

    enum NormFlag : uint8_t {
        kCentred = 1,  // about the mean; else about 0
        kWeighted = 2,
        kBiased = 4,
        kKeepMean = 8,
        kKeepRstd = 16,
        kPaired = 64,     // y beside g, for a softmax's gradient (softmax_grad.hpp)
        kLogarithm = 32,  // of a softmax (softmax.hpp), which has none of the others
        kOnes = 128,      // the weight is 1 and what is given
    };

    // The block. Places in the arena are in bytes from its start.
    struct RowNorm {
        uint32_t x, x_page, y, y_page;  // bank addresses, and the views' first pages
        // Tile row r of x begins r x_next pages on, and x_skip more after each x_beside
        // of them, which lie side by side: heads. y's follow one another.
        uint32_t x_next, x_beside, x_skip;
        // dense, a value a column: the first element, and those from there to the
        // values of the next `each` tile rows; each 0: all rows have the same
        uint32_t weight, weight_first, weight_step;
        uint32_t bias, bias_first, bias_step;
        uint32_t each;
        uint32_t with, with_page;  // kPaired: tiles as x's, a row's behind x's
        uint32_t mean, rstd;       // dense, a value a row
        uint32_t rows;             // tile rows
        uint32_t wide;             // tiles of one
        uint32_t width;            // its columns
        uint32_t eps, over;        // fp32 bits; over: 1 / width
        uint32_t held;             // tile rows in L1 at once
        uint32_t ahead;            // batches a core reads at once
        // at_page: the statistics' register, or a softmax's exponentials
        uint32_t at_slots, at_lines, at_affine, at_page, at_rows;
        // cores that share a row; the page whose head is a core's own part, and behind
        // it that of all
        uint32_t parts, at_sums;
        uint32_t at_pivot;  // the tile that all of them take their pivot from
        // mover A's: which of the row's cores this is, and its tiles of the row
        uint32_t member, begin, end;
        uint8_t type, weight_type, bias_type, flags;  // `type`: of x
        uint8_t y_type;                               // x's, or bf16 of an fp32 x
        // x and y are one row, dense: x_page and y_page are its first element. In L1 it
        // is the first row of tiles whose others mean nothing.
        uint8_t dense;
        uint8_t bands;  // of four rows, that a tile row has: 8 where any has all
        uint8_t pad[9];

        uint32_t page_bytes() const {
            return kPageItems << item_shift(type);
        }

        uint32_t x_page_of(uint32_t row) const {
            return x_page + row * x_next + row / x_beside * x_skip;
        }

        uint32_t y_bytes() const {
            return kPageItems << item_shift(y_type);
        }

        // Of a tile row, or a core's tiles of it, in L1.
        uint32_t row_bytes() const {
            return (flags & kPaired ? 2 : 1) * (end - begin) * page_bytes();
        }

        uint32_t groups() const {
            return (end - begin + 3) / 4;
        }

        // Slots that mover B writes of a tile row: y's pages by four, the statistics.
        uint32_t writes() const {
            return groups() + (flags & kKeepMean ? 1 : 0) + (flags & kKeepRstd ? 1 : 0);
        }

        bool scaled() const {
            return flags & (kWeighted | kBiased);
        }

        // The core's tiles of a row that are 32 columns wide.
        uint32_t whole_tiles() const {
            return (end < width / 32 ? end : width / 32) - begin;
        }

        // The core's columns of a row.
        uint32_t columns() const {
            return (end * 32 < width ? end * 32 : width) - begin * 32;
        }

        // Whether all cores of a row read one tile of it besides: they take their pivot
        // from it, and so their sums add up. Another tile in each row: another bank.
        bool shares_pivot() const {
            return parts > 1 && flags & kCentred;
        }

        uint32_t pivot_tile(uint32_t row) const {
            return row % (width / 32 < 8 ? width / 32 : 8);
        }

        // Tiles are dealt by four, as they are written; one that ends early goes to the
        // last core besides.
        uint32_t fours() const {
            return (width / 32 + 3) / 4;
        }

        Band tiles_of(uint32_t which) const {
            const uint32_t each = fours() / parts, more = fours() % parts;
            const uint32_t first = which * each + (which < more ? which : more);
            const uint32_t past = first + each + (which < more);
            const uint32_t stop = which + 1 == parts ? wide : past * 4;
            return {first * 4, stop - first * 4};
        }

        // The tile rows of core `rank`: of a shared one it is member rank % parts.
        Band rows_of(uint32_t rank, uint32_t size) const {
            if (parts == 1) {
                return dealt(rows, rank, size);
            }
            const uint32_t row = rank / parts;
            return {row, row < rows ? 1u : 0u};
        }

        // What of a row comes from DRAM together: four tiles, then the one that ends
        // early. The first ones in turn, from another in each row: another bank.
        uint32_t whole_batches() const {
            return (whole_tiles() + 3) / 4;
        }

        uint32_t batches() const {
            return whole_batches() + (end * 32 > width);
        }

        // The `i`-th batch of tiles of a row.
        Band batch(uint32_t row, uint32_t i) const {
            const uint32_t all = whole_batches(), tiles = whole_tiles();
            if (i == all) {
                return {width / 32, 1};
            }
            const uint32_t first = (row + i) % all * 4;
            return {begin + first, tiles - first < 4 ? tiles - first : 4};
        }

        // Whether a core's tiles of a row come together: they stay in the registers.
        bool stays() const {
            return batches() == 1;
        }

        // Whether compute is told of the weight and the bias apart from a row's tiles:
        // it has work until they come.
        bool tells_values() const {
            return stays() && scaled() && parts == 1;
        }

        // Pages of the weight, and of the bias.
        uint32_t affine_pages() const {
            return (width + kPageItems - 1) / kPageItems;
        }

        // The weight's and the bias' pages in L1, for held row `seat` or for all.
        uint32_t affine_bytes() const {
            return 2 * 4096 * affine_pages();
        }

        uint32_t affine_at(uint32_t seat) const {
            return at_affine + (each != 0 ? seat * affine_bytes() : 0);
        }
    };

    // A tile row in L1: where its pages, or the core's, are, its number, which of the
    // held ones it is, and whether mover A, which has no other to read, writes some of
    // its y.
    struct NormRow {
        uint32_t data, row, seat, helped;
    };

    // Whether mover A writes tiles 4 i .. 4 i + 3 of a helped row: 3 of 8, the shares
    // at which the two networks to DRAM end together.
    constexpr bool helps(uint32_t i) {
        return (0x52 >> (i & 7) & 1) != 0;
    }

    constexpr uint32_t kShare = 1;  // pack to mover A: the core's part is in L1
    constexpr uint32_t kTold = 1;   // mover A to compute: all cores' are here
    constexpr uint32_t kRowPartBytes = 256;  // two fp32 for each of 32 rows (vector.hpp)

    constexpr uint32_t kMostTogether = 16;  // cores of a row: their parts are a page
    constexpr uint32_t kNormRowsAt = 256;   // the NormRows, after the block
    constexpr uint32_t kMostHeld = 3;
    constexpr uint32_t kNormHeadBytes = 512;

    static_assert(sizeof(RowNorm) <= kNormRowsAt && sizeof(RowNorm) % 16 == 0);
    static_assert(kNormRowsAt + kMostHeld * sizeof(NormRow) <= kNormHeadBytes);

}  // namespace nn
