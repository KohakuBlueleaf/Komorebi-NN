// y = (x - mean) rstd weight + bias over the last dimension of tiles: a core holds a
// tile row in L1, and its statistics in a register, until y is made.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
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
        uint8_t type, weight_type, bias_type, flags;  // `type`: of x
        uint8_t y_type, pad[3];                       // x's, or bf16 of an fp32 x

        uint32_t page_bytes() const {
            return kPageItems << item_shift(type);
        }

        uint32_t y_bytes() const {
            return kPageItems << item_shift(y_type);
        }

        // Of a tile row in L1.
        uint32_t row_bytes() const {
            return (flags & kPaired ? 2 : 1) * wide * page_bytes();
        }

        uint32_t groups() const {
            return (wide + 3) / 4;
        }

        // Slots that mover B writes of a tile row: y's pages by four, the statistics.
        uint32_t writes() const {
            return groups() + (flags & kKeepMean ? 1 : 0) + (flags & kKeepRstd ? 1 : 0);
        }

        bool scaled() const {
            return flags & (kWeighted | kBiased);
        }

        // What of a row comes from DRAM together: four tiles, then the one that ends
        // early. The first ones in turn, from another in each row: another bank.
        uint32_t whole_batches() const {
            return (width / 32 + 3) / 4;
        }

        uint32_t batches() const {
            return whole_batches() + (width % 32 != 0);
        }

        // The `i`-th batch of tiles of a row.
        Band batch(uint32_t row, uint32_t i) const {
            const uint32_t all = whole_batches(), tiles = width / 32;
            if (i == all) {
                return {tiles, 1};
            }
            const uint32_t first = (row + i) % all * 4;
            return {first, tiles - first < 4 ? tiles - first : 4};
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

    // A tile row in L1: where its pages are, its number, which of the held ones it is,
    // and whether mover A, which has no other to read, writes some of its y.
    struct NormRow {
        uint32_t data, row, seat, helped;
    };

    // Whether mover A writes tiles 4 i .. 4 i + 3 of a helped row: 3 of 8, the shares
    // at which the two networks to DRAM end together.
    constexpr bool helps(uint32_t i) {
        return (0x52 >> (i & 7) & 1) != 0;
    }

    constexpr uint32_t kNormRowsAt = 256;  // the NormRows, after the block
    constexpr uint32_t kMostHeld = 3;
    constexpr uint32_t kNormHeadBytes = 512;

    static_assert(sizeof(RowNorm) <= kNormRowsAt);
    static_assert(kNormRowsAt + kMostHeld * sizeof(NormRow) <= kNormHeadBytes);

}  // namespace nn
