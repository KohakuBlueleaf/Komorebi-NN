// y = (x - mean) rstd weight + bias over the last dimension of tiles: a core holds a tile
// row in L1, and its statistics in a register, until y is made.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    enum NormFlag : uint8_t {
        kCentred = 1,  // about the mean; else about 0
        kWeighted = 2,
        kBiased = 4,
        kKeepMean = 8,
        kKeepRstd = 16,
    };

    // The block. Places in the arena are in bytes from its start.
    struct RowNorm {
        uint32_t x, x_page, y, y_page;  // bank addresses, and the views' first pages
        uint32_t weight, weight_page, bias, bias_page;  // dense, a value a column
        uint32_t mean, rstd;                            // dense, a value a row
        uint32_t rows;                                  // tile rows
        uint32_t wide;                                  // tiles of one
        uint32_t width;                                 // its columns
        uint32_t eps, over;                             // fp32 bits; over: 1 / width
        uint32_t held;                                  // tile rows in L1 at once
        uint32_t at_slots, at_lines, at_affine, at_factors, at_page, at_rows;
        uint8_t type, weight_type, bias_type, flags;  // `type`: of x and y

        uint32_t page_bytes() const {
            return kPageItems << item_shift(type);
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

        // Pages of the weight, and of the bias.
        uint32_t affine_pages() const {
            return (width + kPageItems - 1) / kPageItems;
        }
    };

    // A tile row in L1: where its pages are, its number, which of the held ones it is.
    struct NormRow {
        uint32_t data, row, seat, pad;
    };

    constexpr uint32_t kNormRowsAt = 256;  // the NormRows, after the block
    constexpr uint32_t kMostHeld = 3;
    constexpr uint32_t kNormHeadBytes = 512;

    static_assert(sizeof(RowNorm) <= kNormRowsAt);
    static_assert(kNormRowsAt + kMostHeld * sizeof(NormRow) <= kNormHeadBytes);

}  // namespace nn
