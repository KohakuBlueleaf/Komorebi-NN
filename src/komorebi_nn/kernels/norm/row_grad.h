// The gradients of a normalisation over the last dimension of tiles. A core holds a
// tile row of g and x until its dx is made; with d = x - mean, r = rstd and G = g
// weight: dx = r (G - mean(G) - d r r mean(G d)), dweight = sum(g d r), dbias = sum(g).
#pragma once

#include <stdint.h>

#include "sums.h"

namespace nn {

    enum GradFlag : uint8_t {
        kGradCentred = 1,  // there is a mean; else it is 0
        kGradWeighted = 2,
        kGradX = 4,  // dx is asked for
        kGradWeight = 8,
        kGradBias = 16,
    };

    // The block. Places in the arena are in bytes from its start.
    struct RowGrad {
        uint32_t g, g_page, x, x_page, dx, dx_page;   // bank addresses and first pages
        uint32_t weight, weight_page;                 // dense, a value a column
        uint32_t mean, mean_first, rstd, rstd_first;  // dense fp32, a value a row
        uint32_t mean_step, rstd_step;  // elements from a matrix' first row to the next
        uint32_t rows, high;            // tile rows, and those of a matrix
        uint32_t lines;                 // rows of a matrix' last tile row
        uint32_t wide, width;           // tiles of a row, its columns
        uint32_t over;                  // 1 / width, fp32 bits
        uint32_t held;                  // tile rows in L1 at once
        uint32_t ahead;                 // pairs of tile columns read at once
        uint32_t at_slots, at_lines, at_state, at_weight, at_strips, at_rows;
        uint8_t type, weight_type, flags, pad;  // `type`: of g, x and dx
        Sums sums;                              // dweight's and dbias'

        uint32_t page_bytes() const {
            return kPageItems << item_shift(type);
        }

        // Pairs of tile columns: what the registers take at once, a strip each.
        uint32_t pairs() const {
            return (wide + 1) / 2;
        }

        // Slots that mover B writes of a tile row.
        uint32_t writes() const {
            return flags & kGradX ? pairs() : 1;
        }

        bool summed() const {
            return flags & (kGradWeight | kGradBias);
        }

        uint32_t weight_pages() const {
            return (width + kPageItems - 1) / kPageItems;
        }

        uint32_t lines_of(uint32_t row) const {
            return row % high + 1 == high ? lines : 32;
        }

        // The bytes of a page whose rows exist: a tile's upper half comes first.
        uint32_t used_bytes(uint32_t lines) const {
            return lines <= 16 ? page_bytes() / 2 : page_bytes();
        }
    };

    static_assert(sizeof(RowGrad) <= kBlockBytes);

    // A piece in L1, a tile row: its pages, wherever they came from, and which rows of
    // its tiles exist. dx may take x's place.
    struct GradPiece {
        uint32_t g, x, dx,
            state;  // state: a mean and an rstd a row, in columns 0 and 1
        uint32_t row, seat, lines;
        uint32_t first, last;  // whether it is the core's first, its last
        uint32_t start;        // the pair of tile columns it begins with
    };

    // Pair `i` of a row that begins with pair `start`: cores begin at different banks.
    inline uint32_t pair_of(const RowGrad& p, uint32_t start, uint32_t i) {
        const uint32_t at = start + i;
        return at < p.pairs() ? at : at - p.pairs();
    }

    // A strip holds a pair of tile columns' sums so far, of g d r and of g, a band of
    // four rows each: the upper half of a page. In the registers the pair's weight
    // stands below them, a band a column of four equal rows.
    constexpr uint32_t kStripBands = 2;
    constexpr uint32_t kStripBytes = 2048, kStateBytes = 4096;

    // A band's first row in a register, and its first element in a page of L1.
    constexpr uint32_t band_row(uint32_t band) {
        return band * 4 + (band >= 4 ? 16 : 0);
    }

    constexpr uint32_t band_word(uint32_t band) {
        return (band >> 2) * 512 + (band & 3) * 64;
    }

    // Pack's word to mover B, before or among the pages of dx: the core's sums are
    // whole.
    constexpr uint32_t kSumsWhole = 1;

    constexpr uint32_t kMostPieces = 3;
    constexpr uint32_t kGradPiecesAt = 512;  // the GradPieces, after the block
    constexpr uint32_t kGradHeadBytes = 640;
    constexpr uint32_t kGradLineBytes = 256;  // for a statistic's rows as DRAM gives them

    static_assert(sizeof(RowGrad) <= kGradPiecesAt);
    static_assert(kGradPiecesAt + kMostPieces * sizeof(GradPiece) <= kGradHeadBytes);

}  // namespace nn
