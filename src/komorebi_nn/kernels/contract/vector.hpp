// The vector unit's product of fp32 tiles, eight rows of a tile a pass. Dst holds a's
// tile, b's transpose and two tiles of partial sums: eight an element, by k modulo 8.
#pragma once

#include <stdint.h>

#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"

#if defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpi.h"

namespace nn {

    // A vector is four rows of eight columns, every second one: vector 2 b + c of a
    // face begins at row 4 b, column c. A tile has 32 of them, face after face.
    constexpr uint32_t kVectorsA = 0, kSpread = 16, kVectorsB = 32, kPartial = 64;

    // Zeroes `count` vectors from `first` on. Dst's release only marks its rows empty,
    // which the vector unit's loads do not see.
    template <uint32_t first, uint32_t count>
    inline void clear_vectors() {
#pragma GCC unroll 64
        for (uint32_t i = 0; i < count; ++i) {
            sfpi::dst_reg[first + i] = 0.0f;
        }
    }

    inline void clear_partial_sums() {
        _llk_math_eltwise_sfpu_start_(0);
        clear_vectors<kPartial, 64>();
        _llk_math_eltwise_sfpu_done_();
    }

    // Rows 4 band .. + 3 of a, each four times over: vector r * 4 + v from kSpread on
    // is row r at the v-th eight k.
    template <uint32_t band>
    inline void spread_rows() {
#pragma GCC unroll 2
        for (uint32_t side = 0; side < 2; ++side) {
            const uint32_t from = kVectorsA + side * 8 + band * 2;
            const uint32_t to = kSpread + side * 2;
            sfpi::vFloat a0 = sfpi::dst_reg[from], b0 = sfpi::dst_reg[from + 1];
            sfpi::vFloat a1 = a0, a2 = a0, a3 = a0, b1 = b0, b2 = b0, b3 = b0;
            sfpi::subvec_transp(a0, a1, a2, a3, b0, b1, b2, b3);
            sfpi::dst_reg[to] = a0;
            sfpi::dst_reg[to + 1] = b0;
            sfpi::dst_reg[to + 4] = a1;
            sfpi::dst_reg[to + 5] = b1;
            sfpi::dst_reg[to + 8] = a2;
            sfpi::dst_reg[to + 9] = b2;
            sfpi::dst_reg[to + 12] = a3;
            sfpi::dst_reg[to + 13] = b3;
        }
    }

    // Row `row` of the pass times b's 32 columns, added to its partial sums.
    template <uint32_t row>
    inline void add_row() {
        const uint32_t a = kSpread + (row & 3) * 4;
        const sfpi::vFloat a0 = sfpi::dst_reg[a], a1 = sfpi::dst_reg[a + 1];
        const sfpi::vFloat a2 = sfpi::dst_reg[a + 2], a3 = sfpi::dst_reg[a + 3];
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {  // four columns of b, rows of its transpose
            const uint32_t b = kVectorsB + (j >> 2) * 16 + (j & 3) * 2;
            const uint32_t to = (
                kPartial + ((row & 3) * 2 + (j >> 2)) * 8 + (j & 3) * 2 + (row >> 2)
            );
            sfpi::vFloat sum = sfpi::dst_reg[to];
            sum = sum + a0 * sfpi::vFloat(sfpi::dst_reg[b]);
            sum = sum + a1 * sfpi::vFloat(sfpi::dst_reg[b + 1]);
            sum = sum + a2 * sfpi::vFloat(sfpi::dst_reg[b + 8]);
            sum = sum + a3 * sfpi::vFloat(sfpi::dst_reg[b + 9]);
            sfpi::dst_reg[to] = sum;
        }
    }

    // Zeroes the columns from `rest` on of a's half tile and of b's transpose: past the
    // channels' end lies anything, and here 0 times infinity is not 0.
    inline void mask_columns(uint32_t rest) {
        _llk_math_eltwise_sfpu_start_(0);
        const sfpi::vInt past = (sfpi::vConstTileId & 15) - static_cast<int>(rest);
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {  // the faces' sides, even and odd columns
            const uint32_t side = i >> 1, odd = i & 1;
            v_if(past + static_cast<int>(side * 16 + odd) >= 0) {
#pragma GCC unroll 12
                for (uint32_t r = 0; r < 12; ++r) {  // four of a, eight of b
                    const uint32_t from = r < 4 ? kVectorsA : kVectorsB - 16;
                    sfpi::dst_reg
                        [from + (r >> 2) * 16 + side * 8 + (r & 3) * 2 + odd] = (0.0f);
                }
            }
            v_endif;
        }
        _llk_math_eltwise_sfpu_done_();
    }

    template <uint32_t first>
    inline void add_rows_from() {
        spread_rows<first>();
        add_row<0>();
        add_row<1>();
        add_row<2>();
        add_row<3>();
        spread_rows<first + 1>();
        add_row<4>();
        add_row<5>();
        add_row<6>();
        add_row<7>();
    }

    // The pass's rows, 8 (pass % 2) on of the half of a in Dst, times b's transpose.
    inline void add_products(uint32_t pass) {
        _llk_math_eltwise_sfpu_start_(0);
        if (pass & 1) {
            add_rows_from<2>();
        } else {
            add_rows_from<0>();
        }
        _llk_math_eltwise_sfpu_done_();
    }

    // The partial sums, each face transposed, added up into rows 8 pass .. + 7 of tile
    // 0, whose other rows are made zero.
    inline void fold_sums(uint32_t pass) {
        _llk_math_eltwise_sfpu_start_(0);
        clear_vectors<0, 32>();
        const auto column = [](uint32_t from) {
            sfpi::vFloat sum = sfpi::dst_reg[from];
            sum = sum + sfpi::vFloat(sfpi::dst_reg[from + 2]);
            sum = sum + sfpi::vFloat(sfpi::dst_reg[from + 4]);
            sum = sum + sfpi::vFloat(sfpi::dst_reg[from + 6]);
            return sum;
        };
        const uint32_t base = (pass >> 1) * 16 + (pass & 1) * 4;
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {  // the faces' sides, even and odd columns
            const uint32_t from = kPartial + (i >> 1) * 8 + (i & 1);
            const uint32_t to = base + (i >> 1) * 8 + (i & 1);
            sfpi::vFloat a0 = column(from), a1 = column(from + 16);
            sfpi::vFloat a2 = column(from + 32), a3 = column(from + 48);
            sfpi::vFloat b0 = a0, b1 = a1, b2 = a2, b3 = a3;
            sfpi::subvec_transp(a0, a1, a2, a3, b0, b1, b2, b3);
            sfpi::dst_reg[to] = a0 + a2;
            sfpi::dst_reg[to + 2] = a1 + a3;
        }
        _llk_math_eltwise_sfpu_done_();
    }

}  // namespace nn
#endif
