// The vector unit's part of a normalisation of groups. A vector is 8 columns, even or
// odd, of 4 rows (a band); each of its 32 lanes adds up every fourth row of a column.
#pragma once

#include <stdint.h>

#include "row_grad.h"
#include "vector.hpp"

#if defined(TRISC_MATH)

namespace nn::groups {

    constexpr uint32_t kTile = rows::kTile, kState = rows::kState;
    constexpr uint32_t kFp32 = rows::kFp32, kBits = rows::kBits;
    constexpr uint32_t kNextBand = ADDR_MOD_5, kNextFaces = ADDR_MOD_6;

    // The state register, by band: while tiles are added a value near a column's, the
    // sums of the distances from it and of their squares; then what makes y.
    constexpr uint32_t kPivot = 0, kSum = 1, kSquares = 2;
    constexpr uint32_t kTimes = 0, kPlus = 1;

    // From band 3 to band 4, and from band 7 to the next register's first.
    inline void set_steps() {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(
            kNextBand
        );
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 20}}.set(
            kNextFaces
        );
    }

    // A band of vector `i` of columns, as an index of the vector library.
    constexpr uint32_t index(uint32_t tile, uint32_t band, uint32_t i) {
        return tile * kVectors + (band_row(band) + rows::kColumns[i]) / kRows;
    }

    // The sums at 0, the pivots from the first tile: the mean of a lane's first four
    // elements, or its first where the tile has few of its `lines` rows.
    template <bool half>
    __attribute__((noinline)) void begin(uint32_t lines) {
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 4; ++i) {
            const auto load = [&](uint32_t band) __attribute__((always_inline)) {
                vInt bits = load_i(index(0, band, i));
                if constexpr (half) {
                    bits = bits << 16;
                }
                return vFloat(sfpi::as<vFloat>(bits));
            };
            vFloat pivot = load(0);
            if (lines >= 16) {
                pivot = pivot + load(1);
                pivot = pivot + load(2);
                pivot = pivot + load(3);
                pivot = pivot * 0.25f;
            } else if (lines < 4) {
                v_if(vInt(sfpi::vConstTileId) >= int32_t(lines * 16)) {
                    pivot = 0.0f;
                }
                v_endif;
            }
            store(index(kState, kPivot, i), pivot);
            store(index(kState, kSum, i), vFloat(0.0f));
            store(index(kState, kSquares, i), vFloat(0.0f));
        }
    }

    // Register 0, a tile of fp32, with the pivots in rows `lines` and on: they add
    // nothing.
    __attribute__((noinline)) void pad(uint32_t lines) {
#pragma GCC unroll 0
        for (uint32_t band = lines / 4; band < 8; ++band) {
            const int32_t left = (int32_t(lines) - int32_t(band * 4)) * 16;
#pragma GCC unroll 0
            for (uint32_t i = 0; i < 4; ++i) {
                const vFloat pivot = load_f(index(kState, kPivot, i));
                v_if(vInt(sfpi::vConstTileId) >= left) {
                    store(index(0, band, i), pivot);
                }
                v_endif;
            }
        }
    }

    // d = x - pivot, squares += d d, sum += d.
    template <bool half, uint32_t i, uint32_t step>
    [[gnu::always_inline]] inline void add_vector() {
        TTI_SFPLOAD(0, (half ? kBits : kFp32), step, rows::kColumns[i]);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
        }
        TTI_SFPMAD(0, p_sfpu::LCONST_1, 1, 0, 2);
        TTI_SFPMAD(0, 0, 3, 3, 0);
        TTI_SFPMAD(0, p_sfpu::LCONST_1, 2, 2, 0);
    }

    template <bool half, uint32_t i>
    [[gnu::always_inline]] inline void add_columns(uint32_t tiles) {
        constexpr uint32_t at = kState * kTile + rows::kColumns[i];
        TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, at + band_row(kPivot));
        TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, at + band_row(kSum));
        TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, at + band_row(kSquares));
        constexpr uint32_t length = half ? 20 : 16;
        TTI_REPLAY(0, length, 1, 1);
        add_vector<half, i, kNextBand>();
        add_vector<half, i, kNextBand>();
        add_vector<half, i, kNextBand>();
        add_vector<half, i, kNextFaces>();
#pragma GCC unroll 0
        for (uint32_t faces = 1; faces < 2 * tiles; ++faces) {
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
        TTI_SFPSTORE(2, kFp32, ADDR_MOD_7, at + band_row(kSum));
        TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, at + band_row(kSquares));
    }

    // Tiles 0 .. tiles - 1 into the sums.
    template <bool half>
    __attribute__((noinline)) void add(uint32_t tiles) {
        add_columns<half, 0>(tiles);
        add_columns<half, 1>(tiles);
        add_columns<half, 2>(tiles);
        add_columns<half, 3>(tiles);
    }

    // y = x times + plus in x's place, a bf16 as the packer takes it, to nearest.
    template <bool half, uint32_t i, uint32_t step>
    [[gnu::always_inline]] inline void make_vector() {
        TTI_SFPLOAD(0, (half ? kBits : kFp32), ADDR_MOD_7, rows::kColumns[i]);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
        }
        TTI_SFPMAD(0, 1, 2, 0, 0);
        if constexpr (half) {
            TTI_SFPNOP;  // the sum does not wait for the product by itself
            TTI_SFPIADD(0, 5, 0, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_HI16, step, rows::kColumns[i]);
        } else {
            TTI_SFPSTORE(0, kFp32, step, rows::kColumns[i]);
        }
    }

    template <bool half, uint32_t i>
    [[gnu::always_inline]] inline void make_columns(uint32_t tiles) {
        constexpr uint32_t at = kState * kTile + rows::kColumns[i];
        TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, at + band_row(kTimes));
        TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, at + band_row(kPlus));
        constexpr uint32_t length = half ? 24 : 12;
        TTI_REPLAY(0, length, 1, 1);
        make_vector<half, i, kNextBand>();
        make_vector<half, i, kNextBand>();
        make_vector<half, i, kNextBand>();
        make_vector<half, i, kNextFaces>();
#pragma GCC unroll 0
        for (uint32_t faces = 1; faces < 2 * tiles; ++faces) {
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // Tiles 0 .. tiles - 1 made y.
    template <bool half>
    __attribute__((noinline)) void make(uint32_t tiles) {
        if constexpr (half) {
            TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);
        }
        make_columns<half, 0>(tiles);
        make_columns<half, 1>(tiles);
        make_columns<half, 2>(tiles);
        make_columns<half, 3>(tiles);
    }

}  // namespace nn::groups

#endif
