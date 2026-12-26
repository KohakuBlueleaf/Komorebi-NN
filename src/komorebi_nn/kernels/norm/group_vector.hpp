// The vector unit's part of a normalisation of groups and its gradients. A vector is 8
// columns, even or odd, of 4 rows (a band); each of its 32 lanes adds up every fourth
// row of a column.
#pragma once

#include <stdint.h>

#include "../common/tail.h"
#include "group_grad.h"
#include "row_grad.h"
#include "vector.hpp"

#if defined(TRISC_MATH)

namespace nn::groups {

    // Registers: the sums of a tile column, and what makes its result; the tiles' are
    // before them. So a batch of one may come between two of the other.
    constexpr uint32_t kTile = rows::kTile, kState = 7, kMade = 6;
    constexpr uint32_t kFp32 = rows::kFp32, kBits = rows::kBits;
    constexpr uint32_t kNextBand = ADDR_MOD_5, kNextFaces = ADDR_MOD_6;

    // Their bands: a value near a column's, the sums of the distances from it and of
    // their squares; and the factors of y.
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

    // y = x times + plus in x's place: a bf16 as the packer takes it, to nearest, or
    // `raw` as the fp32 it is.
    template <bool half, bool raw, uint32_t i, uint32_t step>
    [[gnu::always_inline]] inline void make_vector() {
        TTI_SFPLOAD(0, (half ? kBits : kFp32), ADDR_MOD_7, rows::kColumns[i]);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
        }
        TTI_SFPMAD(0, 1, 2, 0, 0);
        if constexpr (half && !raw) {
            TTI_SFPNOP;  // the sum does not wait for the product by itself
            TTI_SFPIADD(0, 5, 0, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_HI16, step, rows::kColumns[i]);
        } else {
            TTI_SFPSTORE(0, kFp32, step, rows::kColumns[i]);
        }
    }

    template <bool half, bool raw, uint32_t i>
    [[gnu::always_inline]] inline void make_columns(uint32_t tiles) {
        constexpr uint32_t at = kMade * kTile + rows::kColumns[i];
        TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, at + band_row(kTimes));
        TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, at + band_row(kPlus));
        constexpr uint32_t length = !half ? 12 : raw ? 16 : 24;
        TTI_REPLAY(0, length, 1, 1);
        make_vector<half, raw, i, kNextBand>();
        make_vector<half, raw, i, kNextBand>();
        make_vector<half, raw, i, kNextBand>();
        make_vector<half, raw, i, kNextFaces>();
#pragma GCC unroll 0
        for (uint32_t faces = 1; faces < 2 * tiles; ++faces) {
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // Tiles 0 .. tiles - 1 made y.
    template <bool half, bool raw = false>
    __attribute__((noinline)) void make(uint32_t tiles) {
        if constexpr (half && !raw) {
            TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);
        }
        make_columns<half, raw, 0>(tiles);
        make_columns<half, raw, 1>(tiles);
        make_columns<half, raw, 2>(tiles);
        make_columns<half, raw, 3>(tiles);
    }

    // Tiles 0 .. tiles - 1, y in fp32, made its tail, a bf16: by the map's functions.
    inline void end_with(Tail tail, uint32_t tiles) {
        constexpr uint32_t kSpare = 5 * kVectors;  // a register no batch reaches
        for (uint8_t i = 0; i < tiles; ++i) {
            const Operand y(i, nullptr);
            if (tail == Tail::Silu) {
                silu_short(y.at, y, true);
            } else {
                gelu_short(y.at, y, kSpare, true);
            }
        }
    }

    // Of the gradients, whose registers have x from 0 on and g from kG on. The bands:
    // each column's mean, the sums of g and of g (x - mean); and what makes dx.
    constexpr uint32_t kG = kGradBatch;
    constexpr uint32_t kMean = 0, kSumG = 1, kSumGd = 2;
    constexpr uint32_t kTimesG = 1, kTimesD = 2, kLess = 3;

    // The state of vector `i` of columns in L2, L3, L4 and, with `all`, L6.
    template <uint32_t i, bool all>
    [[gnu::always_inline]] inline void load_state() {
        constexpr uint32_t at = (all ? kMade : kState) * kTile + rows::kColumns[i];
        TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, at + band_row(kMean));
        TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, at + band_row(kSumG));
        TTI_SFPLOAD(4, kFp32, ADDR_MOD_7, at + band_row(kSumGd));
        if constexpr (all) {
            TTI_SFPLOAD(6, kFp32, ADDR_MOD_7, at + band_row(kLess));
        }
    }

    // x in L0, g in L1.
    template <bool half, uint32_t i, uint32_t step>
    [[gnu::always_inline]] inline void load_both() {
        constexpr uint32_t in = rows::kColumns[i];
        TTI_SFPLOAD(0, (half ? kBits : kFp32), ADDR_MOD_7, in);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
        }
        TTI_SFPLOAD(1, (half ? kBits : kFp32), step, kG * kTile + in);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 1, 1);
        }
        TTI_SFPMAD(0, p_sfpu::LCONST_1, 2, 0, 2);  // d
    }

    template <bool half, uint32_t i, uint32_t step>
    [[gnu::always_inline]] inline void gather_vector() {
        load_both<half, i, step>();
        TTI_SFPMAD(1, p_sfpu::LCONST_1, 3, 3, 0);
        TTI_SFPMAD(0, 1, 4, 4, 0);
    }

    template <bool half, uint32_t i>
    [[gnu::always_inline]] inline void gather_columns(uint32_t tiles) {
        constexpr uint32_t at = kState * kTile + rows::kColumns[i];
        load_state<i, false>();
        constexpr uint32_t length = half ? 28 : 20;
        TTI_REPLAY(0, length, 1, 1);
        gather_vector<half, i, kNextBand>();
        gather_vector<half, i, kNextBand>();
        gather_vector<half, i, kNextBand>();
        gather_vector<half, i, kNextFaces>();
#pragma GCC unroll 0
        for (uint32_t faces = 1; faces < 2 * tiles; ++faces) {
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
        TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, at + band_row(kSumG));
        TTI_SFPSTORE(4, kFp32, ADDR_MOD_7, at + band_row(kSumGd));
    }

    // Tiles 0 .. tiles - 1 of x and g into the sums.
    template <bool half>
    __attribute__((noinline)) void gather(uint32_t tiles) {
        gather_columns<half, 0>(tiles);
        gather_columns<half, 1>(tiles);
        gather_columns<half, 2>(tiles);
        gather_columns<half, 3>(tiles);
    }

    // The first tile of x and of g with 0 in rows `lines` and on.
    __attribute__((noinline)) void clear_below(uint32_t lines) {
#pragma GCC unroll 0
        for (uint32_t band = lines / 4; band < 8; ++band) {
            const int32_t left = (int32_t(lines) - int32_t(band * 4)) * 16;
#pragma GCC unroll 0
            for (uint32_t i = 0; i < 4; ++i) {
                v_if(vInt(sfpi::vConstTileId) >= left) {
                    store(index(0, band, i), vInt(0));
                    store(index(kG, band, i), vInt(0));
                }
                v_endif;
            }
        }
    }

    // dx = g times + d times' + less, but for its store.
    template <bool half, uint32_t i>
    [[gnu::always_inline]] inline void apply_vector() {
        load_both<half, i, ADDR_MOD_7>();
        TTI_SFPMAD(1, 3, 6, 1, 0);
        TTI_SFPMAD(0, 4, 1, 1, 0);
        if constexpr (half) {
            TTI_SFPNOP;  // the sum does not wait for the product by itself
            TTI_SFPIADD(0, 5, 1, sfpi::SFPIADD_MOD1_CC_NONE);
        }
    }

    template <bool half, uint32_t i, uint32_t step>
    [[gnu::always_inline]] inline void store_applied() {
        constexpr uint32_t format = half ? sfpi::SFPSTORE_MOD0_FMT_HI16 : kFp32;
        TTI_SFPSTORE(1, format, step, rows::kColumns[i]);
    }

    template <bool half, uint32_t i>
    [[gnu::always_inline]] inline void apply_columns(uint32_t tiles) {
        load_state<i, true>();
        constexpr uint32_t length = half ? 19 : 11;  // two bands but the last store
        TTI_REPLAY(0, length, 1, 1);
        apply_vector<half, i>();
        store_applied<half, i, kNextBand>();
        apply_vector<half, i>();
        store_applied<half, i, kNextBand>();
        TTI_REPLAY(0, length, 0, 0);
        store_applied<half, i, kNextFaces>();
#pragma GCC unroll 0
        for (uint32_t faces = 1; faces < 2 * tiles; ++faces) {
            TTI_REPLAY(0, length, 0, 0);
            store_applied<half, i, kNextBand>();
            TTI_REPLAY(0, length, 0, 0);
            store_applied<half, i, kNextFaces>();
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // Tiles 0 .. tiles - 1 of x made dx, a bf16 as the packer takes it, to nearest.
    template <bool half>
    __attribute__((noinline)) void apply(uint32_t tiles) {
        if constexpr (half) {
            TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);
        }
        apply_columns<half, 0>(tiles);
        apply_columns<half, 1>(tiles);
        apply_columns<half, 2>(tiles);
        apply_columns<half, 3>(tiles);
    }

}  // namespace nn::groups

#endif
