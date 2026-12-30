// The vector unit's part of a normalisation's gradients. A vector is 8 columns, even or
// odd, of 4 rows (a band); the counter steps down the bands of one vector of columns.
#pragma once

#include <stdint.h>

#include "row_grad.h"
#include "vector.hpp"

#if defined(TRISC_MATH)

namespace nn::grads {

    // Registers: two tiles of x, two of g, dweight's and dbias' whole sums, the pair's
    // strip, the row's state.
    constexpr uint32_t kX = 0, kG = 2, kFolded = 4, kStrip = 6, kState = 7;
    constexpr uint32_t kTile = 64;  // rows of a register
    constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t kBits = sfpi::SFPLOAD_MOD0_FMT_INT32;
    constexpr uint32_t kZero = p_sfpu::LCONST_0, kOne = p_sfpu::LCONST_1;

    // The state, by band: mean and rstd; the sums of G and of G d, then what stands for
    // them in dx, -mean(G) and r r mean(G d).
    constexpr uint32_t kMean = 0, kRstd = 2, kFirst = 16, kSecond = 18;

    // `body`, `length` raw instructions, for the first `bands` bands of one vector of
    // columns; its last load or store steps to the next band.
    template <uint32_t length, typename Body>
    [[gnu::always_inline]] inline void down(uint32_t bands, Body body) {
        TTI_REPLAY(0, length, 1, 1);
        body();
#pragma GCC unroll 0
        for (uint32_t band = 1; band < bands; ++band) {
            if (band == 4) {
                TTI_INCRWC(0, 8, 0, 0);
                TTI_INCRWC(0, 8, 0, 0);
            }
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // Element (row, 0) of a band of the state in all its columns.
    sfpi_inline vFloat spread(uint32_t at) {
        vFloat x = load_f(at);
        const vInt column = vInt(sfpi::vConstTileId) & 14;
        v_if(column != 0) {
            x = 0.0f;
        }
        v_endif;
        return rows::across(x);
    }

    // The state as L1 has it made a band's: the statistics in every column, sums of 0.
    __attribute__((noinline)) void begin_row() {
        rows::each_band(8, [&]() __attribute__((always_inline)) {
            store(rows::state(kMean), spread(rows::state(kMean)));
            store(rows::state(kRstd), spread(rows::state(kRstd)));
            store(rows::state(kFirst), vFloat(0.0f));
            store(rows::state(kSecond), vFloat(0.0f));
        });
    }

    // Elements of tile `tile` of x and g past `columns` and `lines` made 0.
    __attribute__((noinline)) void trim(uint32_t tile, int32_t columns, int32_t lines) {
        constexpr int32_t firsts[4] = {0, 1, 16, 17};
#pragma GCC unroll 0
        for (int32_t band = 0; band * 4 < lines; ++band) {
            const int32_t rows = (lines - band * 4) * 16;
#pragma GCC unroll 0
            for (uint32_t i = 0; i < 4; ++i) {
                const int32_t left = columns - firsts[i];
                if (left >= 16 && rows >= 64) {
                    continue;
                }
                const uint32_t in = (band_row(band) + rows::kColumns[i]) / kRows;
                const uint32_t x = (kX + tile) * kVectors + in;
                const uint32_t g = (kG + tile) * kVectors + in;
                const vInt place = vInt(sfpi::vConstTileId);
                const vInt column = place & 14;
                v_if(column >= left) {
                    store(x, vInt(0));
                    store(g, vInt(0));
                }
                v_endif;
                v_if(place >= rows) {
                    store(x, vInt(0));
                    store(g, vInt(0));
                }
                v_endif;
            }
        }
    }

    template <bool half, uint32_t to, uint32_t at>
    [[gnu::always_inline]] inline void load_element() {
        TTI_SFPLOAD(to, (half ? kBits : kFp32), ADDR_MOD_7, at);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, to, 1);
        }
    }

    // A band of a pair's tile `tile` in the strip: sum `which`, or the weight.
    constexpr uint32_t sum_at(uint32_t tile, uint32_t which) {
        return kStrip * kTile + band_row(tile * kStripBands + which);
    }

    constexpr uint32_t weight_at(uint32_t tile) {
        return kStrip * kTile + band_row(2 * kStripBands + tile);
    }

    constexpr uint32_t kStateAt = kState * kTile;

    // Vector `i` of columns of tile `tile`: into the rows' sums and, with `summed`,
    // the columns', which stay in L3 and L4 and join the strip's at the end.
    template <bool half, bool summed, uint32_t tile, uint32_t i>
    [[gnu::always_inline]] inline void add_columns(uint32_t bands) {
        constexpr uint32_t in = rows::kColumns[i];
        if constexpr (summed) {
            TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, weight_at(tile) + in);
            TTI_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, 0);
            TTI_SFPLOADI(4, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        }
        constexpr uint32_t length = 10 + 2 * half + (summed ? 5 : 0);
        down<length>(bands, [&]() __attribute__((always_inline)) {
            load_element<half, 0, (kX + tile) * kTile + in>();
            load_element<half, 1, (kG + tile) * kTile + in>();
            TTI_SFPLOAD(5, kFp32, ADDR_MOD_7, kStateAt + kMean);
            TTI_SFPMAD(0, kOne, 5, 0, 2);  // d
            constexpr uint32_t weighted = summed ? 6 : 1;
            if constexpr (summed) {
                TTI_SFPMAD(1, 2, kZero, 6, 0);  // G
            }
            TTI_SFPLOAD(5, kFp32, ADDR_MOD_7, kStateAt + kFirst);
            TTI_SFPLOAD(7, kFp32, ADDR_MOD_7, kStateAt + kSecond);
            TTI_SFPMAD(weighted, kOne, 5, 5, 0);
            TTI_SFPMAD(weighted, 0, 7, 7, 0);
            TTI_SFPSTORE(5, kFp32, ADDR_MOD_7, kStateAt + kFirst);
            if constexpr (summed) {
                TTI_SFPSTORE(7, kFp32, ADDR_MOD_7, kStateAt + kSecond);
                TTI_SFPMAD(1, kOne, 4, 4, 0);
                TTI_SFPLOAD(5, kFp32, rows::kNextBand, kStateAt + kRstd);
                TTI_SFPMAD(1, 5, kZero, 1, 0);
                TTI_SFPMAD(1, 0, 3, 3, 0);
            } else {
                TTI_SFPSTORE(7, kFp32, rows::kNextBand, kStateAt + kSecond);
            }
        });
        if constexpr (summed) {
            TTI_SFPLOAD(0, kFp32, ADDR_MOD_7, sum_at(tile, 0) + in);
            TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, sum_at(tile, 1) + in);
            TTI_SFPMAD(3, kOne, 0, 3, 0);
            TTI_SFPMAD(4, kOne, 1, 4, 0);
            TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, sum_at(tile, 0) + in);
            TTI_SFPSTORE(4, kFp32, ADDR_MOD_7, sum_at(tile, 1) + in);
        }
    }

    // `one` for each vector of columns of tiles 0 .. tiles - 1.
    template <typename One>
    [[gnu::always_inline]] inline void each_columns(uint32_t tiles, One one) {
        const auto four = [&](auto tile) __attribute__((always_inline)) {
            one(tile, std::integral_constant<uint32_t, 0>{});
            one(tile, std::integral_constant<uint32_t, 1>{});
            one(tile, std::integral_constant<uint32_t, 2>{});
            one(tile, std::integral_constant<uint32_t, 3>{});
        };
        four(std::integral_constant<uint32_t, 0>{});
        if (tiles > 1) {
            four(std::integral_constant<uint32_t, 1>{});
        }
    }

    // `summed`: with the strip, whose weight is 1 where there is none.
    template <bool half, bool summed>
    __attribute__((noinline)) void add(uint32_t tiles, uint32_t bands) {
        each_columns(tiles, [&](auto tile, auto i) __attribute__((always_inline)) {
            add_columns<half, summed, decltype(tile)::value, decltype(i)::value>(bands);
        });
    }

    // The weight of a pair of tiles beside its strip, from the page of raw weights in
    // register kX, `row` the first of the pair's four rows of 16: each value four times
    // below one another, by the transpose; without a page 1. It is 0 in the second
    // tile's, or a last first one's, columns from `columns` on: nothing is known of
    // what follows the weight.
    __attribute__((noinline)) void lay_weight(
        uint32_t row, bool there, bool half, uint32_t tiles, int32_t columns
    ) {
        if (there) {
            const uint32_t format = half ? kBits : kFp32, at = kX * kTile + row;
            TT_SFPLOAD(0, format, ADDR_MOD_7, at);
            TT_SFPLOAD(4, format, ADDR_MOD_7, at + 2);
            if (half) {
                TTI_SFPSHFT(16, 0, 0, 1);
                TTI_SFPSHFT(16, 0, 4, 1);
            }
        } else {
            TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F80);
            TTI_SFPLOADI(4, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F80);
        }
        TTI_SFPMOV(0, 0, 1, 0);
        TTI_SFPMOV(0, 0, 2, 0);
        TTI_SFPMOV(0, 0, 3, 0);
        TTI_SFPMOV(0, 4, 5, 0);
        TTI_SFPMOV(0, 4, 6, 0);
        TTI_SFPMOV(0, 4, 7, 0);
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPSTORE(0, kFp32, ADDR_MOD_7, weight_at(0));  // the even columns
        TTI_SFPSTORE(1, kFp32, ADDR_MOD_7, weight_at(0) + 16);
        TTI_SFPSTORE(2, kFp32, ADDR_MOD_7, weight_at(1));
        TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, weight_at(1) + 16);
        TTI_SFPSTORE(4, kFp32, ADDR_MOD_7, weight_at(0) + 2);
        TTI_SFPSTORE(5, kFp32, ADDR_MOD_7, weight_at(0) + 18);
        TTI_SFPSTORE(6, kFp32, ADDR_MOD_7, weight_at(1) + 2);
        TTI_SFPSTORE(7, kFp32, ADDR_MOD_7, weight_at(1) + 18);
        if (columns < 32) {
            constexpr int32_t firsts[4] = {0, 1, 16, 17};
#pragma GCC unroll 0
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t to = (weight_at(tiles - 1) + rows::kColumns[i]) / kRows;
                v_if((vInt(sfpi::vConstTileId) & 14) >= columns - firsts[i]) {
                    store(to, vFloat(0.0f));
                }
                v_endif;
            }
        }
    }

    // A strip of no rows yet.
    __attribute__((noinline)) void clear_strip() {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        each_columns(2, [&](auto tile, auto i) __attribute__((always_inline)) {
            constexpr uint32_t t = decltype(tile)::value;
            constexpr uint32_t in = rows::kColumns[decltype(i)::value];
            TTI_SFPSTORE(0, kFp32, ADDR_MOD_7, sum_at(t, 0) + in);
            TTI_SFPSTORE(0, kFp32, ADDR_MOD_7, sum_at(t, 1) + in);
        });
    }

    // The four rows of each of the strip's sums added up, 16 columns a row from row
    // `row` of the results' registers on: a page of these is 32 tiles' sums in their
    // order. The transpose of four vectors has a row of each in every register.
    template <uint32_t which>
    [[gnu::always_inline]] inline void fold_band(uint32_t row) {
        TTI_SFPLOAD(0, kFp32, ADDR_MOD_7, sum_at(0, which));  // the even columns
        TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, sum_at(0, which) + 16);
        TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, sum_at(1, which));
        TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, sum_at(1, which) + 16);
        TTI_SFPLOAD(4, kFp32, ADDR_MOD_7, sum_at(0, which) + 2);
        TTI_SFPLOAD(5, kFp32, ADDR_MOD_7, sum_at(0, which) + 18);
        TTI_SFPLOAD(6, kFp32, ADDR_MOD_7, sum_at(1, which) + 2);
        TTI_SFPLOAD(7, kFp32, ADDR_MOD_7, sum_at(1, which) + 18);
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPMAD(1, kOne, 0, 0, 0);  // neither chain waits for its own sum
        TTI_SFPMAD(5, kOne, 4, 4, 0);
        TTI_SFPMAD(2, kOne, 0, 0, 0);
        TTI_SFPMAD(6, kOne, 4, 4, 0);
        TTI_SFPMAD(3, kOne, 0, 0, 0);
        TTI_SFPMAD(7, kOne, 4, 4, 0);
        const uint32_t to = (kFolded + which) * kTile + row;
        TT_SFPSTORE(0, kFp32, ADDR_MOD_7, to);
        TT_SFPSTORE(4, kFp32, ADDR_MOD_7, to + 2);
    }

    __attribute__((noinline)) void fold(uint32_t row) {
        fold_band<0>(row);
        fold_band<1>(row);
    }

    // The row's sums made what dx takes.
    __attribute__((noinline)) void end_row(bool centred, float over) {
        rows::each_band(8, [&]() __attribute__((always_inline)) {
            const vFloat r = load_f(rows::state(kRstd));
            const vFloat along = rows::across(load_f(rows::state(kSecond))) * over;
            store(rows::state(kSecond), along * r * r);
            vFloat level = 0.0f;
            if (centred) {
                level = -(rows::across(load_f(rows::state(kFirst))) * over);
            }
            store(rows::state(kFirst), level);
        });
    }

    template <bool half, uint32_t tile, uint32_t i>
    [[gnu::always_inline]] inline void apply_columns(uint32_t bands, bool weighted) {
        constexpr uint32_t in = rows::kColumns[i], x = (kX + tile) * kTile + in;
        if (weighted) {
            TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, weight_at(tile) + in);
        }
        constexpr uint32_t length = 11 + 4 * half;
        down<length>(bands, [&]() __attribute__((always_inline)) {
            load_element<half, 0, x>();
            load_element<half, 1, (kG + tile) * kTile + in>();
            TTI_SFPLOAD(4, kFp32, ADDR_MOD_7, kStateAt + kMean);
            TTI_SFPMAD(0, kOne, 4, 0, 2);  // d
            TTI_SFPLOAD(5, kFp32, ADDR_MOD_7, kStateAt + kFirst);
            TTI_SFPMAD(1, 2, 5, 1, 0);
            TTI_SFPLOAD(6, kFp32, ADDR_MOD_7, kStateAt + kSecond);
            TTI_SFPMAD(0, 6, 1, 1, 1);
            TTI_SFPLOAD(7, kFp32, ADDR_MOD_7, kStateAt + kRstd);
            TTI_SFPMAD(1, 7, kZero, 1, 0);
            if constexpr (half) {
                TTI_SFPNOP;  // the sum does not wait for the product by itself
                TTI_SFPIADD(0, 3, 1, sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_HI16, rows::kNextBand, x);
            } else {
                TTI_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_FP32, rows::kNextBand, x);
            }
        });
    }

    // dx in x's place, a bf16 as the packer takes it, rounded to nearest.
    template <bool half>
    __attribute__((noinline)) void apply(
        uint32_t tiles, uint32_t bands, bool weighted
    ) {
        TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F80);  // 1, for no weight
        TTI_SFPLOADI(3, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);
        each_columns(tiles, [&](auto tile, auto i) __attribute__((always_inline)) {
            apply_columns<half, decltype(tile)::value, decltype(i)::value>(
                bands, weighted
            );
        });
    }

}  // namespace nn::grads

#endif
