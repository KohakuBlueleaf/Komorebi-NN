// The vector unit's part of a normalisation's gradients. A vector is 8 columns, even or
// odd, of 4 rows (a band); of a band's four vectors, the counter steps through all.
#pragma once

#include <stdint.h>

#include "row_grad.h"
#include "vector.hpp"

#if defined(TRISC_MATH)

namespace nn::grads {

    // Registers: two tiles of x, two of g, a pair's sums over the row, its strip, and
    // the row's state.
    constexpr uint32_t kX = 0, kG = 2, kPart = 5, kStrip = 6, kState = 7;
    constexpr uint32_t kTile = 64;  // rows of a register
    constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t kBits = sfpi::SFPLOAD_MOD0_FMT_INT32;
    constexpr uint32_t kZero = p_sfpu::LCONST_0, kOne = p_sfpu::LCONST_1;

    // The state, by band: mean and rstd; the sums of G and of G d, then what stands for
    // them in dx, -mean(G) and r r mean(G d).
    constexpr uint32_t kMean = 0, kRstd = 2, kFirst = 16, kSecond = 18;

    // `body`, `length` raw instructions, for each vector of a band.
    template <typename Body>
    [[gnu::always_inline]] inline void across_band(uint32_t length, Body body) {
        TT_REPLAY(0, length, 1, 1);
        body();
        TTI_INCRWC(0, 2, 0, 0);
        TT_REPLAY(0, length, 0, 0);
        TTI_INCRWC(0, 14, 0, 0);
        TT_REPLAY(0, length, 0, 0);
        TTI_INCRWC(0, 2, 0, 0);
        TT_REPLAY(0, length, 0, 0);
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
        rows::each_band([&]() __attribute__((always_inline)) {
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

    [[gnu::always_inline]] inline void load_element(
        uint32_t to, uint32_t at, bool half
    ) {
        TT_SFPLOAD(to, (half ? kBits : kFp32), ADDR_MOD_7, at);
        if (half) {
            TT_SFPSHFT(16, 0, to, 1);
        }
    }

    [[gnu::always_inline]] inline void load_state(uint32_t row) {
        constexpr uint32_t state = kState * kTile;
        TT_SFPLOAD(4, kFp32, ADDR_MOD_7, state + row + kMean);
        TT_SFPLOAD(5, kFp32, ADDR_MOD_7, state + row + kRstd);
        TT_SFPLOAD(6, kFp32, ADDR_MOD_7, state + row + kFirst);
        TT_SFPLOAD(7, kFp32, ADDR_MOD_7, state + row + kSecond);
    }

    // Bands of a pair's tile `tile` in the strip and in the sums over the row.
    constexpr uint32_t strip_at(uint32_t reg, uint32_t tile, uint32_t which) {
        return reg * kTile + band_row(tile * kStripBands + which);
    }

    // Tiles 0 .. tiles - 1 of x and g into the row's sums and the columns'.
    template <bool half>
    __attribute__((noinline)) void add(uint32_t tiles, uint32_t bands, uint8_t flags) {
        const bool weighted = flags & kGradWeighted, dx = flags & kGradX;
        const bool to_weight = flags & kGradWeight, to_bias = flags & kGradBias;
#pragma GCC unroll 0
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            across_band(2, [&]() __attribute__((always_inline)) {
                TT_SFPSTORE(kZero, kFp32, ADDR_MOD_7, strip_at(kPart, tile, 1));
                TT_SFPSTORE(kZero, kFp32, ADDR_MOD_7, strip_at(kPart, tile, 2));
            });
        }
        const uint32_t length = (
            3 + 2 * half + (dx ? 2 + 2 * weighted : 0) + 3 * to_bias + 4 * to_weight
        );
#pragma GCC unroll 0
        for (uint32_t band = 0; band < bands; ++band) {
            const uint32_t row = band_row(band);
            load_state(row);
#pragma GCC unroll 0
            for (uint32_t tile = 0; tile < tiles; ++tile) {
                across_band(length, [&]() __attribute__((always_inline)) {
                    load_element(0, (kX + tile) * kTile + row, half);
                    load_element(1, (kG + tile) * kTile + row, half);
                    TTI_SFPMAD(0, kOne, 4, 0, 2);  // d
                    if (dx) {
                        if (weighted) {
                            TT_SFPLOAD(2, kFp32, ADDR_MOD_7, strip_at(kStrip, tile, 0));
                            TTI_SFPMAD(1, 2, kZero, 2, 0);  // G
                            TTI_SFPMAD(2, kOne, 6, 6, 0);
                            TTI_SFPMAD(2, 0, 7, 7, 0);
                        } else {
                            TTI_SFPMAD(1, kOne, 6, 6, 0);
                            TTI_SFPMAD(1, 0, 7, 7, 0);
                        }
                    }
                    if (to_bias) {
                        const uint32_t at = strip_at(kPart, tile, 2);
                        TT_SFPLOAD(3, kFp32, ADDR_MOD_7, at);
                        TTI_SFPMAD(1, kOne, 3, 3, 0);
                        TT_SFPSTORE(3, kFp32, ADDR_MOD_7, at);
                    }
                    if (to_weight) {
                        const uint32_t at = strip_at(kPart, tile, 1);
                        TTI_SFPMAD(1, 5, kZero, 1, 0);
                        TT_SFPLOAD(3, kFp32, ADDR_MOD_7, at);
                        TTI_SFPMAD(1, 0, 3, 3, 0);
                        TT_SFPSTORE(3, kFp32, ADDR_MOD_7, at);
                    }
                });
            }
            TT_SFPSTORE(6, kFp32, ADDR_MOD_7, kState * kTile + row + kFirst);
            TT_SFPSTORE(7, kFp32, ADDR_MOD_7, kState * kTile + row + kSecond);
        }
        // the columns' sums over the row join the running ones
#pragma GCC unroll 0
        for (uint32_t which = 0; which < tiles * 2; ++which) {
            const uint32_t tile = which >> 1, band = 1 + (which & 1);
            if (!(band == 1 ? to_weight : to_bias)) {
                continue;
            }
            across_band(4, [&]() __attribute__((always_inline)) {
                TT_SFPLOAD(0, kFp32, ADDR_MOD_7, strip_at(kPart, tile, band));
                TT_SFPLOAD(1, kFp32, ADDR_MOD_7, strip_at(kStrip, tile, band));
                TTI_SFPMAD(0, kOne, 1, 0, 0);
                TT_SFPSTORE(0, kFp32, ADDR_MOD_7, strip_at(kStrip, tile, band));
            });
        }
    }

    // The row's sums made what dx takes.
    __attribute__((noinline)) void end_row(bool centred, float over) {
        rows::each_band([&]() __attribute__((always_inline)) {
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

    // dx in x's place, a bf16 as the packer takes it, rounded to nearest.
    template <bool half>
    __attribute__((noinline)) void apply(
        uint32_t tiles, uint32_t bands, bool weighted
    ) {
        if constexpr (half) {
            TTI_SFPLOADI(3, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);
        }
        const uint32_t length = 7 + 4 * half + weighted;
#pragma GCC unroll 0
        for (uint32_t band = 0; band < bands; ++band) {
            const uint32_t row = band_row(band);
            load_state(row);
#pragma GCC unroll 0
            for (uint32_t tile = 0; tile < tiles; ++tile) {
                const uint32_t x = (kX + tile) * kTile + row;
                across_band(length, [&]() __attribute__((always_inline)) {
                    load_element(0, x, half);
                    load_element(1, (kG + tile) * kTile + row, half);
                    TTI_SFPMAD(0, kOne, 4, 0, 2);  // d
                    if (weighted) {
                        TT_SFPLOAD(2, kFp32, ADDR_MOD_7, strip_at(kStrip, tile, 0));
                        TTI_SFPMAD(1, 2, 6, 1, 0);
                    } else {
                        TTI_SFPMAD(1, kOne, 6, 1, 0);
                    }
                    TTI_SFPMAD(0, 7, 1, 1, 1);
                    TTI_SFPMAD(1, 5, kZero, 1, 0);
                    if constexpr (half) {
                        TTI_SFPNOP;  // the sum does not wait for the product by itself
                        TTI_SFPIADD(0, 3, 1, sfpi::SFPIADD_MOD1_CC_NONE);
                        TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_HI16, ADDR_MOD_7, x);
                    } else {
                        TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, x);
                    }
                });
            }
        }
    }

}  // namespace nn::grads

#endif
