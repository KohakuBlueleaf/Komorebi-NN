// The vector unit's part of a reduction of tiles: they are added, element by element,
// to a tile of sums that stays in the registers over a group, and that one is folded.
// A vector is 8 columns, even or odd, of 4 rows.
#pragma once

#include <stdint.h>

#include "../map/ops.hpp"
#include "../norm/vector.hpp"

namespace nn::tiles {

    // Registers, x's are before them: the sums, what their additions lost, and the sum
    // of the last batches, which goes into them; for a short group it is the result.
    constexpr uint32_t kSums = 5, kLost = 6, kNow = 7;

}  // namespace nn::tiles

#if defined(TRISC_MATH)

namespace nn::tiles {

    constexpr uint32_t kTile = kVectors * kRows;  // rows of a register
    constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;

    // Register `reg`, as unpack brought it, with the bits `none` where a row is not
    // before `lines` or a column not before `lanes`.
    __attribute__((noinline)) void leave_out(
        uint32_t reg, int32_t lines, int32_t lanes, int32_t none
    ) {
        uint32_t vector = 0;
        each([&]() __attribute__((always_inline)) {
            // vConstTileId: 16 times the row and twice the column of four rows
            const int32_t right = lanes - (vector & 1) - (vector >> 3 & 1) * 16;
            const int32_t below = (lines - (vector >> 1 & 3) * 4 - (vector >> 4) * 16);
            const vInt place = sfpi::vConstTileId;
            v_if((place & 15) >= right || place >= below * 16) {
                store(reg * kVectors, vInt(none));
            }
            v_endif;
            ++vector;
        });
    }

    // The element of tile `i` in L`to`, as an fp32.
    [[gnu::always_inline]] inline void element(uint32_t to, uint32_t i, bool half) {
        TT_SFPLOAD(
            to, half ? sfpi::SFPLOAD_MOD0_FMT_INT32 : kFp32, ADDR_MOD_7, i * kTile
        );
        if (half) {
            TT_SFPSHFT(16, 0, to, 1);
        }
    }

    // Tiles 0 .. count - 1 added to register kNow, or, with `begins`, their sum there.
    __attribute__((noinline)) void add(uint32_t count, bool half, bool begins) {
        const uint32_t each = half ? 3 : 2;
        recorded(count * each + (begins ? 0 : 2), [&]() __attribute__((always_inline)) {
            if (begins) {
                element(1, 0, half);
            } else {
                TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, kNow * kTile);
            }
#pragma GCC unroll 0
            for (uint32_t i = begins; i < count; ++i) {
                element(0, i, half);
                TTI_SFPMAD(0, p_sfpu::LCONST_1, 1, 1, 0);
            }
            TTI_SFPSTORE(1, kFp32, ADDR_MOD_7, kNow * kTile);
        });
    }

    // Register kNow into the sums, what that loses beside them; `begins`: the first.
    __attribute__((noinline)) void merge(bool begins) {
        if (begins) {
            recorded(4, [&]() __attribute__((always_inline)) {
                TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, kNow * kTile);
                TTI_SFPMOV(0, p_sfpu::LCONST_0, 3, 0);
                TTI_SFPSTORE(1, kFp32, ADDR_MOD_7, kSums * kTile);
                TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, kLost * kTile);
            });
            return;
        }
        recorded(12, [&]() __attribute__((always_inline)) {
            TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, kNow * kTile);
            TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, kSums * kTile);
            TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, kLost * kTile);
            TTI_SFPMAD(2, p_sfpu::LCONST_1, 1, 4, 0);  // 4 = sums + new
            TTI_SFPMAD(2, p_sfpu::LCONST_1, 4, 5, 1);  // 5: of it, what was added
            TTI_SFPMAD(5, p_sfpu::LCONST_1, 4, 6, 1);  // 6: and what it was before
            TTI_SFPMAD(5, p_sfpu::LCONST_1, 1, 5, 1);  // what each of them lost
            TTI_SFPMAD(6, p_sfpu::LCONST_1, 2, 6, 1);
            TTI_SFPMAD(5, p_sfpu::LCONST_1, 3, 3, 0);
            TTI_SFPSTORE(4, kFp32, ADDR_MOD_7, kSums * kTile);
            TTI_SFPMAD(6, p_sfpu::LCONST_1, 3, 3, 0);
            TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, kLost * kTile);
        });
    }

    // The largest of register kNow and the tiles times `sign`, 1 or -1: a NaN, which
    // that gives its one form, is the largest.
    __attribute__((noinline)) void most(
        uint32_t count, bool half, bool begins, uint32_t sign
    ) {
        load_value(4, sign);
        const uint32_t each = half ? 5 : 4;
        recorded(
            count * each + 2 - (begins ? 3 : 0), [&]() __attribute__((always_inline)) {
                if (begins) {
                    element(1, 0, half);
                    TTI_SFPMAD(1, 4, p_sfpu::LCONST_0, 1, 0);
                } else {
                    TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, kNow * kTile);
                }
#pragma GCC unroll 0
                for (uint32_t i = begins; i < count; ++i) {
                    element(0, i, half);
                    TTI_SFPMAD(0, 4, p_sfpu::LCONST_0, 0, 0);
                    TTI_SFPNOP;  // the swap would not wait for the product
                    TTI_SFPSWAP(0, 1, 0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
                }
                TTI_SFPSTORE(1, kFp32, ADDR_MOD_7, kNow * kTile);
            }
        );
    }

    // La = La + Lb, or the larger.
    template <bool kMost, uint32_t a, uint32_t b>
    [[gnu::always_inline]] inline void both() {
        if constexpr (kMost) {
            TTI_SFPSWAP(0, a, b, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        } else {
            TTI_SFPMAD(a, p_sfpu::LCONST_1, b, a, 0);
        }
    }

    // What a value is at last: with what its sum lost, where it is not infinite, and
    // times `scale`.
    sfpi_inline vFloat finished(vFloat x, vFloat lost, bool loses, uint32_t scale) {
        if (loses) {
            v_if(sfpi::exexp(x) < 128) {
                x = x + lost;
            }
            v_endif;
        }
        return x * sfpi::as<vFloat>(vUInt(scale));
    }

    // Register `reg`, of which the first `bands` times four rows count, folded to one
    // vector, its first: a row of it for each of the four vectors of columns.
    template <bool kMost>
    __attribute__((noinline)) void fold_rows(uint32_t reg, uint32_t bands) {
        const uint32_t at = reg * kTile;
        const auto four = [&](uint32_t to, uint32_t row)
                              __attribute__((always_inline)) {
                                  TT_SFPLOAD(to, kFp32, ADDR_MOD_7, row);
                                  TT_SFPLOAD(to + 1, kFp32, ADDR_MOD_7, row + 2);
                                  TT_SFPLOAD(to + 2, kFp32, ADDR_MOD_7, row + 16);
                                  TT_SFPLOAD(to + 3, kFp32, ADDR_MOD_7, row + 18);
                              };
        four(0, at);
#pragma GCC unroll 0
        for (uint32_t band = 1; band < bands; ++band) {
            four(4, at + (band & 3) * 4 + (band >> 2) * 32);
            both<kMost, 0, 4>();
            both<kMost, 1, 5>();
            both<kMost, 2, 6>();
            both<kMost, 3, 7>();
        }
        TTI_SFPNOP;
        TTI_SFPTRANSP(0, 0, 0, 0);  // the rows of four vectors become vectors
        both<kMost, 0, 1>();
        both<kMost, 2, 3>();
        TTI_SFPNOP;
        both<kMost, 0, 2>();
        TT_SFPSTORE(0, kFp32, ADDR_MOD_7, at);
    }

    // x over its 8 columns, in each of them.
    template <bool kMost>
    sfpi_inline vFloat over_columns(vFloat x) {
        if constexpr (!kMost) {
            return rows::across(x);
        }
        vFloat turned = sfpi::subvec_shflror1(x);
        x = sfpi::max(x, turned);
        turned = sfpi::subvec_shflror1(x);
        turned = sfpi::subvec_shflror1(turned);
        x = sfpi::max(x, turned);
        turned = sfpi::subvec_shflror1(x);
        turned = sfpi::subvec_shflror1(turned);
        turned = sfpi::subvec_shflror1(turned);
        turned = sfpi::subvec_shflror1(turned);
        return sfpi::max(x, turned);
    }

    // The rows of register `reg`, and with `loses` of kLost, folded and finished in
    // kNow: 32 values in its first row, or, `across`, one in its first element.
    template <bool kMost>
    __attribute__((noinline)) void fold_down(
        uint32_t reg, uint32_t bands, bool loses, bool across, uint32_t scale
    ) {
        fold_rows<kMost>(reg, bands);
        if (loses) {
            fold_rows<kMost>(kLost, bands);
        }
        if (across) {  // the four rows, each the same in all columns, to one
            const auto over = [](uint32_t at) __attribute__((always_inline)) {
                store(at, over_columns<kMost>(load_f(at)));
                TT_SFPLOAD(0, kFp32, ADDR_MOD_7, at * kRows);
                TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
                TTI_SFPMOV(0, p_sfpu::LCONST_0, 2, 0);
                TTI_SFPMOV(0, p_sfpu::LCONST_0, 3, 0);
                TTI_SFPTRANSP(0, 0, 0, 0);
                both<kMost, 0, 1>();
                both<kMost, 2, 3>();
                TTI_SFPNOP;
                both<kMost, 0, 2>();
                TT_SFPSTORE(0, kFp32, ADDR_MOD_7, at * kRows);
            };
            over(reg * kVectors);
            if (loses) {
                over(kLost * kVectors);
            }
        }
        const vFloat x = load_f(reg * kVectors), lost = load_f(kLost * kVectors);
        store(kNow * kVectors, finished(x, lost, loses, scale));
        if (!across) {  // each of the four rows the first of a vector
            TTI_SFPLOAD(0, kFp32, ADDR_MOD_7, kNow * kTile);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 2, 0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 3, 0);
            TTI_SFPTRANSP(0, 0, 0, 0);
            TTI_SFPSTORE(0, kFp32, ADDR_MOD_7, kNow * kTile);
            TTI_SFPSTORE(1, kFp32, ADDR_MOD_7, kNow * kTile + 2);
            TTI_SFPSTORE(2, kFp32, ADDR_MOD_7, kNow * kTile + 16);
            TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, kNow * kTile + 18);
        }
    }

    // The same over the columns: a value a row, in the even columns of the left half.
    template <bool kMost>
    __attribute__((noinline)) void fold_across(
        uint32_t reg, bool loses, uint32_t scale
    ) {
        const auto with = [](vFloat x, vFloat y) __attribute__((always_inline)) {
            return kMost ? sfpi::max(x, y) : x + y;
        };
        const auto over = [&](uint32_t at) __attribute__((always_inline)) {
            const vFloat left = with(load_f(at), load_f(at + 1));
            return (
                over_columns<kMost>(with(left, with(load_f(at + 8), load_f(at + 9))))
            );
        };
        const uint32_t at = reg * kVectors;
        rows::each_band(8, [&]() __attribute__((always_inline)) {
            const vFloat x = over(at);
            vFloat lost = 0.0f;
            if (loses) {
                lost = over(kLost * kVectors);
            }
            store(kNow * kVectors, finished(x, lost, loses, scale));
        });
    }

    // Register `reg` finished in kNow, element by element.
    __attribute__((noinline)) void finish(uint32_t reg, bool loses, uint32_t scale) {
        each([&]() __attribute__((always_inline)) {
            const vFloat x = load_f(reg * kVectors), lost = load_f(kLost * kVectors);
            store(kNow * kVectors, finished(x, lost, loses, scale));
        });
    }

}  // namespace nn::tiles

#endif
