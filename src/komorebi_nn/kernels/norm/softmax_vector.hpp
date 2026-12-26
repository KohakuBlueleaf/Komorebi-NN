// The vector unit's part of a softmax over rows. A vector is 8 columns, even or odd, of
// 4 rows (a band), as in vector.hpp.
#pragma once

#include <stdint.h>

#include "vector.hpp"

#if defined(TRISC_MATH)

namespace nn::rows {

    // The state register, by band: a row's greatest value in each lane, then its
    // negative; the sum of the exponentials; what each of them is multiplied by, or
    // the negative of the sum's logarithm.
    constexpr uint32_t kGreatest = 0, kTotal = 2, kFactor = 16;

    // 2^(m - 1) for m in 1 .. 2 is c0 + m (c1 + c3 m m) within 9.6e-5, and in 1 .. 2.
    // u in 512 .. 768 has the power's exponent and mantissa in its own: 2^(u - 639).
    // (attention/vector.hpp)
    constexpr float kC0 = 0.45805403f, kC1 = 0.46569932f, kC3 = 0.07629461f;
    constexpr float kUnity = 639.0f, kPerLog2 = 1.44269504f;
    constexpr uint32_t kLeastPower = 0x4400;                    // 512 as a bf16
    constexpr uint32_t kPerLog = 12, kCube = 13, kLinear = 14;  // the constants' places

    inline void begin_greatest() {
        each_band([]() __attribute__((always_inline)) {
            store(state(kGreatest), vFloat(-std::numeric_limits<float>::infinity()));
            store(state(kTotal), vFloat(0.0f));
        });
    }

    // Two vectors of columns of a tile into the greatest, L1; any NaN is made the
    // positive one, which is above all.
    template <bool half, uint32_t row, bool last>
    [[gnu::always_inline]] inline void greatest_pair() {
        constexpr uint32_t mode = half ? kBits : kFp32;
        constexpr uint32_t at = row + (last ? kColumns[2] : kColumns[0]);
        TTI_SFPLOAD(0, mode, ADDR_MOD_7, at);
        TTI_SFPLOAD(2, mode, (last ? kNextTile : ADDR_MOD_7), at + 2);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
            TTI_SFPSHFT(16, 0, 2, 1);
        }
        TTI_SFPMAD(0, p_sfpu::LCONST_1, p_sfpu::LCONST_0, 0, 0);
        TTI_SFPMAD(2, p_sfpu::LCONST_1, p_sfpu::LCONST_0, 2, 0);
        TTI_SFPSWAP(0, 1, 0, 1);
        TTI_SFPSWAP(0, 1, 2, 1);
    }

    template <bool half, uint32_t row>
    [[gnu::always_inline]] inline void greatest_band(uint32_t tiles) {
        constexpr uint32_t at = kState * kTile + row, length = half ? 16 : 12;
        TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, at + kGreatest);
        TTI_REPLAY(0, length, 1, 1);
        greatest_pair<half, row, false>();
        greatest_pair<half, row, true>();
#pragma GCC unroll 0
        for (uint32_t tile = 1; tile < tiles; ++tile) {
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
        TTI_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, at + kGreatest);
    }

    // Tiles 0 .. tiles - 1 into the lanes' greatest.
    template <bool half>
    __attribute__((noinline)) void greatest(uint32_t tiles) {
        greatest_band<half, 0>(tiles);
        greatest_band<half, 4>(tiles);
        greatest_band<half, 8>(tiles);
        greatest_band<half, 12>(tiles);
        greatest_band<half, 32>(tiles);
        greatest_band<half, 36>(tiles);
        greatest_band<half, 40>(tiles);
        greatest_band<half, 44>(tiles);
    }

    // The lanes' greatest made the rows' own, negative.
    __attribute__((noinline)) void end_greatest() {
        each_band([]() __attribute__((always_inline)) {
            vFloat most = load_f(state(kGreatest));
            vFloat turned = sfpi::subvec_shflror1(most);
            most = sfpi::max(most, turned);
            turned = sfpi::subvec_shflror1(most);
            turned = sfpi::subvec_shflror1(turned);
            most = sfpi::max(most, turned);
            turned = sfpi::subvec_shflror1(most);
            turned = sfpi::subvec_shflror1(turned);
            turned = sfpi::subvec_shflror1(turned);
            turned = sfpi::subvec_shflror1(turned);
            store(state(kGreatest), -sfpi::max(most, turned));
        });
    }

    // Register `at` with -infinity in columns `columns` and on: no exponential there.
    // `half`: a bf16's bits in the low half.
    __attribute__((noinline)) void shut(uint32_t at, int32_t columns, bool half) {
        const uint32_t none = half ? 0xFF80 : 0xFF800000;
        ckernel::math::clear_dst_reg_addr();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < kVectors; ++i) {
            const int32_t left = columns - (i >> 3 & 1) * 16 - (i & 1);
            const vInt column = vInt(sfpi::vConstTileId) & 14;
            v_if(column >= left) {
                store(at * kVectors, vInt(none));
            }
            v_endif;
            sfpi::dst_reg++;
        }
        ckernel::math::clear_dst_reg_addr();
    }

    inline void load_const(uint32_t to, float x) {
        const uint32_t bits = __builtin_bit_cast(uint32_t, x);
        TT_SFPLOADI(to, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
        TT_SFPLOADI(to, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xFFFF);
    }

    inline void short_constants() {
        sfpi::vConstFloatPrgm0 = kPerLog2;
        sfpi::vConstFloatPrgm1 = kC3;
        sfpi::vConstFloatPrgm2 = kC1;
    }

    // Tiles `first` .. `first + tiles - 1`, bf16, made exp(x - greatest) in fp32, to
    // 1e-4, and added to the rows' sums. An even and an odd vector of columns
    // together: neither waits for its own sums.
    __attribute__((noinline)) void short_powers(uint32_t first, uint32_t tiles) {
        constexpr uint32_t row = kState * kTile, one = p_sfpu::LCONST_1;
        constexpr uint32_t fp32 = sfpi::SFPSTORE_MOD0_FMT_FP32, length = 31;
        load_const(4, kC0);
        load_const(7, kUnity);
#pragma GCC unroll 0
        for (uint32_t side = 2 * first; side < 2 * (first + tiles); ++side) {
            const uint32_t x = (side >> 1) * kTile + (side & 1) * 16;
            TTI_REPLAY(0, length, 1, 1);
            TTI_SFPLOAD(6, kFp32, ADDR_MOD_7, row + kGreatest);
            TT_SFPLOAD(0, kBits, ADDR_MOD_7, x);
            TT_SFPLOAD(3, kBits, ADDR_MOD_7, x + 2);
            TTI_SFPSHFT(16, 0, 0, 1);
            TTI_SFPSHFT(16, 0, 3, 1);
            TTI_SFPMAD(0, one, 6, 0, 0);
            TTI_SFPMAD(3, one, 6, 3, 0);
            TTI_SFPMAD(0, kPerLog, 7, 0, 0);  // u
            TTI_SFPMAD(3, kPerLog, 7, 3, 0);
            TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, kLeastPower);
            TTI_SFPSWAP(0, 0, 1, 1);
            TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATB, kLeastPower);
            TTI_SFPSWAP(0, 3, 6, 1);
            TTI_SFPSHFT(9, 0, 0, 5);
            TTI_SFPSETEXP(127, 0, 1, 1);  // m
            TTI_SFPMAD(1, 1, p_sfpu::LCONST_0, 2, 0);
            TTI_SFPSHFT(9, 3, 3, 5);
            TTI_SFPMAD(2, kCube, kLinear, 2, 0);
            TTI_SFPSETEXP(127, 3, 6, 1);
            TTI_SFPMAD(2, 1, 4, 2, 0);
            TTI_SFPMAD(6, 6, p_sfpu::LCONST_0, 1, 0);
            TTI_SFPSETEXP(0, 2, 0, 2);
            TTI_SFPMAD(1, kCube, kLinear, 1, 0);
            TTI_SFPLOAD(5, kFp32, ADDR_MOD_7, row + kTotal);
            TTI_SFPMAD(1, 6, 4, 1, 0);
            TT_SFPSTORE(0, fp32, ADDR_MOD_7, x);
            TTI_SFPSETEXP(0, 1, 3, 2);
            TTI_SFPMAD(0, one, 5, 5, 0);
            TT_SFPSTORE(3, fp32, ADDR_MOD_7, x + 2);
            TTI_SFPMAD(3, one, 5, 5, 0);
            TTI_SFPSTORE(5, fp32, kNextBand, row + kTotal);
#pragma GCC unroll 7
            for (uint32_t band = 1; band < 8; ++band) {
                if (band == 4) {
                    TTI_INCRWC(0, 8, 0, 0);
                    TTI_INCRWC(0, 8, 0, 0);
                }
                TTI_REPLAY(0, length, 0, 0);
            }
            ckernel::math::clear_dst_reg_addr();
        }
    }

    // Constants of `powers`: 2^f for f from -1/2 to 1/2 is 1 + f (c1 + f (c2 + ..)) to
    // 1e-7. What is added to a number to have its nearest integer in the low bits.
    constexpr float kShift = 12582912.0f;           // 1.5 2^23
    constexpr uint32_t kNearest = 13, kFifth = 14;  // the constants' places
    // below it a power is 0: a bf16 whose own comes out with the exponent 0
    constexpr uint32_t kNothing = 0xC2B0;  // -88

    inline void exact_constants() {
        sfpi::vConstFloatPrgm0 = kPerLog2;
        sfpi::vConstFloatPrgm1 = kShift;
        sfpi::vConstFloatPrgm2 = 0.00132647145f;
    }

    // As short_powers, as exact as fp32 allows, of either type, one vector after the
    // other. `keep`: they take x's place.
    template <bool half, bool keep>
    __attribute__((noinline)) void powers(uint32_t first, uint32_t tiles) {
        constexpr uint32_t row = kState * kTile, one = p_sfpu::LCONST_1;
        constexpr uint32_t fp32 = sfpi::SFPSTORE_MOD0_FMT_FP32;
        constexpr uint32_t length = 18 + half + keep;
        load_const(4, 0.00967151299f);
        load_const(5, 0.0555073395f);
        load_const(6, 0.240222424f);
        load_const(7, 0.693147004f);
#pragma GCC unroll 0
        for (uint32_t side = 4 * first; side < 4 * (first + tiles); ++side) {
            const uint32_t x = (side >> 2) * kTile + kColumns[side & 3];
            TTI_REPLAY(0, length, 1, 1);
            TT_SFPLOAD(0, (half ? kBits : kFp32), ADDR_MOD_7, x);
            TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, row + kGreatest);
            if constexpr (half) {
                TTI_SFPSHFT(16, 0, 0, 1);
            }
            TTI_SFPMAD(0, one, 3, 0, 0);
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, kNothing);
            TTI_SFPSWAP(0, 0, 2, 1);
            TTI_SFPMAD(0, kPerLog, kNearest, 1, 0);  // the integer n
            TTI_SFPMAD(1, one, kNearest, 2, 2);
            TTI_SFPMAD(0, kPerLog, 2, 2, 2);  // f
            TTI_SFPMAD(kFifth, 2, 4, 3, 0);
            TTI_SFPSHFT(23, 0, 1, 1);
            TTI_SFPMAD(3, 2, 5, 3, 0);
            TTI_SFPMAD(3, 2, 6, 3, 0);
            TTI_SFPMAD(3, 2, 7, 3, 0);
            TTI_SFPMAD(3, 2, one, 3, 0);
            // here, for an addition does not wait for the register that it changes
            TTI_SFPLOAD(0, kFp32, ADDR_MOD_7, row + kTotal);
            TTI_SFPIADD(0, 1, 3, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPMAD(3, one, 0, 0, 0);
            if constexpr (keep) {
                TT_SFPSTORE(3, fp32, ADDR_MOD_7, x);
            }
            TTI_SFPSTORE(0, fp32, kNextBand, row + kTotal);
#pragma GCC unroll 7
            for (uint32_t band = 1; band < 8; ++band) {
                if (band == 4) {
                    TTI_INCRWC(0, 8, 0, 0);
                    TTI_INCRWC(0, 8, 0, 0);
                }
                TTI_REPLAY(0, length, 0, 0);
            }
            ckernel::math::clear_dst_reg_addr();
        }
    }

    // The rows' sums made what is left to do. Where the greatest is not finite, the
    // row is NaN.
    __attribute__((noinline)) void end_powers(bool log) {
        log ? log_constants() : lib::sfpu_reciprocal_init<false>();
        each_band([&]() __attribute__((always_inline)) {
            store(state(kTotal), across(load_f(state(kTotal))));
        });
        if (log) {
            each_band([]() __attribute__((always_inline)) {
                store(state(kFactor), -log_of(load_f(state(kTotal))));
            });
        } else {
            each_band([]() __attribute__((always_inline)) {
                const vFloat total = load_f(state(kTotal));
                store(state(kFactor), lib::sfpu_reciprocal_iter<2>(total));
            });
        }
        each_band([]() __attribute__((always_inline)) {
            const vFloat most = load_f(state(kGreatest));
            store(state(kFactor), load_f(state(kFactor)) + (most - most));
        });
        sfpi::vConstIntPrgm0 = 0x8000;  // for rounding
    }

    // Tiles `first` .. `first + tiles - 1` made y: exponentials in fp32 times the
    // factor, or (`log`) x less the greatest less the sum's logarithm. `half`: y is a
    // bf16, rounded to nearest, and so is the x of a logarithm.
    template <bool half, bool log>
    __attribute__((noinline)) void finish(uint32_t first, uint32_t tiles) {
        constexpr uint32_t row = kState * kTile, one = p_sfpu::LCONST_1;
        constexpr bool shifts = half && log;
        constexpr uint32_t length = 7 + 2 * half + 3 * log + 2 * shifts;
        constexpr uint32_t from = shifts ? kBits : kFp32;
        constexpr uint32_t format = (
            half ? sfpi::SFPSTORE_MOD0_FMT_HI16 : sfpi::SFPSTORE_MOD0_FMT_FP32
        );
#pragma GCC unroll 0
        for (uint32_t side = 2 * first; side < 2 * (first + tiles); ++side) {
            const uint32_t x = (side >> 1) * kTile + (side & 1) * 16;
            TTI_REPLAY(0, length, 1, 1);
            TT_SFPLOAD(0, from, ADDR_MOD_7, x);
            TT_SFPLOAD(1, from, ADDR_MOD_7, x + 2);
            TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, row + kFactor);
            if constexpr (shifts) {
                TTI_SFPSHFT(16, 0, 0, 1);
                TTI_SFPSHFT(16, 0, 1, 1);
            }
            if constexpr (log) {
                TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, row + kGreatest);
                TTI_SFPMAD(0, one, 3, 0, 0);
                TTI_SFPMAD(1, one, 3, 1, 0);
                TTI_SFPMAD(0, one, 2, 0, 0);
                TTI_SFPMAD(1, one, 2, 1, 0);
            } else {
                TTI_SFPMAD(0, 2, p_sfpu::LCONST_0, 0, 0);
                TTI_SFPMAD(1, 2, p_sfpu::LCONST_0, 1, 0);
            }
            if constexpr (half) {
                TTI_SFPIADD(0, p_sfpu::LREG12, 0, sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPIADD(0, p_sfpu::LREG12, 1, sfpi::SFPIADD_MOD1_CC_NONE);
            }
            TT_SFPSTORE(0, format, ADDR_MOD_7, x);
            TT_SFPSTORE(1, format, kNextBand, x + 2);
#pragma GCC unroll 7
            for (uint32_t band = 1; band < 8; ++band) {
                if (band == 4) {
                    TTI_INCRWC(0, 8, 0, 0);
                    TTI_INCRWC(0, 8, 0, 0);
                }
                TTI_REPLAY(0, length, 0, 0);
            }
            ckernel::math::clear_dst_reg_addr();
        }
    }

}  // namespace nn::rows

#endif
