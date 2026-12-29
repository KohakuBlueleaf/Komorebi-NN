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
    constexpr uint32_t kOwn = 18;  // of a shared row: exp(the core's greatest - its own)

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

    // The lanes' greatest made the rows' own, negative. `shared`: of a core's part of
    // them, which may be all -infinity where the row is not: a finite one then, against
    // which each of its powers is 0, and which is nothing against the others'.
    __attribute__((noinline)) void end_greatest(bool shared) {
        each_band([&]() __attribute__((always_inline)) {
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
            most = sfpi::max(most, turned);
            if (shared) {
                v_if(sfpi::as<vInt>(most) == vInt(static_cast<int32_t>(0xFF800000))) {
                    most = std::numeric_limits<float>::lowest();
                }
                v_endif;
            }
            store(state(kGreatest), -most);
        });
    }

    // Register `at` with the bits `none` in columns `columns` and on: what adds
    // nothing.
    __attribute__((noinline)) void shut(uint32_t at, int32_t columns, uint32_t none) {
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

    // The registers that power_of_0 takes its factors from.
    inline void load_power() {
        load_const(4, 0.00967151299f);
        load_const(5, 0.0555073395f);
        load_const(6, 0.240222424f);
        load_const(7, 0.693147004f);
    }

    // exp(L0), L0 no greater than 0: L3, still to be given L1, the exponent, by an
    // SFPIADD, one instruction later (11 instructions).
    [[gnu::always_inline]] inline void power_of_0() {
        constexpr uint32_t one = p_sfpu::LCONST_1;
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
    }

    // `body`, `length` instructions of one band the last of which steps to the next,
    // for each of the 8.
    template <uint32_t length, typename Body>
    [[gnu::always_inline]] inline void recorded_bands(Body body) {
        TTI_REPLAY(0, length, 1, 1);
        body();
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

    // As short_powers, as exact as fp32 allows, of either type, one vector after the
    // other. `keep`: they take x's place.
    template <bool half, bool keep>
    __attribute__((noinline)) void powers(uint32_t first, uint32_t tiles) {
        constexpr uint32_t row = kState * kTile, one = p_sfpu::LCONST_1;
        constexpr uint32_t fp32 = sfpi::SFPSTORE_MOD0_FMT_FP32;
        constexpr uint32_t length = 18 + half + keep;
        load_power();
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
            power_of_0();
            // between the two: SFPIADD does not wait for a product that is its VD (the
            // ISA's SFPMAD page, Instruction scheduling)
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

    // The least of the negatives in registers 0 .. count - 1, the row's cores', and of
    // this one's; that of a NaN is below all.
    __attribute__((noinline)) void join_greatest(uint32_t count) {
        constexpr uint32_t at = kState * kTile + kGreatest;
#pragma GCC unroll 0
        for (uint32_t i = 0; i < count; ++i) {
            recorded_bands<4>([&]() __attribute__((always_inline)) {
                TT_SFPLOAD(0, kFp32, ADDR_MOD_7, i * kTile + kGreatest);
                TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, at);
                TTI_SFPSWAP(0, 0, 1, 1);
                TTI_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_FP32, kNextBand, at);
            });
        }
    }

    // Their sums, each times e = exp(the row's greatest negative - the core's), added
    // up; e of register `own`, if it is there, is this core's (kOwn).
    __attribute__((noinline)) void join_powers(
        uint32_t count, uint32_t own, bool begins
    ) {
        constexpr uint32_t row = kState * kTile, one = p_sfpu::LCONST_1;
        constexpr uint32_t fp32 = sfpi::SFPSTORE_MOD0_FMT_FP32;
        if (begins) {
            each_band([]() __attribute__((always_inline)) {
                store(state(kTotal), vFloat(0.0f));
            });
        }
        exact_constants();
        load_power();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t x = i * kTile;
            const uint32_t to = i == own ? row + kOwn : x + kOwn;
            recorded_bands<20>([&]() __attribute__((always_inline)) {
                TT_SFPLOAD(3, kFp32, ADDR_MOD_7, x + kGreatest);
                TTI_SFPLOAD(0, kFp32, ADDR_MOD_7, row + kGreatest);
                TTI_SFPMAD(3, p_sfpu::LCONST_neg1, 0, 0, 0);
                power_of_0();
                TT_SFPLOAD(2, kFp32, ADDR_MOD_7, x + kTotal);
                TTI_SFPIADD(0, 1, 3, sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPLOAD(0, kFp32, ADDR_MOD_7, row + kTotal);
                TTI_SFPMAD(3, 2, 0, 0, 0);
                TT_SFPSTORE(3, fp32, ADDR_MOD_7, to);
                TTI_SFPSTORE(0, fp32, kNextBand, row + kTotal);
            });
        }
    }

    // The rows' sums made what is left to do. Where the greatest is not finite, the
    // row is NaN. `shared`: the sums are those of join_powers.
    __attribute__((noinline)) void end_powers(bool log, bool shared) {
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
        if (shared && !log) {
            each_band([]() __attribute__((always_inline)) {
                store(state(kFactor), load_f(state(kFactor)) * load_f(state(kOwn)));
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

    // ---- the gradients ----

    // The registers of y's pair, beside those of g and dx.
    constexpr uint32_t kWith = 4;

    // One vector of columns of a tile of g into the sums, L1; `by`: times y's, two
    // registers on.
    template <bool half, bool by, uint32_t row, uint32_t i>
    [[gnu::always_inline]] inline void total_vector() {
        constexpr uint32_t mode = half ? kBits : kFp32, at = row + kColumns[i];
        constexpr uint32_t step = i == 3 ? kNextTile : ADDR_MOD_7;
        TTI_SFPLOAD(0, mode, (by ? ADDR_MOD_7 : step), at);
        if constexpr (by) {
            TTI_SFPLOAD(2, mode, step, at + 2 * kTile);
        }
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
            if constexpr (by) {
                TTI_SFPSHFT(16, 0, 2, 1);
            }
        }
        TTI_SFPMAD(0, (by ? 2 : p_sfpu::LCONST_1), 1, 1, 0);
    }

    template <bool half, bool by, uint32_t row>
    [[gnu::always_inline]] inline void total_band(uint32_t tiles) {
        constexpr uint32_t at = kState * kTile + row;
        constexpr uint32_t length = 4 * (1 + half) * (1 + by) + 4;
        TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, at + kTotal);
        TTI_REPLAY(0, length, 1, 1);
        total_vector<half, by, row, 0>();
        total_vector<half, by, row, 1>();
        total_vector<half, by, row, 2>();
        total_vector<half, by, row, 3>();
#pragma GCC unroll 0
        for (uint32_t tile = 1; tile < tiles; ++tile) {
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
        TTI_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, at + kTotal);
    }

    // Tiles 0 .. tiles - 1 into the sums.
    template <bool half, bool by>
    __attribute__((noinline)) void total(uint32_t tiles) {
        total_band<half, by, 0>(tiles);
        total_band<half, by, 4>(tiles);
        total_band<half, by, 8>(tiles);
        total_band<half, by, 12>(tiles);
        total_band<half, by, 32>(tiles);
        total_band<half, by, 36>(tiles);
        total_band<half, by, 40>(tiles);
        total_band<half, by, 44>(tiles);
    }

    // The lanes' sums made the rows' own, negative, and the constants of what follows.
    __attribute__((noinline)) void end_total(bool log, bool wide) {
        each_band([]() __attribute__((always_inline)) {
            store(state(kFactor), -across(load_f(state(kTotal))));
        });
        if (!log) {
            sfpi::vConstIntPrgm0 = 0x8000;  // for rounding
        } else if (wide) {
            exact_constants();
        } else {
            short_constants();
        }
    }

    // The steps between two marks, recorded for a half of a tile's first band and
    // repeated for its others.
    template <uint32_t length>
    [[gnu::always_inline]] inline void other_bands() {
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

    // Tiles `first` .. `first + tiles - 1` of g made y (g - sum).
    template <bool half>
    __attribute__((noinline)) void slope(uint32_t first, uint32_t tiles) {
        constexpr uint32_t mode = half ? kBits : kFp32, one = p_sfpu::LCONST_1;
        constexpr uint32_t length = 11 + 6 * half;
        constexpr uint32_t format = (
            half ? sfpi::SFPSTORE_MOD0_FMT_HI16 : sfpi::SFPSTORE_MOD0_FMT_FP32
        );
#pragma GCC unroll 0
        for (uint32_t side = 0; side < 2 * tiles; ++side) {
            const uint32_t from = (side >> 1) * kTile + (side & 1) * 16;
            const uint32_t g = first * kTile + from, y = kWith * kTile + from;
            TTI_REPLAY(0, length, 1, 1);
            TT_SFPLOAD(0, mode, ADDR_MOD_7, g);
            TT_SFPLOAD(1, mode, ADDR_MOD_7, g + 2);
            TT_SFPLOAD(2, mode, ADDR_MOD_7, y);
            TT_SFPLOAD(3, mode, ADDR_MOD_7, y + 2);
            if constexpr (half) {
                TTI_SFPSHFT(16, 0, 0, 1);
                TTI_SFPSHFT(16, 0, 1, 1);
                TTI_SFPSHFT(16, 0, 2, 1);
                TTI_SFPSHFT(16, 0, 3, 1);
            }
            TTI_SFPLOAD(4, kFp32, ADDR_MOD_7, kState * kTile + kFactor);
            TTI_SFPMAD(0, one, 4, 0, 0);
            TTI_SFPMAD(1, one, 4, 1, 0);
            TTI_SFPMAD(0, 2, p_sfpu::LCONST_0, 0, 0);
            TTI_SFPMAD(1, 3, p_sfpu::LCONST_0, 1, 0);
            if constexpr (half) {
                TTI_SFPIADD(0, p_sfpu::LREG12, 0, sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPIADD(0, p_sfpu::LREG12, 1, sfpi::SFPIADD_MOD1_CC_NONE);
            }
            TT_SFPSTORE(0, format, ADDR_MOD_7, g);
            TT_SFPSTORE(1, format, kNextBand, g + 2);
            other_bands<length>();
        }
    }

    // Tiles `first` .. of g, fp32, made g - exp(y) sum, the exponential as in `powers`.
    __attribute__((noinline)) void log_slope(uint32_t first, uint32_t tiles) {
        constexpr uint32_t one = p_sfpu::LCONST_1, length = 17;
        load_const(4, 0.00967151299f);
        load_const(5, 0.0555073395f);
        load_const(6, 0.240222424f);
        load_const(7, 0.693147004f);
#pragma GCC unroll 0
        for (uint32_t side = 0; side < 4 * tiles; ++side) {
            const uint32_t from = (side >> 2) * kTile + kColumns[side & 3];
            TTI_REPLAY(0, length, 1, 1);
            TT_SFPLOAD(0, kFp32, ADDR_MOD_7, kWith * kTile + from);
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, kNothing);
            TTI_SFPSWAP(0, 0, 2, 1);
            TTI_SFPMAD(0, kPerLog, kNearest, 1, 0);
            TTI_SFPMAD(1, one, kNearest, 2, 2);
            TTI_SFPMAD(0, kPerLog, 2, 2, 2);
            TTI_SFPMAD(kFifth, 2, 4, 3, 0);
            TTI_SFPSHFT(23, 0, 1, 1);
            TTI_SFPMAD(3, 2, 5, 3, 0);
            TTI_SFPMAD(3, 2, 6, 3, 0);
            TTI_SFPMAD(3, 2, 7, 3, 0);
            TTI_SFPMAD(3, 2, one, 3, 0);
            TT_SFPLOAD(0, kFp32, ADDR_MOD_7, first * kTile + from);  // as in `powers`
            TTI_SFPIADD(0, 1, 3, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, kState * kTile + kFactor);
            TTI_SFPMAD(3, 2, 0, 0, 0);
            TT_SFPSTORE(
                0, sfpi::SFPSTORE_MOD0_FMT_FP32, kNextBand, first * kTile + from
            );
            other_bands<length>();
        }
    }

    // The same of bf16, the exponential as in `short_powers`: its steps lose a NaN,
    // which is added to g before.
    __attribute__((noinline)) void short_log_slope(uint32_t first, uint32_t tiles) {
        constexpr uint32_t length = 20;
        load_const(4, kC0);
        TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);  // for rounding
        load_const(7, kUnity);
#pragma GCC unroll 0
        for (uint32_t side = 0; side < 4 * tiles; ++side) {
            const uint32_t from = (side >> 2) * kTile + kColumns[side & 3];
            const uint32_t g = first * kTile + from;
            TTI_REPLAY(0, length, 1, 1);
            TT_SFPLOAD(0, kBits, ADDR_MOD_7, kWith * kTile + from);
            TTI_SFPSHFT(16, 0, 0, 1);
            TTI_SFPMAD(0, kPerLog, 7, 0, 0);  // u
            TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, kLeastPower);
            TTI_SFPSWAP(0, 0, 1, 1);
            TT_SFPLOAD(3, kBits, ADDR_MOD_7, g);
            TTI_SFPSHFT(16, 0, 3, 1);
            TTI_SFPMAD(0, p_sfpu::LCONST_0, 3, 3, 0);
            TTI_SFPSHFT(9, 0, 0, 5);
            TTI_SFPSETEXP(127, 0, 1, 1);  // m
            TTI_SFPMAD(1, 1, p_sfpu::LCONST_0, 2, 0);
            TTI_SFPLOAD(6, kFp32, ADDR_MOD_7, kState * kTile + kFactor);
            TTI_SFPMAD(2, kCube, kLinear, 2, 0);
            TTI_SFPMAD(2, 1, 4, 2, 0);
            TTI_SFPNOP;
            TTI_SFPSETEXP(0, 2, 0, 2);
            TTI_SFPMAD(0, 6, 3, 3, 0);
            TTI_SFPNOP;  // as in `powers`
            TTI_SFPIADD(0, 5, 3, sfpi::SFPIADD_MOD1_CC_NONE);
            TT_SFPSTORE(3, sfpi::SFPSTORE_MOD0_FMT_HI16, kNextBand, g);
            other_bands<length>();
        }
    }

}  // namespace nn::rows

#endif
