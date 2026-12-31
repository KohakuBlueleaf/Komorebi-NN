// The vector unit's steps on a tile's registers as recorded instructions, and silu and
// gelu made of them, to a bf16's accuracy: for math, and for pack, which can do them on
// its half of Dst while math multiplies into the other.
#pragma once

#include <stdint.h>

#include "codes.h"

#if defined(TRISC_MATH) || defined(TRISC_PACK)

#include "cmath_common.h"
#include "sfpi.h"

namespace nn {

    constexpr uint32_t kVectors = 32;  // of a tile

    // An operand of a step: a register, or one value for every element.
    struct Operand {
        uint32_t at;    // the register's first vector
        uint32_t bits;  // the value
        bool held;

        Operand(uint8_t operand, const uint32_t* scalars) :
            at(operand * kVectors), bits(0), held(operand & kScalarBit) {
            if (held) {
                bits = scalars[operand & ~kScalarBit];
            }
        }
    };

    // Recorded steps: the vector unit keeps one vector's instructions as they run and
    // repeats them without the CPU, which would make each of them anew.

    constexpr uint32_t kRows = 2;  // of a register to a vector, in raw addresses

    // `body`, `length` raw instructions, for each vector of the registers.
    template <typename Body>
    inline __attribute__((always_inline)) void recorded(uint32_t length, Body body) {
        TT_REPLAY(0, length + 1, 1, 1);
        body();
        TTI_INCRWC(0, kRows, 0, 0);
#pragma GCC unroll 0
        for (uint32_t i = 1; i < kVectors; ++i) {
            TT_REPLAY(0, length + 1, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // `body`, `length` raw instructions recorded, then `tail`'s, the CPU's own, for
    // each vector: what does not fit the buffer. `tail` moves on to the next one.
    template <typename Body, typename Tail>
    inline __attribute__((always_inline)) void recorded(
        uint32_t length, Body body, Tail tail
    ) {
        TT_REPLAY(0, length, 1, 1);
        body();
        tail();
#pragma GCC unroll 0
        for (uint32_t i = 1; i < kVectors; ++i) {
            TT_REPLAY(0, length, 0, 0);
            tail();
        }
        ckernel::math::clear_dst_reg_addr();
    }

    inline void load_value(uint32_t vector, uint32_t bits) {
        TT_SFPLOADI(vector, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
        TT_SFPLOADI(vector, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xFFFF);
    }

    // An operand's vector: of a register `vector`, loaded for each; a scalar's is
    // `vector` + 2, loaded here once.
    inline uint32_t vector_of(const Operand& x, uint32_t vector) {
        if (x.held) {
            load_value(vector + 2, x.bits);
            return vector + 2;
        }
        return vector;
    }

    inline __attribute__((always_inline)) void load_raw(
        const Operand& x, uint32_t vector
    ) {
        if (!x.held) {
            TT_SFPLOAD(vector, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x.at * kRows);
        }
    }

    // The bits of a (`format` INT32), or its upper half where the packer takes a bf16
    // (HI16: the register's own fp32 has its fields in another order).
    __attribute__((noinline)) void copied(
        uint32_t dst, const Operand& a, uint32_t format
    ) {
        const uint32_t x = vector_of(a, 0);
        recorded(1 + !a.held, [&]() __attribute__((always_inline)) {
            load_raw(a, 0);
            TT_SFPSTORE(x, format, ADDR_MOD_7, dst * kRows);
        });
    }

    // How a short function writes its result: as the fp32 it is, or as a bf16 where
    // the packer takes one, half a unit of it added and the rest cut off.
    struct Written {
        uint32_t half, format;

        explicit Written(bool halves) :
            half(halves ? 0x8000 : 0),
            format(
                halves ? sfpi::SFPSTORE_MOD0_FMT_HI16 : sfpi::SFPSTORE_MOD0_FMT_FP32
            ) {
        }
    };

    // The end of c f(b x), register 0 = f: 1 = |b x| or a limit below it, less the
    // least NaN of a bf16. A NaN is given on; c is in vector `by`.
    constexpr uint32_t kEndSteps = 7;

    inline __attribute__((always_inline)) void scaled_end(
        uint32_t dst, uint32_t by, const Written& end
    ) {
        constexpr uint32_t kZero = p_sfpu::LCONST_0;
        TTI_SFPIADD(
            0, 2, 1, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0
        );
        TTI_SFPMOV(0, 2, 0, 0);
        TTI_SFPENCC(3, 0, 0, 10);
        TT_SFPMAD(0, by, kZero, 0, 0);
        TT_SFPLOADI(1, sfpi::SFPLOADI_MOD0_USHORT, end.half);
        TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);
        TT_SFPSTORE(1, end.format, ADDR_MOD_7, dst * kRows);
    }

    constexpr uint32_t kLeastNan = 0x7F81;  // a bf16's

    // c tanh(b x), a the register of x: t N(t^2) / D(t^2) with t = |b x| no larger than
    // 5, N and D of degree 2, and the sign of b x.
    __attribute__((noinline)) void tanh_short(
        uint32_t dst, const Operand& a, const Operand& b, const Operand& c, bool halves
    ) {
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kN1 = 7, kD1 = 12, kD2 = 13, kB = 14;
        sfpi::vConstFloatPrgm0 = 0.435901433f;
        sfpi::vConstFloatPrgm1 = 0.0129162772f;
        sfpi::vConstFloatPrgm2 = __builtin_bit_cast(float, b.bits);
        load_value(kN1, __builtin_bit_cast(uint32_t, 0.102780923f));
        const uint32_t by = vector_of(c, 4);
        const Written end(halves);
        const uint32_t length = 19 + !c.held + kEndSteps;
        recorded(length, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, a.at * kRows);
            TTI_SFPMAD(0, kB, kZero, 0, 0);
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, 0x40A0);  // 5
            TTI_SFPSETSGN(0, 0, 1, 1);
            TTI_SFPSWAP(0, 2, 1, 1);        // 1 = t, 2 = the larger
            TTI_SFPMAD(1, 1, kZero, 4, 0);  // 4 = t^2
            TTI_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, 0x3A32);
            TTI_SFPMAD(3, 4, kN1, 3, 0);
            TTI_SFPMAD(kD2, 4, kD1, 5, 0);
            TTI_SFPMAD(3, 4, kOne, 3, 0);
            TTI_SFPMAD(5, 4, kOne, 5, 0);
            TTI_SFPMAD(3, 1, kZero, 3, 0);  // 3 = t N, 5 = D
            TTI_SFPARECIP(0, 5, 1, 0);
            TTI_SFPMAD(5, 1, kOne, 5, 1);
            load_raw(c, 4);
            TTI_SFPMAD(1, 5, 1, 5, 0);  // 5 = 1 / D
            TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, kLeastNan);
            TTI_SFPMAD(3, 5, kZero, 3, 0);
            TTI_SFPNOP;
            TTI_SFPSETSGN(0, 3, 0, 0);
            scaled_end(dst, by, end);
        });
    }

    // c exp(b x), or c / (1 + exp(b x)) (`inverse`: sigmoid for b < 0): a the register
    // of x, b the factor over log 2. 2^y, y = b x between the ends where it is 0 and
    // inf (or 1 + 2^y as good as inf), is 2^n of the nearest n times a cubic.
    __attribute__((noinline)) void exp_short(
        uint32_t dst,
        const Operand& a,
        const Operand& b,
        const Operand& c,
        bool halves,
        bool inverse
    ) {
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kB = 5, kSquare = 7, kLinear = 12, kShift = 13, kLeast = 14;
        sfpi::vConstFloatPrgm0 = 0.693292558f;
        sfpi::vConstFloatPrgm1 = 12582912.0f;  // 1.5 2^23
        sfpi::vConstFloatPrgm2 = -127.0f;
        load_value(kB, b.bits);
        load_value(kSquare, __builtin_bit_cast(uint32_t, 0.24222213f));
        const uint32_t by = vector_of(c, 4);
        const Written end(halves);
        const uint32_t most = inverse ? 0x42FE : 0x4300;  // 127, 128
        const uint32_t length = 15 + (inverse ? 5 : 1) + !c.held + kEndSteps;
        recorded(length, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, a.at * kRows);
            TTI_SFPMAD(0, kB, kZero, 1, 0);
            TT_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, most);
            TTI_SFPSWAP(0, 2, 1, 1);  // 1 = the smaller, 2 = the larger
            TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x3D61);
            TTI_SFPSWAP(0, kLeast, 1, 9);  // 1 = y
            TTI_SFPMAD(1, kOne, kShift, 3, 0);
            TTI_SFPMAD(3, kOne, kShift, 4, 2);
            TTI_SFPMAD(1, kOne, 4, 4, 2);  // 4 = y - n
            TTI_SFPMAD(0, 4, kSquare, 0, 0);
            TTI_SFPSHFT(23, 0, 3, 1);
            TTI_SFPMAD(0, 4, kLinear, 0, 0);
            TTI_SFPMAD(0, 4, kOne, 0, 0);
            TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_FLOATB, kLeastNan);
            TTI_SFPIADD(0, 0, 3, sfpi::SFPIADD_MOD1_CC_NONE);  // 3 = 2^y
            if (inverse) {
                TTI_SFPMAD(3, kOne, kOne, 3, 0);
                TTI_SFPLOADI(4, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);  // 2
                TTI_SFPARECIP(0, 3, 0, 0);
                TTI_SFPMAD(3, 0, 4, 3, 1);
                load_raw(c, 4);
                TTI_SFPMAD(0, 3, kZero, 0, 0);
            } else {
                load_raw(c, 4);
                TTI_SFPMOV(0, 3, 0, 0);
            }
            scaled_end(dst, by, end);
        });
    }

    // Register 0 as it is, or by two words more as a bf16.
    inline __attribute__((always_inline)) void store_result(uint32_t dst, bool halves) {
        const Written end(halves);
        if (halves) {
            TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);
            TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);
        }
        TT_SFPSTORE(halves, end.format, ADDR_MOD_7, dst * kRows);
    }

    // x + y, x - y or x y.
    __attribute__((noinline)) void arithmetic(
        uint32_t code, uint32_t dst, const Operand& a, const Operand& b, bool halves
    ) {
        const uint32_t x = vector_of(a, 0), y = vector_of(b, 1);
        const bool times = code == kMulF;
        const uint32_t by = times ? y : p_sfpu::LCONST_1;
        const uint32_t plus = times ? p_sfpu::LCONST_0 : y;
        const uint32_t mode = code == kSubF ? 2 : 0;  // negates y
        const uint32_t length = 2 + !a.held + !b.held + 2 * halves;
        recorded(length, [&]() __attribute__((always_inline)) {
            load_raw(a, 0);
            load_raw(b, 1);
            TT_SFPMAD(x, by, plus, 0, mode);
            store_result(dst, halves);
        });
    }

    // x y + z, or with z or x y negated.
    __attribute__((noinline)) void multiply_add(
        uint32_t code,
        uint32_t dst,
        const Operand& a,
        const Operand& b,
        const Operand& c,
        bool halves
    ) {
        const uint32_t x = vector_of(a, 0), y = vector_of(b, 1), z = vector_of(c, 4);
        const uint32_t mode = code == kMulSub ? 2 : code == kSubMul ? 1 : 0;
        const uint32_t length = 2 + !a.held + !b.held + !c.held + 2 * halves;
        recorded(length, [&]() __attribute__((always_inline)) {
            load_raw(a, 0);
            load_raw(b, 1);
            load_raw(c, 4);
            TT_SFPMAD(x, y, z, 0, mode);
            store_result(dst, halves);
        });
    }

    // x f(x), f(x) = 1 - f(-x): max(x, 0) - t f(-t) for t = |x|, f(-t) = e / (1 + e),
    // e = exp(-t).
    __attribute__((noinline)) void silu_short(
        uint32_t dst, const Operand& a, bool halves
    ) {
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kTwo = 12, kShift = 13, kCubic = 14;
        if (a.held) {
            copied(dst, a, sfpi::SFPSTORE_MOD0_FMT_INT32);
        }
        const uint32_t at = (a.held ? dst : a.at) * kRows;
        sfpi::vConstFloatPrgm0 = 2.0f;
        sfpi::vConstFloatPrgm1 = 12582912.0f;  // 1.5 2^23
        sfpi::vConstFloatPrgm2 = 0.0550090596f;
        load_value(4, __builtin_bit_cast(uint32_t, -1.44269504f));  // -1 / log 2
        load_value(5, __builtin_bit_cast(uint32_t, 0.693282902f));
        load_value(6, __builtin_bit_cast(uint32_t, 0.242210969f));
        load_value(7, 0x7F800000);
        const Written end(halves);
        recorded(29, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, at);
            TTI_SFPSETSGN(0, 1, 1, 1);
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, 0x42AE);  // 87
            TTI_SFPSWAP(0, 2, 1, 1);                              // 1 = t
            // 2^z, z = -t / log 2: its nearest integer in 3, the rest in 2
            TTI_SFPMAD(1, 4, kShift, 3, 0);
            TTI_SFPMAD(3, kOne, kShift, 2, 2);
            TTI_SFPMAD(1, 4, 2, 2, 2);
            TTI_SFPMAD(kCubic, 2, 6, 0, 0);
            TTI_SFPMAD(0, 2, 5, 0, 0);
            TTI_SFPMAD(0, 2, kOne, 0, 0);
            TTI_SFPSHFT(23, 0, 3, 1);
            TTI_SFPIADD(0, 3, 0, sfpi::SFPIADD_MOD1_CC_NONE);  // 0 = e
            // 3 = 1 / (1 + e)
            TTI_SFPMAD(0, kOne, kOne, 2, 0);
            TTI_SFPARECIP(0, 2, 3, 0);
            TTI_SFPMAD(2, 3, kTwo, 2, 1);
            TTI_SFPMAD(3, 2, kZero, 3, 0);
            TTI_SFPMAD(1, 3, kZero, 1, 0);
            TTI_SFPMAD(1, 0, kZero, 0, 0);
            // max(x, 0) less that; x where it is NaN
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, at);
            TTI_SFPMOV(0, 1, 2, 0);
            TTI_SFPSWAP(0, 2, kZero, 1);
            TTI_SFPMAD(2, kOne, 0, 0, 2);
            TTI_SFPSETSGN(0, 1, 2, 1);
            TTI_SFPIADD(0, 7, 2, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST);
            TTI_SFPMOV(0, 1, 0, 0);
            TTI_SFPENCC(3, 0, 0, 10);
            TT_SFPLOADI(1, sfpi::SFPLOADI_MOD0_USHORT, end.half);
            TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);
            TT_SFPSTORE(1, end.format, ADDR_MOD_7, dst * kRows);
        });
    }

    // A polynomial 1 + t (c[0] + ... ) of degree 8, t = |x| taken no larger than
    // `top`: its last coefficient and `top` are loaded as bf16.
    struct Power {
        float c[7];
        uint16_t last, top;
    };

    // gelu(x) = x/2 + |x|/2 - |x| 2^-p, p = -log2 Phi(-t); t no larger than 13.1875
    // (below the normal numbers).
    constexpr Power kGelu = {
        {
            1.14972758f,
            0.462040007f,
            0.0511590317f,
            -0.00750985276f,
            0.000757104834f,
            -4.8677226e-05f,
            1.78072548e-06f
        },
        0xB2F1,
        0x4153
    };

    // The polynomial's constants, for power_steps.
    inline void load_power(const Power& p) {
        sfpi::vConstFloatPrgm0 = p.c[0];  // t
        sfpi::vConstFloatPrgm1 = p.c[1];  // t^2
        sfpi::vConstFloatPrgm2 = p.c[2];  // t^3
        load_value(4, __builtin_bit_cast(uint32_t, p.c[3]));
        load_value(5, __builtin_bit_cast(uint32_t, p.c[4]));
        load_value(6, __builtin_bit_cast(uint32_t, p.c[5]));
        load_value(7, __builtin_bit_cast(uint32_t, p.c[6]));
    }

    // 2 = p of the x in 0, by kPowerSteps steps, even and odd terms side by side.
    constexpr uint32_t kPowerSteps = 13;

    inline __attribute__((always_inline)) void power_steps(const Power& p) {
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        TTI_SFPSETSGN(0, 0, 0, 1);
        TT_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, p.top);
        TTI_SFPSWAP(0, 3, 0, 1);        // 0 = t
        TTI_SFPMAD(0, 0, kZero, 1, 0);  // 1 = t^2
        TT_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, p.last);
        TTI_SFPMAD(3, 1, 6, 2, 0);
        TTI_SFPMAD(7, 1, 5, 3, 0);
        TTI_SFPMAD(2, 1, 4, 2, 0);
        TTI_SFPMAD(3, 1, 14, 3, 0);
        TTI_SFPMAD(2, 1, 13, 2, 0);
        TTI_SFPMAD(3, 1, 12, 3, 0);
        TTI_SFPMAD(2, 1, kOne, 2, 0);
        TTI_SFPMAD(3, 0, 2, 2, 0);
    }

    // Writes p of the values at `x_at` into register `p_at`.
    inline void power_of(uint32_t x_at, uint32_t p_at, const Power& p) {
        load_power(p);
        recorded(kPowerSteps + 2, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
            power_steps(p);
            TT_SFPSTORE(2, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, p_at);
        });
    }

    // 2^f of |f| <= 1/2, 1 + f (a + f (b + f c)) to 2^-13: constants of registers 4
    // to 6.
    inline void load_exp2() {
        load_value(4, __builtin_bit_cast(uint32_t, 0.693282902f));
        load_value(5, __builtin_bit_cast(uint32_t, 0.242210507f));
        load_value(6, __builtin_bit_cast(uint32_t, 0.0550086349f));
    }

    // The rest of gelu, h = |x|/2: x/2 + h - h 2^(1-p); 2^-p is a polynomial times
    // 2^k, k + 1 added to the exponent, the result 0 where that leaves no exponent.
    inline void gelu_from(uint32_t x_at, uint32_t p_at, uint32_t dst_at, bool halves) {
        sfpi::vConstFloatPrgm0 = 12582913.0f;  // 1.5 2^23 and 1
        sfpi::vConstFloatPrgm1 = 6.59375f;     // half of the largest t
        load_exp2();
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kShift = 12, kMost = 13;
        const Written end(halves);
        recorded(20, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, p_at);
            TTI_SFPMAD(1, kOne, kShift, 3, 1);  // 3 = shift - p
            TTI_SFPMULI(0x3F00, 0, 0);          // 0 = x / 2
            TTI_SFPMAD(3, kOne, kShift, 7, 2);  // 7 = k
            TTI_SFPSETSGN(0, 0, 2, 1);          // 2 = h
            TTI_SFPMAD(kOne, 0, 2, 0, 0);       // 0 = x / 2 + h
            TTI_SFPSHFT(23, 3, 3, 1);           // 3 = k + 1 in the exponent's place
            TTI_SFPMAD(1, kOne, 7, 1, 3);       // 1 = -p - k
            TTI_SFPSWAP(0, kMost, 2, 1);
            TTI_SFPMAD(6, 1, 5, 7, 0);
            TTI_SFPMAD(7, 1, 4, 7, 0);
            TTI_SFPMAD(7, 1, kOne, 7, 0);
            TTI_SFPMAD(7, 2, kZero, 7, 0);
            TT_SFPLOADI(2, sfpi::SFPLOADI_MOD0_USHORT, end.half);
            TTI_SFPIADD(0, 7, 3, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPSWAP(0, 3, kZero, 1);  // 3 = max(3, 0)
            TTI_SFPMAD(3, kOne, 0, 0, 1);
            TTI_SFPIADD(0, 0, 2, sfpi::SFPIADD_MOD1_CC_NONE);
            TT_SFPSTORE(2, end.format, ADDR_MOD_7, dst_at);
        });
    }

    // Two passes, the steps of each recorded; `spare` holds p between them.
    __attribute__((noinline)) void gelu_short(
        uint32_t dst, const Operand& a, uint32_t spare, bool halves
    ) {
        if (a.held) {
            copied(dst, a, sfpi::SFPSTORE_MOD0_FMT_INT32);
        }
        const uint32_t x_at = (a.held ? dst : a.at) * kRows;
        power_of(x_at, spare * kRows, kGelu);
        gelu_from(x_at, spare * kRows, dst * kRows, halves);
    }

    // h gelu(x) of two registers, in h's place and with none to spare: x's takes p with
    // the sign of x, h's a = h x; then the result is a times 2^-p below 0, and a times
    // 1 - 2^-p above.
    __attribute__((noinline)) void times_gelu(uint32_t h, uint32_t x) {
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kShift = 12;
        const uint32_t h_at = h * kRows, x_at = x * kRows;
        load_power(kGelu);
        TTI_SFPENCC(3, 0, 0, 10);  // every lane
        recorded(kPowerSteps + 9, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
            TT_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, kGelu.top | 0x8000);
            TTI_SFPSWAP(0, 0, 3, 1);        // 0 = x, no less than -top
            TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, h_at);
            TTI_SFPMAD(0, 2, kZero, 2, 0);
            TT_SFPSTORE(2, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, h_at);
            power_steps(kGelu);             // 2 = p
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
            TTI_SFPSETSGN(0, 2, 0, 0);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
        });
        sfpi::vConstFloatPrgm0 = 12582912.0f;  // 1.5 2^23
        load_exp2();
        recorded(20, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, h_at);
            TTI_SFPSETSGN(0, 1, 2, 1);           // 2 = p
            TTI_SFPMAD(2, kOne, kShift, 3, 1);   // 3 = shift - p
            TTI_SFPMAD(3, kOne, kShift, 7, 2);   // 7 = k
            TTI_SFPSHFT(23, 3, 3, 1);            // 3 = k in the exponent's place
            TTI_SFPMAD(2, kOne, 7, 2, 3);        // 2 = -p - k
            TTI_SFPMAD(6, 2, 5, 7, 0);
            TTI_SFPMAD(7, 2, 4, 7, 0);
            TTI_SFPMAD(7, 2, kOne, 7, 0);
            TTI_SFPSETSGN(0, 0, 2, 1);           // 2 = |a|
            TTI_SFPMAD(7, 2, kZero, 7, 0);
            TTI_SFPIADD(0, 7, 3, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPSWAP(0, 3, kZero, 1);         // 3 = |a| 2^-p, or 0
            TTI_SFPSETCC(0, 1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, 0);
            TTI_SFPENCC(3, 0, 0, 10);
            TTI_SFPMAD(2, kOne, 3, 2, 2);        // 2 = |a| - 3 above 0, else -3
            TTI_SFPSETSGN(0, 2, 0, 0);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, h_at);
        });
    }

    // Register `tile` times four rows of register `by`, its `band`-th such: each four
    // rows of the tile by the same.
    inline void times_columns(uint32_t tile, uint32_t by, uint32_t band) {
        constexpr uint32_t kSides[4] = {0, 1, 8, 9};  // vectors: even, odd; right faces
        constexpr uint32_t kLoad = sfpi::SFPLOAD_MOD0_FMT_FP32;
        constexpr uint32_t kStore = sfpi::SFPSTORE_MOD0_FMT_FP32;
        const uint32_t from = by * kVectors + (band >> 2) * 16 + (band & 3) * 2;
        const uint32_t at = tile * kVectors;
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            TT_SFPLOAD(4 + i, kLoad, ADDR_MOD_7, (from + kSides[i]) * kRows);
        }
        TT_REPLAY(0, 13, 1, 1);
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            TT_SFPLOAD(i, kLoad, ADDR_MOD_7, (at + kSides[i]) * kRows);
        }
        TTI_SFPMAD(0, 4, p_sfpu::LCONST_0, 0, 0);
        TTI_SFPMAD(1, 5, p_sfpu::LCONST_0, 1, 0);
        TTI_SFPMAD(2, 6, p_sfpu::LCONST_0, 2, 0);
        TTI_SFPMAD(3, 7, p_sfpu::LCONST_0, 3, 0);
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            TT_SFPSTORE(i, kStore, ADDR_MOD_7, (at + kSides[i]) * kRows);
        }
        TTI_INCRWC(0, 2 * kRows, 0, 0);
        for (uint32_t i = 1; i < 8; ++i) {
            if (i == 4) {  // over the right faces to the lower ones
                TTI_INCRWC(0, 4 * kRows, 0, 0);
                TTI_INCRWC(0, 4 * kRows, 0, 0);
            }
            TT_REPLAY(0, 13, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // max(x, 0) of a register, in its place.
    inline void relu_short(uint32_t at) {
        recorded(3, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, at * kRows);
            TTI_SFPSWAP(0, 0, p_sfpu::LCONST_0, 1);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, at * kRows);
        });
    }

}  // namespace nn

#endif
