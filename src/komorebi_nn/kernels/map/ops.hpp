// What math does for each step of a map: 32 vectors of a tile's registers, one after
// the other. Bodies are the vector library's where they hold the bounds, else ours.
// Functions that programs seldom call are in functions.hpp.
#pragma once

#include <stdint.h>

#include "../common/threefry.hpp"
#include "codes.h"
#include "short.hpp"

#if defined(TRISC_MATH)

#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_expm1.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_rsqrt.h"
#include "ckernel_sfpu_sqrt.h"
#include "ckernel_sfpu_tanh.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace nn {

    using sfpi::vFloat;
    using sfpi::vInt;
    using sfpi::vUInt;
    namespace lib = ckernel::sfpu;

    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

    sfpi_inline vFloat load_f(uint32_t at) {
        return sfpi::dst_reg[at].mode<sfpi::DataLayout::F32>();
    }

    sfpi_inline void store(uint32_t at, vFloat x) {
        sfpi::dst_reg[at].mode<sfpi::DataLayout::F32>() = x;
    }

    sfpi_inline vInt load_i(uint32_t at) {
        return sfpi::dst_reg[at].mode<sfpi::DataLayout::I32>();
    }

    sfpi_inline void store(uint32_t at, vInt x) {
        sfpi::dst_reg[at].mode<sfpi::DataLayout::I32>() = x;
    }

    template <typename V>
    sfpi_inline V get(const Operand& x);

    template <>
    sfpi_inline vFloat get<vFloat>(const Operand& x) {
        if (x.held) {
            return sfpi::as<vFloat>(vUInt(x.bits));
        }
        return load_f(x.at);
    }

    template <>
    sfpi_inline vInt get<vInt>(const Operand& x) {
        if (x.held) {
            return sfpi::as<vInt>(vUInt(x.bits));
        }
        return load_i(x.at);
    }

    // `body` for each vector of the registers.
    template <typename Body>
    inline __attribute__((always_inline)) void each(Body body) {
#pragma GCC unroll 0
        for (uint32_t i = 0; i < kVectors; ++i) {
            body();
            sfpi::dst_reg++;
        }
        ckernel::math::clear_dst_reg_addr();
    }

    template <typename V, typename F>
    __attribute__((noinline)) void one(uint32_t dst, const Operand& a, F f) {
        each([&]() __attribute__((always_inline)) {
            store(dst, f(get<V>(a)));
        });
    }

    template <typename V, typename F>
    __attribute__((noinline)) void two(
        uint32_t dst, const Operand& a, const Operand& b, F f
    ) {
        each([&]() __attribute__((always_inline)) {
            const V x = get<V>(a);
            const V y = get<V>(b);
            store(dst, f(x, y));
        });
    }

    // x + y, x - y or x y.
    __attribute__((noinline)) void arithmetic(
        uint32_t code, uint32_t dst, const Operand& a, const Operand& b
    ) {
        const uint32_t x = vector_of(a, 0), y = vector_of(b, 1);
        const bool times = code == kMulF;
        const uint32_t by = times ? y : p_sfpu::LCONST_1;
        const uint32_t plus = times ? p_sfpu::LCONST_0 : y;
        const uint32_t mode = code == kSubF ? 2 : 0;  // negates y
        recorded(2 + !a.held + !b.held, [&]() __attribute__((always_inline)) {
            load_raw(a, 0);
            load_raw(b, 1);
            TT_SFPMAD(x, by, plus, 0, mode);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, dst * kRows);
        });
    }

    // x y + z, or with z or x y negated.
    __attribute__((noinline)) void multiply_add(
        uint32_t code,
        uint32_t dst,
        const Operand& a,
        const Operand& b,
        const Operand& c
    ) {
        const uint32_t x = vector_of(a, 0), y = vector_of(b, 1), z = vector_of(c, 4);
        const uint32_t mode = code == kMulSub ? 2 : code == kSubMul ? 1 : 0;
        recorded(2 + !a.held + !b.held + !c.held, [&]() __attribute__((always_inline)) {
            load_raw(a, 0);
            load_raw(b, 1);
            load_raw(c, 4);
            TT_SFPMAD(x, y, z, 0, mode);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, dst * kRows);
        });
    }

    // b where a, an i, is not 0, else c.
    __attribute__((noinline)) void chosen(
        uint32_t dst, const Operand& a, const Operand& b, const Operand& c
    ) {
        const uint32_t x = vector_of(a, 0), y = vector_of(b, 1), z = vector_of(c, 4);
        const uint32_t loads = !a.held + !b.held + !c.held;
        recorded(5 + loads, [&]() __attribute__((always_inline)) {
            load_raw(a, 0);
            load_raw(b, 1);
            load_raw(c, 4);
            TT_SFPMOV(0, y, 7, 0);
            TT_SFPSETCC(0, x, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
            TT_SFPMOV(0, z, 7, 0);
            TTI_SFPENCC(3, 0, 0, 10);
            TT_SFPSTORE(7, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, dst * kRows);
        });
    }

    // -a, or |a|, of a bf16 as the packer takes it: the sign alone changes.
    __attribute__((noinline)) void flipped(
        uint32_t dst, const Operand& a, bool magnitude
    ) {
        const uint32_t x = vector_of(a, 0);
        recorded(2 + !a.held, [&]() __attribute__((always_inline)) {
            load_raw(a, 0);
            if (magnitude) {
                TT_SFPSETSGN(0, x, 0, 1);
            } else {
                TT_SFPMOV(0, x, 0, 1);
            }
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_HI16, ADDR_MOD_7, dst * kRows);
        });
    }

    // Each pair of columns of a tile turned a quarter: the vector 2j holds the even
    // columns of four rows, 2j+1 the odd ones beside them; (re, im) goes to (-im, re).
    __attribute__((noinline)) void turned_pairs(uint32_t dst, const Operand& a) {
        const uint32_t x = vector_of(a, 0), y = a.held ? x : vector_of(a, 1);
        const uint32_t at = a.at * kRows, to = dst * kRows;
        const uint32_t length = a.held ? 4 : 6;
        TT_REPLAY(0, length, 1, 1);
        if (!a.held) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, at);
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, at + kRows);
        }
        TT_SFPMOV(0, y, 4, 1);  // -im
        TT_SFPSTORE(4, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to);
        TT_SFPSTORE(x, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + kRows);
        TTI_INCRWC(0, 2 * kRows, 0, 0);
        for (uint32_t i = 1; i < kVectors / 2; ++i) {
            TT_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // a rounded to a bf16, to nearest even, where the packer takes it: times 1 less 0
    // first, for NaN's one form; then 0x7FFF and the last bit kept are added.
    __attribute__((noinline)) void rounded16(uint32_t dst, const Operand& a) {
        const uint32_t x = vector_of(a, 0);
        TTI_SFPLOADI(4, sfpi::SFPLOADI_MOD0_USHORT, 1);
        TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 0x7FFF);
        recorded(6 + !a.held, [&]() __attribute__((always_inline)) {
            load_raw(a, 0);
            TT_SFPMAD(x, p_sfpu::LCONST_1, p_sfpu::LCONST_0, 0, 2);
            TTI_SFPSHFT(-16 & 0xFFF, 0, 1, 5);  // 1 = 0 >> 16
            TTI_SFPAND(0, 4, 1, 0);
            TTI_SFPIADD(0, 5, 1, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(0, 1, 0, sfpi::SFPIADD_MOD1_CC_NONE);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_HI16, ADDR_MOD_7, dst * kRows);
        });
    }

    // A bf16's bits, brought into the low half of a register, to where an fp32 has
    // them.
    __attribute__((noinline)) void raise_half(uint32_t reg) {
        const uint32_t at = reg * kVectors * kRows;
        recorded(3, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, at);
            TTI_SFPSHFT(16, 0, 0, 1);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, at);
        });
    }

    // ---- f ----

    // -0 as 0 and subnormals as 0, so that a compare of the bits orders numbers.
    sfpi_inline vFloat plain(vFloat x) {
        return x + 0.0f;
    }

    sfpi_inline vInt less(vFloat x, vFloat y, bool or_equal) {
        vInt r = 0;
        if (or_equal) {
            v_if(x <= y) {
                r = 1;
            }
            v_endif;
        } else {
            v_if(x < y) {
                r = 1;
            }
            v_endif;
        }
        v_if(sfpi::is_nan(x)) {
            r = 0;
        }
        v_endif;
        v_if(sfpi::is_nan(y)) {
            r = 0;
        }
        v_endif;
        return r;
    }

    sfpi_inline vInt equal(vFloat x, vFloat y, int same, int other) {
        vInt r = other;
        v_if(sfpi::as<vInt>(x) == sfpi::as<vInt>(y)) {
            r = same;
        }
        v_endif;
        v_if(sfpi::is_nan(x)) {
            r = other;
        }
        v_endif;
        return r;
    }

    template <bool kMax>
    sfpi_inline vFloat extreme(vFloat x, vFloat y) {
        vFloat r = kMax ? sfpi::max(x, y) : sfpi::min(x, y);
        v_if(sfpi::is_nan(x)) {
            r = x;
        }
        v_endif;
        v_if(sfpi::is_nan(y)) {
            r = y;
        }
        v_endif;
        return r;
    }

    // x / y; Prgm0 = 2. The reciprocal of 2^126 and more would be taken as 0.
    sfpi_inline vFloat quotient(vFloat x, vFloat y) {
        v_if(sfpi::exexp(y) >= 126) {
            y = y * 0.25f;
            x = x * 0.25f;
        }
        v_endif;
        const vFloat inverse = lib::sfpu_reciprocal_iter<2>(y);
        vFloat r = x * inverse;
        // what r misses, so that a quotient that is a whole number comes out as one;
        // NaN where r is infinite or y is 0 or infinite
        const vFloat nearer = r + (x - r * y) * inverse;
        v_if(!sfpi::is_nan(nearer)) {
            r = nearer;
        }
        v_endif;
        v_if(sfpi::is_nan(y)) {
            r = y;
        }
        v_endif;
        return r;
    }

    sfpi_inline vFloat high_bits(vFloat x) {
        return sfpi::as<vFloat>(sfpi::as<vInt>(x) & 0xFFFFF000);
    }

    sfpi_inline vFloat log_of(vFloat x) {
        return lib::calculate_log_body<false, false, true>(x, 0);
    }

    inline void log_constants() {
        lib::log_init<false, false, true>();
    }

    template <typename... Rest>
    sfpi_inline vFloat horner(vFloat x, vFloat r, float next, Rest... rest) {
        r = r * x + next;
        if constexpr (sizeof...(rest) != 0) {
            return horner(x, r, rest...);
        }
        return r;
    }

    // What is left of x by j pi / 2, j an integer, pi / 2 in four parts (Prgm0 and 1
    // the last two); NaN from 2^22 on, where j's own rounding ends.
    sfpi_inline vFloat turned_back(vFloat x, vFloat j) {
        const vFloat high = high_bits(j);
        const vFloat low = j - high;
        vFloat r = x + high * -0x1.92p+0f;
        r = r + low * -0x1.92p+0f;
        r = r + high * -0x1.fbp-12f;
        r = r + low * -0x1.fbp-12f;
        r = r + j * sfpi::vConstFloatPrgm0;
        r = r + j * sfpi::vConstFloatPrgm1;
        v_if(sfpi::exexp(x) >= 22) {
            r = kNan;
        }
        v_endif;
        return r;
    }

    inline void turn_constants(float per_turn) {
        sfpi::vConstFloatPrgm0 = -0x1.51p-22f;
        sfpi::vConstFloatPrgm1 = -0x1.0b4612p-34f;
        sfpi::vConstFloatPrgm2 = per_turn;
    }

    // sin(r) with its sign turned by `sign`, |r| up to pi / 2.
    sfpi_inline vFloat sine(vFloat r, vInt sign) {
        const vFloat s = r * r;
        r = sfpi::as<vFloat>(sfpi::as<vInt>(r) ^ sign);
        vFloat p = 0x1.5dc908p-19f;
        p = horner(s, p, -0x1.9f70fp-13f, 0x1.110edap-7f, -0x1.55554cp-3f);
        return p * (r * s) + r;
    }

    // sin or cos: x less an even or odd number of pi / 2, then sin's polynomial, its
    // sign from the parity of the turns.
    template <bool kCosine>
    void circular(uint32_t dst, const Operand& a) {
        turn_constants(0.31830987334251404f);
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat shift = 12582912.0f;  // leaves the integer in the low bits
            vFloat j = x * sfpi::vConstFloatPrgm2 + (kCosine ? 0.5f : 0.0f);
            j = j + shift;
            const vInt sign = sfpi::as<vInt>(j) << 31;
            j = j - shift;
            j = j * 2.0f + (kCosine ? -1.0f : 0.0f);
            vFloat r = turned_back(x, j);
            store(dst, sine(r, sign));
        });
    }

    // exp(-x^2) p((|x| - 2) / (|x| + 2)) / (1 + 2 |x|), and 2 less that below 0.
    inline void erfc(uint32_t dst, const Operand& a, uint32_t spare) {
        sfpi::vConstFloatPrgm0 = 2.0f;
        each([&]() __attribute__((always_inline)) {
            const vFloat t = sfpi::min(sfpi::setsgn(get<vFloat>(a), 0), 10.0f);
            const vFloat q = (t - 2.0f) * lib::sfpu_reciprocal_iter<2>(t + 2.0f);
            vFloat r = -0.000400583114f;
            r = (
                horner(
                    q,
                    r,
                    -0.00122993509f,
                    0.00131352874f,
                    0.00863168854f,
                    -0.00805987697f,
                    -0.0542043f,
                    0.164055347f,
                    -0.16603142f,
                    -0.0927639827f,
                    1.27697837f
                )
            );
            store(spare, r);
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat t = sfpi::min(sfpi::setsgn(get<vFloat>(a), 0), 10.0f);
            const vFloat r = lib::sfpu_reciprocal_iter<2>(t + t + 1.0f);
            store(spare, load_f(spare) * r);
        });
        each([&]() __attribute__((always_inline)) {
            // t^2 = high^2, exact, + left
            const vFloat t = sfpi::min(sfpi::setsgn(get<vFloat>(a), 0), 10.0f);
            const vFloat high = high_bits(t);
            const vFloat left = (t - high) * (t + high);
            const vFloat p = load_f(spare);
            vFloat e = 0.0416666679f;  // exp(-left) - 1
            e = horner(left, e, -0.166666672f, 0.5f, -1.0f) * left;
            store(spare, p * e + p);
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat high = (
                high_bits(sfpi::min(sfpi::setsgn(get<vFloat>(a), 0), 10.0f))
            );
            const vFloat e = lib::_sfpu_exp_fp32_accurate_(-(high * high));
            store(spare, e * load_f(spare));
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            vFloat r = load_f(spare);
            v_if(x < 0.0f) {
                r = 2.0f - r;
            }
            v_endif;
            v_if(sfpi::is_nan(x)) {
                r = x;
            }
            v_endif;
            store(dst, r);
        });
    }

    // gelu'(x) = [x >= 0] -+ (1 - t/t0) 2^-p, t0 where Phi(-t) - t phi(t) is 0.
    constexpr Power kGeluSlope = {
        {
            0.378369212f,
            0.575022519f,
            0.0400529839f,
            -0.007326297f,
            0.000858335407f,
            -6.12436634e-05f,
            2.41130033e-06f
        },
        0xB32C,
        0x4156  // 13.375
    };

    // The tanh form, x sigmoid(2 z(x)), is x/2 + |x|/2 - t e / (1 + e): t = |x|, e =
    // exp(-V), V = t (w0 + k3 t^2). t no larger than 10.125, where that is subnormal.
    __attribute__((noinline)) void gelu_tanh_short(
        uint32_t dst, const Operand& a, bool halves
    ) {
        if (a.held) {
            copied(dst, a, sfpi::SFPSTORE_MOD0_FMT_INT32);
        }
        const uint32_t at = (a.held ? dst : a.at) * kRows;
        sfpi::vConstFloatPrgm0 = 1.59576917f;    // w0 = 2 (2 / pi)^(1/2)
        sfpi::vConstFloatPrgm1 = 0.0713548139f;  // k3 = 0.044715 w0
        sfpi::vConstFloatPrgm2 = -1.44269502f;   // -1 / log 2
        load_exp2();
        load_value(7, __builtin_bit_cast(uint32_t, 12582912.0f));  // 1.5 2^23
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kW0 = 12, kK3 = 13, kLog = 14;
        const Written end(halves);
        recorded(31, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, at);
            TTI_SFPSETSGN(0, 0, 1, 1);                            // 1 = |x|
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, 0x4122);  // 10.125
            TTI_SFPSWAP(0, 2, 1, 1);                              // 1 = t
            TTI_SFPMAD(1, 1, kZero, 2, 0);
            TTI_SFPMAD(2, kK3, kW0, 2, 0);
            TTI_SFPMAD(2, 1, kZero, 2, 0);  // 2 = V
            // e = p 2^k: -V / log 2 is k, from 3's low bits, and a rest in 0
            TTI_SFPMAD(2, kLog, 7, 3, 0);
            TTI_SFPMAD(3, kOne, 7, 0, 2);
            TTI_SFPMAD(2, kLog, 0, 0, 2);
            TTI_SFPSHFT(23, 0, 3, 1);
            TTI_SFPMAD(6, 0, 5, 2, 0);
            TTI_SFPMAD(2, 0, 4, 2, 0);
            TTI_SFPMAD(2, 0, kOne, 2, 0);  // 2 = p
            TTI_SFPMAD(1, 2, kZero, 0, 0);
            // k into the exponents of e and of t e, 0 where that leaves none
            TTI_SFPIADD(0, 3, 2, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(0, 3, 0, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPSWAP(0, 0, kZero, 1);  // 0 = t e
            TTI_SFPSWAP(0, 2, kZero, 1);  // 2 = e
            // 1 = 1 / (1 + e), one step of Newton's
            TTI_SFPMAD(2, kOne, kOne, 2, 0);
            TTI_SFPARECIP(0, 2, 1, 0);
            TTI_SFPMAD(2, 1, kOne, 3, 1);
            TTI_SFPMAD(1, 3, 1, 1, 0);
            TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, at);
            TTI_SFPMULI(0x3F00, 2, 0);
            TTI_SFPSETSGN(0, 2, 3, 1);
            TTI_SFPMAD(kOne, 2, 3, 2, 0);  // 2 = x/2 + |x|/2
            TTI_SFPMAD(0, 1, 2, 0, 1);     // less t e / (1 + e), rounded once
            TT_SFPLOADI(1, sfpi::SFPLOADI_MOD0_USHORT, end.half);
            TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);
            TT_SFPSTORE(1, end.format, ADDR_MOD_7, dst * kRows);
        });
    }

    // g gelu'(x). With t = |x| and h = Phi(-t) - t phi(t), gelu' is h below 0 and
    // 1 - h from 0 on; h = (1 - t/t0) 2^-p. x 0 is added in for a NaN.
    __attribute__((noinline)) void gelu_grad_short(
        uint32_t dst, const Operand& g, const Operand& x, uint32_t spare, bool halves
    ) {
        const uint32_t x_at = x.at * kRows, p_at = spare * kRows;
        const uint32_t g_at = g.at * kRows, dst_at = dst * kRows;
        power_of(x_at, p_at, kGeluSlope);
        sfpi::vConstFloatPrgm0 = 12582912.0f;  // 1.5 2^23
        sfpi::vConstFloatPrgm1 = 13.375f;      // the largest t
        sfpi::vConstFloatPrgm2 = -1.330156f;   // -1 / t0
        load_exp2();
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kShift = 12, kMost = 13, kSlope = 14;
        const Written end(halves);
        recorded(29, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, p_at);
            TTI_SFPMAD(1, kOne, kShift, 3, 1);  // 3 = shift - p
            TTI_SFPSETSGN(0, 0, 2, 1);          // 2 = t
            TTI_SFPSWAP(0, kMost, 2, 1);
            TTI_SFPMAD(3, kOne, kShift, 7, 2);  // 7 = k
            TTI_SFPSHFT(23, 3, 3, 1);           // 3 = k in the exponent's place
            TTI_SFPMAD(1, kOne, 7, 1, 3);       // 1 = -p - k
            TTI_SFPMAD(6, 1, 5, 7, 0);
            TTI_SFPMAD(7, 1, 4, 7, 0);
            TTI_SFPMAD(7, 1, kOne, 7, 0);
            TTI_SFPMAD(2, kSlope, kOne, 2, 0);  // 2 = w = 1 - t / t0
            TTI_SFPMAD(7, 2, kZero, 7, 0);
            TTI_SFPSETSGN(0, 7, 7, 1);
            TTI_SFPIADD(0, 7, 3, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPSWAP(0, 3, kZero, 1);  // 3 = |h|
            TTI_SFPMOV(0, 0, 1, 0);
            TTI_SFPSETSGN(0, kOne, 1, 0);   // 1 = sign of x, as 1
            TTI_SFPMAD(1, 2, kZero, 2, 1);  // 2 = -sign(x) w
            TTI_SFPMULI(0x3F00, 1, 0);
            TTI_SFPSETSGN(0, 3, 2, 0);      // 2 = -sign(x) h
            TTI_SFPADDI(0x3F00, 1, 0);      // 1 = [x >= 0]
            TTI_SFPMAD(0, kZero, 1, 1, 0);  // NaN from a NaN
            TTI_SFPMAD(kOne, 1, 2, 1, 0);
            TT_SFPLOAD(3, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, g_at);
            TTI_SFPMAD(1, 3, kZero, 1, 0);
            TT_SFPLOADI(2, sfpi::SFPLOADI_MOD0_USHORT, end.half);
            TTI_SFPIADD(0, 1, 2, sfpi::SFPIADD_MOD1_CC_NONE);
            TT_SFPSTORE(2, end.format, ADDR_MOD_7, dst_at);
        });
    }

    // g times the tanh form's slope: h = e r^2 (1 + e - 3 V + 2 w0 t) below 0 and 1 - h
    // from 0 on (e, V, t as above, r = 1 / (1 + e)); t no larger than 10.25.
    __attribute__((noinline)) void gelu_tanh_grad_short(
        uint32_t dst, const Operand& g, const Operand& x, bool halves
    ) {
        const uint32_t x_at = x.at * kRows, g_at = g.at * kRows;
        const uint32_t dst_at = dst * kRows;
        sfpi::vConstFloatPrgm0 = 1.59576917f;                       // w0
        sfpi::vConstFloatPrgm1 = 0.0713548139f;                     // k3
        sfpi::vConstFloatPrgm2 = -1.44269502f;                      // -1 / log 2
        load_value(4, __builtin_bit_cast(uint32_t, 0.693124175f));  // 2^f to 2^-18
        load_value(5, __builtin_bit_cast(uint32_t, 0.240240991f));
        load_value(6, __builtin_bit_cast(uint32_t, 0.0559063852f));
        load_value(7, __builtin_bit_cast(uint32_t, 0.00958282407f));
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kW0 = 12, kK3 = 13, kLog = 14;
        constexpr uint32_t kShifted = 0x4B40;  // 1.5 2^23 as a bf16
        const Written end(halves);
        recorded(
            31,
            [&]() __attribute__((always_inline)) {
                TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
                TTI_SFPSETSGN(0, 0, 1, 1);
                TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, 0x4124);  // 10.25
                TTI_SFPSWAP(0, 2, 1, 1);                              // 1 = t
                TTI_SFPMAD(1, 1, kZero, 2, 0);
                TTI_SFPMAD(2, kK3, kW0, 2, 0);
                TTI_SFPMAD(2, 1, kZero, 2, 0);  // 2 = V
                TTI_SFPLOADI(3, sfpi::SFPLOADI_MOD0_FLOATB, kShifted);
                TTI_SFPMAD(2, kLog, 3, 3, 0);
                TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, kShifted);
                TTI_SFPMAD(3, kOne, 0, 0, 2);
                TTI_SFPMAD(2, kLog, 0, 0, 2);  // 0 = the rest of -V / log 2
                // 2 = 2 w0 t - 3 V
                TTI_SFPMULI(0xC040, 2, 0);
                TTI_SFPMAD(kW0, 1, 2, 2, 0);
                TTI_SFPMAD(kW0, 1, 2, 2, 0);
                TTI_SFPMAD(7, 0, 6, 1, 0);
                TTI_SFPMAD(1, 0, 5, 1, 0);
                TTI_SFPMAD(1, 0, 4, 1, 0);
                TTI_SFPMAD(1, 0, kOne, 1, 0);  // 1 = p
                // 1 = e 2^16, so that h stays normal where it is
                TTI_SFPIADD(16, 3, 3, 5);
                TTI_SFPSHFT(23, 0, 3, 1);
                TTI_SFPIADD(0, 3, 1, sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPMOV(0, 1, 0, 0);
                TTI_SFPMULI(0x3780, 0, 0);  // 2^-16
                TTI_SFPADDI(0x3F80, 0, 0);  // 0 = 1 + e
                TTI_SFPMAD(kOne, 0, 2, 2, 0);
                // 3 = 1 / (1 + e)
                TTI_SFPARECIP(0, 0, 3, 0);
                TTI_SFPMAD(0, 3, kOne, 0, 1);
                TTI_SFPMAD(3, 0, 3, 3, 0);
                TTI_SFPMAD(1, 2, kZero, 1, 0);
                TTI_SFPMAD(1, 3, kZero, 1, 0);
            },
            [&]() __attribute__((always_inline)) {
                TTI_SFPMAD(1, 3, kZero, 1, 0);
                TTI_SFPMULI(0x3780, 1, 0);  // 1 = h
                TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
                TTI_SFPSETSGN(0, kOne, 2, 0);  // 2 = sign of x, as 1
                TTI_SFPMAD(2, 1, kZero, 1, 1);
                TTI_SFPMULI(0x3F00, 2, 0);
                TTI_SFPADDI(0x3F00, 2, 0);  // 2 = [x >= 0]
                TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
                TTI_SFPMAD(0, kZero, 2, 2, 0);  // NaN from a NaN
                TTI_SFPMAD(kOne, 2, 1, 1, 0);
                TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, g_at);
                TTI_SFPMAD(1, 2, kZero, 1, 0);
                TT_SFPLOADI(2, sfpi::SFPLOADI_MOD0_USHORT, end.half);
                TTI_SFPIADD(0, 1, 2, sfpi::SFPIADD_MOD1_CC_NONE);
                TT_SFPSTORE(2, end.format, ADDR_MOD_7, dst_at);
                TTI_INCRWC(0, kRows, 0, 0);
            }
        );
    }

    // g silu'(x). With t = |x|, e = exp(-t) and h = silu'(-t) = e (1 - t + e) /
    // (1 + e)^2, silu' is h below 0 and 1 - h from 0 on; t no larger than 87.
    __attribute__((noinline)) void silu_grad_short(
        uint32_t dst, const Operand& g, const Operand& x, bool halves
    ) {
        const uint32_t x_at = x.at * kRows, g_at = g.at * kRows;
        const uint32_t dst_at = dst * kRows;
        sfpi::vConstFloatPrgm0 = 12582912.0f;                       // 1.5 2^23
        sfpi::vConstFloatPrgm1 = -1.44269504f;                      // -1 / log 2
        sfpi::vConstFloatPrgm2 = 87.0f;                             // the largest t
        load_value(4, __builtin_bit_cast(uint32_t, 0.693124175f));  // 2^f to 2^-18
        load_value(5, __builtin_bit_cast(uint32_t, 0.240240991f));
        load_value(6, __builtin_bit_cast(uint32_t, 0.0559063852f));
        load_value(7, __builtin_bit_cast(uint32_t, 0.00958282407f));
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kShift = 12, kLog = 13, kMost = 14;
        const Written end(halves);
        recorded(
            31,
            [&]() __attribute__((always_inline)) {
                TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
                TTI_SFPSETSGN(0, 0, 1, 1);
                TTI_SFPSWAP(0, kMost, 1, 1);  // 1 = t
                TTI_SFPMAD(1, kLog, kShift, 2, 0);
                TTI_SFPMAD(2, kOne, kShift, 3, 2);  // 3 = k
                TTI_SFPSHFT(23, 2, 2, 1);           // 2 = k in place
                TTI_SFPMAD(1, kLog, 3, 3, 2);       // 3 = -t / log 2 - k
                TTI_SFPMAD(7, 3, 6, 0, 0);
                TTI_SFPMAD(0, 3, 5, 0, 0);
                TTI_SFPMAD(0, 3, 4, 0, 0);
                TTI_SFPMAD(0, 3, kOne, 0, 0);
                TTI_SFPIADD(0, 0, 2, sfpi::SFPIADD_MOD1_CC_NONE);  // 2 = e
                TTI_SFPMAD(2, kOne, kOne, 0, 0);                   // 0 = 1 + e
                TTI_SFPARECIP(0, 0, 3, 0);
                TTI_SFPMAD(0, 3, kOne, 0, 1);     // 0 = 1 - (1 + e) r
                TTI_SFPMAD(3, 0, 3, 3, 0);        // 3 = r = 1 / (1 + e)
                TTI_SFPMAD(1, kOne, kOne, 0, 1);  // 0 = 1 - t
                TTI_SFPMAD(kOne, 0, 2, 0, 0);     // + e
                TTI_SFPMAD(0, 2, kZero, 0, 0);
                TTI_SFPMAD(0, 3, kZero, 0, 0);
                TTI_SFPMAD(0, 3, kZero, 0, 0);  // 0 = h
                TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
                TTI_SFPSETSGN(0, kOne, 1, 0);   // 1 = sign of x, as 1
                TTI_SFPMAD(1, 0, kZero, 0, 1);  // 0 = -sign(x) h
                TTI_SFPMULI(0x3F00, 1, 0);
                TTI_SFPADDI(0x3F00, 1, 0);  // 1 = [x >= 0]
                TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
                TTI_SFPMAD(2, kZero, 1, 1, 0);  // NaN from a NaN
                TTI_SFPMAD(kOne, 1, 0, 1, 0);
                TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, g_at);
                TTI_SFPMAD(1, 2, kZero, 1, 0);
            },
            [&]() __attribute__((always_inline)) {
                TT_SFPLOADI(2, sfpi::SFPLOADI_MOD0_USHORT, end.half);
                TTI_SFPIADD(0, 1, 2, sfpi::SFPIADD_MOD1_CC_NONE);
                TT_SFPSTORE(2, end.format, ADDR_MOD_7, dst_at);
                TTI_INCRWC(0, kRows, 0, 0);
            }
        );
    }

    // ---- i ----

    // x < y without the overflow of a difference: 1 or 0.
    sfpi_inline vInt less(vInt x, vInt y) {
        const vInt d = x - y;
        const vInt s = d ^ ((x ^ y) & (d ^ x));
        return sfpi::as<vInt>(sfpi::as<vUInt>(s) >> 31);
    }

    sfpi_inline vInt product(vInt x, vInt y) {
        const vUInt a = sfpi::as<vUInt>(x), b = sfpi::as<vUInt>(y);
        const vUInt high_a = a >> 23, high_b = b >> 23;
        vInt r{sfpi::fractional_mul(a, b, sfpi::FractionalHalf::High)};
        r += vInt(sfpi::fractional_mul(high_a, b));
        r += vInt(sfpi::fractional_mul(a, high_b));
        r <<= 23;
        return r + vInt(sfpi::fractional_mul(a, b));
    }

    // Drops the fraction, saturates, NaN to 0.
    sfpi_inline vInt to_i(vFloat x) {
        const vInt e = sfpi::exexp(x);
        vInt r = 0;
        v_if(e >= 0) {
            r = sfpi::exman(x, sfpi::MantissaMode::ImplicitOne);
            r = sfpi::shft(r, e - 23, sfpi::ShiftMode::Logical);
            v_if(x < 0.0f) {
                r = -r;
            }
            v_endif;
            v_if(e >= 31) {
                r = 0x7FFFFFFF;
                v_if(x < 0.0f) {
                    r = ~r;
                }
                v_endif;
            }
            v_endif;
        }
        v_endif;
        v_if(sfpi::is_nan(x)) {
            r = 0;
        }
        v_endif;
        return r;
    }

    sfpi_inline vFloat to_f(vInt x) {
        vFloat r = (
            sfpi::convert<vFloat>(
                sfpi::convert<sfpi::vSMag>(x), sfpi::RoundMode::Nearest
            )
        );
        v_if(x == static_cast<int32_t>(0x80000000)) {
            r = -2147483648.0f;
        }
        v_endif;
        return r;
    }

    // ---- random numbers ----

    // What the leaves that name an element's place start from, for the page at hand.
    struct PagePlace {
        uint32_t item, row, column, matrix;
        bool tiles;
    };

    // Register `from`, a word, as the draw's number at `at`; register 7: a bf16's mask,
    // or kDrawBelow's bound.
    __attribute__((noinline)) void store_word(
        uint32_t code, uint32_t from, uint32_t at, bool halves
    ) {
        if (code == kDrawBits) {
            TT_SFPSTORE(from, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, at * kRows);
            return;
        }
        TT_SFPSHFT(-8 & 0xFFF, from, from, 5);
        if (code == kDrawBelow) {
            TT_SFPIADD(0, 7, from, kSame);
            TT_SFPSHFT(-31 & 0xFFF, from, from, 5);
            TT_SFPSTORE(from, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, at * kRows);
            return;
        }
        TT_SFPCAST(from, from, 0);
        TT_SFPMULI(0x3380, from, 0);  // 2^-24
        if (halves) {
            TTI_SFPNOP;
            TT_SFPAND(0, 7, from, 0);
        }
        TT_SFPSTORE(from, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, at * kRows);
    }

    // How many instructions that is.
    inline uint32_t word_length(uint32_t code, bool halves) {
        return code == kDrawBits ? 1 : code == kDrawBelow ? 4 : halves ? 6 : 4;
    }

    // The pair in registers 0 and 1, the last bit of 1 which of it the elements are,
    // for box_muller() (functions.hpp).
    inline void store_pair(uint32_t dst, uint32_t spare) {
        TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, dst * kRows);
        TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, spare * kRows);
    }

    // The number in its draw of the page's first element.
    inline uint32_t first_of(const uint32_t* scalars, const PagePlace& place) {
        const uint32_t row_step = scalars[kRowStep], step = scalars[kColumnStep];
        uint32_t base = scalars[kFirst];
        base += (
            place.tiles ? place.row * row_step + place.column * step : place.item * step
        );
        uint32_t matrix = place.matrix;
        const uint32_t* outer = scalars + kDrawScalars;
        for (uint32_t i = scalars[kOuter]; i != 0; --i, outer += 2) {
            const uint32_t rest = i == 1 ? 0 : matrix / outer[0];
            base += (matrix - rest * outer[0]) * outer[1];
            matrix = rest;
        }
        return base;
    }

    // The key in Prgm0 to 2, where threefry<kKeyAt>() has it.
    constexpr uint32_t kKeyAt = 12;

    __attribute__((noinline)) void load_key(const uint32_t* scalars) {
        const uint32_t low = scalars[kKeyLow], high = scalars[kKeyHigh];
        sfpi::vConstIntPrgm0 = static_cast<int>(low);
        sfpi::vConstIntPrgm1 = static_cast<int>(high);
        sfpi::vConstIntPrgm2 = static_cast<int>(third_key(low, high));
    }

    // Register `from`'s halves change places; 2 is overwritten.
    inline __attribute__((always_inline)) void turn_word(uint32_t from) {
        TT_SFPSHFT(16, from, 2, 5);
        TT_SFPSHFT(-16 & 0xFFF, from, from, 5);
        TT_SFPOR(0, 2, from, 0);
    }

    // Registers 0 and 1 the words of the counters of the elements whose numbers are in
    // 0, where words are shared (kWordsShared), 4 those numbers. 2 is overwritten.
    __attribute__((noinline)) void shared_words(const uint32_t* scalars) {
        TTI_SFPMOV(0, 0, 4, 0);
        TTI_SFPSHFT(-5 & 0xFFF, 0, 0, 5);
        TTI_SFPSHFT(3, 0, 0, 5);
        TTI_SFPSHFT(28, 4, 2, 5);
        TTI_SFPSHFT(-29 & 0xFFF, 2, 2, 5);  // 2 = 4 >> 1 & 7
        TTI_SFPIADD(0, 2, 0, kSame);
        load_value(2, scalars[kCounterLow]);
        TTI_SFPIADD(0, 2, 0, kSame);
        load_value(1, scalars[kCounterHigh]);
        threefry<kKeyAt>();
    }

    // The lanes whose number's bit that `shift` takes to the sign is set.
    inline __attribute__((always_inline)) void where_bit(uint32_t shift) {
        TT_SFPSHFT(shift, 4, 2, 5);
        TTI_SFPSETCC(0, 2, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
    }

    // Whether the pairs of a draw's elements lie side by side, in two vectors that
    // follow each other, on every page of it.
    inline bool pairs_beside(const uint32_t* scalars) {
        uint32_t odd = scalars[kRowStep] | scalars[kFirst];
        const uint32_t* outer = scalars + kDrawScalars;
        for (uint32_t i = scalars[kOuter]; i != 0; --i, outer += 2) {
            odd |= outer[1];
        }
        return scalars[kColumnStep] == 1 && (odd & 1) == 0;
    }

    // How a page's elements are numbered in a draw: the lanes' numbers from the
    // vector's first in register 3.
    struct Numbers {
        uint32_t row_step, step, base;
        bool tiles;

        __attribute__((noinline)) Numbers(
            const uint32_t* scalars, const PagePlace& place
        ) :
            row_step(scalars[kRowStep]),
            step(scalars[kColumnStep]),
            base(first_of(scalars, place)),
            tiles(place.tiles) {
            const vInt id = sfpi::vConstTileId;  // 16 times the row and the even column
            sfpi::l_reg[sfpi::LRegs::LReg3] = (
                product(id >> 4, vInt(static_cast<int>(row_step))) +
                product(id & 15, vInt(static_cast<int>(step)))
            );
        }

        // Of a vector's first element.
        inline __attribute__((always_inline)) uint32_t
        operator[](uint32_t vector) const {
            const uint32_t group = vector >> 1;
            const uint32_t rows = (
                (group & 3) * 4 + (tiles ? group >> 3 : group >> 2) * 16
            );
            const uint32_t right = tiles ? (group >> 2 & 1) * 16 * step : 0;
            return base + rows * row_step + right + (vector & 1) * step;
        }

        // pairs_beside() of this page.
        bool paired() const {
            return step == 1 && ((row_step | base) & 1) == 0;
        }

        // Whether the elements that share a word are those of a tile's two halves.
        bool halved() const {
            return tiles && step == 1 && ((row_step | base) & 31) == 0;
        }
    };

    // A dropout's constants, for dropped(): given[0] is its share's bound (bound_of),
    // given[1] what the kept elements are taken times.
    inline void load_dropout(const uint32_t* given, uint32_t half) {
        load_value(5, given[1]);
        load_value(6, given[0]);
        TT_SFPLOADI(7, sfpi::SFPLOADI_MOD0_USHORT, half);
    }

    constexpr uint32_t kDropped = 8;  // instructions of dropped()

    // The vector at `to` that at `from` times 5, or 0 where register `word` is not
    // below the limit. 2 and 4 are overwritten.
    inline __attribute__((always_inline)) void dropped(
        uint32_t word, uint32_t from, uint32_t to, uint32_t format
    ) {
        TT_SFPLOAD(4, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, from * kRows);
        TT_SFPSHFT(-8 & 0xFFF, word, 2, 5);
        TTI_SFPMAD(4, 5, p_sfpu::LCONST_0, 4, 0);
        TTI_SFPIADD(0, 6, 2, sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, 4, 0);
        TTI_SFPENCC(3, 0, 0, 10);
        TTI_SFPIADD(0, 7, 4, kSame);
        TT_SFPSTORE(4, format, ADDR_MOD_7, to * kRows);
    }

    // The dropout's vectors after its first counter's four, by what those recorded: a
    // loop of its own, which stays in the CPU's instruction cache.
    __attribute__((noinline)) void dropout_on(
        uint32_t counter, uint32_t high, uint32_t row_step
    ) {
#pragma GCC unroll 0
        for (uint32_t rows = 4; rows < 32; rows += 4) {
            load_value(0, counter);
            load_value(1, high);
            TTI_SFPIADD(0, 3, 0, kSame);
            rounds<kKeyAt>();
            TTI_INCRWC(0, 2 * kRows, 0, 0);
            if (rows == 16) {  // the lower two faces
                TTI_INCRWC(0, 8, 0, 0);
                TTI_INCRWC(0, 8, 0, 0);
            }
            TTI_REPLAY(0, 2 * kDropped, 0, 0);
            turn_word(0);
            turn_word(1);
            TTI_REPLAY(2 * kDropped, 2 * kDropped, 0, 0);
            counter += row_step;
        }
    }

    // A draw whose words are shared, as store_word() writes it, or a dropout by it of
    // the register at `a` (kDropout, `half` and `format` as Written has them). A
    // counter serves four vectors, or two, or one.
    __attribute__((noinline)) void draw_shared(
        uint32_t code,
        uint32_t dst,
        uint32_t a,
        const uint32_t* scalars,
        const Numbers& numbers,
        bool halves,
        uint32_t format
    ) {
        const bool two = numbers.paired(), four = numbers.halved();
        const uint32_t step = two ? 2 : 1;
        // four: 32 elements side by side have 8 counters, one a pair
        uint32_t counter = scalars[kCounterLow] + (numbers.base >> 2);
        if (four) {
            const vInt id = sfpi::vConstTileId;
            sfpi::l_reg[sfpi::LRegs::LReg3] = (
                product(id >> 4, vInt(static_cast<int>(numbers.row_step >> 2))) +
                ((id & 15) >> 1)
            );
        }
        const uint32_t length = (
            code == kDropout ? kDropped : 1 + word_length(code, halves)
        );
        const auto body = [&](uint32_t word, uint32_t vector)
                              __attribute__((noinline)) {
                                  if (code == kDropout) {
                                      dropped(word, a + vector, dst + vector, format);
                                  } else {
                                      TT_SFPMOV(0, word, 4, 0);
                                      store_word(code, 4, dst + vector, halves);
                                  }
                              };
        // slot: which of its counter's vectors; each is recorded at the first counter
        const auto use = [&](uint32_t word, uint32_t vector, uint32_t slot, bool first)
                             __attribute__((always_inline)) {
                                 if (first) {
                                     TT_REPLAY(slot * 8, length, 1, 1);
                                     body(word, vector);
                                 } else {
                                     TT_REPLAY(slot * 8, length, 0, 0);
                                 }
                             };
#pragma GCC unroll 0
        for (uint32_t vector = 0; vector < kVectors; vector += step) {
            if (four && (vector & 8)) {
                continue;
            }
            if (four) {
                load_value(0, counter);
                load_value(1, scalars[kCounterHigh]);
                TTI_SFPIADD(0, 3, 0, kSame);
                threefry<kKeyAt>();
                counter += numbers.row_step;  // four lines on
            } else {
                load_value(0, numbers[vector]);
                TTI_SFPIADD(0, 3, 0, kSame);
                shared_words(scalars);
            }
            const bool first = vector == 0;
            if (!first) {
                TT_INCRWC(0, step * kRows, 0, 0);
                if (four && vector == 16) {  // the lower two faces
                    TTI_INCRWC(0, 8, 0, 0);
                    TTI_INCRWC(0, 8, 0, 0);
                }
            }
            if (four) {
                use(0, vector, 0, first);
                use(1, vector + 1, 1, first);
                turn_word(0);
                turn_word(1);
                use(0, vector + 8, 2, first);
                use(1, vector + 9, 3, first);
                if (code == kDropout) {
                    dropout_on(counter, scalars[kCounterHigh], numbers.row_step);
                    break;
                }
                continue;
            }
            if (!two) {  // the odd elements' word
                where_bit(31);
                TTI_SFPMOV(0, 1, 0, 0);
                TTI_SFPENCC(3, 0, 0, 10);
            }
            where_bit(27);
            turn_word(0);
            if (two) {
                turn_word(1);
            }
            TTI_SFPENCC(3, 0, 0, 10);
            use(0, vector, 0, first);
            if (two) {
                use(1, vector + 1, 1, first);
            }
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // bound: of kDrawBelow (bound_of).
    __attribute__((noinline)) void draw(
        uint32_t code,
        uint32_t dst,
        uint32_t spare,
        const uint32_t* scalars,
        uint32_t bound,
        const PagePlace& place
    ) {
        load_key(scalars);
        const Numbers numbers(scalars, place);
        const bool halves = scalars[kHalves];
        load_value(7, code == kDrawBelow ? bound : 0xFFFF0000);
        if (scalars[kWordsShared]) {
            draw_shared(code, dst, 0, scalars, numbers, halves, 0);
            return;
        }
        // where a pair lies side by side, one counter serves two vectors
        const bool paired = pairs_beside(scalars);
        if (paired) {
            TTI_SFPSHFT(-1 & 0xFFF, 3, 3, 5);
        }
        TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 1);
        load_value(6, scalars[kCounterLow]);
        const uint32_t length = (
            code == kDrawNormal
                ? (paired ? 7 : 5)
                : word_length(code, halves) * (paired ? 2 : 1)
        );
        // the first counter's, recorded after the rounds
        const auto record = [&]() __attribute__((noinline)) {
            TT_REPLAY(kOddRounds, length, 1, 1);
            if (code == kDrawNormal) {
                TTI_SFPSHFT(-1 & 0xFFF, 1, 1, 5);
                TTI_SFPSHFT(1, 1, 1, 5);
                if (!paired) {
                    TTI_SFPOR(0, 4, 1, 0);
                }
                store_pair(dst, spare);
                if (paired) {
                    TTI_SFPOR(0, 5, 1, 0);
                    store_pair(dst + 1, spare + 1);
                }
            } else {
                store_word(code, 0, dst, halves);
                if (paired) {
                    store_word(code, 1, dst + 1, halves);
                }
            }
        };
#pragma GCC unroll 0
        for (uint32_t vector = 0; vector < kVectors; vector += paired ? 2 : 1) {
            const uint32_t from = numbers[vector];
            if (paired) {
                load_value(0, (from >> 1) + scalars[kCounterLow]);
                TTI_SFPIADD(0, 3, 0, kSame);
            } else {
                load_value(0, from);
                TTI_SFPIADD(0, 3, 0, kSame);
                TTI_SFPMOV(0, 0, 4, 0);
                TTI_SFPAND(0, 5, 4, 0);  // 4: which word of the pair
                TTI_SFPSHFT(-1 & 0xFFF, 0, 0, 5);
                TTI_SFPIADD(0, 6, 0, kSame);
            }
            load_value(1, scalars[kCounterHigh]);
            rounds<kKeyAt, true>(vector == 0);
            if (!paired && code != kDrawNormal) {
                // 0 = 4 ? 1 : 0
                TTI_SFPIADD(
                    0,
                    p_sfpu::LCONST_0,
                    4,
                    kSame | sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST
                );
                TTI_SFPXOR(0, 0, 1, 0);
                TTI_SFPAND(0, 4, 1, 0);
                TTI_SFPXOR(0, 1, 0, 0);
            }
            if (vector != 0) {
                TT_REPLAY(kOddRounds, length, 0, 0);
            } else {
                record();
            }
            TT_INCRWC(0, (paired ? 2 : 1) * kRows, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // ---- the steps ----

// A step of one or two operands: its value from x (and y).
#define NN_ONE(V, ...)                                      \
    one<V>(dst, a, [](V x) __attribute__((always_inline)) { \
        return __VA_ARGS__;                                 \
    });                                                     \
    break
#define NN_TWO(V, ...)                                              \
    two<V>(dst, a, b, [](V x, V y) __attribute__((always_inline)) { \
        return __VA_ARGS__;                                         \
    });                                                             \
    break

    // The steps basic_step names; whether it is one.
    inline bool run_basic(const MapStep& step, const uint32_t* scalars) {
        if (!basic_step(step.code)) {
            return false;
        }
        const uint32_t dst = step.dst * kVectors;
        const Operand a(step.a, scalars), b(step.b, scalars);
        switch (step.code) {
            case kCopy:
                copied(dst, a, sfpi::SFPSTORE_MOD0_FMT_INT32);
                break;
            case kRound16:
                rounded16(dst, a);
                break;
            case kHalf16:
                copied(dst, a, sfpi::SFPSTORE_MOD0_FMT_HI16);
                break;
            case kAddF:
            case kSubF:
            case kMulF:
                arithmetic(step.code, dst, a, b);
                break;
            case kMulAdd:
            case kMulSub:
            case kSubMul:
                multiply_add(step.code, dst, a, b, Operand(step.c, scalars));
                break;
            case kMinF:
                NN_TWO(vFloat, extreme<false>(x, y));
            case kMaxF:
                NN_TWO(vFloat, extreme<true>(x, y));
            case kNegF:
                if (step.halves) {
                    flipped(dst, a, false);
                    break;
                }
                NN_ONE(vFloat, -x);
            case kAbsF:
                if (step.halves) {
                    flipped(dst, a, true);
                    break;
                }
                NN_ONE(vFloat, sfpi::setsgn(x, 0));
            case kEqF:
                NN_TWO(vFloat, equal(plain(x), plain(y), 1, 0));
            case kNeF:
                NN_TWO(vFloat, equal(plain(x), plain(y), 0, 1));
            case kLtF:
                NN_TWO(vFloat, less(plain(x), plain(y), false));
            case kLeF:
                NN_TWO(vFloat, less(plain(x), plain(y), true));
            case kAddI:
                NN_TWO(vInt, x + y);
            case kSubI:
                NN_TWO(vInt, x - y);
            case kMulI:
                NN_TWO(vInt, product(x, y));
            case kMinI:
                NN_TWO(vInt, y ^ ((x ^ y) & -less(x, y)));
            case kMaxI:
                NN_TWO(vInt, x ^ ((x ^ y) & -less(x, y)));
            case kAbsI:
                NN_ONE(vInt, sfpi::as<vInt>(sfpi::abs(x)));
            case kEqI:
            case kNeI:
                each([&]() __attribute__((always_inline)) {
                    const vInt d = get<vInt>(a) ^ get<vInt>(b);
                    vInt r = step.code == kNeI;
                    v_if(d == 0) {
                        r = step.code == kEqI;
                    }
                    v_endif;
                    store(dst, r);
                });
                break;
            case kLtI:
                NN_TWO(vInt, less(x, y));
            case kLeI:
                NN_TWO(vInt, 1 - less(y, x));
            case kWhere:
                chosen(dst, a, b, Operand(step.c, scalars));
                break;
            case kAnd:
                NN_TWO(vInt, x & y);
            case kOr:
                NN_TWO(vInt, x | y);
            case kNotI:
                NN_ONE(vInt, ~x);
            case kToF:
                each([&]() __attribute__((always_inline)) {
                    store(dst, to_f(get<vInt>(a)));
                });
                break;
            case kToI:
                each([&]() __attribute__((always_inline)) {
                    store(dst, to_i(get<vFloat>(a)));
                });
                break;
            case kDiv:
                sfpi::vConstFloatPrgm0 = 2.0f;
                NN_TWO(vFloat, quotient(x, y));
            case kSqrt:
                lib::sqrt_init<false>();
                NN_ONE(vFloat, lib::_calculate_sqrt_body_(x));
            case kRsqrt:
                lib::sqrt_init<false>();
                NN_ONE(vFloat, (lib::_calculate_sqrt_body_<false, true>(x)));
            case kRecip:
                sfpi::vConstFloatPrgm0 = 2.0f;
                NN_ONE(vFloat, quotient(1.0f, x));
            case kExp:
                NN_ONE(vFloat, lib::_sfpu_exp_fp32_accurate_(x));
            case kLog:
                log_constants();
                NN_ONE(vFloat, log_of(x));
        }
        return true;
    }

    // The other steps, but the functions of rare_step; of a normal number its words.
    inline void run_step(
        const MapStep& step, const uint32_t* scalars, const PagePlace& place
    ) {
        if (run_basic(step, scalars)) {
            return;
        }
        const uint32_t dst = step.dst * kVectors, spare = step.c * kVectors;
        if (step.code <= kMatrix) {
            const uint32_t code = step.code;
            uint32_t vector = 0;
            each([&]() __attribute__((always_inline)) {
                // vConstTileId: 16 times the row and twice the column of a face's four
                vInt item = sfpi::vConstTileId + ((vector >> 1) * 64 + (vector & 1));
                if (code == kItem) {
                    item += place.item;
                } else if (code == kRow) {
                    item = ((item >> 4) & 15) + ((vector >> 4) * 16 + place.row);
                } else if (code == kColumn) {
                    item = (item & 15) + ((vector >> 3 & 1) * 16 + place.column);
                } else {
                    item = place.matrix;
                }
                store(dst, item);
                ++vector;
            });
            return;
        }
        if (step.code <= kDrawBelow) {
            draw(step.code, dst, spare, scalars + step.a, scalars[step.b], place);
            return;
        }
        const Operand a(step.a, scalars), b(step.b, scalars);
        switch (step.code) {
            case kTurnPairs:
                turned_pairs(dst, a);
                break;
            case kDropout: {
                const uint32_t* const drawn = scalars + step.b;
                const Written end(step.halves);
                load_key(drawn);
                const Numbers numbers(drawn, place);
                load_dropout(scalars + step.c, end.half);
                draw_shared(kDropout, dst, a.at, drawn, numbers, false, end.format);
                break;
            }
            case kSignF:
                each([&]() __attribute__((always_inline)) {
                    const vFloat x = get<vFloat>(a);
                    vFloat r = sfpi::copysgn(vFloat(1.0f), x);
                    v_if(plain(x) == 0.0f) {
                        r = 0.0f;
                    }
                    v_endif;
                    v_if(sfpi::is_nan(x)) {
                        r = x;
                    }
                    v_endif;
                    store(dst, r);
                });
                break;
            case kNegI:
                NN_ONE(vInt, -x);
            case kSignI:
                NN_ONE(vInt, less(vInt(0), x) - less(x, vInt(0)));
            case kSiluGradShort:
                silu_grad_short(dst, a, b, step.halves);
                break;
            case kGeluGradShort:
                gelu_grad_short(dst, a, b, spare, step.halves);
                break;
            case kGeluTanhGradShort:
                gelu_tanh_grad_short(dst, a, b, step.halves);
                break;
            case kExpm1:
                lib::expm1_init<false, true>();
                NN_ONE(vFloat, lib::_sfpu_expm1_<true>(x));
            case kTanh:
                lib::tanh_init<false, true>();
                NN_ONE(vFloat, lib::_sfpu_tanh_fp32_accurate_(x));
            case kSin:
                circular<false>(dst, a);
                break;
            case kCos:
                circular<true>(dst, a);
                break;
            case kErfc:
                erfc(dst, a, spare);
                break;
            case kSiluShort:
                silu_short(dst, a, step.halves);
                break;
            case kGeluShort:
                gelu_short(dst, a, spare, step.halves);
                break;
            case kGeluTanhShort:
                gelu_tanh_short(dst, a, step.halves);
                break;
            case kXor:
                NN_TWO(vInt, x ^ y);
        }
    }

#undef NN_ONE
#undef NN_TWO

}  // namespace nn

#endif
