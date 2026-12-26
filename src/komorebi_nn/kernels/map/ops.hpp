// What math does for each step of a map: 32 vectors of a tile's registers, one after
// the other. Bodies are the vector library's where they hold the bounds, else ours.
#pragma once

#include <stdint.h>

#include "../common/threefry.hpp"
#include "codes.h"

#if defined(TRISC_MATH)

#include "ckernel_sfpu_atan2.h"
#include "ckernel_sfpu_binary_remainder.h"
#include "ckernel_sfpu_div_int32_floor.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_exp2.h"
#include "ckernel_sfpu_expm1.h"
#include "ckernel_sfpu_gcd.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_log1p.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_rsqrt.h"
#include "ckernel_sfpu_sqrt.h"
#include "ckernel_sfpu_tanh.h"
#include "ckernel_sfpu_trigonometry.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_rounding_ops.h"

namespace nn {

    using sfpi::vFloat;
    using sfpi::vInt;
    using sfpi::vUInt;
    namespace lib = ckernel::sfpu;

    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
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

    // What is left of |x| by |y|, the quotient taken 12 bits at a time, so that each
    // product is exact; 0 where it is 2^34 or more. Prgm0 = 2.
    template <bool kFloor>
    void remainder(uint32_t dst, const Operand& a, const Operand& b) {
        each([&]() __attribute__((always_inline)) {
            vFloat y = sfpi::setsgn(get<vFloat>(b), 0);
            vFloat r = sfpi::setsgn(get<vFloat>(a), 0);
            vFloat inverse = lib::sfpu_reciprocal_iter<2>(y);
            v_if(r * inverse >= 17179869184.0f) {
                r = 0.0f;
            }
            v_endif;
#pragma GCC unroll 3
            for (uint32_t i = 0; i < 3; ++i) {
                const vFloat q = lib::_trunc_body_(high_bits(r * inverse));
                const vFloat high = high_bits(y);
                r = r - q * high;
                r = r - q * (y - high);
            }
            v_if(r < 0.0f) {
                r = r + y;
            }
            v_endif;
            v_if(r >= y) {
                r = r - y;
            }
            v_endif;
            const vFloat x = get<vFloat>(a);
            v_if(sfpi::as<vInt>(y) == 0x7F800000) {
                r = sfpi::setsgn(x, 0);
            }
            v_endif;
            if constexpr (kFloor) {
                y = get<vFloat>(b);
                v_if(r != 0.0f && (sfpi::as<vInt>(x) ^ sfpi::as<vInt>(y)) < 0) {
                    r = sfpi::setsgn(y, 0) - r;
                }
                v_endif;
                r = sfpi::copysgn(r, y);
            } else {
                r = sfpi::copysgn(r, x);
            }
            v_if(sfpi::exexp(x) == 128) {
                r = kNan;
            }
            v_endif;
            v_if(sfpi::is_nan(y)) {
                r = kNan;
            }
            v_endif;
            v_if(sfpi::is_zero(y)) {
                r = kNan;
            }
            v_endif;
            store(dst, r);
        });
    }

    // atan2(y, x), both brought down where a reciprocal would be taken as 0.
    sfpi_inline vFloat angle(vFloat y, vFloat x) {
        v_if(sfpi::exexp(x) >= 126 || sfpi::exexp(y) >= 126) {
            x = x * 0.25f;
            y = y * 0.25f;
        }
        v_endif;
        return lib::_sfpu_atan2_<false, true>(y, x);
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

    // log(x) / log(base), the scale's bits given.
    inline void log_in_base(uint32_t dst, const Operand& a, float scale) {
        log_constants();
        one<vFloat>(dst, a, [scale](vFloat x) __attribute__((always_inline)) {
            return log_of(x) * scale;
        });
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

    inline void tangent(uint32_t dst, const Operand& a) {
        turn_constants(0.6366197466850281f);
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat shift = 12582912.0f;
            vFloat j = x * sfpi::vConstFloatPrgm2 + shift;
            const vInt odd = sfpi::as<vInt>(j) << 31;
            j = j - shift;
            store(dst, lib::sfpu_tan<true>(turned_back(x, j), odd));
        });
    }

    // log1p of what `body` leaves in `spare`, then `end` of it, for asinh, acosh,
    // atanh.
    template <typename Body, typename End>
    inline void through_log1p(uint32_t dst, uint32_t spare, Body body, End end) {
        each([&]() __attribute__((always_inline)) {
            store(spare, body());
        });
        lib::log1p_init<false, false, true>();
        each([&]() __attribute__((always_inline)) {
            store(spare, lib::calculate_log1p_fp32<true>(load_f(spare)));
        });
        each([&]() __attribute__((always_inline)) {
            store(dst, end(load_f(spare)));
        });
    }

    constexpr float kLarge = 268435456.0f;  // 2^28: x^2 + 1 is x^2
    constexpr float kLn2 = 0.693147182f;

    // |x| to 0.75: a polynomial; to 2^28: log1p(|x| + x^2 / (1 + sqrt(1 + x^2)));
    // beyond: log(2 |x|).
    inline void asinh(uint32_t dst, const Operand& a, uint32_t spare) {
        lib::sqrt_init<false>();
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat root = lib::_calculate_sqrt_body_(x * x + 1.0f);
            store(spare, root + 1.0f);
        });
        sfpi::vConstFloatPrgm0 = 2.0f;
        through_log1p(
            dst,
            spare,
            [&]() __attribute__((always_inline)) {
                const vFloat i = lib::sfpu_reciprocal_iter<2>(load_f(spare));
                const vFloat t = sfpi::setsgn(get<vFloat>(a), 0);
                vFloat r = t + (t * t) * i;
                v_if(t >= kLarge) {
                    r = t;
                }
                v_endif;
                return r;
            },
            [&](vFloat r) __attribute__((always_inline)) {
                const vFloat x = get<vFloat>(a);
                const vFloat t = sfpi::setsgn(x, 0);
                v_if(t >= kLarge) {
                    r = r + kLn2;
                }
                v_endif;
                v_if(t < 0.75f) {
                    const vFloat s = x * x;
                    vFloat p = 4.375355784e-03f;
                    p = (
                        horner(
                            s,
                            p,
                            -1.484858524e-02f,
                            2.785361186e-02f,
                            -4.417778924e-02f,
                            7.495806366e-02f,
                            -1.666652262e-01f,
                            1.0f
                        )
                    );
                    r = p * t;
                }
                v_endif;
                return sfpi::copysgn(r, x);
            }
        );
    }

    // log1p((x - 1) + sqrt((x - 1)(x + 1))), from 2^28 on log(2 x).
    inline void acosh(uint32_t dst, const Operand& a, uint32_t spare) {
        lib::sqrt_init<false>();
        through_log1p(
            dst,
            spare,
            [&]() __attribute__((always_inline)) {
                const vFloat t = get<vFloat>(a) - 1.0f;
                vFloat r = t + lib::_calculate_sqrt_body_(t * (t + 2.0f));
                v_if(t >= kLarge) {
                    r = t;
                }
                v_endif;
                return r;
            },
            [&](vFloat r) __attribute__((always_inline)) {
                const vFloat x = get<vFloat>(a);
                v_if(x - 1.0f >= kLarge) {
                    r = r + kLn2;
                }
                v_endif;
                v_if(x < 1.0f) {
                    r = kNan;
                }
                v_endif;
                return r;
            }
        );
    }

    // log1p(2 |x| / (1 - |x|)) / 2.
    inline void atanh(uint32_t dst, const Operand& a, uint32_t spare) {
        sfpi::vConstFloatPrgm0 = 2.0f;
        through_log1p(
            dst,
            spare,
            [&]() __attribute__((always_inline)) {
                const vFloat t = sfpi::setsgn(get<vFloat>(a), 0);
                return (t + t) * lib::sfpu_reciprocal_iter<2>(1.0f - t);
            },
            [&](vFloat r) __attribute__((always_inline)) {
                const vFloat x = get<vFloat>(a);
                r = r * 0.5f;
                v_if(sfpi::setsgn(x, 0) > 1.0f) {
                    r = kNan;
                }
                v_endif;
                return sfpi::copysgn(r, x);
            }
        );
    }

    // (e + 1 / e) / 2, e = exp(|x|), from a quarter of e.
    sfpi_inline vFloat hyperbolic_cosine(vFloat x) {
        const vFloat q = lib::_sfpu_quarter_exp_abs_<true>(x);
        vFloat i = lib::_sfpu_reciprocal_gt0_<true>(q) * 0.125f;
        v_if(sfpi::exexp(q) >= 24) {
            i = 0.0f;
        }
        v_endif;
        return q + q + i;
    }

    // `body` for eight vectors, which leaves a register room for four values a vector.
    template <typename Body>
    inline __attribute__((always_inline)) void each_of_eight(Body body) {
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 8; ++i) {
            body();
            sfpi::dst_reg++;
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // |x|^y for eight vectors, into `one`: 2^(y log2 |x|), the logarithm and the
    // product in two parts each, so that the error does not grow with the exponent.
    inline void power_of_eight(const Operand& a, const Operand& b, uint32_t one) {
        const uint32_t two = one + 8;
        const uint32_t three = one + 16;
        // log |m| = hi + lo, |x| = m 2^e, m from sqrt(1/2) to sqrt(2)
        each_of_eight([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            vInt e = sfpi::exexp(x);
            vFloat m = sfpi::setexp(sfpi::setsgn(x, 0), 127);
            v_if(m >= 1.41421354f) {
                m = m * 0.5f;
                e = e + 1;
            }
            v_endif;
            store(
                three,
                sfpi::convert<vFloat>(
                    sfpi::convert<sfpi::vSMag>(e), sfpi::RoundMode::Nearest
                )
            );
            store(one, m - 1.0f);
        });
        each_of_eight([&]() __attribute__((always_inline)) {
            const vFloat f = load_f(one);
            vFloat p = -0.0615141131f;
            p = (
                horner(
                    f,
                    p,
                    0.107433893f,
                    -0.107940637f,
                    0.110120527f,
                    -0.124250896f,
                    0.142869443f,
                    -0.166694343f,
                    0.200000361f,
                    -0.249999657f,
                    0.333333343f
                )
            );
            store(two, (p * f) * (f * f));
        });
        each_of_eight([&]() __attribute__((always_inline)) {
            const vFloat f = load_f(one);
            const vFloat high = high_bits(f);
            const vFloat square = (high * high) * 0.5f;  // exact
            const vFloat hi = f - square;
            vFloat lo = (f - hi) - square;
            lo = lo - ((f - high) * (f + high)) * 0.5f;
            store(one, hi);
            store(two, load_f(two) + lo);
        });
        // log2 |x|: twelve bits, and the rest
        each_of_eight([&]() __attribute__((always_inline)) {
            const vFloat hi = load_f(one);
            const vFloat lo = load_f(two);
            const vFloat high = high_bits(hi + lo);
            const vFloat left = (hi - high) + lo;
            const vFloat product = high * 1.4423828f;  // exact
            vFloat rest = left * 1.44269504f;
            rest = high * 0.0003122284f + rest;
            const vFloat e = load_f(three);
            const vFloat sum = e + product;
            rest = (product - (sum - e)) + rest;
            const vFloat top = high_bits(sum);
            store(one, top);
            store(two, (sum - top) + rest);
        });
        // times y, less its integer
        each_of_eight([&]() __attribute__((always_inline)) {
            const vFloat y = sfpi::symmetric_clamp(get<vFloat>(b), 8589934592.0f);
            const vFloat high = high_bits(y);
            const vFloat top = load_f(one);
            const vFloat rest = load_f(two);
            const vFloat left = (y - high) * (top + rest);
            store(two, high * rest + left);
            store(one, high * top);  // exact
        });
        each_of_eight([&]() __attribute__((always_inline)) {
            vFloat p = load_f(one);
            vFloat r = load_f(two);
            const vFloat s = p + r;
            v_if(sfpi::setsgn(s, 0) >= 160.0f) {
                p = sfpi::copysgn(vFloat(160.0f), s);
                r = 0.0f;
            }
            v_endif;
            const vFloat n = lib::_round_even_(p + r);
            store(three, n);
            store(one, (p - n) + r);
        });
        each_of_eight([&]() __attribute__((always_inline)) {
            const vFloat r = load_f(one);
            vFloat p = 1.53160236e-05f;
            p = (
                horner(
                    r,
                    p,
                    0.000154682159f,
                    0.00133334263f,
                    0.00961803365f,
                    0.0555041097f,
                    0.240226507f,
                    0.693147182f,
                    1.0f
                )
            );
            const vInt n = (
                sfpi::convert<vInt>(sfpi::convert<sfpi::vSMag16>(
                    load_f(three), sfpi::RoundMode::Nearest
                ))
            );
            const vInt e = sfpi::exexp(p, sfpi::ExponentMode::Biased) + n;
            p = sfpi::setexp(p, e);
            v_if(e >= 255) {
                p = kInfinity;
            }
            v_endif;
            v_if(e <= 0) {
                p = 0.0f;
            }
            v_endif;
            store(one, p);
        });
    }

    // The same for eight vectors, with what IEEE 754 says of signs, zeros, infinities
    // and NaN.
    inline void power_signed(
        uint32_t dst, const Operand& a, const Operand& b, uint32_t one
    ) {
        each_of_eight([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat y = get<vFloat>(b);
            const vFloat t = sfpi::setsgn(x, 0);
            vFloat r = load_f(one);
            v_if(t == kInfinity) {
                r = kInfinity;
                v_if(y < 0.0f) {
                    r = 0.0f;
                }
                v_endif;
            }
            v_endif;
            v_if(sfpi::is_zero(x)) {
                r = 0.0f;
                v_if(y < 0.0f) {
                    r = kInfinity;
                }
                v_endif;
            }
            v_endif;
            v_if(sfpi::is_nan(x)) {
                r = kNan;
            }
            v_endif;
            v_if(sfpi::is_nan(y)) {
                r = kNan;
            }
            v_endif;
            v_if(x == 1.0f || sfpi::is_zero(y)) {
                r = 1.0f;
            }
            v_endif;
            store(one, r);
        });
        each_of_eight([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat y = get<vFloat>(b);
            const vFloat whole = lib::_round_even_(y);
            const vFloat half = y * 0.5f;
            const vFloat halves = lib::_round_even_(half);
            vFloat r = load_f(one);
            v_if(x < 0.0f) {
                v_if(half != halves) {
                    r = -r;
                }  // odd, or no integer
                v_endif;
                v_if(whole != y && sfpi::exexp(x) != 128 && x != -0.0f) {
                    r = kNan;
                }
                v_endif;
                v_if(whole != y) {
                    r = sfpi::setsgn(r, 0);
                }
                v_endif;
            }
            v_endif;
            store(dst, r);
        });
    }

    __attribute__((noinline)) void power(
        uint32_t dst, Operand a, Operand b, uint32_t spare
    ) {
#pragma GCC unroll 0
        for (uint32_t i = 0; i < kVectors; i += 8) {
            power_of_eight(a, b, spare);
            power_signed(dst + i, a, b, spare);
            a.at += 8;
            b.at += 8;
        }
    }

    // |x| < 0.927: x + x p(x^2); beyond: 1 - exp(p(|x|)).
    inline void erf(uint32_t dst, const Operand& a, uint32_t spare) {
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat t = sfpi::min(sfpi::setsgn(x, 0), 4.0f);
            vFloat r = -1.72853470e-5f;
            r = (
                horner(
                    t,
                    r,
                    3.83197126e-4f,
                    -3.88396438e-3f,
                    2.42546219e-2f,
                    -1.06777877e-1f,
                    -6.34846687e-1f,
                    -1.28717512e-1f
                )
            );
            store(spare, r * t - t);
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat r = 1.0f - lib::_sfpu_exp_fp32_accurate_(load_f(spare));
            store(spare, r);
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            vFloat y = sfpi::copysgn(load_f(spare), x);
            v_if(sfpi::setsgn(x, 0) < 0.927734375f) {
                const vFloat s = x * x;
                vFloat r = -5.96761703e-4f;
                r = (
                    horner(
                        s,
                        r,
                        4.99119423e-3f,
                        -2.67681349e-2f,
                        1.12819925e-1f,
                        -3.76125336e-1f,
                        1.28379166e-1f
                    )
                );
                y = x * (r + 1.0f);
            }
            v_endif;
            v_if(sfpi::is_nan(x)) {
                y = x;
            }
            v_endif;
            store(dst, y);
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

    // f(-t) = e / (1 + e), e = exp(-t): `gated` as recorded steps, the constants held.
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

    // Writes p of the values at `x_at` into register `p_at`: even and odd terms side
    // by side.
    inline void power_of(uint32_t x_at, uint32_t p_at, const Power& p) {
        sfpi::vConstFloatPrgm0 = p.c[0];  // t
        sfpi::vConstFloatPrgm1 = p.c[1];  // t^2
        sfpi::vConstFloatPrgm2 = p.c[2];  // t^3
        load_value(4, __builtin_bit_cast(uint32_t, p.c[3]));
        load_value(5, __builtin_bit_cast(uint32_t, p.c[4]));
        load_value(6, __builtin_bit_cast(uint32_t, p.c[5]));
        load_value(7, __builtin_bit_cast(uint32_t, p.c[6]));
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        recorded(15, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x_at);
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

    // Two polynomials in w = -log((1 - x)(1 + x)) and its root (M. Giles, 2012).
    inline void erfinv(uint32_t dst, const Operand& a, uint32_t spare) {
        log_constants();
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            store(spare, -log_of((1.0f - x) * (1.0f + x)));
        });
        lib::sqrt_init<false>();
        each([&]() __attribute__((always_inline)) {
            const vFloat w = load_f(spare);
            vFloat t = lib::_calculate_sqrt_body_(w) - 3.0f;
            v_if(load_f(spare) < 5.0f) {
                t = load_f(spare) - 2.5f;
            }
            v_endif;
            store(spare, t);
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat t = load_f(spare);
            vFloat r = 2.81022636e-08f;
            r = (
                horner(
                    t,
                    r,
                    3.43273939e-07f,
                    -3.5233877e-06f,
                    -4.39150654e-06f,
                    0.00021858087f,
                    -0.00125372503f,
                    -0.00417768164f,
                    0.246640727f,
                    1.50140941f
                )
            );
            v_if((1.0f - x) * (1.0f + x) <= 0.006737947f) {  // w is 5 or more
                vFloat p = -0.000200214257f;
                r = (
                    horner(
                        t,
                        p,
                        0.000100950558f,
                        0.00134934322f,
                        -0.00367342844f,
                        0.00573950773f,
                        -0.0076224613f,
                        0.00943887047f,
                        1.00167406f,
                        2.83297682f
                    )
                );
            }
            v_endif;
            store(spare, r * x);
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat t = sfpi::setsgn(x, 0);
            vFloat r = load_f(spare);
            v_if(t == 1.0f) {
                r = sfpi::copysgn(vFloat(kInfinity), x);
            }
            v_endif;
            v_if(t > 1.0f) {
                r = kNan;
            }
            v_endif;
            store(dst, r);
        });
    }

    // x less the integer nearest to it, in -0.5 .. 0.5.
    sfpi_inline vFloat fraction(vFloat x) {
        return x - lib::_round_even_(x);
    }

    // sin(pi r), r in -0.5 .. 0.5.
    sfpi_inline vFloat sine_of_turns(vFloat r) {
        const vFloat s = r * r;
        vFloat p = -0.0070221615f;
        p = (
            horner(
                s, p, 0.082046479f, -0.59925133f, 2.55016327f, -5.16771269f, 3.14159274f
            )
        );
        return p * r;
    }

    // Where lgamma is worked out: x itself from -0.5 to 0.7, else |x|.
    sfpi_inline vFloat folded(vFloat x) {
        vFloat t = sfpi::setsgn(x, 0);
        v_if(x > -0.5f && x < 0.7f) {
            t = x;
        }
        v_endif;
        return t;
    }

    // From -0.5 to 0.7: -log|x + x^2 p(x)|; to 1.5 and to 3 a polynomial about the
    // zeros 1 and 2; beyond, Stirling's; below -0.5 by reflection.
    inline void lgamma(uint32_t dst, const Operand& a, uint32_t spare) {
        sfpi::vConstFloatPrgm0 = 2.0f;
        each([&]() __attribute__((always_inline)) {
            const vFloat t = folded(get<vFloat>(a));
            v_if(t < 0.7f) {
                vFloat r = -0.00129090599f;
                r = (
                    horner(
                        t,
                        r,
                        0.00720270677f,
                        -0.00956816319f,
                        -0.0422239788f,
                        0.166544363f,
                        -0.0420032144f,
                        -0.655878067f,
                        0.577215672f
                    )
                );
                store(spare, (r * t) * t + t);
            }
            v_endif;
            v_if(t >= 0.7f && t < 1.5f) {
                const vFloat u = 1.0f - t;
                vFloat r = 0.0440971069f;
                r = (
                    horner(
                        u,
                        r,
                        0.098064363f,
                        0.112338468f,
                        0.112866171f,
                        0.124363326f,
                        0.143822774f,
                        0.169603169f,
                        0.207395285f,
                        0.270580024f,
                        0.400685489f,
                        0.822467029f,
                        0.577215672f
                    )
                );
                store(spare, r * u);
            }
            v_endif;
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat t = sfpi::setsgn(get<vFloat>(a), 0);
            v_if(t >= 1.5f && t < 3.0f) {
                const vFloat u = t - 2.0f;
                vFloat r = 4.57693641e-05f;
                r = (
                    horner(
                        u,
                        r,
                        -0.000212583705f,
                        0.000538155087f,
                        -0.00120816473f,
                        0.00288643641f,
                        -0.00738226296f,
                        0.0205809753f,
                        -0.067352511f,
                        0.322467029f,
                        0.422784328f
                    )
                );
                store(spare, r * u);
            }
            v_endif;
            const vFloat i = lib::sfpu_reciprocal_iter<2>(t);
            v_if(t >= 3.0f) {
                vFloat r = -0.000455582573f;
                r = horner(i * i, r, 0.000784909062f, -0.00277759391f, 0.0833333358f);
                store(spare, r * i + 0.918938533f);
            }
            v_endif;
        });
        log_constants();
        each([&]() __attribute__((always_inline)) {
            vFloat t = folded(get<vFloat>(a));
            v_if(t < 0.7f) {
                t = sfpi::setsgn(load_f(spare), 0);
            }
            v_endif;
            const vFloat l = log_of(t);
            t = folded(get<vFloat>(a));
            v_if(t < 0.7f) {
                store(spare, -l);
            }
            v_endif;
            v_if(t >= 3.0f) {
                const vFloat m = (l * 0.5f) * (t - 0.5f);
                store(spare, (m - t) + (m + load_f(spare)));
            }
            v_endif;
        });
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            const vFloat s = sine_of_turns(fraction(x)) * x;
            const vFloat l = 1.14472985f - log_of(sfpi::setsgn(s, 0));
            vFloat r = load_f(spare);
            const vFloat y = get<vFloat>(a);
            v_if(y <= -0.5f) {
                r = l - r;
            }
            v_endif;
            v_if(y < -8388608.0f) {
                r = kInfinity;
            }  // an integer
            v_endif;
            v_if(sfpi::exexp(y) == 128) {
                r = sfpi::setsgn(y, 0);
            }
            v_endif;
            store(dst, r);
        });
    }

    // From 1 to 3 a polynomial about 2, beyond the asymptotic series; from 0 to 1 by
    // psi(x + 1) - 1 / x, below by psi(1 - x) - pi cot(pi x).
    inline void digamma(uint32_t dst, const Operand& a, uint32_t spare) {
        const auto moved = [&](vFloat x) __attribute__((always_inline)) {
            v_if(x < 0.0f) {
                x = 1.0f - x;
            }
            v_elseif(x < 1.0f) {
                x = x + 1.0f;
            }
            v_endif;
            return x;
        };
        sfpi::vConstFloatPrgm0 = 2.0f;
        each([&]() __attribute__((always_inline)) {
            const vFloat t = moved(get<vFloat>(a));
            v_if(t < 3.0f) {
                vFloat r = 0.000187332495f;
                r = (
                    horner(
                        t - 2.0f,
                        r,
                        -0.000324877794f,
                        -1.57532418e-06f,
                        -0.000161567717f,
                        0.00122034061f,
                        -0.00225645839f,
                        0.00397044932f,
                        -0.00825757068f,
                        0.0173688028f,
                        -0.0369436182f,
                        0.0823204964f,
                        -0.202055886f,
                        0.644934177f,
                        0.422784328f
                    )
                );
                store(spare, r);
            }
            v_endif;
            const vFloat i = lib::sfpu_reciprocal_iter<2>(t);
            v_if(t >= 3.0f) {
                const vFloat s = i * i;
                vFloat r = 0.00413815351f;
                r = (
                    horner(
                        s, r, -0.00389205408f, 0.0039584036f, -0.00833320525f, 0.0833333358f
                    )
                );
                store(spare, r * s + i * 0.5f);
            }
            v_endif;
        });
        log_constants();
        each([&]() __attribute__((always_inline)) {
            const vFloat l = log_of(moved(get<vFloat>(a)));
            const vFloat t = moved(get<vFloat>(a));
            v_if(t >= 3.0f) {
                store(spare, l - load_f(spare));
            }
            v_endif;
        });
        sfpi::vConstFloatPrgm0 = 2.0f;
        each([&]() __attribute__((always_inline)) {
            const vFloat x = get<vFloat>(a);
            vFloat u = fraction(x);
            v_if(x >= 0.0f) {
                u = x;
            }
            v_endif;
            const vFloat i = lib::sfpu_reciprocal_iter<2>(u);
            vFloat r = load_f(spare);
            v_if(x < 1.0f) {
                r = r - i;
            }
            v_endif;
            v_if(x < 0.0f) {
                const vFloat s = u * u;
                vFloat p = 7.0239625f;
                p = (
                    horner(
                        s,
                        p,
                        -0.92649281f,
                        2.82528353f,
                        1.87047589f,
                        2.01376295f,
                        2.00756431f,
                        2.03470063f,
                        2.16464639f,
                        3.28986812f
                    )
                );
                r = p * u + r;
                v_if(sfpi::is_zero(u)) {
                    r = kNan;
                }
                v_endif;
            }
            v_endif;
            const vFloat y = get<vFloat>(a);
            v_if(sfpi::is_zero(y)) {
                r = sfpi::copysgn(vFloat(kInfinity), -y);
            }
            v_endif;
            store(dst, r);
        });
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

    // The two registers of a library body that takes no scalar: a scalar b, or a, is
    // laid out in the spare one, and a in dst where both are.
    struct Pair {
        uint32_t a, b;

        Pair(const MapStep& step, const uint32_t* scalars) : a(step.a), b(step.b) {
            if (b & kScalarBit) {
                fill(step.c, Operand(b, scalars));
                b = step.c;
                if (a & kScalarBit) {
                    fill(step.dst, Operand(a, scalars));
                    a = step.dst;
                }
            } else if (a & kScalarBit) {
                fill(step.c, Operand(a, scalars));
                a = step.c;
            }
        }

        static void fill(uint32_t to, const Operand& value) {
            each([&]() __attribute__((always_inline)) {
                store(to * kVectors, get<vInt>(value));
            });
        }
    };

    // ---- random numbers ----

    // What the leaves that name an element's place start from, for the page at hand.
    struct PagePlace {
        uint32_t item, row, column, matrix;
        bool tiles;
    };

    // Register `from`, a word, as the draw's number at `at`; register 7: a bf16's mask.
    inline void store_word(uint32_t code, uint32_t from, uint32_t at, bool halves) {
        if (code == kDrawBits) {
            TT_SFPSTORE(from, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, at * kRows);
            return;
        }
        TT_SFPSHFT(-8 & 0xFFF, from, from, 5);
        TT_SFPCAST(from, from, 0);
        TT_SFPMULI(0x3380, from, 0);  // 2^-24
        if (halves) {
            TTI_SFPNOP;
            TT_SFPAND(0, 7, from, 0);
        }
        TT_SFPSTORE(from, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, at * kRows);
    }

    // The pair in registers 0 and 1, the last bit of 1 which of it the elements are,
    // for box_muller().
    inline void store_pair(uint32_t dst, uint32_t spare) {
        TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, dst * kRows);
        TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, spare * kRows);
    }

    // The words' upper 24 bits, and `more`, times 2^-24.
    sfpi_inline vFloat unit_of(uint32_t at, int more) {
        const vInt word = sfpi::shft(load_i(at), -8, sfpi::ShiftMode::Logical);
        return to_f(word + more) * 0x1p-24f;
    }

    // Box-Muller of the pairs store_pair() left.
    __attribute__((noinline)) void box_muller(uint32_t dst, uint32_t spare) {
        log_constants();
        each([&]() __attribute__((always_inline)) {
            store(dst, sfpi::setsgn(log_of(unit_of(dst, 1)) * -2.0f, 0));
        });
        lib::sqrt_init<false>();
        each([&]() __attribute__((always_inline)) {
            store(dst, lib::_calculate_sqrt_body_(load_f(dst)));
        });
        each([&]() __attribute__((always_inline)) {
            // in turns, exact: a half turn off changes the sign, and the cosine is the
            // sine of what is left to a quarter
            vFloat turns = unit_of(spare, 0);
            vInt sign = 0;
            v_if(turns >= 0.75f) {
                turns = turns - 1.0f;
            }
            v_elseif(turns >= 0.25f) {
                turns = turns - 0.5f;
                sign = sfpi::as<vInt>(vUInt(0x80000000u));
            }
            v_endif;
            v_if((load_i(spare) & 1) == 0) {
                turns = 0.25f - sfpi::setsgn(turns, 0);
            }
            v_endif;
            store(dst, load_f(dst) * sine(turns * 6.283185307179586f, sign));
        });
    }

    __attribute__((noinline)) void draw(
        uint32_t code,
        uint32_t dst,
        uint32_t spare,
        const uint32_t* scalars,
        const PagePlace& place
    ) {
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
        // where a pair lies side by side, one counter serves two vectors
        const bool paired = step == 1 && ((row_step | base) & 1) == 0;
        const uint32_t key[] = {scalars[kKeyLow], scalars[kKeyHigh]};
        const bool halves = scalars[kHalves];
        sfpi::vConstIntPrgm0 = static_cast<int>(key[0]);
        sfpi::vConstIntPrgm1 = static_cast<int>(key[1]);
        sfpi::vConstIntPrgm2 = static_cast<int>(third_key(key[0], key[1]));
        {
            const vInt id = sfpi::vConstTileId;  // 16 times the row and the even column
            sfpi::l_reg[sfpi::LRegs::LReg3] = (
                product(id >> 4, vInt(static_cast<int>(row_step))) +
                product(id & 15, vInt(static_cast<int>(step)))
            );
        }
        if (paired) {
            TTI_SFPSHFT(-1 & 0xFFF, 3, 3, 5);
        }
        TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 1);
        load_value(6, scalars[kCounterLow]);
        load_value(7, 0xFFFF0000);
        for (uint32_t vector = 0; vector < kVectors; vector += paired ? 2 : 1) {
            const uint32_t group = vector >> 1;
            uint32_t from = base + (vector & 1) * step;
            from += (
                place.tiles
                    ? ((group & 3) * 4 + (group >> 3) * 16) * row_step +
                        (group >> 2 & 1) * 16 * step
                    : group * 4 * row_step
            );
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
            threefry<12>();  // Prgm0 to 2
            if (code == kDrawNormal) {
                TTI_SFPSHFT(-1 & 0xFFF, 1, 1, 5);
                TTI_SFPSHFT(1, 1, 1, 5);
                if (!paired) {
                    TTI_SFPOR(0, 4, 1, 0);
                }
                store_pair(dst + vector, spare + vector);
                if (paired) {
                    TTI_SFPOR(0, 5, 1, 0);
                    store_pair(dst + vector + 1, spare + vector + 1);
                }
            } else if (paired) {
                store_word(code, 0, dst + vector, halves);
                store_word(code, 1, dst + vector + 1, halves);
            } else {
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
                store_word(code, 0, dst + vector, halves);
            }
        }
        if (code == kDrawNormal) {
            box_muller(dst, spare);
        }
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

    inline void run_step(
        const MapStep& step, const uint32_t* scalars, const PagePlace& place
    ) {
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
        if (step.code <= kDrawNormal) {
            draw(step.code, dst, spare, scalars + step.a, place);
            return;
        }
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
            case kRemF:
                sfpi::vConstFloatPrgm0 = 2.0f;
                remainder<true>(dst, a, b);
                break;
            case kFmodF:
                sfpi::vConstFloatPrgm0 = 2.0f;
                remainder<false>(dst, a, b);
                break;
            case kNegF:
                NN_ONE(vFloat, -x);
            case kAbsF:
                NN_ONE(vFloat, sfpi::setsgn(x, 0));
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
            case kRemI:
            case kFmodI:
                lib::remainder_int32_init<false>();
                each([&]() __attribute__((always_inline)) {
                    const vInt x = get<vInt>(a), y = get<vInt>(b);
                    vInt r = lib::compute_unsigned_remainder_int32(x, y);
                    const vInt again = get<vInt>(a);
                    v_if(again < 0) {
                        r = -r;
                    }
                    v_endif;
                    if (step.code == kRemI) {
                        const vInt by = get<vInt>(b);
                        v_if(r != 0 && (again ^ by) < 0) {
                            r += by;
                        }
                        v_endif;
                    }
                    store(dst, r);
                });
                break;
            case kNegI:
                NN_ONE(vInt, -x);
            case kAbsI:
                NN_ONE(vInt, sfpi::as<vInt>(sfpi::abs(x)));
            case kSignI:
                NN_ONE(vInt, less(vInt(0), x) - less(x, vInt(0)));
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
            case kWhere: {
                const Operand c(step.c, scalars);
                each([&]() __attribute__((always_inline)) {
                    const vInt x = get<vInt>(a);
                    vInt r = get<vInt>(b);
                    const vInt other = get<vInt>(c);
                    v_if(x == 0) {
                        r = other;
                    }
                    v_endif;
                    store(dst, r);
                });
                break;
            }
            case kDiv:
                sfpi::vConstFloatPrgm0 = 2.0f;
                NN_TWO(vFloat, quotient(x, y));
            case kPow:
                power(dst, a, b, spare);
                break;
            case kSiluGradShort:
                silu_grad_short(dst, a, b, step.halves);
                break;
            case kGeluGradShort:
                gelu_grad_short(dst, a, b, spare, step.halves);
                break;
            case kGeluTanhGradShort:
                gelu_tanh_grad_short(dst, a, b, step.halves);
                break;
            case kAtan2:
                sfpi::vConstFloatPrgm0 = 2.0f;
                each([&]() __attribute__((always_inline)) {
                    const vFloat r = angle(get<vFloat>(a), get<vFloat>(b));
                    store(dst, sfpi::copysgn(r, get<vFloat>(a)));
                });
                break;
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
            case kExp2:
                lib::exp2_init<false, true>();
                NN_ONE(vFloat, lib::_sfpu_exp2_fp32_accurate_(x));
            case kExpm1:
                lib::expm1_init<false, true>();
                NN_ONE(vFloat, lib::_sfpu_expm1_<true>(x));
            case kLog:
                log_constants();
                NN_ONE(vFloat, log_of(x));
            case kLog2:
                log_in_base(dst, a, 1.44269504f);
                break;
            case kLog10:
                log_in_base(dst, a, 0.434294482f);
                break;
            case kLog1p:
                lib::log1p_init<false, false, true>();
                NN_ONE(vFloat, lib::calculate_log1p_fp32<true>(x));
            case kAsin:
                lib::asin_init<true>();
                NN_ONE(vFloat, lib::sfpu_asin_fp32(x));
            case kAcos:
                lib::acos_init<true>();
                NN_ONE(vFloat, lib::sfpu_acos_fp32(x));
            case kAtan:
                lib::atan_init<false, true>();
                NN_ONE(vFloat, lib::sfpu_atan_fp32(x));
            case kTanh:
                lib::tanh_init<false, true>();
                NN_ONE(vFloat, lib::_sfpu_tanh_fp32_accurate_(x));
            case kSinh:
                lib::sinh_init<false, true>();
                NN_ONE(vFloat, lib::_sfpu_sinh_<true>(x));
            case kSin:
                circular<false>(dst, a);
                break;
            case kCos:
                circular<true>(dst, a);
                break;
            case kTan:
                tangent(dst, a);
                break;
            case kCosh:
                lib::cosh_init<false, true>();
                NN_ONE(vFloat, hyperbolic_cosine(x));
            case kAsinh:
                asinh(dst, a, spare);
                break;
            case kAcosh:
                acosh(dst, a, spare);
                break;
            case kAtanh:
                atanh(dst, a, spare);
                break;
            case kErf:
                erf(dst, a, spare);
                break;
            case kErfc:
                erfc(dst, a, spare);
                break;
            case kErfinv:
                erfinv(dst, a, spare);
                break;
            case kLgamma:
                lgamma(dst, a, spare);
                break;
            case kDigamma:
                digamma(dst, a, spare);
                break;
            case kFloor:
                NN_ONE(vFloat, lib::_floor_body_(x));
            case kCeil:
                NN_ONE(vFloat, lib::_ceil_body_(x));
            case kTrunc:
                NN_ONE(vFloat, lib::_trunc_body_(x));
            case kRound:
                NN_ONE(vFloat, lib::_round_even_(x));
            case kSiluShort:
                silu_short(dst, a, step.halves);
                break;
            case kGeluShort:
                gelu_short(dst, a, spare, step.halves);
                break;
            case kGeluTanhShort:
                gelu_tanh_short(dst, a, step.halves);
                break;
            case kAnd:
                NN_TWO(vInt, x & y);
            case kOr:
                NN_TWO(vInt, x | y);
            case kXor:
                NN_TWO(vInt, x ^ y);
            case kShl:
            case kShr:
                each([&]() __attribute__((always_inline)) {
                    const vInt x = get<vInt>(a);
                    vInt by = get<vInt>(b);
                    vInt r = x;
                    if (step.code == kShl) {
                        r = sfpi::shft(x, by, sfpi::ShiftMode::Logical);
                        v_if(by < 0 || by >= 32) {
                            r = 0;
                        }
                        v_endif;
                    } else {
                        v_if(by < 0 || by >= 32) {
                            by = 31;
                        }
                        v_endif;
                        r = sfpi::shft(x, -by, sfpi::ShiftMode::Arithmetic);
                    }
                    store(dst, r);
                });
                break;
            case kIdiv: {
                const Pair pair(step, scalars);
                lib::div_trunc_init<false>();
                for (uint32_t i = 0; i < kVectors; ++i) {
                    lib::calculate_div_int32_body<false>(pair.a, pair.b, step.dst);
                    sfpi::dst_reg++;
                }
                ckernel::math::clear_dst_reg_addr();
                break;
            }
            case kGcd: {
                const Pair pair(step, scalars);
                lib::calculate_sfpu_gcd_init();
                lib::calculate_sfpu_gcd<kVectors>(pair.a, pair.b, step.dst);
                ckernel::math::clear_dst_reg_addr();
                break;
            }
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
        }
    }

#undef NN_ONE
#undef NN_TWO

}  // namespace nn

#endif
