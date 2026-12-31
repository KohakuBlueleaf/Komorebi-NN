// The map's functions that programs seldom call (rare_step, codes.h). Their code is an
// overlay of math's (functions.cpp), which a core loads for a program that has one.
#pragma once

#include <stdint.h>

#include "codes.h"
#include "ops.hpp"

namespace nn {

    // A step for the overlay, on the page in the registers.
    struct RareStep {
        MapStep step;
        const uint32_t* scalars;
    };

}  // namespace nn

#if defined(TRISC_MATH)

#include "ckernel_sfpu_atan2.h"
#include "ckernel_sfpu_binary_remainder.h"
#include "ckernel_sfpu_div_int32_floor.h"
#include "ckernel_sfpu_exp2.h"
#include "ckernel_sfpu_gcd.h"
#include "ckernel_sfpu_log1p.h"
#include "ckernel_sfpu_trigonometry.h"
#include "sfpu/ckernel_sfpu_rounding_ops.h"

namespace nn {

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

    // log(x) / log(base), the scale's bits given.
    inline void log_in_base(uint32_t dst, const Operand& a, float scale) {
        log_constants();
        one<vFloat>(dst, a, [scale](vFloat x) __attribute__((always_inline)) {
            return log_of(x) * scale;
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

    // The words' upper 24 bits, and `more`, times 2^-24.
    sfpi_inline vFloat unit_of(uint32_t at, int more) {
        const vInt word = sfpi::shft(load_i(at), -8, sfpi::ShiftMode::Logical);
        return to_f(word + more) * 0x1p-24f;
    }

    // `body` for each `by` vectors, 1 or 2.
    template <typename Body>
    inline __attribute__((always_inline)) void each_by(uint32_t by, Body body) {
#pragma GCC unroll 0
        for (uint32_t i = 0; i < kVectors; i += by) {
            body();
            TT_INCRWC(0, by * kRows, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    enum class Part { cosine, sine, by_word };

    // The radius in `from` times the cosine or the sine of the angle whose word is in
    // `spare`; by_word: its last bit says which.
    __attribute__((noinline)) void by_angle(
        uint32_t from, uint32_t to, uint32_t spare, Part part, uint32_t by
    ) {
        each_by(by, [&]() __attribute__((always_inline)) {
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
            vInt odd = part == Part::sine ? 1 : 0;
            if (part == Part::by_word) {
                odd = load_i(spare) & 1;
            }
            v_if(odd == 0) {
                turns = 0.25f - sfpi::setsgn(turns, 0);
            }
            v_endif;
            store(to, load_f(from) * sine(turns * 6.283185307179586f, sign));
        });
    }

    // Box-Muller of the pairs pair_tail() left. by 2: a pair is two vectors that
    // follow each other, with one radius, the first the cosine's.
    __attribute__((noinline)) void box_muller(
        uint32_t dst, uint32_t spare, uint32_t by
    ) {
        log_constants();
        each_by(by, [&]() __attribute__((always_inline)) {
            store(dst, sfpi::setsgn(log_of(unit_of(dst, 1)) * -2.0f, 0));
        });
        lib::sqrt_init<false>();
        each_by(by, [&]() __attribute__((always_inline)) {
            store(dst, lib::_calculate_sqrt_body_(load_f(dst)));
        });
        if (by == 2) {
            by_angle(dst, dst + 1, spare, Part::sine, by);
        }
        by_angle(dst, dst, spare, by == 2 ? Part::cosine : Part::by_word, by);
    }

    // A number that is a bf16, for SFPLOADI.
    constexpr uint32_t upper_of(float x) {
        return __builtin_bit_cast(uint32_t, x) >> 16;
    }

    // `body`, of `length` instructions, for each vector or each two: recorded at the
    // first and replayed.
    template <typename Body>
    inline __attribute__((always_inline)) void replayed_pairs(
        uint32_t length, bool two, Body body
    ) {
        TT_REPLAY(0, length + 1, 1, 1);
        body();
        TT_INCRWC(0, (two ? 2 : 1) * kRows, 0, 0);
#pragma GCC unroll 0
        for (uint32_t i = two ? 2 : 1; i < kVectors; i += two ? 2 : 1) {
            TT_REPLAY(0, length + 1, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // box_muller()'s radius to a bf16's accuracy: sqrt(-2 log u), u = ((word >> 8) + 1)
    // 2^-24 = m 2^-e, m in 0.75 .. 1.5: -2 log m = t p(t), t = m - 1; the root by a
    // guess from the bits and one step.
    __attribute__((noinline)) void short_radius(uint32_t dst, bool beside) {
        constexpr uint32_t kOne = p_sfpu::LCONST_1, kZero = p_sfpu::LCONST_0;
        constexpr uint32_t kGuess = 12, kStep = 13, kExponent = 14;
        sfpi::vConstIntPrgm0 = 0x5F0B6000;  // these two: no bias in the variance
        sfpi::vConstFloatPrgm1 = 1.8908f;
        sfpi::vConstIntPrgm2 = 0xFF800000;
        load_value(3, 0x3F400000 + 0x7FFFFF);
        load_value(4, __builtin_bit_cast(uint32_t, 0x1.62e430p-23f));  // 2 log 2
        load_value(5, __builtin_bit_cast(uint32_t, -0x1.62p-1f));
        load_value(6, __builtin_bit_cast(uint32_t, 0x1.02p+0f));
        load_value(7, __builtin_bit_cast(uint32_t, -0x1.ffea8cp+0f));
        replayed_pairs(24, beside, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, dst * kRows);
            TTI_SFPSHFT(-8 & 0xFFF, 0, 0, 5);
            TTI_SFPIADD(1, 0, 0, kSame | sfpi::SFPIADD_MOD1_ARG_IMM);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPDIVP2(-24 & 0xFFF, 0, 0, 1);
            TTI_SFPMOV(0, 0, 1, 0);
            TTI_SFPIADD(0, 3, 1, kSame | sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST);
            TTI_SFPAND(0, kExponent, 1, 0);  // 1 = e << 23
            TTI_SFPIADD(0, 1, 0, kSame);     // 0 = m
            TTI_SFPCAST(1, 1, 0);
            TTI_SFPMAD(0, kOne, kOne, 0, 2);
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, upper_of(0x1.82p-2f));
            TTI_SFPMAD(2, 0, 5, 2, 0);
            TTI_SFPMAD(2, 0, 6, 2, 0);
            TTI_SFPMAD(2, 0, 7, 2, 0);
            TTI_SFPMAD(2, 0, kZero, 2, 0);
            TTI_SFPMAD(1, 4, 2, 1, 0);  // 1 = x, whose root is taken
            TTI_SFPNOP;
            TTI_SFPSHFT(-1 & 0xFFF, 1, 0, 5);
            TTI_SFPIADD(0, kGuess, 0, kSame | sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST);
            TTI_SFPMAD(1, 0, kZero, 2, 0);
            TTI_SFPMAD(0, 2, kStep, 0, 1);
            TTI_SFPMAD(2, 0, kZero, 0, 0);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, dst * kRows);
        });
    }

    // The radius in dst times the cosine and the sine of the angle whose word is in
    // `spare`: of s = turns - 1/2, a = |s|, the sine is s (1/2 - a) p(a (1/2 - a)), the
    // cosine d q(d^2), d = 1/4 - a.
    __attribute__((noinline)) void short_turn(
        uint32_t dst, uint32_t spare, bool beside, bool halves
    ) {
        constexpr uint32_t kZero = p_sfpu::LCONST_0, kQuarter = 6;
        const uint32_t at = dst * kRows, word = spare * kRows;
        const Written end(halves);
        load_value(4, __builtin_bit_cast(uint32_t, 0x1p-24f));
        load_value(5, __builtin_bit_cast(uint32_t, -0.5f));
        load_value(kQuarter, __builtin_bit_cast(uint32_t, 0.25f));
        load_value(7, __builtin_bit_cast(uint32_t, -0x1.92p+5f));
        sfpi::vConstFloatPrgm0 = -0x1.920a9ap+3f;
        sfpi::vConstFloatPrgm1 = 0x1.495ccep+5f;
        sfpi::vConstFloatPrgm2 = -0x1.9215a4p+2f;
        replayed_pairs(beside ? 26 : 29, beside, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, word);
            TTI_SFPSHFT(-8 & 0xFFF, 0, 0, 5);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 4, 5, 0, 0);
            TTI_SFPABS(0, 0, 1, sfpi::SFPABS_MOD1_FLOAT);
            TTI_SFPMAD(1, p_sfpu::LCONST_1, kQuarter, 1, 1);  // 1 = d
            TTI_SFPMAD(1, p_sfpu::LCONST_1, kQuarter, 2, 0);  // 1/2 - a
            TTI_SFPMAD(0, 2, kZero, 0, 0);
            TTI_SFPABS(0, 0, 3, sfpi::SFPABS_MOD1_FLOAT);
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, upper_of(-0x1.32p+6f));
            TTI_SFPMAD(2, 3, 7, 2, 0);
            TTI_SFPMAD(2, 3, 12, 2, 0);
            TTI_SFPMAD(0, 2, kZero, 0, 0);  // 0 = the sine
            TTI_SFPMAD(1, 1, kZero, 3, 0);
            TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, upper_of(-0x1.2ap+6f));
            TTI_SFPMAD(2, 3, 13, 2, 0);
            TTI_SFPMAD(2, 3, 14, 2, 0);
            TTI_SFPMAD(1, 2, kZero, 1, 0);  // 1 = the cosine
            TT_SFPLOAD(3, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, at);
            TTI_SFPMAD(0, 3, kZero, 0, 0);
            TTI_SFPMAD(1, 3, kZero, 1, 0);
            if (!beside) {  // the word's last bit: the sine's element
                TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, word);
                TTI_SFPSHFT(31, 0, 2, 1);
                TTI_SFPSETCC(0, 2, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
                TTI_SFPMOV(0, 0, 1, 0);
                TTI_SFPENCC(3, 0, 0, 10);
            }
            TT_SFPLOADI(2, sfpi::SFPLOADI_MOD0_USHORT, end.half);
            TTI_SFPIADD(0, 2, 1, kSame);
            TT_SFPSTORE(1, end.format, ADDR_MOD_7, at);
            if (beside) {
                TTI_SFPIADD(0, 2, 0, kSame);
                TT_SFPSTORE(0, end.format, ADDR_MOD_7, at + kRows);
            }
        });
    }

    // ---- the steps ----

// As in ops.hpp.
#define NN_ONE(V, ...)                                      \
    one<V>(dst, a, [](V x) __attribute__((always_inline)) { \
        return __VA_ARGS__;                                 \
    });                                                     \
    break

    // The steps rare_step names; of a normal number what comes after its words.
    inline void run_rare(const MapStep& step, const uint32_t* scalars) {
        const uint32_t dst = step.dst * kVectors, spare = step.c * kVectors;
        if (step.code == kDrawNormal) {
            const uint32_t* const drawn = scalars + step.a;
            const bool beside = pairs_beside(drawn);
            if (drawn[kHalves]) {
                short_radius(dst, beside);
                short_turn(dst, spare, beside, step.halves);
            } else {
                box_muller(dst, spare, beside ? 2 : 1);
            }
            return;
        }
        const Operand a(step.a, scalars), b(step.b, scalars);
        switch (step.code) {
            case kRemF:
                sfpi::vConstFloatPrgm0 = 2.0f;
                remainder<true>(dst, a, b);
                break;
            case kFmodF:
                sfpi::vConstFloatPrgm0 = 2.0f;
                remainder<false>(dst, a, b);
                break;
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
            case kPow:
                power(dst, a, b, spare);
                break;
            case kAtan2:
                sfpi::vConstFloatPrgm0 = 2.0f;
                each([&]() __attribute__((always_inline)) {
                    const vFloat r = angle(get<vFloat>(a), get<vFloat>(b));
                    store(dst, sfpi::copysgn(r, get<vFloat>(a)));
                });
                break;
            case kExp2:
                lib::exp2_init<false, true>();
                NN_ONE(vFloat, lib::_sfpu_exp2_fp32_accurate_(x));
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
            case kSinh:
                lib::sinh_init<false, true>();
                NN_ONE(vFloat, lib::_sfpu_sinh_<true>(x));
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
        }
    }

#undef NN_ONE

}  // namespace nn

#endif
