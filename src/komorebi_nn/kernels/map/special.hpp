// The map's functions that special_step (codes.h) names: an overlay of math's
// (special.cpp) beside that of the other rare ones, which it would make too large.
#pragma once

#include "functions.hpp"

#if defined(TRISC_MATH)

namespace nn {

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

    inline void run_special(const MapStep& step, const uint32_t* scalars) {
        const uint32_t dst = step.dst * kVectors, spare = step.c * kVectors;
        const Operand a(step.a, scalars);
        switch (step.code) {
            case kErfinv:
                erfinv(dst, a, spare);
                break;
            case kLgamma:
                lgamma(dst, a, spare);
                break;
            case kDigamma:
                digamma(dst, a, spare);
                break;
        }
    }

}  // namespace nn

#endif
