// Special functions, Fourier transforms and distances.
#include <ATen/ExpandUtils.h>

#include <tuple>
#include <utility>
#include <vector>

#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;

        // ---- Bessel functions of order 0 and 1 ----

        Value polynomial(Value t, std::initializer_list<double> from_highest) {
            Value r = t * 0.0;
            for (double c : from_highest) {
                r = r * t + c;
            }
            return r;
        }

        // exp(-|x|) I0(x), by Abramowitz and Stegun 9.8.1 and 9.8.2: 2e-7 relative.
        Value i0e(Value x) {
            const Value a = abs(x), t = (a / 3.75) * (a / 3.75), u = 3.75 / a;
            const Value low = polynomial(
                t,
                {
                    0.0045813,
                    0.0360768,
                    0.2659732,
                    1.2067492,
                    3.0899424,
                    3.5156229,
                    1.0
                }
            ) *
                exp(-a);
            const Value high = polynomial(
                u,
                {
                    0.00392377,
                    -0.01647633,
                    0.02635537,
                    -0.02057706,
                    0.00916281,
                    -0.00157565,
                    0.00225319,
                    0.01328592,
                    0.39894228
                }
            ) *
                rsqrt(a);
            return where(a < 3.75, low, high);
        }

        // exp(-|x|) I1(x), by 9.8.3 and 9.8.4.
        Value i1e(Value x) {
            const Value a = abs(x), t = (a / 3.75) * (a / 3.75), u = 3.75 / a;
            const Value low = a *
                polynomial(t,
                           {0.00032411,
                            0.00301532,
                            0.02658733,
                            0.15084934,
                            0.51498869,
                            0.87890594,
                            0.5}) *
                exp(-a);
            const Value high = polynomial(
                u,
                {
                    -0.00420059,
                    0.01787654,
                    -0.02895312,
                    0.02282967,
                    -0.01031555,
                    0.00163801,
                    -0.00362018,
                    -0.03988024,
                    0.39894228
                }
            ) *
                rsqrt(a);
            const Value r = where(a < 3.75, low, high);
            return where(x < 0, -r, r);
        }

        void real(torch::Library& m, const char* name, Value (*fn)(Value)) {
            op(m, name, [fn](const T& x, T& out) -> T& {
                fit(out, x.sizes());
                Map map(out);
                map.to(out, fn(map.f(x)));
                map.run();
                return out;
            });
        }

        // Hurwitz zeta(s, q) for s > 1: terms until q + k is 8 or more, then Euler and
        // Maclaurin's correction. A q below 0 needs a whole s, and more terms.
        T zeta(const T& exponent, const T& start) {
            const auto sizes = at::infer_size(exponent.sizes(), start.sizes());
            const double low = start.numel() ? start.min().item<double>() : 0;
            const int count = (
                low < 0 ? 8 + static_cast<int>(std::min(-low + 1, 1e3)) : 8
            );
            T sum = at::zeros(sizes, exponent.options().dtype(at::kFloat));
            for (int first = 0; first < count; first += 8) {
                Map terms(sum);
                const Value power = -terms.f(exponent), from = terms.f(start);
                Value more = terms.f(sum);
                for (int k = first; k < std::min(first + 8, count); ++k) {
                    more = more + pow(from + k, power);
                }
                terms.to(sum, more);
                terms.run();
            }
            Map m(sizes);
            const Value s = m.f(exponent);
            const Value q = m.f(start);
            const Value a = q + count;
            const Value r = 1.0 / (a * a);
            Value rest = 1.0 - (s + 3.0) * (s + 4.0) * r / 42.0;
            rest = 1.0 - rest * (s + 1.0) * (s + 2.0) * r / 60.0;
            rest = a / (s - 1.0) + 0.5 + rest * s / (a * 12.0);
            const Value all = m.f(sum) + pow(a, -s) * rest;
            const T value = (
                m.result(
                    at::kFloat, where(s == 1, INFINITY, where((s < 1) | (a <= 0), NAN, all))
                )
            );
            Map poles(sizes);
            const Value p = poles.f(exponent), at = poles.f(start), v = poles.f(value);
            const Value pole = (p > 1) & (at <= 0) & (at == floor(at));
            const Value none = (p > 1) & (at < 0) & (p != floor(p));
            return poles.result(at::kFloat, where(pole, INFINITY, where(none, NAN, v)));
        }

        T& zeta_out(const T& x, const T& q, T& out) {
            fit(out, at::infer_size(x.sizes(), q.sizes()));
            return out.copy_(zeta(x, q));
        }

        T& polygamma_out(int64_t n, const T& x, T& out) {
            TORCH_CHECK(n >= 0, "polygamma(n, x) does not support negative n.");
            if (n == 0) {
                return at::digamma_out(out, x);
            }
            fit(out, x.sizes());
            const T order = at::full(
                {}, static_cast<double>(n) + 1, x.options().dtype(at::kFloat)
            );
            if (n > 1) {
                const double factorial = std::tgamma(static_cast<double>(n) + 1);
                return out.copy_(zeta(order, x) * (n % 2 ? factorial : -factorial));
            }
            // Below a half by reflection.
            Map flip(x.sizes());
            const Value v = flip.f(x);
            const T z = (
                zeta(order, flip.result(at::kFloat, where(v < 0.5, 1.0 - v, v)))
            );
            Map m(out);
            const Value u = m.f(x), root = sin((u - floor(u)) * M_PI);
            m.to(out, where(u < 0.5, (M_PI * M_PI) / (root * root) - m.f(z), m.f(z)));
            m.run();
            return out;
        }

        T& mvlgamma_out(const T& x, int64_t p, T& out) {
            fit(out, x.sizes(), at::kFloat);
            const auto d = static_cast<double>(p);
            T sum = at::full_like(x, d * (d - 1) / 4 * std::log(M_PI), at::kFloat);
            for (int64_t k = 0; k < p; ++k) {
                sum = sum + at::lgamma(x.to(at::kFloat) - static_cast<double>(k) / 2);
            }
            return out.copy_(sum);
        }

        std::tuple<T&, T&> frexp_out(const T& x, T& mantissa, T& exponent) {
            fit(mantissa, x.sizes(), x.scalar_type());
            fit(exponent, x.sizes());
            Map m(x.sizes());
            const Value v = m.f(x), bits = bits_i(v);
            const Value none = (v == 0) | ((v - v) != 0);
            const Value e = where(none, 0, ((bits >> 23) & 255) - 126);
            m.to(mantissa, where(none, v, bits_f((bits & -2139095041.0) | 1056964608)));
            m.to(exponent, e);
            m.run();
            return {mantissa, exponent};
        }

        T& cross_out(const T& a, const T& b, int64_t dim, T& out) {
            fit(out, at::infer_size(a.sizes(), b.sizes()));
            const T u = a.expand_as(out), v = b.expand_as(out);
            const auto at = [&](const T& t, int64_t k) {
                return t.select(dim, k);
            };
            Map m(at(out, 0).sizes());
            Value x[3], y[3];
            for (int k = 0; k < 3; ++k) {
                x[k] = m(at(u, k));
                y[k] = m(at(v, k));
            }
            const T r = blank(out.sizes(), out.scalar_type());
            for (int k = 0; k < 3; ++k) {
                const int i = (k + 1) % 3, j = (k + 2) % 3;
                m.to(at(r, k), x[i] * y[j] - x[j] * y[i]);
            }
            m.run();
            return out.copy_(r);
        }

        // ---- a weight as a direction and a length ----

        T length_but(const T& v, int64_t dim) {
            std::vector<int64_t> others;
            for (int64_t i = 0; i < v.dim(); ++i) {
                if (i != dim) {
                    others.push_back(i);
                }
            }
            return at::linalg_vector_norm(v, 2, others, true, at::kFloat);
        }

        std::tuple<T, T> weight_norm(const T& v, const T& g, int64_t dim) {
            const T n = length_but(v, dim);
            Map m(v.sizes());
            return {m.result(v.scalar_type(), m.f(v) * m.f(g) / m.f(n)), n};
        }

        std::tuple<T, T> weight_norm_backward(
            const T& grad, const T& v, const T& g, const T& norms, int64_t dim
        ) {
            const T n = norms.to(at::kFloat);
            std::vector<int64_t> others;
            for (int64_t i = 0; i < v.dim(); ++i) {
                if (i != dim) {
                    others.push_back(i);
                }
            }
            Map p(v.sizes());
            const T along = (
                p.result(at::kFloat, p.f(grad) * p.f(v)).sum(others, true) / n
            );
            Map m(v.sizes());
            const Value d = (
                (m.f(grad) - m.f(v) * m.f(along) / m.f(n)) * m.f(g) / m.f(n)
            );
            return {m.result(v.scalar_type(), d), along.to(g.scalar_type())};
        }

        // ---- Fourier transforms: a product with the matrix of the transform ----

        // cos and sin of 2 pi j k / n, [from, to] each.
        std::pair<T, T> waves(int64_t n, int64_t from, int64_t to, const T& like) {
            const T c = at::empty({from, to}, at::kFloat),
                    s = at::empty({from, to}, at::kFloat);
            // j k goes round: there are n of them, and libm takes 20 ns for each.
            std::vector<std::pair<float, float>> round(n);
            for (int64_t i = 0; i < n; ++i) {
                const double a = (
                    2 * M_PI * static_cast<double>(i) / static_cast<double>(n)
                );
                round[i] = {
                    static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))
                };
            }
            float *cosines = c.data_ptr<float>(), *sines = s.data_ptr<float>();
            for (int64_t j = 0; j < from; ++j) {
                int64_t at = 0;
                for (int64_t k = 0; k < to; ++k) {
                    std::tie(*cosines++, *sines++) = round[at];
                    at += j % n;
                    at -= at >= n ? n : 0;
                }
            }
            return {c.to(like.device()), s.to(like.device())};
        }

        // 0: as it is; 1: over sqrt(n); 2: over n.
        double normalising(int64_t mode, int64_t n) {
            const auto size = static_cast<double>(n);
            return mode == 0 ? 1 : mode == 1 ? 1 / std::sqrt(size) : 1 / size;
        }

        T part(const T& x, int64_t k) {
            return at::view_as_real(x.resolve_conj()).select(-1, k);
        }

        T c2c(const T& x, Ints dim, int64_t mode, bool forward) {
            T re = part(x, 0), im = part(x, 1);
            double by = 1;
            for (int64_t d : dim) {
                const int64_t n = x.size(d);
                const auto [c, s] = waves(n, n, n, x);
                const T a = re.transpose(d, -1), b = im.transpose(d, -1);
                // (a + i b)(c -+ i s)
                const T sign_s = forward ? s : -s;
                re = (at::matmul(a, c) + at::matmul(b, sign_s)).transpose(d, -1);
                im = (at::matmul(b, c) - at::matmul(a, sign_s)).transpose(d, -1);
                by *= normalising(mode, n);
            }
            return at::complex(re * by, im * by);
        }

        T r2c(const T& x, Ints dim, int64_t mode, bool onesided) {
            const int64_t last = dim.back(), n = x.size(last);
            const auto [c, s] = waves(n, n, onesided ? n / 2 + 1 : n, x);
            const T a = x.to(at::kFloat).transpose(last, -1);
            const double by = normalising(mode, n);
            const T out = (
                at::complex(
                    (at::matmul(a, c) * by).transpose(last, -1),
                    (at::matmul(a, s) * -by).transpose(last, -1)
                )
            );
            return (
                dim.size() > 1
                    ? c2c(out, dim.slice(0, dim.size() - 1), mode, true)
                    : out
            );
        }

        T c2r(const T& x, Ints dim, int64_t mode, int64_t n) {
            const int64_t last = dim.back();
            const T in = (
                dim.size() > 1 ? c2c(x, dim.slice(0, dim.size() - 1), mode, false) : x
            );
            const int64_t half = n / 2 + 1;
            const auto [c, s] = waves(n, half, n, x);
            // The half not given is the conjugate of this one: all but its ends twice.
            const T twice = at::full({half, 1}, 2.0, c.options());
            twice[0].fill_(1);
            if (n % 2 == 0) {
                twice[half - 1].fill_(1);
            }
            const T a = part(in, 0).narrow(last, 0, half).transpose(last, -1);
            const T b = part(in, 1).narrow(last, 0, half).transpose(last, -1);
            const T sum = at::matmul(a, c * twice) - at::matmul(b, s * twice);
            return (sum * normalising(mode, n)).transpose(last, -1).contiguous();
        }

        // ---- distances: composed, autograd goes through their parts ----

        T distance(const T& difference, double p) {
            const T d = difference.abs();
            if (p == 0) {
                const T count = d.ne(0).to(d.scalar_type()).sum(-1);
                if (!d.requires_grad()) {
                    return count;
                }
                const T all = at::ones({}, d.options().dtype(at::kBool));
                return count + d.sum(-1).masked_fill(all, 0);  // its gradient is 0
            }
            if (p == 1) {
                return d.sum(-1);
            }
            if (std::isinf(p)) {
                return at::amax(d, -1);
            }
            // The gradient at 0 is 0, as torch's.
            const T s = p == 2 ? (difference * difference).sum(-1) : d.pow(p).sum(-1);
            const T zero = s == 0;
            const T r = s.masked_fill(zero, 1).pow(1 / p);
            return r.masked_fill(zero, 0);
        }

        T cdist(const T& a, const T& b, double p, std::optional<int64_t>) {
            TORCH_CHECK(
                a.size(-1) == b.size(-1),
                "X1 and X2 must have the same number of columns. X1: ",
                a.size(-1),
                " X2: ",
                b.size(-1)
            );
            return distance(a.unsqueeze(-2) - b.unsqueeze(-3), p);
        }

        T pdist(const T& x, double p) {
            const T at = at::triu_indices(x.size(0), x.size(0), 1).to(x.device());
            return distance(x.index_select(0, at[0]) - x.index_select(0, at[1]), p);
        }

    }  // namespace

    KNN_OPS(m) {
        real(m, "special_i0e.out", i0e);
        real(m, "special_i1e.out", i1e);
        real(m, "special_modified_bessel_i0.out", [](Value x) {
            return i0e(x) * exp(abs(x));
        });
        real(m, "special_modified_bessel_i1.out", [](Value x) {
            return i1e(x) * exp(abs(x));
        });
        real(m, "i0.out", [](Value x) {
            return i0e(x) * exp(abs(x));
        });
        real(m, "special_i1.out", [](Value x) {
            return i1e(x) * exp(abs(x));
        });
        op(m, "special_zeta.out", &zeta_out);
        op(m, "polygamma.out", &polygamma_out);
        op(m, "mvlgamma.out", &mvlgamma_out);
        op(m, "frexp.Tensor_out", &frexp_out);
        op(m, "linalg_cross.out", &cross_out);
        op(m, "_weight_norm_interface", &weight_norm);
        op(m, "_weight_norm_interface_backward", &weight_norm_backward);
        op(m, "_fft_c2c", &c2c);
        op_out(m, "_fft_c2c.out", &c2c);
        op_out(m, "_fft_r2c.out", &r2c);
        op_out(m, "_fft_c2r.out", &c2r);
        op(m, "_fft_r2c", &r2c);
        op(m, "_fft_c2r", &c2r);
    }

    KNN_COMPOSED(m) {
        op(m, "_cdist_forward", &cdist);
        op(m, "_pdist_forward", &pdist);
    }

}  // namespace knn::face
