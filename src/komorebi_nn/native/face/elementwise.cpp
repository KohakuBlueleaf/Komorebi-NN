// Elementwise operators: each one expression, for its out= form; torch makes the
// functional and the in-place form from it.
#include <ATen/ExpandUtils.h>

#include "face/op.hpp"
#include "face/values.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using S = at::Scalar;
        using Fn1 = Value (*)(Value);
        using Fn2 = Value (*)(Value, Value);

        // ---- one input ----

        // A function of the reals; integers are computed as fp32. `half`: its short
        // form.
        void real(torch::Library& m, const char* name, Fn1 fn, Fn1 half = nullptr) {
            op(m, name, [fn, half](const T& self, T& out) -> T& {
                fit(out, self.sizes());
                Map map(out);
                const bool shorter = half && shortens(self, out);
                map.to(out, (shorter ? half : fn)(map.f(self)));
                map.run();
                return out;
            });
        }

        // A function that keeps the input's kind.
        void own(torch::Library& m, const char* name, Fn1 fn) {
            op(m, name, [fn](const T& self, T& out) -> T& {
                fit(out, self.sizes());
                Map map(out);
                map.to(out, fn(map(self)));
                map.run();
                return out;
            });
        }

        Value unless_integer(Value x, Fn1 fn) {
            return x.kind == Kind::i ? x : fn(x);
        }

        using Fn1c = std::pair<Value, Value> (*)(Value, Value);

        // `fn` of real tensors, `half` its short form, `cfn` of complex ones.
        void both(
            torch::Library& m, const char* name, Fn1 fn, Fn1c cfn, Fn1 half = nullptr
        ) {
            const bool real = std::string_view(name) == "abs.out";
            op(m, name, [fn, cfn, half, real](const T& self, T& out) -> T& {
                const auto type = self.scalar_type();
                fit(out, self.sizes(), real ? c10::toRealValueType(type) : type);
                Map map(out);
                if (self.is_complex()) {
                    const auto [re, im] = map.pair(self);
                    const auto [a, b] = cfn(re, im);
                    map.to(out, a, b);
                } else {
                    const bool shorter = half && shortens(self, out);
                    map.to(out, (shorter ? half : fn)(map(self)));
                }
                map.run();
                return out;
            });
        }

        T& nan_to_num_out(
            const T& self,
            std::optional<double> nan,
            std::optional<double> pos,
            std::optional<double> neg,
            T& out
        ) {
            fit(out, self.sizes(), self.scalar_type());
            Map m(out);
            Value x = m(self);
            if (x.kind == Kind::f) {
                const bool narrow = held_as(self.scalar_type()) == DType::bf16;
                const double most = narrow ? 0x1.fep127 : 0x1.fffffep127;
                x = where(x == INFINITY, pos.value_or(most), x);
                x = where(x == -INFINITY, neg.value_or(-most), x);
                x = where(x != x, nan.value_or(0), x);
            }
            m.to(out, x);
            m.run();
            return out;
        }

        T& round_decimals_out(const T& self, int64_t decimals, T& out) {
            fit(out, self.sizes());
            const double ten = std::pow(10.0, static_cast<double>(std::abs(decimals)));
            Map m(out);
            const Value x = m(self);
            m.to(
                out,
                x.kind == Kind::i
                    ? x
                    : decimals < 0
                        ? round(x / ten) * ten
                        : round(x * ten) / ten
            );
            m.run();
            return out;
        }

        T& logit_out(const T& self, std::optional<double> eps, T& out) {
            fit(out, self.sizes(), at::kFloat);
            Map m(out);
            Value x = m.f(self);
            x = eps ? where(x < *eps, *eps, min(x, 1 - *eps)) : x;
            m.to(out, log(x / (1.0 - x)));
            m.run();
            return out;
        }

        T logit(const T& self, std::optional<double> eps) {
            T out = (
                blank(
                    self.sizes(),
                    c10::typeMetaToScalarType(
                        c10::isIntegralType(self.scalar_type(), true)
                            ? at::get_default_dtype()
                            : self.dtype()
                    )
                )
            );
            return logit_out(self, eps, out);
        }

        T& logit_(T& self, std::optional<double> eps) {
            return logit_out(self, eps, self);
        }

        T isnan(const T& self) {
            Map m(self.sizes());
            if (self.is_complex()) {
                const auto [re, im] = m.pair(self);
                return m.result(at::kBool, (re != re) | (im != im));
            }
            const Value x = m(self);
            return m.result(at::kBool, x.kind == Kind::f ? x != x : m.i(0));
        }

        T relu(const T& self) {
            Map m(self.sizes());
            const Value x = m(self);
            return m.result(self.scalar_type(), max(x, 0));
        }

        T& relu_(T& self) {
            Map m(self);
            m.to(self, max(m(self), 0));
            m.run();
            return self;
        }

        T angle_of(const T& self) {
            const bool complex = self.is_complex();
            const auto dtype = (
                complex
                    ? at::kFloat
                    : c10::isIntegralType(self.scalar_type(), true)
                        ? c10::typeMetaToScalarType(at::get_default_dtype())
                        : self.scalar_type()
            );
            Map m(self.sizes());
            if (complex) {
                const auto [re, im] = m.pair(self);
                return m.result(dtype, atan2(im, re));
            }
            const Value x = m.f(self);
            return m.result(dtype, where(x != x, x, where(x < 0, m.f(M_PI), m.f(0.0))));
        }

        T& angle_out(const T& self, T& out) {
            fit(out, self.sizes(), at::kFloat);
            settle(out, cast(angle_of(self), DType::fp32));
            return out;
        }

        // ---- two inputs ----

        // A result computed as `common`: before it is stored in another dtype it is
        // wrapped to that one's width.
        Value computed(Value v, at::ScalarType common, const T& out) {
            const auto type = out.scalar_type();
            if (
                type == common || type == at::kBool ||
                !c10::isIntegralType(common, true)
            ) {
                return v;
            }
            return common == at::kByte ? to_i(v) & 255 : stored(v, common);
        }

        // Of the promoted dtype of both; `flt`: as reals whatever they are.
        T& binary(const T& self, const T& other, T& out, Fn2 fn, bool flt) {
            fit(out, at::infer_size(self.sizes(), other.sizes()));
            const auto common = at::result_type(self, other);
            Map m(out);
            const Value a = flt ? m.f(self) : m.as(self, common);
            const Value b = flt ? m.f(other) : m.as(other, common);
            m.to(out, flt ? fn(a, b) : computed(fn(a, b), common, out));
            m.run();
            return out;
        }

        // 1 or -1 for an integer above or below all that 32 bits hold, else 0.
        int beyond(const S& s, at::ScalarType common) {
            if (!c10::isIntegralType(common, true)) {
                return 0;
            }
            const int64_t v = s.toLong();
            return (
                (v > std::numeric_limits<int32_t>::max()) -
                (v < std::numeric_limits<int32_t>::min())
            );
        }

        int beyond(const T& t, at::ScalarType common) {
            return t.is_cpu() && t.dim() == 0 ? beyond(t.item(), common) : 0;
        }

        Value bound(Map& m, const S& s, at::ScalarType common) {
            return m.number(s, common);
        }

        Value bound(Map& m, const T& t, at::ScalarType common) {
            return m.as(t, common);
        }

        // max(x, b), min(x, b): a bound beyond 32 bits that cuts nothing is dropped.
        template <class B>
        Value at_least(Map& m, Value x, const B& b, at::ScalarType common) {
            return beyond(b, common) < 0 ? x : max(x, bound(m, b, common));
        }

        template <class B>
        Value at_most(Map& m, Value x, const B& b, at::ScalarType common) {
            return beyond(b, common) > 0 ? x : min(x, bound(m, b, common));
        }

        void pairwise(torch::Library& m, const char* name, Fn2 fn) {
            op(m, name, [fn](const T& self, const T& other, T& out) -> T& {
                return binary(self, other, out, fn, false);
            });
        }

        void real2(torch::Library& m, const char* name, Fn2 fn) {
            op(m, name, [fn](const T& self, const T& other, T& out) -> T& {
                return binary(self, other, out, fn, true);
            });
        }

        // A comparison: `name`.Tensor_out and .Scalar_out. With an integer beyond 32
        // bits it is that of 0 with 1 or -1 for every element.
        void compare(
            torch::Library& m, const char* tensor, const char* scalar, Fn2 fn
        ) {
            op(m, tensor, [fn](const T& self, const T& other, T& out) -> T& {
                if (self.is_complex() || other.is_complex()) {
                    fit(out, at::infer_size(self.sizes(), other.sizes()));
                    Map map(out);
                    const auto [a, b] = map.pair(self);
                    const auto [c, d] = map.pair(other);
                    // Only equality reaches complex numbers.
                    map.to(out, fn((a == c) & (b == d), map.i(1)));
                    map.run();
                    return out;
                }
                const auto common = at::result_type(self, other);
                const int a = beyond(self, common), b = beyond(other, common);
                if (a || b) {
                    fit(out, at::infer_size(self.sizes(), other.sizes()));
                    Map map(out);
                    map.to(out, fn(map.i(a), map.i(b)));
                    map.run();
                    return out;
                }
                return binary(self, other, out, fn, false);
            });
            op(m, scalar, [fn](const T& self, const S& other, T& out) -> T& {
                fit(out, self.sizes());
                const auto common = at::result_type(self, other);
                Map map(out);
                const int b = beyond(other, common);
                map.to(
                    out,
                    b
                        ? fn(map.i(0), map.i(b))
                        : fn(map.as(self, common), map.number(other, common))
                );
                map.run();
                return out;
            });
        }

        T& add_scaled(
            const T& self, const T& other, const S& alpha, T& out, double sign
        ) {
            fit(out, at::infer_size(self.sizes(), other.sizes()));
            const auto sum = [&](Value a, Value b) {
                b = alpha.equal(1) ? b : b * alpha.toDouble();
                return sign < 0 ? a - b : a + b;
            };
            if (!alpha.isComplex() && on_terms(out, self, &other, sum)) {
                return out;
            }
            Map m(out);
            if (alpha.isComplex()) {
                return add_scaled(self, other.mul(alpha), 1, out, sign);
            }
            if (out.is_complex()) {
                const auto [a, b] = m.pair(self);
                const auto [c, d] = m.pair(other);
                const double k = sign * alpha.toDouble();
                m.to(out, a + c * k, b + d * k);
                m.run();
                return out;
            }
            const auto common = at::result_type(self, other);
            const Value a = m.as(self, common);
            Value b = m.as(other, common);
            if (!alpha.equal(1)) {
                b = b * m.number(alpha, common);
            }
            m.to(out, computed(sign < 0 ? a - b : a + b, common, out));
            m.run();
            return out;
        }

        T& add_out(const T& self, const T& other, const S& alpha, T& out) {
            return add_scaled(self, other, alpha, out, 1);
        }

        T& sub_out(const T& self, const T& other, const S& alpha, T& out) {
            return add_scaled(self, other, alpha, out, -1);
        }

        T rsub(const T& self, const T& other, const S& alpha) {
            return at::sub(other, self, alpha);
        }

        // out = `t` scaled by a number, on its terms where it is open.
        bool scaled(const T& t, const T& by, T& out, bool divides) {
            if (t.is_cpu() || !Bridge::is_open(storage_of(t).lies().base)) {
                return false;
            }
            const auto n = number(by);
            if (!n || n->isComplex()) {
                return false;
            }
            fit(out, t.sizes());
            return on_terms(out, t, nullptr, [&](Value v, Value) {
                return divides ? v / n->toDouble() : v * n->toDouble();
            });
        }

        T& mul_out(const T& self, const T& other, T& out) {
            if (scaled(self, other, out, false) || scaled(other, self, out, false)) {
                return out;
            }
            if (!out.is_complex()) {
                return binary(
                    self,
                    other,
                    out,
                    [](Value a, Value b) {
                        return a * b;
                    },
                    false
                );
            }
            fit(out, at::infer_size(self.sizes(), other.sizes()));
            Map m(out);
            const auto [a, b] = m.pair(self);
            const auto [c, d] = m.pair(other);
            m.to(out, a * c - b * d, a * d + b * c);
            m.run();
            return out;
        }

        T& div_out(const T& self, const T& other, T& out) {
            if (scaled(self, other, out, true)) {
                return out;
            }
            if (
                other.is_cpu() && other.dim() == 0 && other.item().equal(1) &&
                out.scalar_type() == self.scalar_type()
            ) {
                fit(out, self.sizes());
                return out.copy_(self);  // shares memory until one is written
            }
            if (!out.is_complex()) {
                return binary(
                    self,
                    other,
                    out,
                    [](Value a, Value b) {
                        return a / b;
                    },
                    true
                );
            }
            fit(out, at::infer_size(self.sizes(), other.sizes()));
            Map m(out);
            const auto [a, b] = m.pair(self);
            const auto [c, d] = m.pair(other);
            // Smith's way: by the larger part of the divisor, so nothing overflows.
            const Value flip = abs(c) < abs(d);
            const Value big = where(flip, d, c), small = where(flip, c, d);
            const Value r = small / big, den = big + small * r;
            m.to(
                out,
                where(flip, a * r + b, a + b * r) / den,
                where(flip, b * r - a, b - a * r) / den
            );
            m.run();
            return out;
        }

        // Integer division towards minus infinity.
        Value floor_div(Value a, Value b) {
            if (a.kind == Kind::f) {
                // From the remainder, as torch: the quotient of the exact multiple.
                const Value q = round((a - rem(a, b)) / b);
                return where(b == 0, a / b, q);
            }
            return idiv(a - rem(a, b), b);
        }

        Value trunc_div(Value a, Value b) {
            return a.kind == Kind::f ? trunc(a / b) : idiv(a, b);
        }

        void no_zero(const T& self, const T& other) {
            const auto n = number(other);
            if (
                n && n->isIntegral(true) && n->toLong() == 0 &&
                c10::isIntegralType(at::result_type(self, other), true)
            ) {
                TORCH_CHECK(false, "ZeroDivisionError");
            }
        }

        T& div_mode_out(
            const T& self, const T& other, std::optional<std::string_view> mode, T& out
        ) {
            if (!mode) {
                return div_out(self, other, out);
            }
            no_zero(self, other);
            return (
                binary(
                    self, other, out, *mode == "floor" ? floor_div : trunc_div, false
                )
            );
        }

        T& floor_divide_out(const T& self, const T& other, T& out) {
            const auto sizes = at::infer_size(self.sizes(), other.sizes());
            fit(out, sizes, at::result_type(self, other));
            return div_mode_out(self, other, "floor", out);
        }

        T floor_divide(const T& self, const T& other) {
            return at::div(self, other, "floor");
        }

        T& floor_divide_(T& self, const T& other) {
            return div_mode_out(self, other, "floor", self);
        }

        T& remainder_out(const T& self, const T& other, T& out) {
            no_zero(self, other);
            return binary(self, other, out, rem, false);
        }

        T remainder_scalar(const S& self, const T& other) {
            return (
                at::remainder(
                    at::scalar_tensor(self, at::dtype(at::result_type(self, other))),
                    other
                )
            );
        }

        // Integer powers of integers by squaring; reals by pow, small whole powers by
        // products, which are exact where the result is.
        Value power(Map& m, Value x, const S& exponent) {
            if (x.kind == Kind::i) {
                int64_t n = exponent.toLong();
                TORCH_CHECK(
                    n >= 0, "Integers to negative integer powers are not allowed."
                );
                Value r = m.i(1);
                bool any = false;
                for (; n; n >>= 1) {
                    if (n & 1) {
                        r = any ? r * x : x;
                        any = true;
                    }
                    if (n > 1) {
                        x = x * x;
                    }
                }
                return r;
            }
            const double p = exponent.toDouble();
            return (
                p == 0
                    ? m.f(1.0)
                    : p == 1
                        ? x
                        : p == 2
                            ? x * x
                            : p == 3
                                ? x * x * x
                                : p == .5
                                    ? sqrt(x)
                                    : p == -1
                                        ? recip(x)
                                        : p == -2
                                            ? recip(x * x)
                                            : p == -.5
                                                ? rsqrt(x)
                                                : pow(x, p)
            );
        }

        T& pow_scalar_out(const T& self, const S& exponent, T& out) {
            fit(out, self.sizes());
            Map m(out);
            m.to(out, power(m, m.as(self, at::result_type(self, exponent)), exponent));
            m.run();
            return out;
        }

        T& pow_out(const T& self, const T& exponent, T& out) {
            return binary(
                self,
                exponent,
                out,
                [](Value a, Value b) {
                    if (a.kind == Kind::f) {
                        return pow(a, b);
                    }
                    // 31 bits of exponent; a negative one gives 0 but for 1 and -1.
                    Value r = where(b & 1, a, a.expr->scalar(1, Kind::i)), x = a;
                    for (int k = 1; k < 8; ++k) {
                        x = x * x;
                        r = where((b >> k) & 1, r * x, r);
                    }
                    const Value unit = where(a == -1, 1 - ((b & 1) << 1), to_i(a == 1));
                    return where(b < 0, unit, r);
                },
                false
            );
        }

        T& pow_base_out(const S& self, const T& exponent, T& out) {
            const auto base = (
                at::scalar_tensor(self, at::dtype(at::result_type(self, exponent)))
            );
            fit(out, exponent.sizes(), base.scalar_type());
            return pow_out(base, exponent, out);
        }

        T& logical(const T& self, const T& other, T& out, Fn2 fn) {
            fit(out, at::infer_size(self.sizes(), other.sizes()));
            Map m(out);
            auto truth = [](Value v) {
                return v.truth ? v : v != 0;
            };
            m.to(out, fn(truth(m(self)), truth(m(other))));
            m.run();
            return out;
        }

        void logical(torch::Library& m, const char* name, Fn2 fn) {
            op(m, name, [fn](const T& self, const T& other, T& out) -> T& {
                return logical(self, other, out, fn);
            });
        }

        // ---- shifts of the old operators ----

        T shift(const T& self, const T& other, bool left) {
            return (
                left
                    ? at::bitwise_left_shift(self, other)
                    : at::bitwise_right_shift(self, other)
            );
        }

        // ---- three inputs ----

        T& where_out(const T& cond, const T& self, const T& other, T& out) {
            for (const T& t : {self, other}) {
                if (const auto n = number(t)) {
                    check_holds(at::result_type(self, other), *n);
                }
            }
            fit(
                out,
                at::infer_size(
                    cond.sizes(), at::infer_size(self.sizes(), other.sizes())
                ),
                at::result_type(self, other)
            );
            const auto common = out.scalar_type();
            Map m(out);
            if (out.is_complex()) {
                const Value c = m(cond);
                const auto [a, b] = m.pair(self);
                const auto [d, e] = m.pair(other);
                m.to(out, where(c, a, d), where(c, b, e));
            } else {
                m.to(out, where(m(cond), m.as(self, common), m.as(other, common)));
            }
            m.run();
            return out;
        }

        T where_self(const T& cond, const T& self, const T& other) {
            const auto sizes = (
                at::infer_size(
                    cond.sizes(), at::infer_size(self.sizes(), other.sizes())
                )
            );
            T out = blank(sizes, at::result_type(self, other));
            return where_out(cond, self, other, out);
        }

        T& addc(
            const T& self, const T& a, const T& b, const S& value, T& out, bool divide
        ) {
            fit(
                out, at::infer_size(self.sizes(), at::infer_size(a.sizes(), b.sizes()))
            );
            const auto common = out.scalar_type();
            Map m(out);
            const Value x = m.as(self, common);
            const Value y = m.as(a, common);
            const Value z = m.as(b, common);
            const Value v = divide ? y / z : y * z;
            m.to(out, x + (value.equal(1) ? v : v * m.number(value, common)));
            m.run();
            return out;
        }

        T& addcmul_out(const T& self, const T& a, const T& b, const S& value, T& out) {
            return addc(self, a, b, value, out, false);
        }

        T& addcdiv_out(const T& self, const T& a, const T& b, const S& value, T& out) {
            return addc(self, a, b, value, out, true);
        }

        // torch's form: from the end when the weight is at least a half.
        Value lerp(Value a, Value b, Value w) {
            return where(abs(w) < 0.5, a + w * (b - a), b - (b - a) * (1.0 - w));
        }

        T& lerp_scalar_out(const T& self, const T& end, const S& weight, T& out) {
            fit(out, at::infer_size(self.sizes(), end.sizes()));
            Map m(out);
            const Value a = m.f(self), b = m.f(end);
            const double w = weight.toDouble();
            m.to(out, std::abs(w) < 0.5 ? a + (b - a) * w : b - (b - a) * (1 - w));
            m.run();
            return out;
        }

        T& lerp_out(const T& self, const T& end, const T& weight, T& out) {
            fit(
                out,
                at::infer_size(
                    self.sizes(), at::infer_size(end.sizes(), weight.sizes())
                )
            );
            Map m(out);
            m.to(out, lerp(m.f(self), m.f(end), m.f(weight)));
            m.run();
            return out;
        }

        T& clamp_out(
            const T& self,
            const std::optional<S>& lo,
            const std::optional<S>& hi,
            T& out
        ) {
            fit(out, self.sizes());
            const auto common = out.scalar_type();
            Map m(out);
            Value x = m.as(self, common);
            // A NaN bound makes everything NaN, as torch.
            x = lo ? at_least(m, x, *lo, common) : x;
            x = hi ? at_most(m, x, *hi, common) : x;
            m.to(out, x);
            m.run();
            return out;
        }

        T& clamp_tensor_out(
            const T& self, const OptTensor& lo, const OptTensor& hi, T& out
        ) {
            auto sizes = self.sizes().vec();
            for (const auto* bound : {&lo, &hi}) {
                sizes = (
                    given(*bound) ? at::infer_size(sizes, (*bound)->sizes()) : sizes
                );
            }
            fit(out, sizes);
            const auto common = out.scalar_type();
            Map m(out);
            Value x = m.as(self, common);
            x = given(lo) ? at_least(m, x, *lo, common) : x;
            x = given(hi) ? at_most(m, x, *hi, common) : x;
            m.to(out, x);
            m.run();
            return out;
        }

        T& clamp_min_out(const T& self, const S& lo, T& out) {
            return clamp_out(self, lo, std::nullopt, out);
        }

        T& clamp_max_out(const T& self, const S& hi, T& out) {
            return clamp_out(self, std::nullopt, hi, out);
        }

        T& clamp_min_tensor_out(const T& self, const T& lo, T& out) {
            return clamp_tensor_out(self, lo, std::nullopt, out);
        }

        T& clamp_max_tensor_out(const T& self, const T& hi, T& out) {
            return clamp_tensor_out(self, std::nullopt, hi, out);
        }

        // The larger or smaller of two, of the promoted dtype of both.
        T& larger_out(const T& self, const T& other, T& out) {
            const auto common = at::result_type(self, other);
            if (beyond(self, common)) {
                return larger_out(other, self, out);
            }
            fit(out, at::infer_size(self.sizes(), other.sizes()));
            Map m(out);
            m.to(out, at_least(m, m.as(self, common), other, common));
            m.run();
            return out;
        }

        T& smaller_out(const T& self, const T& other, T& out) {
            const auto common = at::result_type(self, other);
            if (beyond(self, common)) {
                return smaller_out(other, self, out);
            }
            fit(out, at::infer_size(self.sizes(), other.sizes()));
            Map m(out);
            m.to(out, at_most(m, m.as(self, common), other, common));
            m.run();
            return out;
        }

        T& masked_fill_scalar_(T& self, const T& mask, const S& value) {
            TORCH_CHECK(
                mask.scalar_type() == at::kBool,
                "masked_fill_ only supports boolean masks"
            );
            check_holds(self.scalar_type(), value);
            Map m(self);
            const Value c = m(mask);
            if (self.is_complex()) {
                const auto z = value.toComplexDouble();
                const auto [re, im] = m.pair(self);
                m.to(self, where(c, z.real(), re), where(c, z.imag(), im));
            } else {
                m.to(self, where(c, m.number(value, self.scalar_type()), m(self)));
            }
            m.run();
            return self;
        }

        T& masked_fill_tensor_(T& self, const T& mask, const T& value) {
            TORCH_CHECK(
                value.dim() == 0, "masked_fill_ only supports a 0-dimensional value"
            );
            Map m(self);
            const Value c = m(mask);
            const Value x = m(self);
            m.to(self, where(c, m.as(value, self.scalar_type()), x));
            m.run();
            return self;
        }

        // ---- complex ----

        T& complex_out(const T& re, const T& im, T& out) {
            TORCH_CHECK(
                re.scalar_type() == im.scalar_type(),
                "Expected object of scalar type ",
                re.scalar_type(),
                " but got scalar type ",
                im.scalar_type(),
                " for second argument"
            );
            fit(out, at::infer_size(re.sizes(), im.sizes()), at::kComplexFloat);
            Map m(out);
            m.to(out, m.f(re), m.f(im));
            m.run();
            return out;
        }

        T& polar_out(const T& abs, const T& angle, T& out) {
            fit(out, at::infer_size(abs.sizes(), angle.sizes()), at::kComplexFloat);
            Map m(out);
            const Value r = m.f(abs), t = m.f(angle);
            m.to(out, r * cos(t), r * sin(t));
            m.run();
            return out;
        }

        // ---- diagonals ----

        T& triangle(const T& self, int64_t diagonal, T& out, bool lower) {
            TORCH_CHECK(self.dim() >= 2, "tril and triu need at least 2 dimensions");
            fit(out, self.sizes());
            Map m(out);
            const Value off = m.index(-1) - m.index(-2);
            const Value kept = (
                lower
                    ? off <= static_cast<double>(diagonal)
                    : off >= static_cast<double>(diagonal)
            );
            const auto [re, im] = self.is_complex() ? m.pair(self)
                                                    : std::pair{m(self), m.f(0.0)};
            m.to(out, where(kept, re, 0), where(kept, im, 0));
            m.run();
            return out;
        }

        T& tril_out(const T& self, int64_t diagonal, T& out) {
            return triangle(self, diagonal, out, true);
        }

        T& triu_out(const T& self, int64_t diagonal, T& out) {
            return triangle(self, diagonal, out, false);
        }

        bool equal(const T& self, const T& other) {
            if (self.sizes() != other.sizes()) {
                return false;
            }
            return self.numel() == 0 || at::eq(self, other).all().item<bool>();
        }

    }  // namespace

    KNN_OPS(m) {
        using P = std::pair<Value, Value>;
        both(m, "abs.out", abs, [](Value a, Value b) -> P {
            // By the larger part, so that nothing overflows.
            const Value x = abs(a), y = abs(b), big = max(x, y), small = min(x, y);
            const Value r = small / big;
            return {where(big == 0, 0, big * sqrt(r * r + 1.0)), b};
        });
        both(m, "neg.out", operator-, [](Value a, Value b) -> P {
            return {-a, -b};
        });
        both(
            m,
            "conj_physical.out",
            [](Value x) {
                return x;
            },
            [](Value a, Value b) -> P {
                return {a, -b};
            }
        );
        both(m, "sgn.out", sign, [](Value a, Value b) -> P {
            const Value r = sqrt(a * a + b * b);
            return {where(r == 0, 0, a / r), where(r == 0, 0, b / r)};
        });
        both(
            m,
            "exp.out",
            [](Value x) {
                return exp(to_f(x));
            },
            [](Value a, Value b) -> P {
                const Value r = exp(a);
                return {r * cos(b), r * sin(b)};
            },
            exp_short
        );

        real(m, "acos.out", acos);
        real(m, "acosh.out", acosh);
        real(m, "asin.out", asin);
        real(m, "asinh.out", asinh);
        real(m, "atan.out", atan);
        real(m, "atanh.out", atanh);
        real(m, "cos.out", cos);
        real(m, "cosh.out", cosh);
        real(m, "digamma.out", digamma);
        real(m, "erf.out", erf);
        real(m, "erfc.out", erfc);
        real(m, "erfinv.out", erfinv);
        real(m, "exp2.out", exp2);
        real(m, "expm1.out", expm1);
        real(m, "lgamma.out", lgamma);
        real(m, "log.out", log);
        real(m, "log10.out", log10);
        real(m, "log1p.out", log1p);
        real(m, "log2.out", log2);
        real(m, "reciprocal.out", recip);
        real(m, "rsqrt.out", rsqrt);
        real(m, "sigmoid.out", sigmoid, sigmoid_short);
        real(m, "sin.out", sin);
        real(m, "sinh.out", sinh);
        real(m, "sqrt.out", sqrt);
        real(m, "tan.out", tan);
        real(m, "tanh.out", tanh, tanh_short);
        real(m, "hardsigmoid.out", [](Value x) {
            return min(max(x + 3.0, 0), 6) / 6.0;
        });
        real(m, "mish.out", mish, mish_short);
        real(m, "sinc.out", [](Value x) {
            const Value p = x * M_PI;
            return where(x == 0, 1, sin(p) / p);
        });
        real(m, "special_ndtri.out", [](Value x) {
            return erfinv(x * 2.0 - 1.0) * M_SQRT2;
        });
        real(m, "special_entr.out", [](Value x) {
            return where(x == 0, 0, where(x < 0, -INFINITY, -x * log(x)));
        });

        own(m, "ceil.out", [](Value x) {
            return unless_integer(x, ceil);
        });
        own(m, "floor.out", [](Value x) {
            return unless_integer(x, floor);
        });
        own(m, "round.out", [](Value x) {
            return unless_integer(x, round);
        });
        own(m, "trunc.out", [](Value x) {
            return unless_integer(x, trunc);
        });
        own(m, "frac.out", [](Value x) {
            return x - trunc(x);
        });
        own(m, "sign.out", sign);
        own(m, "signbit.out", [](Value x) {
            return x.kind == Kind::i ? x < 0 : bits_i(x) < 0;
        });
        own(m, "logical_not.out", [](Value x) {
            return x == 0;
        });
        own(m, "bitwise_not.out", [](Value x) {
            return x.truth ? x == 0 : x ^ -1;
        });
        own(m, "isposinf.out", [](Value x) {
            return x.kind == Kind::i ? x != x : x == INFINITY;
        });
        own(m, "isneginf.out", [](Value x) {
            return x.kind == Kind::i ? x != x : x == -INFINITY;
        });
        op(m, "nan_to_num.out", &nan_to_num_out);
        op(m, "round.decimals_out", &round_decimals_out);
        op(m, "logit.out", &logit_out);
        op(m, "logit", &logit);
        op(m, "logit_", &logit_);
        op(m, "isnan", &isnan);
        op(m, "relu", &relu);
        op(m, "relu_", &relu_);
        op(m, "angle", &angle_of);
        op(m, "angle.out", &angle_out);

        op(m, "add.out", &add_out);
        op(m, "sub.out", &sub_out);
        op(m, "rsub.Tensor", &rsub);
        op(m, "mul.out", &mul_out);
        op(m, "div.out", &div_out);
        op(m, "div.out_mode", &div_mode_out);
        op(m, "floor_divide", &floor_divide);
        op(m, "floor_divide.out", &floor_divide_out);
        op(m, "floor_divide_.Tensor", &floor_divide_);
        op(m, "remainder.Tensor_out", &remainder_out);
        op(m, "remainder.Scalar_Tensor", &remainder_scalar);
        op(m, "pow.Tensor_Scalar_out", &pow_scalar_out);
        op(m, "pow.Tensor_Tensor_out", &pow_out);
        op(m, "pow.Scalar_out", &pow_base_out);
        pairwise(m, "fmod.Tensor_out", fmod);
        op(m, "maximum.out", &larger_out);
        op(m, "minimum.out", &smaller_out);
        pairwise(m, "fmax.out", [](Value a, Value b) {
            return (
                a.kind == Kind::i
                    ? max(a, b)
                    : where(a != a, b, where(b != b, a, max(a, b)))
            );
        });
        pairwise(m, "fmin.out", [](Value a, Value b) {
            return (
                a.kind == Kind::i
                    ? min(a, b)
                    : where(a != a, b, where(b != b, a, min(a, b)))
            );
        });
        pairwise(m, "bitwise_and.Tensor_out", operator&);
        pairwise(m, "bitwise_or.Tensor_out", operator|);
        pairwise(m, "bitwise_xor.Tensor_out", operator^);
        pairwise(m, "bitwise_left_shift.Tensor_out", operator<<);
        pairwise(m, "bitwise_right_shift.Tensor_out", operator>>);
        pairwise(m, "gcd.out", gcd);
        pairwise(m, "lcm.out", [](Value a, Value b) {
            const Value g = gcd(a, b);
            return where(g == 0, g, abs(idiv(a, g) * b));
        });
        pairwise(m, "heaviside.out", [](Value a, Value b) {
            const Value one = a.kind == Kind::f ? to_f(a > 0) : a > 0;
            return where(a == 0, b, where(a != a, a, one));
        });
        real2(m, "atan2.out", atan2);
        real2(m, "copysign.out", [](Value a, Value b) {
            return bits_f((bits_i(a) & 2147483647) | (bits_i(b) & -2147483648.0));
        });
        real2(m, "hypot.out", [](Value a, Value b) {
            const Value x = abs(a), y = abs(b), big = max(x, y);
            const Value r = min(x, y) / big;
            const Value inf = (x == INFINITY) | (y == INFINITY);
            return where(big == 0, 0, where(inf, INFINITY, big * sqrt(r * r + 1.0)));
        });
        real2(m, "xlogy.OutTensor", [](Value a, Value b) {
            return where((a == 0) & (b == b), 0, a * log(b));
        });
        real2(m, "special_xlog1py.out", [](Value a, Value b) {
            return where((a == 0) & (b == b), 0, a * log1p(b));
        });
        real2(m, "logaddexp.out", [](Value a, Value b) {
            const Value top = max(a, b);
            return where(a == b, top + M_LN2, top + log1p(exp(-abs(a - b))));
        });
        real2(m, "logaddexp2.out", [](Value a, Value b) {
            const Value top = max(a, b);
            return where(a == b, top + 1.0, top + log1p(exp2(-abs(a - b))) * M_LOG2E);
        });
        real2(m, "nextafter.out", [](Value a, Value b) {
            const Value away = (a < b) ^ (a < 0);
            const Value bits = bits_i(a) + where(away, 1, a.expr->scalar(-1, Kind::i));
            const Value tiny = (
                bits_f(where(b < 0, -2147483647.0, a.expr->scalar(1, Kind::i)))
            );
            return (
                where(
                    (a != a) | (b != b),
                    a + b,
                    where(a == b, b, where(a == 0, tiny, bits_f(bits)))
                )
            );
        });

        compare(m, "eq.Tensor_out", "eq.Scalar_out", operator==);
        compare(m, "ne.Tensor_out", "ne.Scalar_out", operator!=);
        compare(m, "lt.Tensor_out", "lt.Scalar_out", operator<);
        compare(m, "le.Tensor_out", "le.Scalar_out", operator<=);
        compare(m, "gt.Tensor_out", "gt.Scalar_out", operator>);
        compare(m, "ge.Tensor_out", "ge.Scalar_out", operator>=);
        logical(m, "logical_and.out", operator&);
        logical(m, "logical_or.out", operator|);
        logical(m, "logical_xor.out", operator^);

        op(m, "__lshift__.Tensor", [](const T& a, const T& b) {
            return shift(a, b, true);
        });
        op(m, "__rshift__.Tensor", [](const T& a, const T& b) {
            return shift(a, b, false);
        });
        op(m, "__lshift__.Scalar", [](const T& a, const S& b) {
            return shift(a, at::scalar_tensor(b, at::dtype(a.scalar_type())), true);
        });
        op(m, "__rshift__.Scalar", [](const T& a, const S& b) {
            return shift(a, at::scalar_tensor(b, at::dtype(a.scalar_type())), false);
        });

        op(m, "__ilshift__.Tensor", [](T& a, const T& b) -> T& {
            return a.copy_(shift(a, b, true));
        });
        op(m, "__irshift__.Tensor", [](T& a, const T& b) -> T& {
            return a.copy_(shift(a, b, false));
        });
        op(m, "__ilshift__.Scalar", [](T& a, const S& b) -> T& {
            return (
                a.copy_(
                    shift(a, at::scalar_tensor(b, at::dtype(a.scalar_type())), true)
                )
            );
        });
        op(m, "__irshift__.Scalar", [](T& a, const S& b) -> T& {
            return (
                a.copy_(
                    shift(a, at::scalar_tensor(b, at::dtype(a.scalar_type())), false)
                )
            );
        });

        op(m, "where.self", &where_self);
        op(m, "where.self_out", &where_out);
        op(m, "addcmul.out", &addcmul_out);
        op(m, "addcdiv.out", &addcdiv_out);
        op(m, "lerp.Scalar_out", &lerp_scalar_out);
        op(m, "lerp.Tensor_out", &lerp_out);
        op(m, "clamp.out", &clamp_out);
        op(m, "clamp.Tensor_out", &clamp_tensor_out);
        op(m, "clamp_min.out", &clamp_min_out);
        op(m, "clamp_max.out", &clamp_max_out);
        op(m, "clamp_min.Tensor_out", &clamp_min_tensor_out);
        op(m, "clamp_max.Tensor_out", &clamp_max_tensor_out);
        op(m, "masked_fill_.Scalar", &masked_fill_scalar_);
        op(m, "masked_fill_.Tensor", &masked_fill_tensor_);
        op(m, "complex.out", &complex_out);
        op(m, "polar.out", &polar_out);
        op(m, "tril.out", &tril_out);
        op(m, "triu.out", &triu_out);
        op(m, "equal", &equal);
    }

}  // namespace knn::face
