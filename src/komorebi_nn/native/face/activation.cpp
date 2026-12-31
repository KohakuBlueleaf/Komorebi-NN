// Activations, losses, and their gradients.
#include <ATen/ExpandUtils.h>
#include <ATen/core/Reduction.h>

#include "face/op.hpp"
#include "face/values.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using S = at::Scalar;

        // out = fn(map, ..) in fp32 over `like`'s sizes.
        template <class F>
        T& each(const T& like, T& out, F fn) {
            fit(out, like.sizes(), like.scalar_type());
            Map m(out);
            m.to(out, fn(m));
            m.run();
            return out;
        }

        // ---- activations ----

        T& elu_out(
            const T& x, const S& alpha, const S& scale, const S& input_scale, T& out
        ) {
            const double a = alpha.toDouble();
            const double s = scale.toDouble();
            const double k = input_scale.toDouble();
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                return where(v > 0, v * s, expm1(v * k) * (a * s));
            });
        }

        T& elu_backward_out(
            const T& grad,
            const S& alpha,
            const S& scale,
            const S& input_scale,
            bool is_result,
            const T& x,
            T& out
        ) {
            const double a = alpha.toDouble();
            const double s = scale.toDouble();
            const double k = input_scale.toDouble();
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x), g = m.f(grad);
                const Value low = (
                    is_result ? (v + a * s) * k : exp(v * k) * (a * s * k)
                );
                return where(v > 0, g * s, g * low);
            });
        }

        T& silu_out(const T& x, T& out) {
            const bool half = shortens(x, out);
            return each(x, out, [&](Map& m) {
                return half ? silu_short(m.f(x)) : silu(m.f(x));
            });
        }

        T& gelu_out(const T& x, std::string_view approximate, T& out) {
            TORCH_CHECK(
                approximate == "none" || approximate == "tanh",
                "approximate argument must be either none or tanh."
            );
            const bool half = shortens(x, out);
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                if (approximate == "tanh") {
                    return half ? gelu_tanh_short(v) : gelu_tanh(v);
                }
                return half ? gelu_short(v) : gelu(v);
            });
        }

        T& gelu_backward_out(
            const T& grad, const T& x, std::string_view approximate, T& out
        ) {
            const bool half = shortens(x, out);
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x), g = m.f(grad);
                if (approximate == "tanh") {
                    if (half) {
                        return gelu_tanh_grad_short(g, v);
                    }
                    const Value t = (
                        tanh((v + v * v * v * 0.044715) * 0.79788456080286536)
                    );
                    const Value dt = (v * v * 0.134145 + 1.0) * 0.79788456080286536;
                    return g * ((t + 1.0) + v * (1.0 - t * t) * dt) * 0.5;
                }
                if (half) {
                    return gelu_grad_short(g, v);
                }
                const Value density = exp(v * v * -0.5) * 0.3989422804014327;
                return g * (erfc(v * -0.70710678118654752) * 0.5 + v * density);
            });
        }

        T& silu_backward_out(const T& grad, const T& x, T& out) {
            const bool half = shortens(x, out);
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x), g = m.f(grad);
                if (half) {
                    return silu_grad_short(g, v);
                }
                const Value s = sigmoid(v);
                return g * s * (v * (1.0 - s) + 1.0);
            });
        }

        T& glu_out(const T& x, int64_t dim, T& out) {
            TORCH_CHECK(x.dim() > 0, "glu does not support 0-dimensional tensors");
            const int64_t n = x.size(dim);
            TORCH_CHECK(
                n % 2 == 0,
                "Halving dimension must be even, but dimension ",
                dim,
                " is size ",
                n
            );
            const T a = x.narrow(dim, 0, n / 2), b = x.narrow(dim, n / 2, n / 2);
            const bool half = shortens(x, out);
            return each(a, out, [&](Map& m) {
                return m.f(a) * sigmoid(m.f(b), half);
            });
        }

        T& glu_backward_out(const T& grad, const T& x, int64_t dim, T& out) {
            const int64_t n = x.size(dim) / 2;
            const T a = x.narrow(dim, 0, n), b = x.narrow(dim, n, n);
            fit(out, x.sizes(), x.scalar_type());
            T da = out.narrow(dim, 0, n), db = out.narrow(dim, n, n);
            Map m(a.sizes());
            const bool half = shortens(x, out);
            const Value g = m.f(grad), v = m.f(b), s = sigmoid(v, half);
            m.to(da, g * s);
            // a short s near 1 is too far off for 1 - s
            m.to(db, g * s * (half ? sigmoid_short(-v) : 1.0 - s) * m.f(a));
            m.run();
            return out;
        }

        T& hardswish_out(const T& x, T& out) {
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                return v * min(max(v + 3.0, 0), 6) / 6.0;
            });
        }

        T& hardswish_backward_out(const T& grad, const T& x, T& out) {
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x), g = m.f(grad);
                return where(v <= -3.0, 0, where(v < 3.0, g * (v / 3.0 + 0.5), g));
            });
        }

        T& hardtanh_out(const T& x, const S& low, const S& high, T& out) {
            if (c10::isIntegralType(x.scalar_type(), true)) {
                return at::clamp_out(out, x, low.toLong(), high.toLong());
            }
            return at::clamp_out(out, x, low, high);
        }

        T& hardtanh_backward_out(
            const T& grad, const T& x, const S& low, const S& high, T& out
        ) {
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                return (
                    where((v <= low.toDouble()) | (v >= high.toDouble()), 0, m.f(grad))
                );
            });
        }

        T& leaky_relu_out(const T& x, const S& slope, T& out) {
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                return where(v > 0, v, v * slope.toDouble());
            });
        }

        T& leaky_relu_backward_out(
            const T& grad, const T& x, const S& slope, bool, T& out
        ) {
            return each(x, out, [&](Map& m) {
                const Value g = m.f(grad);
                return where(m.f(x) > 0, g, g * slope.toDouble());
            });
        }

        std::tuple<T&, T&> log_sigmoid_out(const T& x, T& out, T& buffer) {
            const bool half = shortens(x, out);
            each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                return half ? log_sigmoid_short(v) : -softplus(-v);
            });
            fit(buffer, {0});
            return {out, buffer};
        }

        std::tuple<T, T> log_sigmoid(const T& x) {
            T out = blank({0}, x.scalar_type()), buffer = blank({0}, x.scalar_type());
            log_sigmoid_out(x, out, buffer);
            return {out, buffer};
        }

        T& log_sigmoid_backward_out(const T& grad, const T& x, const T&, T& out) {
            const bool half = shortens(x, out);
            return each(x, out, [&](Map& m) {
                return m.f(grad) * sigmoid(-m.f(x), half);
            });
        }

        T& logit_backward_out(
            const T& grad, const T& x, std::optional<double> eps, T& out
        ) {
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x), g = m.f(grad) / (v * (1.0 - v));
                const double low = eps.value_or(0);
                return where((v < low) | (v > 1 - low), eps ? 0.0 : NAN, g);
            });
        }

        // Whether softplus in bf16 needs no threshold: from 17 on it is its value.
        bool plain(double beta, const S& threshold) {
            return beta == 1 && threshold.toDouble() >= 17;
        }

        T& softplus_out(const T& x, const S& beta, const S& threshold, T& out) {
            const double b = beta.toDouble();
            const bool half = shortens(x, out);
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                if (half && plain(b, threshold)) {
                    return softplus_short(v);
                }
                return (
                    where(v * b > threshold.toDouble(), v, softplus(v * b, half) / b)
                );
            });
        }

        T& softplus_backward_out(
            const T& grad, const T& x, const S& beta, const S& threshold, T& out
        ) {
            const double b = beta.toDouble();
            const bool half = shortens(x, out);
            return each(x, out, [&](Map& m) {
                const Value g = m.f(grad);
                if (half && plain(b, threshold)) {
                    return g * sigmoid_short(m.f(x));
                }
                const Value v = m.f(x) * b;
                return where(v > threshold.toDouble(), g, g * sigmoid(v, half));
            });
        }

        T& softshrink_out(const T& x, const S& lambda, T& out) {
            const double l = lambda.toDouble();
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                return where(v > l, v - l, where(v < -l, v + l, v * 0.0));
            });
        }

        T& hardshrink_out(const T& x, const S& lambda, T& out) {
            const double l = lambda.toDouble();
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                return where((v >= -l) & (v <= l), 0, v);
            });
        }

        T& shrink_backward_out(const T& grad, const T& x, const S& lambda, T& out) {
            const double l = lambda.toDouble();
            return each(x, out, [&](Map& m) {
                const Value v = m.f(x);
                return where((v >= -l) & (v <= l), 0, m.f(grad));
            });
        }

        T& threshold_out(const T& x, const S& threshold, const S& value, T& out) {
            const auto type = x.scalar_type();
            return each(x, out, [&](Map& m) {
                const Value v = m(x);
                return where(v <= m.number(threshold, type), m.number(value, type), v);
            });
        }

        T& threshold_backward_out(
            const T& grad, const T& x, const S& threshold, T& out
        ) {
            return each(x, out, [&](Map& m) {
                return where(m.f(x) <= threshold.toDouble(), 0, m.f(grad));
            });
        }

        T prelu(const T& x, const T& w) {
            Map m(x.sizes());
            const Value v = m.f(x);
            return m.result(x.scalar_type(), where(v > 0, v, v * m.f(w)));
        }

        std::tuple<T, T> prelu_backward(const T& grad, const T& x, const T& w) {
            Map m(x.sizes());
            const Value v = m.f(x), g = m.f(grad);
            const T dx = m.make(x.scalar_type(), where(v > 0, g, g * m.f(w)));
            const T dw = m.make(x.scalar_type(), where(v > 0, 0, g * v));
            m.run();
            return {dx, dw};
        }

        using Grad = Value (*)(Value g, Value x);

        // `name`(grad, x, out); y for a function given its result.
        void backward(torch::Library& m, const char* name, Grad fn) {
            op(m, name, [fn](const T& grad, const T& x, T& out) -> T& {
                return each(x, out, [&](Map& map) {
                    return fn(map.f(grad), map.f(x));
                });
            });
        }

        void backward_new(torch::Library& m, const char* name, Grad fn) {
            op(m, name, [fn](const T& grad, const T& x) -> T {
                Map map(x.sizes());
                return map.result(x.scalar_type(), fn(map.f(grad), map.f(x)));
            });
        }

        // ---- losses ----

        // The mean, the sum, or each of fn's values, in fp32 until the end.
        template <class F>
        T& loss(at::IntArrayRef sizes, int64_t reduction, T& out, F fn) {
            if (reduction == at::Reduction::None) {
                fit(out, sizes, at::kFloat);
                Map m(out);
                m.to(out, fn(m));
                m.run();
                return out;
            }
            Map m(sizes);
            const Input values = m.held(DType::fp32, fn(m));
            const bool mean = reduction == at::Reduction::Mean;
            fit(out, {}, at::kFloat);
            settle(
                out,
                bridge().reduce(
                    mean ? ReduceOp::mean : ReduceOp::sum,
                    values,
                    dim_bits({}, static_cast<int64_t>(sizes.size())),
                    false,
                    DType::fp32
                )
            );
            return out;
        }

        // grad times fn's derivative, over the count for a mean.
        template <class F>
        T& loss_backward(
            const T& grad, at::IntArrayRef sizes, int64_t reduction, T& out, F fn
        ) {
            fit(out, sizes, at::kFloat);
            Map m(out);
            const double by = (
                reduction == at::Reduction::Mean
                    ? 1.0 / static_cast<double>(c10::multiply_integers(sizes))
                    : 1.0
            );
            m.to(out, fn(m) * m.f(grad) * by);
            m.run();
            return out;
        }

        T& mse_out(const T& x, const T& y, int64_t reduction, T& out) {
            return loss(
                at::infer_size(x.sizes(), y.sizes()), reduction, out, [&](Map& m) {
                    const Value d = m.f(x) - m.f(y);
                    return d * d;
                }
            );
        }

        T& mse_backward_out(
            const T& grad, const T& x, const T& y, int64_t reduction, T& out
        ) {
            const auto sizes = at::infer_size(x.sizes(), y.sizes());
            return loss_backward(grad, sizes, reduction, out, [&](Map& m) {
                return (m.f(x) - m.f(y)) * 2.0;
            });
        }

        T& smooth_l1_out(
            const T& x, const T& y, int64_t reduction, double beta, T& out
        ) {
            return loss(
                at::infer_size(x.sizes(), y.sizes()), reduction, out, [&](Map& m) {
                    const Value d = abs(m.f(x) - m.f(y));
                    return (
                        beta == 0
                            ? d
                            : where(d < beta, d * d * (0.5 / beta), d - 0.5 * beta)
                    );
                }
            );
        }

        T& smooth_l1_backward_out(
            const T& grad,
            const T& x,
            const T& y,
            int64_t reduction,
            double beta,
            T& out
        ) {
            const auto sizes = at::infer_size(x.sizes(), y.sizes());
            return loss_backward(grad, sizes, reduction, out, [&](Map& m) {
                const Value d = m.f(x) - m.f(y);
                return beta == 0 ? sign(d) : min(max(d / beta, -1), 1);
            });
        }

        T& huber_out(const T& x, const T& y, int64_t reduction, double delta, T& out) {
            return loss(
                at::infer_size(x.sizes(), y.sizes()), reduction, out, [&](Map& m) {
                    const Value d = abs(m.f(x) - m.f(y));
                    return where(d <= delta, d * d * 0.5, (d - 0.5 * delta) * delta);
                }
            );
        }

        T& huber_backward_out(
            const T& grad,
            const T& x,
            const T& y,
            int64_t reduction,
            double delta,
            T& out
        ) {
            const auto sizes = at::infer_size(x.sizes(), y.sizes());
            return loss_backward(grad, sizes, reduction, out, [&](Map& m) {
                return min(max(m.f(x) - m.f(y), -delta), delta);
            });
        }

        // Their functional forms: a loss has the dtype torch's arithmetic of input
        // and target gives, a gradient its input's.
        T mse(const T& x, const T& y, int64_t reduction) {
            T out = blank({0}, at::result_type(x, y));
            mse_out(x, y, reduction, out);
            return out;
        }

        T smooth_l1(const T& x, const T& y, int64_t reduction, double beta) {
            T out = blank({0}, at::result_type(x, y));
            smooth_l1_out(x, y, reduction, beta, out);
            return out;
        }

        T smooth_l1_backward(
            const T& grad, const T& x, const T& y, int64_t reduction, double beta
        ) {
            T out = blank({0}, x.scalar_type());
            smooth_l1_backward_out(grad, x, y, reduction, beta, out);
            return out;
        }

        T huber_backward(
            const T& grad, const T& x, const T& y, int64_t reduction, double delta
        ) {
            T out = blank({0}, x.scalar_type());
            huber_backward_out(grad, x, y, reduction, delta, out);
            return out;
        }

        T& bce_out(
            const T& x, const T& y, const OptTensor& w, int64_t reduction, T& out
        ) {
            return loss(x.sizes(), reduction, out, [&](Map& m) {
                const Value p = m.f(x), t = m.f(y);
                const Value v = (
                    -(t * max(log(p), -100) + (1.0 - t) * max(log1p(-p), -100))
                );
                return given(w) ? v * m.f(*w) : v;
            });
        }

        T& bce_backward_out(
            const T& grad,
            const T& x,
            const T& y,
            const OptTensor& w,
            int64_t reduction,
            T& out
        ) {
            return loss_backward(grad, x.sizes(), reduction, out, [&](Map& m) {
                const Value p = m.f(x);
                const Value v = (p - m.f(y)) / max(p * (1.0 - p), 1e-12);
                return given(w) ? v * m.f(*w) : v;
            });
        }

        // The class dim of a log-probability tensor; the target as an index along it.
        int64_t class_dim(const T& x) {
            return x.dim() == 1 ? 0 : 1;
        }

        // -weight of each target's class, 0 where it is ignored: fp32, target's sizes.
        T target_weights(const T& target, const OptTensor& weight, int64_t ignore) {
            T w;
            if (given(weight)) {
                Map m(target.sizes());
                const Value t = m(target);
                const T safe = (
                    m.result(at::kInt, where(t == static_cast<double>(ignore), 0, t))
                );
                w = weight->index_select(0, safe.reshape({-1})).reshape(target.sizes());
            }
            Map m(target.sizes());
            const Value kept = m(target) != static_cast<double>(ignore);
            return (
                m.result(at::kFloat, where(kept, w.defined() ? -m.f(w) : m.f(-1.0), 0))
            );
        }

        T safe_target(const T& target, int64_t ignore) {
            Map m(target.sizes());
            const Value t = m(target);
            return m.result(at::kInt, where(t == static_cast<double>(ignore), 0, t));
        }

        std::tuple<T&, T&> nll_out(
            const T& x,
            const T& target,
            const OptTensor& weight,
            int64_t reduction,
            int64_t ignore,
            T& out,
            T& total
        ) {
            const int64_t d = class_dim(x);
            TORCH_CHECK(
                target.dim() == x.dim() - 1 || (x.dim() == 1 && target.dim() <= 1),
                "expected a target of ",
                x.dim() - 1,
                " dims for an input of ",
                x.sizes(),
                ", got one of ",
                target.sizes()
            );
            const T at = x.dim() == 1 ? target.reshape({1}) : target.unsqueeze(d);
            const T w = target_weights(at, weight, ignore);
            const T picked = x.gather(d, safe_target(at, ignore));
            Map m(at.sizes());
            const T each = m.result(at::kFloat, m.f(picked) * m.f(w));
            fit(total, {});
            if (reduction == at::Reduction::None) {
                fit(out, target.sizes(), at::kFloat);
                out.copy_(each.reshape(target.sizes()));
                total.fill_(0);
                return {out, total};
            }
            const T sum = each.sum(), kept = w.sum().neg();
            total.copy_(kept);
            fit(out, {}, at::kFloat);
            out.copy_(reduction == at::Reduction::Mean ? sum / kept : sum);
            return {out, total};
        }

        std::tuple<T, T> nll(
            const T& x,
            const T& target,
            const OptTensor& weight,
            int64_t reduction,
            int64_t ignore
        ) {
            T out = blank({0}, x.scalar_type()), total = blank({0}, x.scalar_type());
            nll_out(x, target, weight, reduction, ignore, out, total);
            return {out, total};
        }

        T& nll_backward_out(
            const T& grad,
            const T& x,
            const T& target,
            const OptTensor& weight,
            int64_t reduction,
            int64_t ignore,
            const T& total,
            T& out
        ) {
            const int64_t d = class_dim(x);
            const T at = x.dim() == 1 ? target.reshape({1}) : target.unsqueeze(d);
            const T w = target_weights(at, weight, ignore);
            Map m(at.sizes());
            Value v = m.f(w);
            v = (
                v *
                m.f(reduction == at::Reduction::None ? grad.reshape(at.sizes()) : grad)
            );
            v = reduction == at::Reduction::Mean ? v / m.f(total) : v;
            const T g = m.result(x.scalar_type(), v);
            fit(out, x.sizes());
            out.zero_();
            return out.scatter_(d, safe_target(at, ignore), g);
        }

        T reduced(const T& loss, int64_t reduction) {
            return (
                reduction == at::Reduction::Mean
                    ? loss.mean()
                    : reduction == at::Reduction::Sum
                        ? loss.sum()
                        : loss
            );
        }

        // ---- composed: autograd goes through their parts ----

        T multi_margin(
            const T& x,
            const T& target,
            const S& p,
            const S& margin,
            const OptTensor& weight,
            int64_t reduction
        ) {
            const T in = x.dim() < 2 ? x.reshape({1, -1}) : x;
            const T at = target.reshape({-1, 1});
            T z = (margin - in.gather(1, at) + in).clamp_min(0);
            z = p.equal(1) ? z : z * z;
            z = given(weight)
                ? z * weight->index_select(0, at.reshape({-1})).unsqueeze(1)
                : z;
            const T other = at::ones_like(in.detach()).scatter(1, at, 0);
            const T each = (z * other).sum(1) / in.size(1);
            return reduced(x.dim() < 2 ? each.squeeze(0) : each, reduction);
        }

        std::tuple<T, T> multilabel_margin(
            const T& x, const T& target, int64_t reduction
        ) {
            const T in = x.dim() < 2 ? x.reshape({1, -1}) : x;
            const T t = target.reshape(in.sizes());
            // Targets count up to the first negative one.
            const T valid = (
                std::get<0>(at::cummin(t.ge(0).to(at::kInt), 1)).to(in.dtype())
            );
            const T safe = t.clamp_min(0);
            const T marked = (
                at::zeros_like(in.detach()).scatter_add(1, safe, valid).clamp_max(1)
            );
            const T own = in.gather(1, safe).unsqueeze(2);
            const T z = (1 - own + in.unsqueeze(1)).clamp_min(0);
            const T each = (z * valid.unsqueeze(2) * (1 - marked).unsqueeze(1))
                               .sum({1, 2}) /
                in.size(1);
            return {
                reduced(x.dim() < 2 ? each.squeeze(0) : each, reduction),
                marked.reshape(target.sizes())
            };
        }

        // The forward variables in logs, one step of the input at a time, every
        // sequence at once.
        // ---- recurrent cells ----

        T with_bias(const T& gates, const OptTensor& bias) {
            return given(bias) ? gates + *bias : gates;
        }

        std::tuple<T, T, T> lstm_cell(
            const T& from_x,
            const T& from_h,
            const T& c,
            const OptTensor& bx,
            const OptTensor& bh
        ) {
            const auto g = (with_bias(from_x, bx) + with_bias(from_h, bh)).chunk(4, 1);
            const T next = g[1].sigmoid() * c + g[0].sigmoid() * g[2].tanh();
            return {g[3].sigmoid() * next.tanh(), next, at::empty({0}, c.options())};
        }

        std::tuple<T, T> gru_cell(
            const T& from_x,
            const T& from_h,
            const T& h,
            const OptTensor& bx,
            const OptTensor& bh
        ) {
            const auto x = with_bias(from_x, bx).chunk(3, 1);
            const auto y = with_bias(from_h, bh).chunk(3, 1);
            const T fresh = (x[2] + (x[0] + y[0]).sigmoid() * y[2]).tanh();
            const T next = fresh + (x[1] + y[1]).sigmoid() * (h - fresh);
            return {next, at::empty({0}, h.options())};
        }

        // Never: nested tensors are not held, and torch then keeps to the padded ones.
        bool left_aligned(const T&, const T&) {
            return false;
        }

        // The log probability of what cannot be; finite, for the gradient's sake.
        constexpr double kNever = -1e30;

        std::tuple<T, T> ctc(
            const T& log_probs,
            const T& targets,
            at::IntArrayRef in_lengths,
            at::IntArrayRef target_lengths,
            int64_t blank_label,
            bool zero_infinity
        ) {
            const int64_t steps = log_probs.size(0), n = log_probs.size(1);
            int64_t longest = 0;
            for (int64_t l : target_lengths) {
                longest = std::max(longest, l);
            }
            // Labels with blanks between, padded: [n, 2 longest + 1], made on the host.
            const T cpu = targets.to(at::kLong).cpu();
            const int64_t wide = 2 * longest + 1;
            T labels = at::full({n, wide}, blank_label, at::kLong);
            T skips = at::zeros({n, wide}, at::kBool);
            for (int64_t i = 0, at = 0; i < n; ++i) {
                for (int64_t k = 0; k < target_lengths[i]; ++k) {
                    const T l = cpu.dim() == 1 ? cpu[at + k] : cpu[i][k];
                    labels[i][2 * k + 1] = l;
                    skips[i][2 * k + 1] = (
                        k > 0 &&
                        labels[i][2 * k - 1].item<int64_t>() != l.item<int64_t>()
                    );
                }
                at += cpu.dim() == 1 ? target_lengths[i] : 0;
            }
            labels = labels.to(log_probs.device());
            skips = skips.to(log_probs.device());
            const T none = at::full(
                {n, 2}, kNever, log_probs.options().dtype(at::kFloat)
            );
            const T probs = log_probs.to(at::kFloat);
            T first = at::arange(wide, labels.options()).lt(2).unsqueeze(0);
            T a = (probs[0].gather(1, labels).masked_fill(first.logical_not(), kNever));
            std::vector<T> all{a};
            for (int64_t t = 1; t < steps; ++t) {
                const T one = at::cat(
                    {none.narrow(1, 0, 1), a.narrow(1, 0, wide - 1)}, 1
                );
                T sum = at::logaddexp(a, one);
                if (wide > 2) {
                    const T two = at::cat({none, a.narrow(1, 0, wide - 2)}, 1);
                    sum = (
                        at::logaddexp(sum, two.masked_fill(skips.logical_not(), kNever))
                    );
                }
                a = sum + probs[t].gather(1, labels);
                all.push_back(a);
            }
            const T alpha = at::stack(all);
            std::vector<T> losses;
            for (int64_t i = 0; i < n; ++i) {
                const T row = alpha[in_lengths[i] - 1][i];
                const int64_t l = target_lengths[i];
                losses.push_back(
                    -(l ? at::logaddexp(row[2 * l], row[2 * l - 1]) : row[0])
                );
            }
            T loss = at::stack(losses);
            loss = at::where(loss > -kNever / 2, zero_infinity ? 0.0 : INFINITY, loss);
            return {loss.to(log_probs.scalar_type()), alpha};
        }

        std::tuple<T, T> ctc_tensor(
            const T& log_probs,
            const T& targets,
            const T& in_lengths,
            const T& target_lengths,
            int64_t blank_label,
            bool zero_infinity
        ) {
            const T a = in_lengths.to(at::kLong).cpu().contiguous();
            const T b = target_lengths.to(at::kLong).cpu().contiguous();
            return ctc(
                log_probs,
                targets,
                {a.data_ptr<int64_t>(), static_cast<size_t>(a.numel())},
                {b.data_ptr<int64_t>(), static_cast<size_t>(b.numel())},
                blank_label,
                zero_infinity
            );
        }

    }  // namespace

    KNN_OPS(m) {
        op(m, "_nested_tensor_from_mask_left_aligned", &left_aligned);
        op(m, "elu.out", &elu_out);
        op(m, "elu_backward.grad_input", &elu_backward_out);
        op(m, "silu.out", &silu_out);
        op(m, "silu_backward.grad_input", &silu_backward_out);
        op_new(m, "silu_backward", &silu_backward_out);
        op(m, "gelu.out", &gelu_out);
        op(m, "gelu_backward.grad_input", &gelu_backward_out);
        op(m, "glu.out", &glu_out);
        op(m, "glu_backward.grad_input", &glu_backward_out);
        op_new(m, "glu_backward", &glu_backward_out);
        op(m, "hardswish.out", &hardswish_out);
        op_new(m, "hardswish", &hardswish_out);
        op_in_place(m, "hardswish_", &hardswish_out);
        op_new(m, "hardswish_backward", &hardswish_backward_out);
        op(m, "hardtanh.out", &hardtanh_out);
        op_new(m, "hardtanh", &hardtanh_out);
        op_in_place(m, "hardtanh_", &hardtanh_out);
        op(m, "hardtanh_backward.grad_input", &hardtanh_backward_out);
        op_new(m, "hardtanh_backward", &hardtanh_backward_out);
        op(m, "leaky_relu.out", &leaky_relu_out);
        op(m, "leaky_relu_backward.grad_input", &leaky_relu_backward_out);
        op(m, "log_sigmoid_forward", &log_sigmoid);
        op(m, "log_sigmoid_forward.output", &log_sigmoid_out);
        op(m, "log_sigmoid_backward.grad_input", &log_sigmoid_backward_out);
        op_new(m, "log_sigmoid_backward", &log_sigmoid_backward_out);
        op(m, "logit_backward.grad_input", &logit_backward_out);
        op(m, "softplus.out", &softplus_out);
        op(m, "softplus_backward.grad_input", &softplus_backward_out);
        op(m, "softshrink.out", &softshrink_out);
        op(m, "softshrink_backward.grad_input", &shrink_backward_out);
        op(m, "hardshrink.out", &hardshrink_out);
        op(m, "hardshrink_backward.grad_input", &shrink_backward_out);
        op(m, "threshold.out", &threshold_out);
        op(m, "threshold_backward.grad_input", &threshold_backward_out);
        op(m, "_prelu_kernel", &prelu);
        op(m, "_prelu_kernel_backward", &prelu_backward);

        backward(m, "sigmoid_backward.grad_input", [](Value g, Value y) {
            return g * y * (1.0 - y);
        });
        backward(m, "tanh_backward.grad_input", [](Value g, Value y) {
            return g * (1.0 - y * y);
        });
        backward(m, "hardsigmoid_backward.grad_input", [](Value g, Value x) {
            return where((x > -3.0) & (x < 3.0), g / 6.0, 0);
        });
        backward_new(m, "mish_backward", [](Value g, Value x) {
            const Value t = tanh(softplus(x));
            return g * (t + x * sigmoid(x) * (1.0 - t * t));
        });

        op(m, "mse_loss.out", &mse_out);
        op(m, "mse_loss", &mse);
        op(m, "mse_loss_backward.grad_input", &mse_backward_out);
        op_new(m, "mse_loss_backward", &mse_backward_out);
        op(m, "smooth_l1_loss.out", &smooth_l1_out);
        op(m, "smooth_l1_loss", &smooth_l1);
        op(m, "smooth_l1_loss_backward.grad_input", &smooth_l1_backward_out);
        op(m, "smooth_l1_loss_backward", &smooth_l1_backward);
        op(m, "huber_loss.out", &huber_out);
        op_new(m, "huber_loss", &huber_out);
        op(m, "huber_loss_backward.out", &huber_backward_out);
        op(m, "huber_loss_backward", &huber_backward);
        op(m, "binary_cross_entropy.out", &bce_out);
        op_new(m, "binary_cross_entropy", &bce_out);
        op(m, "binary_cross_entropy_backward.grad_input", &bce_backward_out);
        op_new(m, "binary_cross_entropy_backward", &bce_backward_out);
        op(m, "nll_loss_forward.output", &nll_out);
        op(m, "nll_loss_backward.grad_input", &nll_backward_out);
        op(m, "nll_loss2d_forward", &nll);
        op(m, "nll_loss2d_forward.output", &nll_out);
        op(m, "nll_loss2d_backward.grad_input", &nll_backward_out);
        op_new(m, "nll_loss2d_backward", &nll_backward_out);
    }

    KNN_COMPOSED(m) {
        op(m, "_thnn_fused_lstm_cell", &lstm_cell);
        op(m, "_thnn_fused_gru_cell", &gru_cell);
        op(m, "multi_margin_loss", &multi_margin);
        op(m, "multilabel_margin_loss_forward", &multilabel_margin);
        op(m, "_ctc_loss", &ctc);
        op(m, "_ctc_loss.Tensor", &ctc_tensor);
    }

}  // namespace knn::face
