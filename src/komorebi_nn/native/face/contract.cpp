// Matrix products, convolutions, normalisation, softmax and attention.
#include <ATen/Context.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/transformers/attention.h>
#include <ATen/native/transformers/sdp_utils_cpp.h>
#include <c10/core/GradMode.h>

#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using S = at::Scalar;
        using Ints = at::IntArrayRef;
        using Mask3 = std::array<bool, 3>;

        // ---- matrix products ----

        T part(const T& t, int64_t k) {
            return at::view_as_real(t.resolve_conj()).select(-1, k);
        }

        // out = a b + bias, for matrices of any leading dims.
        void product(const T& a, const T& b, const OptTensor& bias, const T& out) {
            TORCH_CHECK(
                a.scalar_type() == b.scalar_type(),
                "expected m1 and m2 to have the same dtype, but got: ",
                a.scalar_type(),
                " != ",
                b.scalar_type()
            );
            if (out.numel() == 0) {
                return;
            }
            if (a.is_complex()) {
                T re = (
                    at::matmul(part(a, 0), part(b, 0)) -
                    at::matmul(part(a, 1), part(b, 1))
                );
                T im = (
                    at::matmul(part(a, 0), part(b, 1)) +
                    at::matmul(part(a, 1), part(b, 0))
                );
                const T sum = at::complex(re, im);
                out.copy_(given(bias) ? sum + *bias : sum);
                return;
            }
            if (a.size(-1) == 0) {
                given(bias) ? out.copy_(*bias) : out.zero_();
                return;
            }
            if (!a.is_floating_point()) {
                const T sum = (
                    at::sum(
                        a.unsqueeze(-2) * b.mT().unsqueeze(-3),
                        -1,
                        false,
                        out.scalar_type()
                    )
                );
                out.copy_(given(bias) ? sum + *bias : sum);
                return;
            }
            settle(
                out,
                bridge().matmul(
                    input(a), input(b), input(bias), held_as(out.scalar_type())
                )
            );
        }

        T& mm_out(const T& self, const T& other, T& out) {
            TORCH_CHECK(
                self.dim() == 2 && other.dim() == 2 && self.size(1) == other.size(0),
                "mat1 and mat2 shapes cannot be multiplied (",
                self.sizes(),
                " and ",
                other.sizes(),
                ")"
            );
            fit(out, {self.size(0), other.size(1)});
            product(self, other, {}, out);
            return out;
        }

        T& bmm_out(const T& self, const T& other, T& out) {
            fit(out, {self.size(0), self.size(1), other.size(2)});
            product(self, other, {}, out);
            return out;
        }

        // beta self + alpha a b, its product kept in fp32 until the sum.
        T& add_product(
            const T& self, const T& a, const T& b, const S& beta, const S& alpha, T& out
        ) {
            std::vector<int64_t> sizes = a.sizes().vec();
            sizes.back() = b.size(-1);
            const auto type = out.scalar_type();
            if (!out.is_floating_point() || a.size(-1) == 0) {
                // Integers take the factors as integers, as torch does.
                const bool whole = !out.is_floating_point() && !out.is_complex();
                const S by = whole ? S(alpha.toLong()) : alpha;
                const S of = whole ? S(beta.toLong()) : beta;
                const T p = at::matmul(a, b).mul(by);
                const T r = of.equal(0) ? p : p.add(self, of);
                fit(out, sizes);
                return out.copy_(r);
            }
            fit(out, sizes);
            if (out.numel() == 0) {
                return out;
            }
            // A row for a bias is part of the product.
            if (
                beta.equal(1) && alpha.equal(1) && self.dim() == 1 &&
                self.size(0) == sizes.back()
            ) {
                product(a, b, self, out);
                return out;
            }
            const Tensor p = bridge().matmul(input(a), input(b), {}, DType::fp32);
            Map m(out);
            Value v = m(p);
            v = alpha.equal(1) ? v : v * alpha.toDouble();
            if (!beta.equal(0)) {
                const Value x = m.as(self, type);
                v = v + (beta.equal(1) ? x : x * beta.toDouble());
            }
            m.to(out, v);
            m.run();
            return out;
        }

        T& addmm_out(
            const T& self, const T& a, const T& b, const S& beta, const S& alpha, T& out
        ) {
            return add_product(self, a, b, beta, alpha, out);
        }

        T& addmm_activation_out(
            const T& self,
            const T& a,
            const T& b,
            const S& beta,
            const S& alpha,
            bool gelu,
            T& out
        ) {
            add_product(self, a, b, beta, alpha, out);
            return gelu ? at::gelu_(out) : at::relu_(out);
        }

        T& addmv_out(
            const T& self, const T& a, const T& v, const S& beta, const S& alpha, T& out
        ) {
            fit(out, {a.size(0)});
            const T first = beta.equal(0) || self.dim() == 0 ? self : self.unsqueeze(1);
            T r = blank({a.size(0), 1}, out.scalar_type());
            add_product(first, a, v.unsqueeze(1), beta, alpha, r);
            return out.copy_(r.squeeze(1));
        }

        T& addbmm_out(
            const T& self, const T& a, const T& b, const S& beta, const S& alpha, T& out
        ) {
            // Batches side by side: one product of longer rows.
            const int64_t inner = a.size(0) * a.size(2);
            const T rows = a.transpose(0, 1).reshape({a.size(1), inner});
            const T columns = b.reshape({inner, b.size(2)});
            return add_product(self, rows, columns, beta, alpha, out);
        }

        T dot(const T& self, const T& other) {
            TORCH_CHECK(
                self.dim() == 1 && self.sizes() == other.sizes(),
                "inconsistent tensor size, expected tensor [",
                self.sizes(),
                "] and src [",
                other.sizes(),
                "] to have the same number of elements"
            );
            return at::mm(self.unsqueeze(0), other.unsqueeze(1)).squeeze();
        }

        T vdot(const T& self, const T& other) {
            return face::dot(self.conj().resolve_conj(), other);
        }

        // One call, the bias in it.
        T linear(const T& x, const T& w, const OptTensor& bias) {
            if (w.dim() == 1 || x.dim() == 1) {
                const T one = w.dim() == 1 ? w.unsqueeze(0) : w;
                T y = face::linear(x.dim() == 1 ? x.unsqueeze(0) : x, one, {});
                y = x.dim() == 1 ? y.squeeze(0) : y;
                y = w.dim() == 1 ? y.squeeze(-1) : y;
                return given(bias) ? y + *bias : y;
            }
            TORCH_CHECK(
                x.size(-1) == w.size(1),
                "linear: an input of ",
                x.sizes(),
                " does not fit a weight of ",
                w.sizes(),
                ": its last dim must be ",
                w.size(1)
            );
            auto sizes = x.sizes().vec();
            sizes.back() = w.size(0);
            const T out = blank(sizes, x.scalar_type());
            product(x, w.t(), bias, out);
            return out;
        }

        std::tuple<T, T, T> linear_backward(
            const T& x, const T& grad, const T& w, Mask3 wanted
        ) {
            const T one = w.dim() == 1 ? w.unsqueeze(0) : w;
            const T g = w.dim() == 1 ? grad.unsqueeze(-1) : grad;
            const int64_t n = one.size(0) ? g.numel() / one.size(0) : 0;
            T dx, dw, db;
            if (wanted[0]) {
                dx = at::matmul(g, one);
            }
            const T rows = g.reshape({n, one.size(0)});
            if (wanted[1]) {
                dw = at::mm(rows.t(), x.reshape({n, one.size(1)})).reshape(w.sizes());
            }
            if (wanted[2]) {
                db = w.dim() == 1 ? rows.sum() : rows.sum(0);
            }
            return {dx, dw, db};
        }

        // ---- convolutions ----

        Dims window_dims(Ints v, int64_t n) {
            Dims d = Dims::filled(static_cast<int>(n), v.empty() ? 1 : v[0]);
            for (size_t i = 0; i < v.size() && v.size() > 1; ++i) {
                d[static_cast<int>(i)] = v[i];
            }
            return d;
        }

        Window window(const T& w, Ints stride, Ints padding, Ints dilation) {
            const int64_t n = w.dim() - 2;
            const Dims pad = window_dims(padding, n);
            return {window_dims(stride, n), pad, pad, window_dims(dilation, n)};
        }

        T convolution(
            const T& x,
            const T& w,
            const OptTensor& bias,
            Ints stride,
            Ints padding,
            Ints dilation,
            bool transposed,
            Ints output_padding,
            int64_t groups
        ) {
            const Window win = window(w, stride, padding, dilation);
            const auto dtype = x.scalar_type();
            TORCH_CHECK(
                w.scalar_type() == dtype,
                "Input type (",
                dtype,
                ") and weight type (",
                w.scalar_type(),
                ") should be the same"
            );
            std::vector<int64_t> sizes{
                x.size(0), transposed ? w.size(1) * groups : w.size(0)
            };
            const Dims more = window_dims(output_padding, w.dim() - 2);
            for (int64_t i = 2; i < x.dim(); ++i) {
                const int k = static_cast<int>(i) - 2;
                const int64_t span = win.dilation[k] * (w.size(i) - 1) + 1;
                const int64_t pad = 2 * win.pad_low[k];
                sizes.push_back(
                    transposed
                        ? (x.size(i) - 1) * win.stride[k] + span - pad +
                            (output_padding.empty() ? 0 : more[k])
                        : (x.size(i) + pad - span) / win.stride[k] + 1
                );
            }
            const T out = blank(sizes, dtype);
            if (out.numel() == 0) {
                return out;
            }
            const DType held = held_as(dtype);
            if (!transposed) {
                settle(
                    out,
                    bridge().conv(input(x), input(w), input(bias), win, groups, held)
                );
                return out;
            }
            const Input y = (
                bridge().conv_input_grad(
                    input(x),
                    input(w),
                    dims(sizes),
                    win,
                    groups,
                    given(bias) ? DType::fp32 : held
                )
            );
            if (!given(bias)) {
                settle(out, y);
                return out;
            }
            std::vector<int64_t> channel(x.dim(), 1);
            channel[1] = -1;
            Map m(sizes);
            return m.result(dtype, m(y) + m.f(bias->reshape(channel)));
        }

        std::tuple<T, T, T> convolution_backward(
            const T& grad,
            const T& x,
            const T& w,
            Ints stride,
            Ints padding,
            Ints dilation,
            bool transposed,
            Ints,
            int64_t groups,
            Mask3 wanted
        ) {
            const Window win = window(w, stride, padding, dilation);
            const DType held = held_as(x.scalar_type());
            T dx, dw, db;
            if (grad.numel() == 0 || x.numel() == 0) {
                return {
                    wanted[0] ? at::zeros_like(x) : dx,
                    wanted[1] ? at::zeros_like(w) : dw,
                    wanted[2] ? at::zeros({grad.size(1)}, w.options()) : db
                };
            }
            Bridge& b = bridge();
            if (wanted[0]) {
                dx = make(
                    transposed
                        ? b.conv(input(grad), input(w), {}, win, groups, held)
                        : b.conv_input_grad(
                            input(grad), input(w), dims(x.sizes()), win, groups, held
                        ),
                    x.scalar_type()
                );
                // An output_padding of a stride or more reaches past x.
                for (int64_t i = 2; i < x.dim(); ++i) {
                    dx = dx.narrow(i, 0, x.size(i));
                }
            }
            if (wanted[1]) {
                const T &of = transposed ? x : grad, &with = transposed ? grad : x;
                dw = (
                    make(
                        b.conv_weight_grad(
                            input(of), input(with), dims(w.sizes()), win, groups, held
                        ),
                        w.scalar_type()
                    )
                );
            }
            if (wanted[2]) {
                std::vector<int64_t> others{0};
                for (int64_t i = 2; i < grad.dim(); ++i) {
                    others.push_back(i);
                }
                db = grad.sum(others);
            }
            return {dx, dw, db};
        }

        // ---- normalisation ----

        // Dims of 1 in front, up to `rank`.
        Input ranked(const OptTensor& t, int rank) {
            Input in = input(t);
            while (given(t) && in.view.sizes.size() < rank) {
                in.view.sizes.insert(0, 1);
                in.view.strides.insert(0, 0);
            }
            return in;
        }

        T reshaped(const T& t, Ints sizes) {
            return t.defined() ? t.reshape(sizes) : t;
        }

        OptTensor reshaped(const OptTensor& t, Ints sizes) {
            return given(t) ? OptTensor(t->reshape(sizes)) : t;
        }

        using Three = std::tuple<T, T, T>;

        // y, mean and the variance in the place torch has 1 / std: only the backward
        // below reads it.
        Three normalized(
            const T& x,
            uint32_t over,
            const OptTensor& w,
            const OptTensor& b,
            double eps
        ) {
            const auto float_type = at::kFloat;
            if (x.numel() == 0) {
                auto kept = x.sizes().vec();
                for (int64_t i = 0; i < x.dim(); ++i) {
                    kept[i] = over >> i & 1 ? 1 : kept[i];
                }
                const auto zeros = at::zeros(kept, x.options().dtype(float_type));
                return {at::empty_like(x), zeros, zeros.clone()};
            }
            const int rank = static_cast<int>(x.dim());
            const auto r = (
                bridge().normalize(
                    input(x), over, ranked(w, rank), ranked(b, rank), eps
                )
            );
            return {
                make(r.y, x.scalar_type()),
                make(r.mean, float_type),
                make(r.rstd, float_type)
            };
        }

        Three normalized_backward(
            const T& grad,
            const T& x,
            const T& mean,
            const T& rstd,
            uint32_t over,
            const OptTensor& w,
            Ints affine,
            Mask3 wanted
        ) {
            const auto like = given(w) ? w->scalar_type() : x.scalar_type();
            if (x.numel() == 0) {
                const auto z = [&] {
                    return at::zeros(affine, x.options().dtype(like));
                };
                return {
                    wanted[0] ? at::zeros_like(x) : T(),
                    wanted[1] ? z() : T(),
                    wanted[2] ? z() : T()
                };
            }
            const auto g = (
                bridge().normalize_backward(
                    input(grad),
                    input(x),
                    cast(mean, DType::fp32),
                    cast(rstd, DType::fp32),
                    over,
                    ranked(w, static_cast<int>(x.dim())),
                    dims(affine),
                    wanted
                )
            );
            const auto out = [&](const Input& t, bool want, at::ScalarType type) {
                return want ? make(t, type) : T();
            };
            return {
                out(g.x, wanted[0], x.scalar_type()),
                out(g.weight, wanted[1], like),
                out(g.bias, wanted[2], like)
            };
        }

        // A norm's 1 / sqrt(var), as torch keeps it, as var.
        T var_of(const T& rstd) {
            return rstd.square().reciprocal_();
        }

        uint32_t last(const T& x, size_t n) {
            const auto rank = static_cast<uint32_t>(x.dim());
            return ((1u << rank) - 1) & ~((1u << (rank - n)) - 1);
        }

        Three layer_norm(
            const T& x, Ints shape, const OptTensor& w, const OptTensor& b, double eps
        ) {
            TORCH_CHECK(
                x.dim() >= static_cast<int64_t>(shape.size()) &&
                    x.sizes().slice(x.dim() - shape.size()) == shape,
                "Given normalized_shape=",
                shape,
                ", expected input with shape [*, ",
                shape,
                "], but got input of size ",
                x.sizes()
            );
            return normalized(x, last(x, shape.size()), w, b, eps);
        }

        Three native_layer_norm(
            const T& x, Ints shape, const OptTensor& w, const OptTensor& b, double eps
        ) {
            return face::layer_norm(x, shape, w, b, eps);
        }

        Three native_layer_norm_backward(
            const T& grad,
            const T& x,
            Ints shape,
            const T& mean,
            const T& rstd,
            const OptTensor& w,
            const OptTensor&,
            Mask3 wanted
        ) {
            return (
                normalized_backward(
                    grad, x, mean, rstd, last(x, shape.size()), w, shape, wanted
                )
            );
        }

        Three native_group_norm(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            int64_t n,
            int64_t c,
            int64_t rest,
            int64_t groups,
            double eps
        ) {
            const std::vector<int64_t> affine{groups, c / groups, 1};
            auto [y, mean, rstd] = normalized(
                x.reshape({n, groups, c / groups, rest}),
                0b1100,
                reshaped(w, affine),
                reshaped(b, affine),
                eps
            );
            return {
                y.reshape(x.sizes()),
                mean.reshape({n, groups}),
                rstd.reshape({n, groups})
            };
        }

        Three native_group_norm_backward(
            const T& grad,
            const T& x,
            const T& mean,
            const T& rstd,
            const OptTensor& w,
            int64_t n,
            int64_t c,
            int64_t rest,
            int64_t groups,
            Mask3 wanted
        ) {
            const std::vector<int64_t> sizes{n, groups, c / groups, rest},
                affine{groups, c / groups, 1};
            auto [dx, dw, db] = normalized_backward(
                grad.reshape(sizes),
                x.reshape(sizes),
                mean.reshape({n, groups, 1, 1}),
                rstd.reshape({n, groups, 1, 1}),
                0b1100,
                reshaped(w, affine),
                affine,
                wanted
            );
            return {reshaped(dx, x.sizes()), reshaped(dw, {c}), reshaped(db, {c})};
        }

        // Every dim but the channels'.
        uint32_t around(const T& x) {
            return ((1u << x.dim()) - 1) & ~2u;
        }

        std::vector<int64_t> channels(const T& x) {
            std::vector<int64_t> s(x.dim() - 1, 1);
            s[0] = x.size(1);
            return s;
        }

        // The running statistics' step: in place, both in one call.
        void follow(
            const OptTensor& kept_mean,
            const OptTensor& kept_var,
            const T& mean,
            const T& rstd,
            double eps,
            double momentum,
            int64_t n
        ) {
            if (!given(kept_mean) || !mean.numel()) {
                return;
            }
            Map m(*kept_mean);
            const Value r = m(rstd.reshape({-1}));
            const Value a = m(*kept_mean), b = m(*kept_var);
            const double unbiased = static_cast<double>(n) / static_cast<double>(n - 1);
            m.to(*kept_mean, a * (1 - momentum) + m(mean.reshape({-1})) * momentum);
            m.to(
                *kept_var,
                b * (1 - momentum) + (1.0 / (r * r) - eps) * (momentum * unbiased)
            );
            m.run();
        }

        Three native_batch_norm(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            const OptTensor& kept_mean,
            const OptTensor& kept_var,
            bool training,
            double momentum,
            double eps
        ) {
            const auto shape = channels(x);
            if (training) {
                auto [y, mean, rstd] = (
                    normalized(
                        x, around(x), reshaped(w, shape), reshaped(b, shape), eps
                    )
                );
                follow(
                    kept_mean,
                    kept_var,
                    mean,
                    rstd,
                    eps,
                    momentum,
                    x.size(1) ? x.numel() / x.size(1) : 0
                );
                return {y, mean.reshape({-1}), rstd.reshape({-1})};
            }
            Map m(x.sizes());
            Value v = m.f(x);
            v = (
                (v - m.f(kept_mean->reshape(shape))) *
                rsqrt(m.f(kept_var->reshape(shape)) + eps)
            );
            v = given(w) ? v * m.f(w->reshape(shape)) : v;
            v = given(b) ? v + m.f(b->reshape(shape)) : v;
            return {
                m.result(x.scalar_type(), v),
                blank({0}, at::kFloat),
                blank({0}, at::kFloat)
            };
        }

        Three native_batch_norm_backward(
            const T& grad,
            const T& x,
            const OptTensor& w,
            const OptTensor& kept_mean,
            const OptTensor& kept_var,
            const OptTensor& mean,
            const OptTensor& rstd,
            bool training,
            double eps,
            Mask3 wanted
        ) {
            const auto shape = channels(x);
            const std::vector<int64_t> flat{x.size(1)};
            std::vector<int64_t> wide(x.dim(), 1);
            wide[1] = x.size(1);
            if (training) {
                auto [dx, dw, db] = (
                    normalized_backward(
                        grad,
                        x,
                        mean->reshape(wide),
                        rstd->reshape(wide),
                        around(x),
                        reshaped(w, shape),
                        shape,
                        wanted
                    )
                );
                return {dx, reshaped(dw, flat), reshaped(db, flat)};
            }
            const auto like = given(w) ? w->scalar_type() : x.scalar_type();
            std::vector<int64_t> others{0};
            for (int64_t i = 2; i < x.dim(); ++i) {
                others.push_back(i);
            }
            T dx, dw, db;
            if (wanted[0]) {
                Map m(x.sizes());
                const Value v = m.f(grad) * rsqrt(m.f(kept_var->reshape(shape)) + eps);
                dx = (
                    m.result(x.scalar_type(), given(w) ? v * m.f(w->reshape(shape)) : v)
                );
            }
            if (wanted[1]) {
                Map m(x.sizes());
                const Value v = (
                    (m.f(x) - m.f(kept_mean->reshape(shape))) *
                    rsqrt(m.f(kept_var->reshape(shape)) + eps)
                );
                dw = m.result(at::kFloat, v * m.f(grad)).sum(others).to(like);
            }
            if (wanted[2]) {
                db = grad.sum(others, false, at::kFloat).to(like);
            }
            return {dx, dw, db};
        }

        std::tuple<T, T, T, T> batch_norm_with_update(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            T& kept_mean,
            T& kept_var,
            double momentum,
            double eps
        ) {
            const auto [y, mean, var] = (
                face::native_batch_norm(
                    x, w, b, kept_mean, kept_var, true, momentum, eps
                )
            );
            return {y, mean, var, blank({0}, at::kByte)};
        }

        Three batch_norm_backward(
            const T& grad,
            const T& x,
            const T& w,
            const OptTensor& kept_mean,
            const OptTensor& kept_var,
            const OptTensor& mean,
            const OptTensor& var,
            bool update,
            double eps,
            Mask3 wanted,
            const T&
        ) {
            return (
                face::native_batch_norm_backward(
                    grad, x, w, kept_mean, kept_var, mean, var, update, eps, wanted
                )
            );
        }

        Three batch_norm_legit(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            T& kept_mean,
            T& kept_var,
            bool training,
            double momentum,
            double eps
        ) {
            return (
                face::native_batch_norm(
                    x, w, b, kept_mean, kept_var, training, momentum, eps
                )
            );
        }

        Three batch_norm_no_stats(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            bool,
            double momentum,
            double eps
        ) {
            return face::native_batch_norm(x, w, b, {}, {}, true, momentum, eps);
        }

        std::tuple<T, T> batch_norm_update_stats(
            const T& x,
            const OptTensor& kept_mean,
            const OptTensor& kept_var,
            double momentum
        ) {
            const auto [y, mean, rstd] = face::native_batch_norm(
                x, {}, {}, kept_mean, kept_var, true, momentum, 0
            );
            return {mean, var_of(rstd)};
        }

        // ---- softmax ----

        T& softmax_out(const T& x, int64_t dim, bool, T& out) {
            fit(out, x.sizes());
            if (x.dim() == 0) {
                return out.fill_(1);
            }
            if (x.numel()) {
                const int d = static_cast<int>(at::maybe_wrap_dim(dim, x.dim()));
                settle(
                    out,
                    bridge().softmax(input(x), d, false, held_as(out.scalar_type()))
                );
            }
            return out;
        }

        // Softmax with 0 for a row of -inf only: a query that sees no key.
        T safe_softmax(const T& x, int64_t dim, std::optional<at::ScalarType> dtype) {
            T out = at::softmax(x, dim, dtype);
            Map m(out);
            const Value p = m.f(out);
            m.to(out, where((m.f(x) == -INFINITY) & (p != p), 0.0, p));
            m.run();
            return out;
        }

        T& log_softmax_out(const T& x, int64_t dim, bool, T& out) {
            fit(out, x.sizes());
            if (x.dim() == 0) {
                return out.fill_(0);
            }
            if (x.numel()) {
                const int d = static_cast<int>(at::maybe_wrap_dim(dim, x.dim()));
                settle(
                    out, bridge().softmax(input(x), d, true, held_as(out.scalar_type()))
                );
            }
            return out;
        }

        T& softmax_backward_out(
            const T& grad, const T& y, int64_t dim, at::ScalarType, T& out
        ) {
            fit(out, y.sizes());
            if (y.numel() == 0) {
                return out;
            }
            Map p(y.sizes());
            const Input product = p.held(DType::fp32, p.f(grad) * p.f(y));
            const Tensor sum = bridge().reduce(
                ReduceOp::sum, product, dim_bits({{dim}}, y.dim()), true, DType::fp32
            );
            Map m(out);
            m.to(out, m.f(y) * (m.f(grad) - m(sum)));
            m.run();
            return out;
        }

        T& log_softmax_backward_out(
            const T& grad, const T& y, int64_t dim, at::ScalarType, T& out
        ) {
            fit(out, y.sizes());
            if (y.numel() == 0) {
                return out;
            }
            const Tensor sum = bridge().reduce(
                ReduceOp::sum,
                input(grad),
                dim_bits({{dim}}, y.dim()),
                true,
                DType::fp32
            );
            Map m(out);
            m.to(out, m.f(grad) - exp(m.f(y)) * m(sum));
            m.run();
            return out;
        }

        // ---- attention ----

        int64_t sdp_choice(
            const T& q,
            const T& k,
            const T& v,
            const OptTensor& mask,
            double dropout,
            bool causal,
            std::optional<double>,
            bool
        ) {
            const at::Context& on = at::globalContext();
            const bool train = (
                at::GradMode::is_enabled() &&
                (q.requires_grad() || k.requires_grad() || v.requires_grad())
            );
            const bool fits = (
                (
                    on.userEnabledFlashSDP() || on.userEnabledMemEfficientSDP() ||
                    on.userEnabledOverrideableSDP()
                ) &&
                q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && dropout == 0 &&
                q.size(0) == k.size(0) && k.size(0) == v.size(0) &&
                k.size(1) == v.size(1) && k.size(1) && q.size(1) % k.size(1) == 0 &&
                q.numel() && k.numel() && v.numel() &&
                !(given(mask) && (mask->requires_grad() || mask->dim() > 4)) &&
                bridge().attends(
                    held_as(q.scalar_type()),
                    {q.size(2), q.size(3)},
                    {v.size(2), v.size(3)},
                    !given(mask) && !causal && !train && q.size(1) == k.size(1)
                )
            );
            return (
                static_cast<int64_t>(
                    fits ? at::SDPBackend::overrideable : at::SDPBackend::math
                )
            );
        }

        AttentionCall how(
            const T& q, const OptTensor& mask, bool causal, std::optional<double> scale
        ) {
            AttentionCall call;
            call.mask = ranked(mask, 4);
            call.causal = causal;
            call.scale = scale.value_or(1 / std::sqrt(static_cast<double>(q.size(-1))));
            return call;
        }

        using Attention9 = std::tuple<T, T, T, T, c10::SymInt, c10::SymInt, T, T, T>;

        Attention9 attention(
            const T& q,
            const T& k,
            const T& v,
            const OptTensor& mask,
            double,
            bool causal,
            bool,
            std::optional<double> scale
        ) {
            const bool train = (
                q.requires_grad() || k.requires_grad() || v.requires_grad()
            );
            const auto r = (
                bridge().attention(
                    input(q), input(k), input(v), how(q, mask, causal, scale), train
                )
            );
            const T none = blank({0}, at::kFloat);
            return {
                make(r.out, q.scalar_type()),
                train ? make(r.lse, at::kFloat) : none,
                none,
                none,
                q.size(2),
                k.size(2),
                none,
                none,
                none
            };
        }

        std::tuple<T, T, T, T> attention_backward(
            const T& grad,
            const T& q,
            const T& k,
            const T& v,
            const T& mask,
            std::array<bool, 4>,
            const T& out,
            const T& lse,
            const T&,
            const T&,
            c10::SymInt,
            c10::SymInt,
            double,
            bool causal,
            const T&,
            const T&,
            std::optional<double> scale
        ) {
            const AttentionCall call = how(q, mask, causal, scale);
            Tensor sums;
            if (lse.numel() == 0) {
                sums = bridge().attention(input(q), input(k), input(v), call, true).lse;
            }
            const auto g = (
                bridge().attention_backward(
                    input(grad),
                    input(q),
                    input(k),
                    input(v),
                    input(out),
                    sums ? Input(sums) : input(lse),
                    call
                )
            );
            return {
                make(g[0], q.scalar_type()),
                make(g[1], k.scalar_type()),
                make(g[2], v.scalar_type()),
                T()
            };
        }

        // The projection of a multi-head attention, split into q, k and v heads.
        Three transform_qkv(const T& qkv, const T& bias, int64_t heads) {
            const int64_t n = qkv.size(0), s = qkv.size(1), d = qkv.size(2) / 3;
            const T t = (qkv + bias)
                            .reshape({n, s, 3, heads, d / heads})
                            .permute({2, 0, 3, 1, 4});
            const T q = t.select(0, 0) / std::sqrt(static_cast<double>(d / heads));
            return {q, t.select(0, 1).contiguous(), t.select(0, 2).contiguous()};
        }

        std::tuple<T, T> multi_head(
            const T& q,
            const T& k,
            const T& v,
            int64_t,
            int64_t heads,
            const T& qkv_weight,
            const T& qkv_bias,
            const T& proj_weight,
            const T& proj_bias,
            const OptTensor& mask,
            bool need_weights,
            bool average,
            std::optional<int64_t> mask_type
        ) {
            const int64_t n = q.size(0), d = q.size(2);
            const auto split = [&](const T& x, int64_t i) {
                const T w = qkv_weight.narrow(0, i * d, d);
                const T y = given(qkv_bias)
                    ? face::linear(x, w, qkv_bias.narrow(0, i * d, d))
                    : face::linear(x, w, {});
                return y.reshape({n, x.size(1), heads, d / heads}).transpose(1, 2);
            };
            const T a = split(q, 0), b = split(k, 1), c = split(v, 2);
            OptTensor keep;
            if (given(mask)) {
                // Type 1 is a padding mask [N, S]; the others broadcast as they are.
                T m = mask->to(at::kBool).logical_not();
                keep = mask_type.value_or(-1) == 1 ? m.reshape({n, 1, 1, -1})
                    : m.dim() == 3 ? m.reshape({n, heads, m.size(1), m.size(2)})
                                   : m;
            }
            T y, weights;
            if (need_weights) {
                T scores = (
                    at::matmul(a, b.mT()) / std::sqrt(static_cast<double>(d / heads))
                );
                scores = (
                    keep ? scores.masked_fill(keep->logical_not(), -INFINITY) : scores
                );
                weights = at::softmax(scores, -1);
                y = at::matmul(weights, c);
                weights = average ? weights.mean(1) : weights;
            } else {
                y = at::scaled_dot_product_attention(a, b, c, keep);
            }
            return {
                face::linear(
                    y.transpose(1, 2).reshape({n, q.size(1), d}), proj_weight, proj_bias
                ),
                weights
            };
        }

        T masked_softmax(
            const T& x,
            const T& mask,
            std::optional<int64_t> dim,
            std::optional<int64_t> type
        ) {
            T m = mask.to(at::kBool);
            if (m.dim() == 2 && x.dim() == 4) {
                m = type.value_or(-1) == 0 ? m.reshape({1, 1, m.size(0), m.size(1)})
                                           : m.reshape({m.size(0), 1, 1, m.size(1)});
            }
            return at::softmax(x.masked_fill(m, -INFINITY), dim.value_or(x.dim() - 1));
        }

        // One layer of nn.TransformerEncoder in inference.
        T encoder_layer(
            const T& x,
            int64_t width,
            int64_t heads,
            const T& qkv_weight,
            const T& qkv_bias,
            const T& proj_weight,
            const T& proj_bias,
            bool gelu,
            bool first,
            double eps,
            const T& w1,
            const T& b1,
            const T& w2,
            const T& b2,
            const T& fw1,
            const T& fb1,
            const T& fw2,
            const T& fb2,
            const OptTensor& mask,
            std::optional<int64_t> type
        ) {
            const auto norm = [&](const T& t, const T& w, const T& b) {
                return std::get<0>(face::layer_norm(t, {width}, w, b, eps));
            };
            const auto attend = [&](const T& t) {
                return (
                    std::get<0>(multi_head(
                        t,
                        t,
                        t,
                        width,
                        heads,
                        qkv_weight,
                        qkv_bias,
                        proj_weight,
                        proj_bias,
                        mask,
                        false,
                        true,
                        type
                    ))
                );
            };
            const auto forward = [&](const T& t) {
                const T h = face::linear(t, fw1, fb1);
                return face::linear(gelu ? at::gelu(h) : at::relu(h), fw2, fb2);
            };
            if (first) {
                const T y = x + attend(norm(x, w1, b1));
                return y + forward(norm(y, w2, b2));
            }
            const T y = norm(x + attend(x), w1, b1);
            return norm(y + forward(y), w2, b2);
        }

    }  // namespace

    KNN_OPS(m) {
        op(m, "mm.out", &mm_out);
        op(m, "bmm.out", &bmm_out);
        op(m, "addmm.out", &addmm_out);
        op(m, "_addmm_activation.out", &addmm_activation_out);
        op(m, "baddbmm.out", &addmm_out);
        op(m, "addmv.out", &addmv_out);
        op(m, "addbmm.out", &addbmm_out);
        op_new(m, "addbmm", &addbmm_out);
        op_in_place(m, "addbmm_", &addbmm_out);
        op(m, "dot", &dot);
        op(m, "vdot", &vdot);
        op(m, "linear", &linear);
        op(m, "linear_backward", &linear_backward);

        op(m, "convolution_overrideable", &convolution);
        op(m, "convolution_backward_overrideable", &convolution_backward);

        op(m, "native_layer_norm", &native_layer_norm);
        op(m, "native_layer_norm_backward", &native_layer_norm_backward);
        op(m, "native_group_norm", &native_group_norm);
        op(m, "native_group_norm_backward", &native_group_norm_backward);
        op(m, "native_batch_norm", &native_batch_norm);
        op(m, "native_batch_norm_backward", &native_batch_norm_backward);
        op(m, "_batch_norm_with_update", &batch_norm_with_update);
        op(m, "batch_norm_backward", &batch_norm_backward);
        op(m, "_native_batch_norm_legit", &batch_norm_legit);
        op(m, "_native_batch_norm_legit.no_stats", &batch_norm_no_stats);
        op(m, "batch_norm_update_stats", &batch_norm_update_stats);

        op(m, "_safe_softmax", &safe_softmax);
        op(m, "_softmax.out", &softmax_out);
        op(m, "_log_softmax.out", &log_softmax_out);
        op(m, "_softmax_backward_data.out", &softmax_backward_out);
        op(m, "_log_softmax_backward_data.out", &log_softmax_backward_out);
        op(m, "_masked_softmax", &masked_softmax);

        op(m, "_fused_sdp_choice", &sdp_choice);
        op(m, "_scaled_dot_product_fused_attention_overrideable", &attention);
        op(
            m,
            "_scaled_dot_product_fused_attention_overrideable_backward",
            &attention_backward
        );
        op(m, "_transform_bias_rescale_qkv", &transform_qkv);
        op(m, "_native_multi_head_attention", &multi_head);
        op(m, "_transformer_encoder_layer_fwd", &encoder_layer);
    }

}  // namespace knn::face

namespace at::native {
    REGISTER_PRIVATEUSE1_DISPATCH(_fused_sdp_choice_stub, &knn::face::sdp_choice);
}
