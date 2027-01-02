// Matrix products, normalisation, softmax and multi-head attention.
#include <algorithm>
#include <numeric>
#include <c10/core/GradMode.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>

#include "bridge/placing.hpp"
#include "face/digits.hpp"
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

        // out = a b + bias, for matrices of any leading dims; `totals`: as the
        // bridge's.
        void product(
            const T& a,
            const T& b,
            const OptTensor& bias,
            const T& out,
            Tensor* totals = nullptr
        ) {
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
                const T more = given(bias) ? *bias : T();
                out.copy_(integer_product(a, b, more, 1, 1, out.scalar_type()));
                return;
            }
            settle(
                out,
                bridge().matmul(
                    input(a),
                    factor(b),
                    input(bias),
                    held_as(out.scalar_type()),
                    true,
                    {},
                    totals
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
            const bool whole = !a.is_floating_point() && !a.is_complex();
            if (whole && a.size(-1) != 0 && a.scalar_type() == b.scalar_type()) {
                // Integers take the factors as integers, as torch does.
                const T r = (
                    integer_product(a, b, self, alpha.toLong(), beta.toLong(), type)
                );
                fit(out, sizes);
                return out.copy_(r);
            }
            if (!out.is_floating_point() || a.size(-1) == 0) {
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
            if (beta.equal(1) && alpha.equal(1) && self.sizes() == out.sizes()) {
                const Input more = input(self);
                if (more.dtype() == DType::bf16 || more.dtype() == DType::fp32) {
                    const DType held = held_as(type);
                    settle(
                        out, bridge().matmul(input(a), factor(b), {}, held, false, more)
                    );
                    return out;
                }
            }
            const Input p = bridge().matmul(input(a), factor(b), {}, DType::fp32);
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
            TORCH_CHECK(
                out.scalar_type() == a.scalar_type(),
                "self and batch1 must have the same dtype, but got ",
                out.scalar_type(),
                " and ",
                a.scalar_type()
            );
            fit(out, {a.size(1), b.size(2)});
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

        // Matrices of rows side by side, [t, s, c], where flattening them would copy:
        // s is no whole tiles, and little of the last one is padding.
        T matrices_of(const T& x) {
            const int64_t s = x.dim() < 3 ? 0 : x.size(-2), c = x.size(-1);
            const bool copies = s % 32 != 0 && s >= 16 && x.is_contiguous();
            const int64_t t = copies && c ? x.numel() / (s * c) : 0;
            return t > 1 && t <= 4096 ? x.view({t, s, c}) : T();
        }

        // `type`: of the weight's gradient and the bias', else x's and `grad`'s.
        std::tuple<T, T, T> linear_backward_as(
            const T& x,
            const T& grad,
            const T& w,
            Mask3 wanted,
            std::optional<at::ScalarType> type
        ) {
            const auto made = type.value_or(x.scalar_type());
            const T one = w.dim() == 1 ? w.unsqueeze(0) : w;
            const T g = w.dim() == 1 ? grad.unsqueeze(-1) : grad;
            if (g.dim() > 2 && g.is_floating_point() && !g.is_complex()) {
                // the rows of both in the order that the gradient's have in memory
                const Input in = input(g);
                const Dims order = order_of(in.view);
                const auto to = sizes_of(order), back = sizes_of(inverse(order));
                // not where rows are left out between them: no order mends that
                if (
                    order.back() == g.dim() - 1 && rows_apart(in) &&
                    !rows_apart(input(g.permute(to)))
                ) {
                    auto [dx, dw, db] = (
                        linear_backward_as(
                            x.permute(to), g.permute(to), one, wanted, type
                        )
                    );
                    dx = dx.defined() ? dx.permute(back) : dx;
                    dw = dw.defined() ? dw.reshape(w.sizes()) : dw;
                    return {dx, dw, db};
                }
            }
            const int64_t n = one.size(0) ? g.numel() / one.size(0) : 0;
            T dx, dw, db;
            if (wanted[0]) {
                dx = face::linear(g, one.t(), {});
            }
            // The bias' gradient, the sums of g, is made beside the weight's.
            Tensor sums;
            Tensor* const totals = wanted[2] && w.dim() == 2 ? &sums : nullptr;
            const T gs = matrices_of(g), xs = gs.defined() ? matrices_of(x) : T();
            if (wanted[1] && xs.defined()) {
                dw = (
                    make(
                        bridge().summed_matmul(
                            input(gs.mT()), input(xs), held_as(made), true, totals
                        ),
                        made
                    )
                );
            } else if (wanted[1]) {
                const T gt = g.reshape({n, one.size(0)}).t();
                const T rows = x.reshape({n, one.size(1)});
                dw = blank({one.size(0), one.size(1)}, made);
                product(gt, rows, {}, dw, totals);
            }
            if (sums) {
                db = make(sums, made);
            } else if (wanted[2]) {
                std::vector<int64_t> all(g.dim() - 1);
                std::iota(all.begin(), all.end(), 0);
                db = (
                    w.dim() == 1
                        ? g.sum(type)
                        : !all.empty()
                            ? g.sum(all, false, type)
                            : type
                                ? g.to(*type, false, true)
                                : g.clone()
                );
            }
            return {dx, wanted[1] ? dw.reshape(w.sizes()) : dw, db};
        }

        std::tuple<T, T, T> linear_backward(
            const T& x, const T& grad, const T& w, Mask3 wanted
        ) {
            return linear_backward_as(x, grad, w, wanted, {});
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

        // A statistic that may lie in a larger storage, without a copy: a view of it.
        T statistic(const Input& in) {
            const T whole = make(Input(in.base), at::kFloat);
            const View& v = in.view;
            if (v == View::whole(in.base.shape)) {
                return whole;
            }
            return (whole.as_strided(sizes_of(v.sizes), sizes_of(v.strides), v.offset));
        }

        // y, mean and the variance in the place torch has 1 / std: only the backward
        // below reads it. Without `center` the mean is 0 and none is given; not `keep`:
        // y alone.
        Three normalized(
            const T& x,
            uint32_t over,
            const OptTensor& w,
            const OptTensor& b,
            double eps,
            bool center = true,
            nn::Tail tail = nn::Tail::None,
            std::optional<at::ScalarType> type = {},
            bool ones = false,
            bool keep = true
        ) {
            const auto float_type = at::kFloat, made = type.value_or(x.scalar_type());
            if (x.numel() == 0) {
                auto kept = x.sizes().vec();
                for (int64_t i = 0; i < x.dim(); ++i) {
                    kept[i] = over >> i & 1 ? 1 : kept[i];
                }
                const auto zeros = at::zeros(kept, x.options().dtype(float_type));
                return {
                    at::empty(x.sizes(), x.options().dtype(made)), zeros, zeros.clone()
                };
            }
            const int rank = static_cast<int>(x.dim());
            const auto r = (
                bridge().normalize(
                    input(x),
                    over,
                    ranked(w, rank),
                    ranked(b, rank),
                    eps,
                    center,
                    tail,
                    held_as(made),
                    ones,
                    keep
                )
            );
            return {
                make(r.y, made),
                r.mean ? statistic(r.mean) : T(),
                r.rstd ? statistic(r.rstd) : T()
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
            const auto g = bridge().normalize_backward(
                input(grad),
                input(x),
                mean.defined() ? cast(mean, DType::fp32) : Input{},
                cast(rstd, DType::fp32),
                over,
                ranked(w, static_cast<int>(x.dim())),
                dims(affine),
                held_as(like),
                wanted,
                true
            );
            return {
                wanted[0] ? make(g.x, x.scalar_type()) : T(),
                wanted[1] ? make(g.weight, affine, like) : T(),
                wanted[2] ? make(g.bias, affine, like) : T()
            };
        }

        // The last n of so many dims.
        uint32_t last(size_t rank, size_t n) {
            return ((1u << rank) - 1) & ~((1u << (rank - n)) - 1);
        }

        uint32_t last(const T& x, size_t n) {
            return last(static_cast<size_t>(x.dim()), n);
        }

        // Rows [.., W] for a normalisation over each. Where they are neither the rows
        // of matrices in tiles nor heads side by side, which its kernels take, they are
        // brought into one matrix [rows, W] first: a read and a write.
        class Rows {
        public:
            // `ordered`: one matrix in the order of x's dims, whatever its own is;
            // `heads`: what lies as heads side by side is taken so.
            explicit Rows(const T& x, bool ordered = false, bool heads = false) :
                x_(x), seen_(x) {
                const bool turns = (
                    x.dim() > 1 && x.numel() && x.size(-1) >= 32 &&
                    (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat)
                );
                heads = heads && turns && !ordered && bridge().takes_heads(input(x));
                if (turns && !heads && (ordered || !in_tile_rows(input(x)))) {
                    const T one = matrix(x);
                    seen_ = one.defined() ? one : x;
                    alone_ = one.defined();
                }
                kept_ = turns && !alone_ && in_tile_rows(input(x));
            }

            const T& x() const {
                return seen_;
            }

            // x's gradient as x() lies.
            T beside(const T& grad) const {
                if (alone_) {
                    const T one = matrix(grad);
                    return one.defined() ? one : grad.reshape(seen_.sizes());
                }
                if (!kept_ || grad.scalar_type() != x_.scalar_type()) {
                    return grad;
                }
                const Input in = input(grad);
                const Dims order = order_of(input(x_).view);
                if (in_tile_rows(in) && order_of(in.view) == order) {
                    return grad;
                }
                const Input made = bridge().move(permuted(in, order));
                return make(permuted(made, inverse(order)), grad.scalar_type());
            }

            // A value a row, [.., 1], and back.
            T of_rows(const T& t) const {
                return alone_ && t.defined() ? t.reshape({seen_.size(0), 1}) : t;
            }

            T back(const T& t) const {
                if (!alone_ || !t.defined()) {
                    return t;
                }
                auto sizes = x_.sizes().vec();
                sizes.back() = t.size(-1);
                return t.reshape(sizes);
            }

        private:
            // One matrix of all rows, in the order of the dims: as they lie, or a copy.
            static T matrix(const T& t) {
                const Input in = input(t);
                const std::vector<int64_t> sizes{t.numel() / t.size(-1), t.size(-1)};
                if (in_order(in.view, in.base.shape)) {
                    const T one = t.reshape(sizes);
                    if (in_tile_rows(input(one))) {
                        return one;
                    }
                }
                const Input made = bridge().rows(in);
                return made ? make(made, t.scalar_type()) : T();
            }

            const T& x_;
            T seen_;
            bool alone_ = false;  // x() is a matrix of its own
            bool kept_ = false;   // x() is x, in tile rows
        };

        Three over_rows(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            double eps,
            bool center = true,
            bool keep = true
        ) {
            const Rows rows(x, false, true);
            const T& seen = rows.x();
            const auto [y, mean, rstd] = normalized(
                seen, last(seen, 1), w, b, eps, center, nn::Tail::None, {}, false, keep
            );
            return {rows.back(y), rows.back(mean), rows.back(rstd)};
        }

        Three over_rows_backward(
            const T& grad,
            const T& x,
            const T& mean,
            const T& rstd,
            const OptTensor& w,
            Mask3 wanted
        ) {
            const Rows rows(x);
            const T& seen = rows.x();
            const auto [dx, dw, db] = (
                normalized_backward(
                    rows.beside(grad),
                    seen,
                    rows.of_rows(mean),
                    rows.of_rows(rstd),
                    last(seen, 1),
                    w,
                    x.sizes().slice(x.dim() - 1),
                    wanted
                )
            );
            return {rows.back(dx), dw, db};
        }

        std::tuple<T, T> rms_norm_of(
            const T& x,
            Ints shape,
            const OptTensor& w,
            std::optional<double> eps,
            bool keep
        ) {
            TORCH_CHECK(
                x.dim() >= static_cast<int64_t>(shape.size()) &&
                    x.sizes().slice(x.dim() - shape.size()) == shape,
                "rms_norm: the last dims of an input of size ",
                x.sizes(),
                " are not normalized_shape ",
                shape
            );
            const double least = eps.value_or(std::numeric_limits<float>::epsilon());
            const auto [y, none, rstd] =

                shape.size() == 1
                ? over_rows(x, w, {}, least, false, keep)
                : normalized(x, last(x, shape.size()), w, {}, least, false);
            return {y, rstd};
        }

        std::tuple<T, T> fused_rms_norm(
            const T& x, Ints shape, const OptTensor& w, std::optional<double> eps
        ) {
            return rms_norm_of(x, shape, w, eps, true);
        }

        // Whether a call written as others may be made as one: no gradient will read
        // what those leave for it, and nothing looks at them, a trace, a mode or a
        // transform of functions.
        bool alone(std::initializer_list<const T*> inputs) {
            const bool learns = (
                at::GradMode::is_enabled() &&
                !c10::impl::tls_local_dispatch_key_set().excluded_.has(
                    c10::DispatchKey::AutogradFunctionality
                )
            );
            return !c10::impl::TorchDispatchModeTLS::any_modes_set() &&
                std::ranges::all_of(inputs, [&](const T* t) {
                    return (
                        !t->defined() ||
                        (
                            kept::is_real(*t) && !(learns && t->requires_grad()) &&
                            !t->_fw_grad(0).defined()
                        )
                    );
                });
        }

        const T& or_none(const OptTensor& t) {
            static const T none;
            return t ? *t : none;
        }

        // torch's own form is a chain of calls; this one's gradient is the pair's.
        T rms_norm(
            const T& x, Ints shape, const OptTensor& w, std::optional<double> eps
        ) {
            if (alone({&x, &or_none(w)})) {
                const at::AutoDispatchBelowADInplaceOrView below;
                return std::get<0>(rms_norm_of(x, shape, w, eps, false));
            }
            return std::get<0>(at::_fused_rms_norm(x, shape, w, eps));
        }

        std::tuple<T, T> fused_rms_norm_backward(
            const T& grad,
            const T& x,
            Ints shape,
            const T& rstd,
            const OptTensor& w,
            std::array<bool, 2> wanted
        ) {
            const Mask3 asked{wanted[0], wanted[1] && given(w), false};
            const auto [dx, dw, none] = (
                shape.size() == 1
                    ? over_rows_backward(grad, x, T(), rstd, w, asked)
                    : normalized_backward(
                        grad, x, T(), rstd, last(x, shape.size()), w, shape, asked
                    )
            );
            return {dx, dw};
        }

        // Images [N, C, ..] for a normalisation over their pixels, whose order is
        // nothing to it: taken as x has them in memory. take() gives x, or its
        // gradient, so, each row of a matrix a pixel, for which there is a quick
        // kernel. To bring an image there is a read and a write, less than the
        // reductions and maps that take any other.
        class Images {
        public:
            explicit Images(const T& x) : sizes_(x.sizes()) {
                for (int64_t d = 0; d < x.dim(); ++d) {
                    order_.push_back(d);
                }
                if (x.dim() < 3 || !x.numel()) {
                    return;
                }
                const View view = input(x).view;
                std::stable_sort(order_.begin() + 2, order_.end(), [&](int a, int b) {
                    return view.strides[a] > view.strides[b];
                });
            }

            // The pixels in the order of x's in memory.
            T turn(const T& x) const {
                return x.permute(order_);
            }

            T take(const T& x) const {
                const T seen = turn(x);
                const bool turns = (
                    x.dim() > 2 && x.numel() > x.size(0) * x.size(1) &&
                    (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat)
                );
                const Input in = turns ? input(seen) : Input{};
                return (
                    !turns || in_pixel_tiles(in)
                        ? seen
                        : make(bridge().pixels(in), x.scalar_type())
                );
            }

            // take()'s with the groups a dim of their own. The pixels are one more, but
            // of images in no quick kernel's order: apart, their matrices stay whole.
            static std::vector<int64_t> split(const T& seen, int64_t groups) {
                std::vector<int64_t> sizes{seen.size(0), groups, seen.size(1) / groups};
                const auto pixels = seen.sizes().slice(2);
                if (seen.dim() < 4 || in_pixel_tiles(input(seen))) {
                    sizes.push_back(c10::multiply_integers(pixels));
                } else {
                    sizes.insert(sizes.end(), pixels.begin(), pixels.end());
                }
                return sizes;
            }

            // What was made of take()'s, in any shape of its order, as x is seen.
            T back(const T& y) const {
                return y.defined() ? back(y, sizes_[0], sizes_[1]) : y;
            }

            // The same of another number of images or channels.
            T back(const T& y, int64_t n, int64_t c) const {
                std::vector<int64_t> sizes, places(order_.size());
                for (size_t k = 0; k < order_.size(); ++k) {
                    sizes.push_back(sizes_[order_[k]]);
                    places[order_[k]] = k;
                }
                sizes[0] = n;
                sizes[1] = c;
                return y.reshape(sizes).permute(places);
            }

        private:
            std::vector<int64_t> order_;
            Ints sizes_;
        };

        // Few channels leave a tile almost empty: many such images are one of all their
        // channels, side by side, with as many times the groups.
        bool narrow(const T& x) {
            const int64_t n = x.size(0), c = x.size(1);
            return x.dim() > 2 && c < 16 && n > 1 && n * c >= 16 && x.numel() > n * c;
        }

        T side_by_side(const T& x) {
            std::vector<int64_t> order;
            for (int64_t d = 0; d < x.dim(); ++d) {
                order.push_back((d + 2) % x.dim());
            }
            const int64_t all = x.size(0) * x.size(1);
            return x.permute(order).reshape({1, -1, all}).transpose(1, 2);
        }

        // side_by_side() undone, of a tensor of its shape.
        T one_by_one(const T& y, const T& like) {
            if (!y.defined()) {
                return y;
            }
            std::vector<int64_t> sizes, places;
            for (int64_t d = 0; d < like.dim(); ++d) {
                sizes.push_back(like.size((d + 2) % like.dim()));
                places.push_back((d + like.dim() - 2) % like.dim());
            }
            return y.transpose(1, 2).reshape(sizes).permute(places);
        }

        OptTensor repeated(const OptTensor& t, int64_t n) {
            return given(t) ? OptTensor(t->repeat({n})) : t;
        }

        Three over_groups(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            int64_t groups,
            double eps,
            nn::Tail tail = nn::Tail::None
        ) {
            const int64_t n = x.size(0), c = x.size(1);
            if (narrow(x)) {
                const auto [y, mean, rstd] = (
                    over_groups(
                        side_by_side(x),
                        repeated(w, n),
                        repeated(b, n),
                        n * groups,
                        eps,
                        tail
                    )
                );
                return {
                    one_by_one(y, x),
                    mean.reshape({n, groups}),
                    rstd.reshape({n, groups})
                };
            }
            const Images images(x);
            const T seen = images.take(x);
            const auto sizes = Images::split(seen, groups);
            std::vector<int64_t> affine(sizes.size() - 1, 1);
            affine[0] = groups;
            affine[1] = c / groups;
            auto [y, mean, rstd] = (
                normalized(
                    seen.reshape(sizes),
                    last(sizes.size(), sizes.size() - 2),
                    reshaped(w, affine),
                    reshaped(b, affine),
                    eps,
                    true,
                    tail
                )
            );
            return {
                images.back(y), mean.reshape({n, groups}), rstd.reshape({n, groups})
            };
        }

        Three native_group_norm(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            int64_t,
            int64_t,
            int64_t,
            int64_t groups,
            double eps
        ) {
            return over_groups(x, w, b, groups, eps);
        }

        Three native_group_norm_backward(
            const T& grad,
            const T& x,
            const T& mean,
            const T& rstd,
            const OptTensor& w,
            int64_t n,
            int64_t c,
            int64_t,
            int64_t groups,
            Mask3 wanted
        ) {
            if (narrow(x)) {
                const auto like = given(w) ? w->scalar_type() : x.scalar_type();
                const auto [dx, dw, db] = face::native_group_norm_backward(
                    side_by_side(grad),
                    side_by_side(x),
                    mean,
                    rstd,
                    given(w) ? repeated(w->to(at::kFloat), n) : w,  // so are the sums
                    1,
                    n * c,
                    0,
                    n * groups,
                    wanted
                );
                const auto sum = [&](const T& each) {
                    return each.defined() ? each.reshape({n, c}).sum(0).to(like) : each;
                };
                return {one_by_one(dx, x), sum(dw), sum(db)};
            }
            const Images images(x);
            const T seen = images.take(x);
            const auto sizes = Images::split(seen, groups);
            std::vector<int64_t> affine(sizes.size() - 1, 1), kept(sizes.size(), 1);
            affine[0] = kept[1] = groups;
            affine[1] = c / groups;
            kept[0] = n;
            auto [dx, dw, db] = (
                normalized_backward(
                    images.take(grad).reshape(sizes),
                    seen.reshape(sizes),
                    mean.reshape(kept),
                    rstd.reshape(kept),
                    last(sizes.size(), sizes.size() - 2),
                    reshaped(w, affine),
                    affine,
                    wanted
                )
            );
            return {images.back(dx), reshaped(dw, {c}), reshaped(db, {c})};
        }

        // x normalised over several last dims, with a weight an element. The groups'
        // kernel makes the statistics and dx; its columns are the dim that lies
        // innermost in memory, so x stays where it is: seen as images [n, columns,
        // pixels..] of one group, or, where that dim is not normalised over, of a group
        // a column.
        class Planes {
        public:
            Planes(const T& x, int64_t over) :
                sizes_(x.sizes()), lead_(x.dim() - over) {
                const View view = input(x).view;
                int64_t c = x.dim() - 1;
                for (int64_t d = c - 1; d >= 0; --d) {
                    const bool nearer = view.strides[d] < view.strides[c];
                    c = x.size(d) != 1 && (x.size(c) == 1 || nearer) ? d : c;
                }
                for (int64_t d = 0; d < lead_; ++d) {
                    if (d != c) {
                        order_.push_back(d);
                    }
                }
                images_ = order_.size();
                order_.push_back(c);
                for (int64_t d = lead_; d < x.dim(); ++d) {
                    if (d != c) {
                        order_.push_back(d);
                    }
                }
                whole_ = c >= lead_;
            }

            // Few columns leave tiles empty, and no kernel takes them.
            bool narrow() const {
                return sizes_[order_[images_]] < 16;
            }

            // Whether the columns are normalised over: one group.
            bool whole() const {
                return whole_;
            }

            // x, a tensor of its sizes, or of some of them and else 1.
            T seen(const T& t) const {
                const T turned = t.permute(order_);
                std::vector<int64_t> sizes{1};
                for (int64_t k = 0; k < turned.dim(); ++k) {
                    if (k < images_) {
                        sizes[0] *= turned.size(k);
                    } else {
                        sizes.push_back(turned.size(k));
                    }
                }
                return turned.reshape(sizes);
            }

            // One such, with the leading dims or without them (1), as x is seen.
            T back(const T& t, bool leading, bool others) const {
                if (!t.defined()) {
                    return t;
                }
                std::vector<int64_t> sizes, places(order_.size());
                for (size_t k = 0; k < order_.size(); ++k) {
                    const int64_t d = order_[k];
                    sizes.push_back((d < lead_ ? leading : others) ? sizes_[d] : 1);
                    places[d] = k;
                }
                return t.reshape(sizes).permute(places);
            }

            // A weight, of the last dims, as a tensor of x's rank.
            T ranked(const T& w) const {
                std::vector<int64_t> sizes(lead_, 1);
                sizes.insert(sizes.end(), w.sizes().begin(), w.sizes().end());
                return w.reshape(sizes);
            }

        private:
            Ints sizes_;
            int64_t lead_, images_ = 0;  // leading dims, and those that are images
            std::vector<int64_t> order_;
            bool whole_ = false;
        };

        // Whether several dims are normalised over as Planes.
        bool in_planes(const T& x, size_t over) {
            return (
                over > 1 && x.numel() > 1 && !Planes(x, over).narrow() &&
                (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat)
            );
        }

        // [n, groups] as values of images of so many dims.
        T of_images(const T& kept, int64_t rank) {
            std::vector<int64_t> sizes(rank, 1);
            sizes[0] = kept.size(0);
            sizes[1] = kept.size(1);
            return kept.reshape(sizes);
        }

        Three over_planes(
            const T& x, size_t over, const OptTensor& w, const OptTensor& b, double eps
        ) {
            const Planes planes(x, over);
            const T seen = planes.seen(x);
            const Images images(seen);
            const T taken = images.take(seen);
            const int64_t groups = planes.whole() ? 1 : taken.size(1);
            auto [y, mean, rstd] = over_groups(taken, {}, {}, groups, eps);
            if (given(w) || given(b)) {
                const auto affine = [&](const T& t) {
                    const T one = planes.seen(planes.ranked(t));
                    return planes.whole() ? images.take(one) : images.turn(one);
                };
                Map m(taken.sizes());
                Value v = (
                    (m.f(taken) - m.f(of_images(mean, taken.dim()))) *
                    m.f(of_images(rstd, taken.dim()))
                );
                v = given(w) ? v * m.f(affine(*w)) : v;
                v = given(b) ? v + m.f(affine(*b)) : v;
                y = m.result(x.scalar_type(), v);
            }
            return {
                planes.back(images.back(y), true, true),
                planes.back(mean, true, false),
                planes.back(rstd, true, false)
            };
        }

        Three over_planes_backward(
            const T& grad,
            const T& x,
            const T& mean,
            const T& rstd,
            size_t over,
            const OptTensor& w,
            Ints affine,
            Mask3 wanted
        ) {
            const Planes planes(x, over);
            const T seen = planes.seen(x);
            const Images images(seen);
            const T taken = images.take(seen), g = images.take(planes.seen(grad));
            const int64_t n = taken.size(0), c = taken.size(1);
            const int64_t groups = planes.whole() ? 1 : c;
            const T means = planes.seen(mean).reshape({n, groups});
            const T rstds = planes.seen(rstd).reshape({n, groups});
            const auto like = given(w) ? w->scalar_type() : x.scalar_type();
            T dx, dw, db;
            if (wanted[0]) {
                // weighted gradients rounded to bf16 would add to dx's error: 2.3e-3
                // for 1.7e-3, so the kernel takes them, and x, in fp32
                T weighted = g, wide = taken;
                if (given(w)) {
                    const T one = planes.seen(planes.ranked(*w));
                    Map m(taken.sizes());
                    const Value by = (
                        m.f(planes.whole() ? images.take(one) : images.turn(one))
                    );
                    weighted = m.result(at::kFloat, m.f(g) * by);
                    wide = taken.to(at::kFloat);
                }
                dx = std::get<0>(face::native_group_norm_backward(
                    weighted,
                    wide,
                    means,
                    rstds,
                    {},
                    n,
                    c,
                    0,
                    groups,
                    {true, false, false}
                ));
                dx = planes.back(images.back(dx), true, true).to(x.scalar_type());
            }
            // terms of a weight an element, summed over the images with the dims in
            // memory's order, columns last; the sum then lies as w does
            const auto summed = [&](const T& terms) {
                std::vector<int64_t> dims{0};
                if (!planes.whole()) {
                    dims.push_back(terms.dim() - 1);
                }
                const T each = terms.movedim(1, -1).sum(dims, true, at::kFloat);
                const T sum = (
                    images.back(each.movedim(-1, 1), 1, planes.whole() ? c : 1)
                );
                const T made = planes.back(sum, false, true).reshape(affine).to(like);
                const Input in = input(made);
                return (
                    in_order(in.view, in.base.shape)
                        ? made
                        : make(bridge().move(in), like)
                );
            };
            if (wanted[1]) {
                Map m(taken.sizes());
                const Value v = (
                    (m.f(taken) - m.f(of_images(means, taken.dim()))) *
                    m.f(of_images(rstds, taken.dim())) * m.f(g)
                );
                dw = summed(m.result(at::kFloat, v));
            }
            if (wanted[2]) {
                db = summed(g);
            }
            return {dx, dw, db};
        }

        Three layer_norm(
            const T& x,
            Ints shape,
            const OptTensor& w,
            const OptTensor& b,
            double eps,
            bool keep
        ) {
            TORCH_CHECK(
                !shape.empty(),
                "Expected normalized_shape to be at least 1-dimensional, i.e., "
                "containing at least one element, but got normalized_shape = ",
                shape
            );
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
            if (shape.size() == 1) {
                return over_rows(x, w, b, eps, true, keep);
            }
            return (
                in_planes(x, shape.size())
                    ? over_planes(x, shape.size(), w, b, eps)
                    : normalized(x, last(x, shape.size()), w, b, eps)
            );
        }

        Three native_layer_norm(
            const T& x, Ints shape, const OptTensor& w, const OptTensor& b, double eps
        ) {
            return face::layer_norm(x, shape, w, b, eps, true);
        }

        T layer_norm_alone(
            const T& x,
            c10::SymIntArrayRef shape,
            const OptTensor& w,
            const OptTensor& b,
            double eps,
            bool
        ) {
            const auto sizes = c10::asIntArrayRefSlowOpt(shape);
            if (sizes && alone({&x, &or_none(w), &or_none(b)})) {
                const at::AutoDispatchBelowADInplaceOrView below;
                return std::get<0>(face::layer_norm(x, *sizes, w, b, eps, false));
            }
            return at::native::layer_norm_symint(x, shape, w, b, eps, false);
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
            const size_t over = shape.size();
            if (over == 1) {
                return over_rows_backward(grad, x, mean, rstd, w, wanted);
            }
            return (
                in_planes(x, over)
                    ? over_planes_backward(grad, x, mean, rstd, over, w, shape, wanted)
                    : normalized_backward(
                        grad, x, mean, rstd, last(x, over), w, shape, wanted
                    )
            );
        }

        // Images::take()'s as one of all their pixels, [1, C, pixels], and back: a
        // batch normalisation is one of its groups of a channel. None where they lie
        // otherwise, or on several cards, whose statistics are combined.
        OptTensor joined(const T& x) {
            if (x.dim() < 3 || !x.numel()) {
                return {};
            }
            const Input in = input(x);
            if (!in_pixel_tiles(in) || in.base.placement.kind == Placement::kSplit) {
                return {};
            }
            return x.transpose(0, 1).reshape({1, x.size(1), -1});
        }

        T parted(const T& y, const T& like) {
            auto sizes = like.sizes().vec();
            std::swap(sizes[0], sizes[1]);
            return y.defined() ? y.reshape(sizes).transpose(0, 1) : y;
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

        // The running statistics' step: in place, both in one call. `var(m)`: the
        // variance as the map has it.
        template <typename Var>
        void follow(
            const OptTensor& kept_mean,
            const OptTensor& kept_var,
            const T& mean,
            double momentum,
            int64_t n,
            Var var
        ) {
            if (!given(kept_mean) || !mean.numel()) {
                return;
            }
            Map m(*kept_mean);
            const Value v = var(m);
            const Value a = m(*kept_mean), b = m(*kept_var);
            const double unbiased = static_cast<double>(n) / static_cast<double>(n - 1);
            m.to(*kept_mean, a * (1 - momentum) + m(mean.reshape({-1})) * momentum);
            m.to(*kept_var, b * (1 - momentum) + v * (momentum * unbiased));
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
                const Images images(x);
                const T seen = images.take(x);
                const OptTensor one = joined(seen);
                const int64_t c = x.size(1);
                auto [y, mean, rstd] = (
                    one
                        ? over_groups(*one, w, b, c, eps)
                        : normalized(
                            seen, around(x), reshaped(w, shape), reshaped(b, shape), eps
                        )
                );
                y = images.back(one ? parted(y, seen) : y);
                const int64_t n = c ? x.numel() / c : 0;
                follow(kept_mean, kept_var, mean, momentum, n, [&](Map& m) {
                    const Value r = m(rstd.reshape({-1}));
                    return 1.0 / (r * r) - eps;
                });
                return {y, mean.reshape({-1}), rstd.reshape({-1})};
            }
            const auto times = [&](Map& m, const std::vector<int64_t>& sizes) {
                const Value r = rsqrt(m.f(kept_var->reshape(sizes)) + eps);
                return given(w) ? r * m.f(w->reshape(sizes)) : r;
            };
            Map m(x.sizes());
            Value v = m.f(x);
            if (x.numel() > 1 << 20) {
                // y = x by + plus, the two made once a channel: a command more, some 10
                // us, that a small image does not save
                const std::vector<int64_t> flat{x.size(1)};
                Map few(flat);
                const Value r = times(few, flat), less = few.f(*kept_mean) * r;
                const T by = few.make(at::kFloat, r);
                const T plus = (
                    few.make(at::kFloat, given(b) ? few.f(*b) - less : -less)
                );
                few.run();
                v = v * m.f(by.reshape(shape)) + m.f(plus.reshape(shape));
            } else {
                v = (v - m.f(kept_mean->reshape(shape))) * times(m, shape);
                v = given(b) ? v + m.f(b->reshape(shape)) : v;
            }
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
                const Images images(x);
                const T seen = images.take(x), g = images.take(grad);
                const OptTensor one = joined(seen), of_one = joined(g);
                if (one && of_one) {
                    const int64_t c = x.size(1), all = one->size(2);
                    const auto [dx, dw, db] = (
                        face::native_group_norm_backward(
                            *of_one, *one, *mean, *rstd, w, 1, c, all, c, wanted
                        )
                    );
                    return {images.back(parted(dx, seen)), dw, db};
                }
                auto [dx, dw, db] = (
                    normalized_backward(
                        g,
                        seen,
                        mean->reshape(wide),
                        rstd->reshape(wide),
                        around(x),
                        reshaped(w, shape),
                        shape,
                        wanted
                    )
                );
                return {images.back(dx), reshaped(dw, flat), reshaped(db, flat)};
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
            TORCH_CHECK(
                x.numel(),
                "input tensor must have at least one element, but got input_sizes = ",
                x.sizes()
            );
            const Images images(x);
            const T seen = images.take(x);
            const auto made = bridge().statistics(input(seen), around(seen));
            const std::vector<int64_t> flat{x.size(1)};
            const T mean = make(made.first, at::kFloat).reshape(flat);
            const T var = make(made.second, at::kFloat).reshape(flat);
            const int64_t n = x.numel() / x.size(1);
            follow(kept_mean, kept_var, mean, momentum, n, [&](Map& m) {
                return m(var);
            });
            return {mean, var};
        }

        // One of each image and channel is a group normalisation with a channel a
        // group.
        T instance_norm(
            const T& x,
            const OptTensor& w,
            const OptTensor& b,
            const OptTensor& kept_mean,
            const OptTensor& kept_var,
            bool of_input,
            double momentum,
            double eps,
            bool cudnn
        ) {
            const bool kept = given(kept_mean) || given(kept_var);
            // a trace's sizes may be symbols
            const auto n = x.dim() < 3 ? c10::SymInt(0) : x.sym_size(0);
            const auto c = x.dim() < 3 ? c10::SymInt(0) : x.sym_size(1);
            if (kept || !of_input || x.dim() < 3 || x.sym_numel() == 0) {
                return (
                    at::native::instance_norm(
                        x, w, b, kept_mean, kept_var, of_input, momentum, eps, cudnn
                    )
                );
            }
            const auto rest = x.sym_numel() / (n * c);
            const int64_t groups = c.guard_int(__FILE__, __LINE__);
            return (
                std::get<0>(
                    at::native_group_norm_symint(x, w, b, n, c, rest, groups, eps)
                )
            );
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

        template <bool log>
        T& softmax_backward_out(
            const T& grad, const T& y, int64_t dim, at::ScalarType, T& out
        ) {
            fit(out, y.sizes());
            if (y.dim() == 0) {
                return out.fill_(0);
            }
            if (y.numel()) {
                const int d = static_cast<int>(at::maybe_wrap_dim(dim, y.dim()));
                const DType held = held_as(out.scalar_type());
                settle(
                    out, bridge().softmax_backward(input(grad), input(y), d, log, held)
                );
            }
            return out;
        }

        // ---- multi-head attention ----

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
                return std::get<0>(face::layer_norm(t, {width}, w, b, eps, false));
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

        // What torch's bilinear and its gradients are made of: the sum over `sumdim` of
        // the product of three operands, each with dims of size 1 where `expand` says
        // so. torch takes one position of dim `along` at a time; here it is as many as
        // leave what two operands make small, and these are the two whose product needs
        // the least memory.
        T trilinear(
            const T& i1,
            const T& i2,
            const T& i3,
            at::IntArrayRef expand1,
            at::IntArrayRef expand2,
            at::IntArrayRef expand3,
            at::IntArrayRef sumdim,
            int64_t along
        ) {
            constexpr int64_t kMost = 1 << 27;  // elements of what two of them make
            const int64_t dims = i1.dim() + expand1.size();
            const auto in = [](at::IntArrayRef some, int64_t d) {
                return std::find(some.begin(), some.end(), d) != some.end();
            };

            struct Factor {
                T x;
                std::string dims;  // a letter for each

                bool has(int64_t d) const {
                    return dims.find(char('a' + d)) != std::string::npos;
                }
            };

            std::vector<int64_t> sizes(dims, 1);
            std::vector<Factor> factors;
            const at::IntArrayRef expands[] = {expand1, expand2, expand3};
            for (const T* const x : {&i1, &i2, &i3}) {
                Factor factor{*x, {}};
                for (int64_t d = 0; d < dims; ++d) {
                    if (!in(expands[factors.size()], d)) {
                        sizes[d] = std::max(sizes[d], x->size(factor.dims.size()));
                        factor.dims += char('a' + d);
                    }
                }
                factors.push_back(factor);
            }
            // The dims of the product of all factors but `last`, and its elements.
            const auto pair = [&](size_t last) {
                std::pair<std::string, double> made{{}, 1};
                for (int64_t d = 0; d < dims; ++d) {
                    const bool third = factors[last].has(d);
                    const bool first = factors[(last + 1) % 3].has(d);
                    if (
                        (first || factors[(last + 2) % 3].has(d)) &&
                        (third || !in(sumdim, d))
                    ) {
                        made.first += char('a' + d);
                        made.second *= sizes[d];
                    }
                }
                return made;
            };
            const int64_t all = sizes[along];
            // What lies between the two products at a time, and then in all.
            const auto held = [&](size_t last) {
                const auto [made, elements] = pair(last);
                const bool parts = made.find(char('a' + along)) != std::string::npos;
                const double least = parts ? elements / all : elements;
                return std::pair{
                    std::max(least, std::min<double>(elements, kMost)), elements
                };
            };
            size_t last = 2;
            for (const size_t other : {0, 1}) {
                if (held(other) < held(last)) {
                    last = other;
                }
            }
            const auto [middle, elements] = pair(last);
            int64_t some = all;
            if (elements > kMost && middle.find(char('a' + along)) != std::string::npos) {
                some = std::clamp<int64_t>(kMost / (elements / all), 1, all);
                some = some < 32 ? some : some / 32 * 32;  // whole tiles
            }
            std::string out;
            for (int64_t d = 0; d < dims; ++d) {
                if (!in(sumdim, d)) {
                    out += char('a' + d);
                }
            }
            std::vector<T> parts;
            for (int64_t at = 0; at < all; at += some) {
                const auto part = [&](const Factor& factor) {
                    const size_t dim = factor.dims.find(char('a' + along));
                    const bool whole = (
                        dim == std::string::npos || factor.x.size(dim) == 1
                    );
                    return whole
                        ? factor.x
                        : factor.x.narrow(dim, at, std::min(some, all - at));
                };
                const Factor& a = factors[last == 0], & b = factors[last == 2 ? 1 : 2];
                const Factor& c = factors[last];
                const T two = (
                    at::einsum(a.dims + "," + b.dims + "->" + middle, {part(a), part(b)})
                );
                const T three = (
                    at::einsum(middle + "," + c.dims + "->" + out, {two, part(c)})
                );
                if (!parts.empty() && in(sumdim, along)) {
                    parts[0] = parts[0] + three;
                } else {
                    parts.push_back(three);
                }
            }
            return parts.size() == 1 ? parts[0] : at::cat(parts, out.find('a' + along));
        }

    }  // namespace

    at::Tensor matmul_plus(
        const at::Tensor& a,
        const at::Tensor& b,
        const std::optional<at::Tensor>& bias,
        const at::Tensor& plus,
        std::optional<at::ScalarType> type
    ) {
        const auto made = type.value_or(a.scalar_type());
        const DType held = held_as(made);
        return (
            make(
                bridge().matmul(input(a), factor(b), input(bias), held, false, input(plus)),
                made
            )
        );
    }

    at::Tensor product(
        const at::Tensor& a,
        const at::Tensor& b,
        const std::optional<at::Tensor>& bias,
        const std::optional<at::Tensor>& plus,
        std::optional<at::ScalarType> type,
        const std::optional<at::Tensor>& scale
    ) {
        const auto made = type.value_or(a.scalar_type());
        const Input out = (
            bridge().matmul(
                input(a),
                factor(b),
                input(bias),
                held_as(made),
                false,
                input(plus),
                nullptr,
                input(scale)
            )
        );
        return make(out, made);
    }

    std::tuple<at::Tensor, at::Tensor, at::Tensor> linear_gradients(
        const at::Tensor& x,
        const at::Tensor& grad,
        const at::Tensor& w,
        std::array<bool, 3> wanted,
        at::ScalarType type
    ) {
        return linear_backward_as(x, grad, w, wanted, type);
    }

    at::Tensor group_norm(
        const at::Tensor& x,
        int64_t groups,
        const std::optional<at::Tensor>& weight,
        const std::optional<at::Tensor>& bias,
        double eps,
        nn::Tail tail
    ) {
        TORCH_CHECK(
            x.dim() >= 2 && groups > 0 && x.size(1) % groups == 0,
            "group_norm: the channels of an input of size ",
            x.sizes(),
            " are not ",
            groups,
            " groups"
        );
        return std::get<0>(over_groups(x, weight, bias, groups, eps, tail));
    }

    std::tuple<at::Tensor, at::Tensor, at::Tensor> norm_of_rows(
        const at::Tensor& x,
        const std::optional<at::Tensor>& weight,
        const std::optional<at::Tensor>& bias,
        double eps,
        at::ScalarType type,
        bool ones,
        bool center,
        bool keep
    ) {
        const int64_t width = x.size(-1);
        const auto own = [&](const OptTensor& t) {
            return given(t) && t->numel() != width;
        };
        // rows of values that are a matrix' own take the matrices as x has them
        const bool apart = own(weight) || own(bias);
        const Dims order = order_of(input(x).view);
        const bool turned = !std::is_sorted(order.begin(), order.end());
        const bool whole = in_tile_rows(input(x)) && !turned;
        if (apart && !whole && x.size(-2) % 32 != 0) {
            const auto [y, mean, rstd] = over_rows(x, {}, {}, eps, center, keep);
            Map m(x.sizes());
            Value v = m.f(y);
            if (given(weight)) {
                v = v * (ones ? m.f(*weight) + 1.0 : m.f(*weight));
            }
            v = given(bias) ? v + m.f(*bias) : v;
            return {m.result(type, v), mean, rstd};
        }
        const Rows rows(x, apart && turned, !apart);
        const T seen = apart ? rows.back(rows.x()) : rows.x();
        const auto flat = [&](const OptTensor& t) {
            return own(t) ? t : reshaped(t, {width});
        };
        const auto [y, mean, rstd] = (
            normalized(
                seen,
                last(seen, 1),
                flat(weight),
                flat(bias),
                eps,
                center,
                nn::Tail::None,
                type,
                ones,
                keep
            )
        );
        if (apart) {
            return {y, mean, rstd};
        }
        return {rows.back(y), rows.back(mean), rows.back(rstd)};
    }

    KNN_OPS(m) {
        op(m, "mm.out", &mm_out);
        op(m, "bmm.out", &bmm_out);
        op(m, "_trilinear", &trilinear);
        op(m, "addmm.out", &addmm_out);
        op(m, "_addmm_activation.out", &addmm_activation_out);
        op(m, "baddbmm.out", &addmm_out);
        op_new(m, "baddbmm", &addmm_out);
        op(m, "addmv.out", &addmv_out);
        op(m, "addbmm.out", &addbmm_out);
        op_new(m, "addbmm", &addbmm_out);
        op_in_place(m, "addbmm_", &addbmm_out);
        op(m, "dot", &dot);
        op(m, "vdot", &vdot);
        op(m, "linear", &linear);
        op(m, "linear_backward", &linear_backward);

        op(m, "native_layer_norm", &native_layer_norm);
        op(m, "native_layer_norm_backward", &native_layer_norm_backward);
        op(m, "_fused_rms_norm", &fused_rms_norm);
        op(m, "_fused_rms_norm_backward", &fused_rms_norm_backward);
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
        op(m, "_softmax_backward_data.out", &softmax_backward_out<false>);
        op(m, "_log_softmax_backward_data.out", &softmax_backward_out<true>);
        op(m, "_masked_softmax", &masked_softmax);

        op(m, "_transform_bias_rescale_qkv", &transform_qkv);
        op(m, "_native_multi_head_attention", &multi_head);
        op(m, "_transformer_encoder_layer_fwd", &encoder_layer);
    }

    KNN_COMPOSED(m) {
        op(m, "layer_norm", &layer_norm_alone);
        op(m, "rms_norm", &rms_norm);
        op(m, "instance_norm", &instance_norm);
    }

}  // namespace knn::face
