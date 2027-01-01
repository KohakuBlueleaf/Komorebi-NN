// Scaled dot product attention: by the device's kernel, or made of matmul and softmax
// where that does not take the call.
#include <ATen/Context.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/transformers/attention.h>
#include <ATen/native/transformers/sdp_utils_cpp.h>

#include "face/recorded.hpp"
#include "face/op.hpp"
#include "face/random.hpp"

namespace knn::face {

    bool& sums_kept() {
        thread_local bool kept = false;
        return kept;
    }

    namespace {

        using T = at::Tensor;

        // `mask` with leading dims of size 1 up to rank 4.
        T wide(const T& mask) {
            std::vector<int64_t> sizes(4 - mask.dim(), 1);
            sizes.insert(sizes.end(), mask.sizes().begin(), mask.sizes().end());
            return mask.reshape(sizes);
        }

        // ---- attention made of matmul, softmax and matmul ----

        // Of the weights: the share dropped, and the numbers that say which.
        struct Dropout {
            double share = 0;
            Draw draw{};
        };

        // What runs where the device's kernel does not take a call. Scores are fp32,
        // and so are weights, but those that a product of bf16 takes: with one fp32
        // operand it is the vector unit's, some 60 times slower. When they do not fit
        // in memory, the queries are taken in slices.
        class Composed {
        public:
            Composed(
                const T& q,
                const T& k,
                const T& v,
                const OptTensor& mask,
                bool causal,
                double scale,
                const Dropout& dropout
            ) :
                q_(q),
                k_(k),
                v_(v),
                mask_(given(mask) ? wide(*mask) : T()),
                causal_(causal),
                scale_(scale),
                dropout_(dropout),
                heads_(q.size(1)),
                rows_(q.size(2)),
                halves_(
                    q.scalar_type() == at::kBFloat16 &&
                    k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16
                ) {
                // Query heads that share a key head are more queries of that head.
                if (heads_ != k.size(1)) {
                    if (mask_.defined() && (mask_.size(1) > 1 || mask_.size(2) > 1)) {
                        mask_ = joined(
                            mask_.expand({mask_.size(0), heads_, rows_, mask_.size(3)})
                        );
                    }
                    q_ = joined(q);
                }
            }

            T forward() {
                std::vector<T> parts;
                in_slices(0, q_.size(2), [&](int64_t first, int64_t n) {
                    T p = weights(first, n, halves_ ? at::kBFloat16 : at::kFloat);
                    if (dropout_.share > 0) {
                        drop(p, {p}, first);
                    }
                    parts.push_back(product(p, v_, q_.scalar_type()));
                });
                return apart(parts.size() == 1 ? parts[0] : at::cat(parts, 2));
            }

            // The gradients of q, k and v, and with `learns` that of the scores.
            std::array<T, 4> backward(const T& grad_in, bool learns) {
                const T grad = heads_ == k_.size(1) ? grad_in : joined(grad_in);
                std::vector<T> dq, ds;
                T dk, dv, keys = k_;
                if (halves_) {
                    // A row of dscores sums to 0, but not once it is rounded: what is
                    // left must not meet what all keys share.
                    const T sum = k_.sum({2}, true, at::kFloat);
                    const double each = 1.0 / static_cast<double>(k_.size(2));
                    Map m(k_.sizes());
                    keys = m.result(at::kBFloat16, m.f(k_) - m.f(sum) * each);
                }
                in_slices(0, q_.size(2), [&](int64_t first, int64_t n) {
                    const T g = grad.narrow(2, first, n),
                            p = weights(first, n, at::kFloat);
                    // With t = g v': dscores = p (t - sum(p t)).
                    const T t = product(g, v_.mT(), at::kFloat);
                    T kept = p;  // the weights the values met
                    if (dropout_.share > 0) {
                        kept = at::empty_like(p);
                        drop(p, {kept, t}, first);
                    }
                    const T mean = dot(p, t);
                    Map m(t);
                    m.to(t, m.f(p) * (m.f(t) - m.f(mean)) * scale_);
                    m.run();
                    const bool half = halves_ && g.scalar_type() == at::kBFloat16;
                    const T by = half ? t.to(at::kBFloat16) : t;
                    const T of = half ? kept.to(at::kBFloat16) : kept;
                    const T to_q = product(by, keys, q_.scalar_type());
                    T to_k = product(by.mT(), q_.narrow(2, first, n), at::kFloat);
                    T to_v = product(of.mT(), g, at::kFloat);
                    to_k = dk.defined() ? dk + to_k : to_k;
                    to_v = dv.defined() ? dv + to_v : to_v;
                    // All memory is had: a slice counts whole or not at all.
                    dq.push_back(to_q);
                    if (learns) {
                        ds.push_back(t);
                    }
                    dk = to_k;
                    dv = to_v;
                });
                return {
                    apart(dq.size() == 1 ? dq[0] : at::cat(dq, 2)),
                    dk.to(k_.scalar_type()),
                    dv.to(v_.scalar_type()),
                    learns ? apart(ds.size() == 1 ? ds[0] : at::cat(ds, 2)) : T()
                };
            }

        private:
            // [B, H, S, X] as [B, key heads, S H / key heads, X], and back.
            T joined(const T& t) const {
                return t.reshape({t.size(0), k_.size(1), -1, t.size(3)});
            }

            T apart(const T& t) const {
                return heads_ == k_.size(1)
                    ? t
                    : t.reshape({t.size(0), heads_, rows_, t.size(3)});
            }

            // Dropout of the queries from `first` on: to[0] = that of p, to[1] its own.
            // The queries lead the numbering, so that a slice goes on where one ended.
            void drop(const T& p, const std::vector<T>& to, int64_t first) const {
                const auto turned = [](const T& t) {
                    return t.permute({2, 0, 1, 3});
                };
                const T from = turned(p);
                Map m(from);
                Draw draw = dropout_.draw;
                draw.offset += Bridge::random_count({
                    first,
                    from.size(1),
                    from.size(2),
                    from.size(3)
                });
                const double keep = 1 - dropout_.share, by = keep > 0 ? 1 / keep : 0;
                const Value kept = m.draw(RandomKind::uniform, draw) < keep;
                m.to(turned(to[0]), where(kept, m.f(from) * by, 0));
                if (to.size() > 1) {
                    const T other = turned(to[1]);
                    m.to(other, where(kept, m.f(other) * by, 0));
                }
                m.run();
            }

            static T product(const T& a, const T& b, at::ScalarType dtype) {
                return make(
                    bridge().matmul(input(a), input(b), {}, held_as(dtype)), dtype
                );
            }

            // The sum of a b over the last dim, kept.
            static T dot(const T& a, const T& b) {
                Map m(a.sizes());
                const Input ab = m.held(DType::fp32, m.f(a) * m.f(b));
                return (
                    make(
                        bridge().reduce(ReduceOp::sum, ab, 1u << 3, true, DType::fp32),
                        at::kFloat
                    )
                );
            }

            // Runs f(first, count) over `count` rows, in halves where memory ends.
            template <class F>
            static void in_slices(int64_t first, int64_t count, const F& f) {
                constexpr int64_t least = 32;
                try {
                    f(first, count);
                    return;
                } catch (const OutOfMemory&) {
                    if (count <= least) {
                        throw;
                    }
                }
                const int64_t half = (count / 2 + least - 1) / least * least;
                in_slices(first, half, f);
                in_slices(first + half, count - half, f);
            }

            // softmax(q k' scale + mask) of `n` queries, as `dtype`; 0 for one that
            // sees no key.
            T weights(int64_t first, int64_t n, at::ScalarType dtype) const {
                const T q = q_.narrow(2, first, n);
                const auto scaled = [&] {
                    Map s(q.sizes());
                    return s.result(at::kFloat, s.f(q) * scale_);
                };
                const T scores = product(halves_ ? q : scaled(), k_.mT(), at::kFloat);
                const bool masked = causal_ || mask_.defined();
                if (masked || halves_) {
                    Map m(scores);
                    Value x = halves_ ? m.f(scores) * scale_ : m.f(scores);
                    if (mask_.defined()) {
                        const T part = (
                            mask_.size(2) > 1 ? mask_.narrow(2, first, n) : mask_
                        );
                        x = (
                            part.scalar_type() == at::kBool
                                ? where(m(part), x, -INFINITY)
                                : x + m.f(part)
                        );
                    }
                    if (causal_) {
                        const Value row = (
                            rem(
                                m.index(2) + static_cast<double>(first),
                                static_cast<double>(rows_)
                            )
                        );
                        x = where(m.index(3) <= row, x, -INFINITY);
                    }
                    m.to(scores, x);
                    m.run();
                }
                const T p = (make(
                    bridge().softmax(input(scores), 3, false, held_as(dtype)), dtype
                ));
                if (masked) {
                    Map m(p);
                    const Value x = m.f(p);
                    m.to(p, where((m.f(scores) == -INFINITY) & (x != x), 0.0, x));
                    m.run();
                }
                return p;
            }

            T q_, k_, v_, mask_;
            bool causal_;
            double scale_;
            Dropout dropout_;
            int64_t heads_, rows_;
            bool halves_;  // q, k and v are bf16
        };

        // ---- attention ----

        int64_t sdp_choice(
            const T& q,
            const T& k,
            const T& v,
            const OptTensor& mask,
            double,
            bool,
            std::optional<double>,
            bool
        ) {
            const at::Context& on = at::globalContext();
            const bool fits = (
                (
                    on.userEnabledFlashSDP() || on.userEnabledMemEfficientSDP() ||
                    on.userEnabledOverrideableSDP()
                ) &&
                q.dim() == 4 && k.dim() == 4 && v.dim() == 4 &&
                q.sym_size(0) == k.sym_size(0) && k.sym_size(0) == v.sym_size(0) &&
                k.sym_size(1) == v.sym_size(1) && k.sym_size(1) != 0 &&
                q.sym_size(1) % k.sym_size(1) == 0 && q.sym_numel() != 0 &&
                k.sym_numel() != 0 && v.sym_numel() != 0 &&
                !(given(mask) && mask->dim() > 4)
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
            if (given(mask)) {
                call.mask = input(wide(*mask));
            }
            call.causal = causal;
            call.scale = scale.value_or(1 / std::sqrt(static_cast<double>(q.size(-1))));
            return call;
        }

        // The gradient of a mask, of `scores` [B, H, Sq, Sk] and as large as the mask:
        // that of the scores over `scale` times 1 / scale, summed over what the mask
        // was broadcast over.
        T mask_gradient(const T& mask, const T& scores, double scale) {
            const T like = wide(mask);
            uint32_t over = 0;
            for (int i = 0; i < 4; ++i) {
                over |= uint32_t(like.size(i) != scores.size(i)) << i;
            }
            T sums = scores;
            if (over != 0) {
                sums = (
                    make(
                        bridge().reduce(
                            ReduceOp::sum, input(scores), over, true, DType::fp32
                        ),
                        at::kFloat
                    )
                );
            }
            Map m(sums);
            return (
                m.result(mask.scalar_type(), m.f(sums) * (1 / scale))
                .reshape(mask.sizes())
            );
        }

        using Attention9 = std::tuple<T, T, T, T, c10::SymInt, c10::SymInt, T, T, T>;

        // The numbers of a call's dropout as its gradient is given them.
        Draw draw_of(double share, const T& seed, const T& offset) {
            if (share == 0) {
                return {};
            }
            return told(seed.data_ptr<int64_t>(), offset.data_ptr<int64_t>());
        }

        // A mask alike for all queries of a head, whose rows the kernels read; not one
        // whose gradient is asked for.
        bool reads_rows(const OptTensor& mask, const T& k, bool learns) {
            return (
                given(mask) && !learns && mask->dim() >= 2 && mask->size(-2) == 1 &&
                mask->size(-1) == k.size(2) && k.size(2) > 1
            );
        }

        // Asks `question`, Bridge::attends or attends_backward, about one call.
        bool kernel(
            bool (Bridge::*question)(DType, const Dims&, const Dims&, bool) const,
            const T& q,
            const T& k,
            const T& v,
            const AttentionCall& call,
            bool lengths = false  // the kernel reads the mask's rows itself
        ) {
            const bool plain = (
                !(call.mask && call.causal && !lengths) && call.scale >= kLeastScale
            );
            return (bridge().*question)(
                held_as(q.scalar_type()),
                {q.size(2), q.size(3)},
                {v.size(2), v.size(3)},
                plain
            );
        }

        Attention9 attention(
            const T& q,
            const T& k,
            const T& v,
            const OptTensor& mask,
            double share,
            bool causal,
            bool,
            std::optional<double> scale
        ) {
            AttentionCall call = how(q, mask, causal, scale);
            const T none = blank({0}, at::kFloat);
            T out, sums = none, seed = none, offset = none;
            if (share > 0) {
                // q heads that share a k head are more rows of it
                const int64_t rows = q.size(2) * (q.size(1) / k.size(1));
                call.dropout = share;
                call.draw = next_draw(
                    {rows, q.size(0), k.size(1), k.size(2)}, std::nullopt
                );
                // int64: a scalar tensor is float32 unless told, which rounds them
                seed = (
                    at::scalar_tensor(static_cast<int64_t>(call.draw.seed), at::kLong)
                );
                offset = (
                    at::scalar_tensor(static_cast<int64_t>(call.draw.offset), at::kLong)
                );
                tell(call.draw, seed.data_ptr<int64_t>(), offset.data_ptr<int64_t>());
            }
            const bool learns = given(mask) && mask->requires_grad();
            const bool trains = (
                sums_kept() || q.requires_grad() || k.requires_grad() ||
                v.requires_grad() || learns
            );
            const bool lengths = reads_rows(mask, k, learns);
            const bool backward = (
                trains && kernel(&Bridge::attends_backward, q, k, v, call, lengths)
            );
            // With dropout both directions go one way: the composed form numbers the
            // weights of shared heads differently.
            const bool composed = share > 0 && trains && !backward;
            if (!composed && kernel(&Bridge::attends, q, k, v, call, lengths)) {
                const bool with_sums = backward;
                const auto r = (
                    bridge().attention(input(q), input(k), input(v), call, with_sums)
                );
                out = make(r.out, q.scalar_type());
                sums = with_sums ? make(r.lse, at::kFloat) : none;
            } else {
                const Dropout dropout{share, call.draw};
                out = Composed(q, k, v, mask, causal, call.scale, dropout).forward();
            }
            return {out, sums, none, none, q.size(2), k.size(2), seed, offset, none};
        }

        std::tuple<T, T, T, T> attention_backward(
            const T& grad,
            const T& q,
            const T& k,
            const T& v,
            const T& mask,
            std::array<bool, 4> asks,
            const T& out,
            const T& lse,
            const T&,
            const T&,
            c10::SymInt,
            c10::SymInt,
            double share,
            bool causal,
            const T& seed,
            const T& offset,
            std::optional<double> scale
        ) {
            AttentionCall call = how(q, mask, causal, scale);
            call.dropout = share;
            call.draw = draw_of(share, seed, offset);
            const OptTensor given_mask = (
                mask.defined() && mask.numel() > 0 ? OptTensor(mask) : OptTensor()
            );
            const bool learns = asks[3] && given_mask.has_value();
            const bool lengths = reads_rows(given_mask, k, learns);
            if (!kernel(&Bridge::attends_backward, q, k, v, call, lengths)) {
                const Dropout dropout{share, call.draw};
                Composed composed(q, k, v, mask, causal, call.scale, dropout);
                const auto g = composed.backward(grad, learns);
                return {
                    g[0],
                    g[1],
                    g[2],
                    learns ? mask_gradient(mask, g[3], call.scale) : T()
                };
            }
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
                    call,
                    learns
                )
            );
            return {
                make(g[0], q.scalar_type()),
                make(g[1], k.scalar_type()),
                make(g[2], v.scalar_type()),
                learns ? mask_gradient(mask, make(g[3], q.scalar_type()), call.scale)
                       : T()
            };
        }

        // torch's scaled_dot_product_attention turns a bool mask into floats before the
        // fused op: here it takes the bool as it is, so that its rows can be read.
        T scaled_dot_product(
            const T& q,
            const T& k,
            const T& v,
            const OptTensor& mask,
            double share,
            bool causal,
            std::optional<double> scale,
            bool gqa
        ) {
            const bool keeps = (
                given(mask) && mask->scalar_type() == at::kBool && !causal &&
                q.dim() == 4 && k.dim() == 4 && v.dim() == 4 &&
                (gqa || q.size(1) == k.size(1))
            );
            if (
                keeps &&
                at::_fused_sdp_choice(q, k, v, mask, share, causal) ==
                    static_cast<int64_t>(at::SDPBackend::overrideable)
            ) {
                return (
                    std::get<0>(at::_scaled_dot_product_fused_attention_overrideable(
                        q, k, v, mask, share, causal, false, scale
                    ))
                );
            }
            return (
                at::native::scaled_dot_product_attention(
                    q, k, v, mask, share, causal, scale, gqa
                )
            );
        }

    }  // namespace

    // At autograd's key: the composite stays the backend's form, which a trace takes
    // apart to the fused op.
    TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
        op(m, "scaled_dot_product_attention", &scaled_dot_product);
    }

    KNN_OPS(m) {
        op(m, "_fused_sdp_choice", &sdp_choice);
        op(m, "_scaled_dot_product_fused_attention_overrideable", &attention);
        op(
            m,
            "_scaled_dot_product_fused_attention_overrideable_backward",
            &attention_backward,
            kept::Drawn<14, 15>()
        );
    }

}  // namespace knn::face

namespace at::native {
    REGISTER_PRIVATEUSE1_DISPATCH(_fused_sdp_choice_stub, &knn::face::sdp_choice);
}
