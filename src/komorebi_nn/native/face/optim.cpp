// The fused optimizers: one call a parameter that writes it and its state in place.
#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using List = at::TensorList;

        // With a gradient scaler: 1 / scale, or nothing when the step is skipped.
        std::optional<double> unscale(
            const OptTensor& scale, const OptTensor& found_inf
        ) {
            if (given(found_inf) && found_inf->item<double>() != 0) {
                return std::nullopt;
            }
            return given(scale) ? 1 / scale->item<double>() : 1.0;
        }

        // A step count or learning rate, on tt or on the host, as one element.
        Value one(Map& m, const T& t) {
            return t.is_cpu() ? m.f(t.item<double>()) : m.f(t.reshape({1}));
        }

        void adam(
            List params,
            List grads,
            List means,
            List squares,
            List most,
            List steps,
            const T& lr,
            double beta1,
            double beta2,
            double decay,
            double eps,
            bool amsgrad,
            bool maximize,
            const OptTensor& scale,
            const OptTensor& found_inf,
            bool decoupled
        ) {
            const auto by = unscale(scale, found_inf);
            if (!by) {
                return;
            }
            for (size_t k = 0; k < params.size(); ++k) {
                if (params[k].numel() == 0) {
                    continue;
                }
                const bool shrink = decay != 0;
                Map m(params[k].sizes());
                Value step, root, keep;
                if (steps[k].is_cpu() && lr.is_cpu()) {
                    const double t = steps[k].item<double>(), rate = lr.item<double>();
                    step = m.f(rate / (1 - std::pow(beta1, t)));
                    root = m.f(1 / std::sqrt(1 - std::pow(beta2, t)));
                    keep = m.f(1 - rate * decay);
                } else {  // once, on the card: nothing is read back
                    Map f(at::IntArrayRef{1});
                    const Value t = one(f, steps[k]), rate = one(f, lr);
                    const T a = f.make(at::kFloat, rate / -expm1(t * std::log(beta1)));
                    const T b = f.make(at::kFloat, rsqrt(-expm1(t * std::log(beta2))));
                    const T c = f.make(at::kFloat, 1.0 - rate * decay);
                    f.run();
                    step = m.f(a);
                    root = m.f(b);
                    keep = m.f(c);
                }
                Value p = m.f(params[k]), g = m.f(grads[k]);
                g = *by == 1 ? g : g * *by;
                g = maximize ? -g : g;
                if (shrink) {
                    if (decoupled) {
                        p = p * keep;
                    } else {
                        g = g + p * decay;
                    }
                }
                const Value a = m.f(means[k]), b = m.f(squares[k]);
                const Value mean = a + (g - a) * (1 - beta1);
                const Value square = b * beta2 + g * g * (1 - beta2);
                const Value top = amsgrad ? max(m.f(most[k]), square) : square;
                // the parameter first: its state lies as it does (Map::whole())
                m.to(params[k], p - step * mean / (sqrt(top) * root + eps));
                if (amsgrad) {
                    m.to(most[k], top);
                }
                m.to(means[k], mean);
                m.to(squares[k], square);
                m.run();
            }
        }

        template <bool decoupled>
        void fused_adam(
            List p,
            List g,
            List m,
            List v,
            List most,
            List steps,
            double lr,
            double beta1,
            double beta2,
            double decay,
            double eps,
            bool amsgrad,
            bool maximize,
            const OptTensor& scale,
            const OptTensor& found
        ) {
            adam(
                p,
                g,
                m,
                v,
                most,
                steps,
                at::scalar_tensor(lr, at::kDouble),
                beta1,
                beta2,
                decay,
                eps,
                amsgrad,
                maximize,
                scale,
                found,
                decoupled
            );
        }

        template <bool decoupled>
        void fused_adam_tensor(
            List p,
            List g,
            List m,
            List v,
            List most,
            List steps,
            const T& lr,
            double beta1,
            double beta2,
            double decay,
            double eps,
            bool amsgrad,
            bool maximize,
            const OptTensor& scale,
            const OptTensor& found
        ) {
            adam(
                p,
                g,
                m,
                v,
                most,
                steps,
                lr,
                beta1,
                beta2,
                decay,
                eps,
                amsgrad,
                maximize,
                scale,
                found,
                decoupled
            );
        }

        void sgd_tensor(
            List params,
            List grads,
            List buffers,
            double decay,
            double momentum,
            const T& lr,
            double dampening,
            bool nesterov,
            bool maximize,
            bool first,
            const OptTensor& scale,
            const OptTensor& found_inf
        ) {
            const auto by = unscale(scale, found_inf);
            if (!by) {
                return;
            }
            for (size_t k = 0; k < params.size(); ++k) {
                if (params[k].numel() == 0) {
                    continue;
                }
                Map m(params[k].sizes());
                const Value p = m.f(params[k]);
                Value g = m.f(grads[k]);
                g = *by == 1 ? g : g * *by;
                g = maximize ? -g : g;
                g = decay ? g + p * decay : g;
                Value kept = g;
                if (momentum) {
                    kept = first ? g : m.f(buffers[k]) * momentum + g * (1 - dampening);
                    g = nesterov ? g + kept * momentum : kept;
                }
                m.to(params[k], p - g * m.f(lr));
                if (momentum) {
                    m.to(buffers[k], kept);
                }
                m.run();
            }
        }

        void sgd(
            List p,
            List g,
            List buffers,
            double decay,
            double momentum,
            double lr,
            double dampening,
            bool nesterov,
            bool maximize,
            bool first,
            const OptTensor& scale,
            const OptTensor& found
        ) {
            sgd_tensor(
                p,
                g,
                buffers,
                decay,
                momentum,
                at::scalar_tensor(lr, at::kDouble),
                dampening,
                nesterov,
                maximize,
                first,
                scale,
                found
            );
        }

        void adagrad_tensor(
            List params,
            List grads,
            List sums,
            List steps,
            const T& lr,
            double lr_decay,
            double decay,
            double eps,
            bool maximize,
            const OptTensor& scale,
            const OptTensor& found_inf
        ) {
            const auto by = unscale(scale, found_inf);
            if (!by) {
                return;
            }
            for (size_t k = 0; k < params.size(); ++k) {
                if (params[k].numel() == 0) {
                    continue;
                }
                Map f(at::IntArrayRef{1});
                const T rate = (
                    f.result(
                        at::kFloat, one(f, lr) / ((one(f, steps[k]) - 1.0) * lr_decay + 1.0)
                    )
                );
                Map m(params[k].sizes());
                const Value p = m.f(params[k]);
                Value g = m.f(grads[k]);
                g = *by == 1 ? g : g * *by;
                g = maximize ? -g : g;
                g = decay ? g + p * decay : g;
                const Value sum = m.f(sums[k]) + g * g;
                m.to(params[k], p - m.f(rate) * g / (sqrt(sum) + eps));
                m.to(sums[k], sum);
                m.run();
            }
        }

        void adagrad(
            List p,
            List g,
            List sums,
            List steps,
            double lr,
            double lr_decay,
            double decay,
            double eps,
            bool maximize,
            const OptTensor& scale,
            const OptTensor& found
        ) {
            adagrad_tensor(
                p,
                g,
                sums,
                steps,
                at::scalar_tensor(lr, at::kDouble),
                lr_decay,
                decay,
                eps,
                maximize,
                scale,
                found
            );
        }

        // ---- the gradient scaler ----

        // A sum is not finite when an element is not, or when fp32 does not hold it: a
        // scale to lower as well.
        void unscale_grads(List grads, T& found_inf, const T& inv_scale) {
            std::vector<T> sums;
            for (const T& g : grads) {
                if (g.numel() == 0) {
                    continue;
                }
                sums.push_back(g.sum(at::kFloat).reshape({1}));
                Map m(g.sizes());
                m.to(g, m.f(g) * m.f(inv_scale));
                m.run();
            }
            if (sums.empty()) {
                return;
            }
            const T all = at::cat(sums);
            Map m(all.sizes());
            const Value sum = m.f(all);
            const T bad = m.result(at::kFloat, where((sum - sum) != 0, m.f(1), 0.0));
            found_inf.copy_(at::maximum(found_inf, bad.amax()));
        }

        T& update_scale(
            T& scale,
            T& tracker,
            const T& found_inf,
            double growth,
            double backoff,
            int64_t every
        ) {
            Map m(scale.sizes());
            const Value s = m.f(scale), n = m(tracker) + 1.0, bad = m.f(found_inf) > 0;
            const Value grown = s * growth, due = n == static_cast<double>(every);
            // Growing stops before infinity.
            const Value next = where(due & (grown < INFINITY), grown, s);
            m.to(scale, where(bad, s * backoff, next));
            m.to(tracker, where(bad | due, 0, n));
            m.run();
            return scale;
        }

    }  // namespace

    KNN_OPS(m) {
        op(m, "_fused_adam_", &fused_adam<false>);
        op(m, "_fused_adam_.tensor_lr", &fused_adam_tensor<false>);
        op(m, "_fused_adamw_", &fused_adam<true>);
        op(m, "_fused_adamw_.tensor_lr", &fused_adam_tensor<true>);
        op(m, "_fused_sgd_", &sgd);
        op(m, "_fused_sgd_.tensor_lr", &sgd_tensor);
        op(m, "_fused_adagrad_", &adagrad);
        op(m, "_fused_adagrad_.tensor_lr", &adagrad_tensor);
        op(m, "_amp_foreach_non_finite_check_and_unscale_", &unscale_grads);
        op(m, "_amp_update_scale_", &update_scale);
    }

}  // namespace knn::face
