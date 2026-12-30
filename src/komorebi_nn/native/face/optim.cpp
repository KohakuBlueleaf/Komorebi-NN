// The fused optimizers: one call a parameter that writes it and its state in place.
#include <cmath>
#include <optional>

#include "bridge/recorder.hpp"
#include "face/op.hpp"
#include "face/random.hpp"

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

        // The host's numbers of one step, others at the next one. In a graph's list,
        // which knows none of them, they are as they are.
        class Rates {
        public:
            explicit Rates(std::initializer_list<double> values) :
                values_(values), changing_(values) {
            }

            Value operator()(Map& m, size_t k) const {
                return listed_ ? m.f(values_[k]) : m.f(changing_, k);
            }

            // Number k, or the one element of `t` where that is on tt.
            Value operator()(Map& m, size_t k, const T& t) const {
                return t.is_cpu() ? (*this)(m, k) : m.f(t.reshape({1}));
            }

            const Changing& changing() const {
                return changing_;
            }

        private:
            std::vector<double> values_;
            Changing changing_;
            bool listed_ = Recorder::current() != nullptr;
        };

        double on_host(const T& t) {
            return t.is_cpu() ? t.item<double>() : 0;
        }

        // f(): one parameter's step, as a call of its own that is kept. It writes
        // `writes`, and depends on `with` alone, those among it.
        template <class F, class... With>
        void step(
            const std::vector<const T*>& writes, const F& f, const With&... with
        ) {
            static const char which = 0;  // an address for each F
            if (!kept::on()) {
                return f();
            }
            kept::Words words(&which);
            (words.add(with), ...);
            kept::into(current_op(), words, writes, f);
        }

        // As torch does it, a step by a gradient scaler leaves the gradient divided by the
        // scale: the next weight that has the same one takes it as it is then.
        void divided(std::vector<const T*>& writes, const T& grad, double by) {
            if (by != 1) {
                writes.push_back(&grad);
            }
        }

        // The words of a step count or learning rate: of the host's, where it is.
        const T& where_it_is(const T& t) {
            static const T none;
            return t.is_cpu() ? none : t;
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
            const double rate = on_host(lr);
            std::optional<Rates> rates;
            double count = 0;  // the steps that `rates` are of
            for (size_t k = 0; k < params.size(); ++k) {
                if (params[k].numel() == 0) {
                    continue;
                }
                const bool here = steps[k].is_cpu() && lr.is_cpu();
                const double t = on_host(steps[k]);
                if (!here) {
                    rates = Rates{t, rate};
                } else if (!rates || t != count) {
                    count = t;
                    rates = Rates{
                        rate / (1 - std::pow(beta1, t)),
                        1 / std::sqrt(1 - std::pow(beta2, t)),
                        1 - rate * decay
                    };
                }
                const auto run = [&] {
                    Map m(params[k].sizes());
                    Value step, root, keep;
                    if (here) {
                        step = (*rates)(m, 0);
                        root = (*rates)(m, 1);
                        keep = (*rates)(m, 2);
                    } else {  // once, on the card: nothing is read back
                        Map f(at::IntArrayRef{1});
                        const Value t = (*rates)(f, 0, steps[k]);
                        const Value rate = (*rates)(f, 1, lr);
                        const Value a = rate / -expm1(t * std::log(beta1));
                        const Value b = rsqrt(-expm1(t * std::log(beta2)));
                        const T made[] = {
                            f.make(at::kFloat, a),
                            f.make(at::kFloat, b),
                            f.make(at::kFloat, 1.0 - rate * decay)
                        };
                        f.run();
                        step = m.f(made[0]);
                        root = m.f(made[1]);
                        keep = m.f(made[2]);
                    }
                    Value p = m.f(params[k]);
                    const Value whole = m.f(grads[k]);
                    const Value left = *by == 1 ? whole : whole * *by;
                    Value g = maximize ? -left : left;
                    if (decay != 0) {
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
                    if (*by != 1 && !amsgrad) {
                        m.to(grads[k], left);
                    }
                    m.run();
                    if (*by != 1 && amsgrad) {  // a map has four results at most
                        Map last(grads[k].sizes());
                        last.to(grads[k], last.f(grads[k]) * *by);
                        last.run();
                    }
                };
                const T none;
                const T& top = amsgrad ? most[k] : none;
                std::vector<const T*> writes{&params[k], &means[k], &squares[k]};
                if (amsgrad) {
                    writes.push_back(&top);
                }
                divided(writes, grads[k], *by);
                step(
                    writes,
                    run,
                    params[k],
                    grads[k],
                    means[k],
                    squares[k],
                    top,
                    where_it_is(steps[k]),
                    where_it_is(lr),
                    rates->changing(),
                    beta1,
                    beta2,
                    decay,
                    eps,
                    *by,
                    maximize,
                    decoupled
                );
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
            const Rates rates{on_host(lr)};
            for (size_t k = 0; k < params.size(); ++k) {
                if (params[k].numel() == 0) {
                    continue;
                }
                const auto run = [&] {
                    Map m(params[k].sizes());
                    const Value p = m.f(params[k]);
                    const Value whole = m.f(grads[k]);
                    const Value left = *by == 1 ? whole : whole * *by;
                    Value g = maximize ? -left : left;
                    g = decay ? g + p * decay : g;
                    Value kept = g;
                    if (momentum) {
                        const Value before = first ? g : m.f(buffers[k]);
                        kept = first ? g : before * momentum + g * (1 - dampening);
                        g = nesterov ? g + kept * momentum : kept;
                    }
                    const Value rate = lr.is_cpu() ? rates(m, 0) : m.f(lr);
                    m.to(params[k], p - g * rate);
                    if (momentum) {
                        m.to(buffers[k], kept);
                    }
                    if (*by != 1) {
                        m.to(grads[k], left);
                    }
                    m.run();
                };
                const T none;
                const T& buffer = momentum ? buffers[k] : none;
                std::vector<const T*> writes{&params[k]};
                if (momentum) {
                    writes.push_back(&buffer);
                }
                divided(writes, grads[k], *by);
                step(
                    writes,
                    run,
                    params[k],
                    grads[k],
                    buffer,
                    where_it_is(lr),
                    rates.changing(),
                    decay,
                    momentum,
                    dampening,
                    *by,
                    nesterov,
                    maximize,
                    first
                );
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
                const Rates rates{on_host(lr), on_host(steps[k])};
                const auto run = [&] {
                    Map f(at::IntArrayRef{1});
                    const Value count = rates(f, 1, steps[k]) - 1.0;
                    const T rate = f.result(
                        at::kFloat, rates(f, 0, lr) / (count * lr_decay + 1.0)
                    );
                    Map m(params[k].sizes());
                    const Value p = m.f(params[k]);
                    const Value whole = m.f(grads[k]);
                    const Value left = *by == 1 ? whole : whole * *by;
                    Value g = maximize ? -left : left;
                    g = decay ? g + p * decay : g;
                    const Value sum = m.f(sums[k]) + g * g;
                    m.to(params[k], p - m.f(rate) * g / (sqrt(sum) + eps));
                    m.to(sums[k], sum);
                    if (*by != 1) {
                        m.to(grads[k], left);
                    }
                    m.run();
                };
                std::vector<const T*> writes{&params[k], &sums[k]};
                divided(writes, grads[k], *by);
                step(
                    writes,
                    run,
                    params[k],
                    grads[k],
                    sums[k],
                    where_it_is(steps[k]),
                    where_it_is(lr),
                    rates.changing(),
                    lr_decay,
                    decay,
                    eps,
                    *by,
                    maximize
                );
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
