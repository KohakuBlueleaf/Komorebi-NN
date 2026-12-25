// Random numbers: draws of the bridge, turned into torch's distributions.
#include "face/random.hpp"

#include <ATen/ExpandUtils.h>

#include "face/op.hpp"

namespace knn::face {

    Generator::Generator() :
        GeneratorImpl(
            {c10::DeviceType::PrivateUse1, 0},
            c10::DispatchKeySet(c10::DispatchKey::PrivateUse1)
        ) {
    }

    void Generator::set_current_seed(uint64_t seed) {
        key = seed;
        used = 0;
    }

    void Generator::set_offset(uint64_t offset) {
        used = offset;
    }

    uint64_t Generator::get_offset() const {
        return used;
    }

    uint64_t Generator::current_seed() const {
        return key;
    }

    uint64_t Generator::seed() {
        set_current_seed(c10::detail::getNonDeterministicRandom());
        return key;
    }

    void Generator::set_state(const c10::TensorImpl& state) {
        TORCH_CHECK(
            state.numel() == 16 && state.dtype_initialized() &&
                state.dtype() == caffe2::TypeMeta::Make<uint8_t>(),
            "a tt generator's state is 16 bytes, got ",
            state.numel(),
            " elements"
        );
        std::memcpy(&key, state.data(), 8);
        std::memcpy(&used, static_cast<const char*>(state.data()) + 8, 8);
    }

    c10::intrusive_ptr<c10::TensorImpl> Generator::get_state() const {
        const at::Tensor t = at::empty({16}, at::kByte);
        std::memcpy(t.data_ptr(), &key, 8);
        std::memcpy(t.data_ptr<uint8_t>() + 8, &used, 8);
        return t.getIntrusivePtr();
    }

    Generator* Generator::clone_impl() const {
        auto* g = new Generator;
        g->key = key;
        g->used = used;
        return g;
    }

    const at::Generator& default_generator() {
        static const at::Generator g = at::make_generator<Generator>();
        return g;
    }

    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;

        // Numbers for `like`, of its sizes and placed as its values are.
        Tensor draw(RandomKind kind, DType dtype, const T& like, const Gen& gen) {
            const at::Generator& g = gen && gen->defined() ? *gen : default_generator();
            TORCH_CHECK(
                g.device().type() == c10::DeviceType::PrivateUse1,
                "Expected a 'tt' device type for generator but found '",
                g.device().type(),
                "'; make it with torch.Generator('tt')"
            );
            auto* own = static_cast<Generator*>(g.unsafeGetGeneratorImpl());
            const Dims shape = dims(like.sizes());
            uint64_t from = 0;
            {
                std::lock_guard<std::mutex> hold(own->mutex_);
                const uint64_t count = Bridge::random_count(shape);
                from = own->used;
                if (count && from >> 33 != (from + count - 1) >> 33) {
                    from = (from + count - 1) >> 33 << 33;  // one high word a draw
                }
                own->used = from + count;
            }
            const Placement place = place_for(like, dtype, shape);
            return bridge().random(kind, dtype, shape, own->key, from, place);
        }

        // self = fn(draws), written through any view.
        template <class F>
        T& drawn(T& self, RandomKind kind, const Gen& gen, F fn) {
            if (self.numel()) {
                const DType dtype = kind == RandomKind::bits ? DType::i32 : DType::fp32;
                const Tensor r = draw(kind, dtype, self, gen);
                Map m(self.sizes());
                m.to(self, fn(m, m(r)));
                m.run();
            }
            return self;
        }

        void real(const T& self, const char* what) {
            TORCH_CHECK(
                self.is_floating_point(),
                what,
                " needs a floating point tensor, got ",
                self.scalar_type()
            );
        }

        T& normal_(T& self, double mean, double std, Gen gen) {
            TORCH_CHECK(std >= 0, "normal expects std >= 0.0, but found std ", std);
            if (self.is_complex()) {
                T pairs = at::view_as_real(self);
                normal_(pairs, 0, std * M_SQRT1_2, gen);
                return mean == 0 ? self : self.add_(mean);
            }
            real(self, "normal_");
            if (mean == 0 && std == 1 && self.numel()) {
                settle(
                    self,
                    draw(RandomKind::normal, held_as(self.scalar_type()), self, gen)
                );
                return self;
            }
            return drawn(self, RandomKind::normal, gen, [&](Map&, Value z) {
                return z * std + mean;
            });
        }

        T& uniform_(T& self, double from, double to, Gen gen) {
            if (self.is_complex()) {
                T pairs = at::view_as_real(self);
                uniform_(pairs, from, to, gen);
                return self;
            }
            real(self, "uniform_");
            TORCH_CHECK(
                from <= to,
                "uniform_ expects to return a [from, to) range, but found from=",
                from,
                " > to=",
                to
            );
            if (from == 0 && to == 1 && self.numel()) {
                settle(
                    self,
                    draw(RandomKind::uniform, held_as(self.scalar_type()), self, gen)
                );
                return self;
            }
            return drawn(self, RandomKind::uniform, gen, [&](Map&, Value u) {
                return u * (to - from) + from;
            });
        }

        T& normal_tensors_out(const T& mean, const T& std, Gen gen, T& out) {
            const auto sizes = at::infer_size(mean.sizes(), std.sizes());
            fit(out, sizes);
            return drawn(out, RandomKind::normal, gen, [&](Map& m, Value z) {
                return z * m.f(std) + m.f(mean);
            });
        }

        T normal_tensors(const T& mean, const T& std, Gen gen) {
            T out = blank({0}, mean.scalar_type());
            return normal_tensors_out(mean, std, gen, out);
        }

        T& normal_mean_out(const T& mean, double std, Gen gen, T& out) {
            return normal_tensors_out(mean, at::scalar_tensor(std), gen, out);
        }

        T normal_mean(const T& mean, double std, Gen gen) {
            return normal_tensors(mean, at::scalar_tensor(std), gen);
        }

        T& normal_std_out(double mean, const T& std, Gen gen, T& out) {
            return normal_tensors_out(at::scalar_tensor(mean), std, gen, out);
        }

        T normal_std(double mean, const T& std, Gen gen) {
            T out = blank({0}, std.scalar_type());
            return normal_std_out(mean, std, gen, out);
        }

        T& random_from_(T& self, int64_t from, std::optional<int64_t> to, Gen gen) {
            const auto type = self.scalar_type();
            // Up to the largest value the dtype holds exactly.
            const int64_t most = type == at::kBool ? 2
                : type == at::kByte                ? 256
                : type == at::kChar                ? 128
                : type == at::kShort               ? 32768
                : held_as(type) == DType::bf16     ? 256
                : held_as(type) == DType::fp32     ? 1 << 24
                                                   : int64_t{1} << 31;
            const int64_t range = to.value_or(most) - from;
            TORCH_CHECK(
                range > 0,
                "random_ expects 'from' to be less than 'to', but got from=",
                from,
                " >= to=",
                to.value_or(most)
            );
            TORCH_CHECK(
                range <= int64_t{1} << 31,
                "random_: a range of ",
                range,
                " values is wider than the 2^31 tt draws from"
            );
            return drawn(self, RandomKind::bits, gen, [&](Map&, Value bits) {
                Value v = bits & 2147483647;
                v = range == int64_t{1} << 31 ? v : rem(v, static_cast<double>(range));
                return from ? v + static_cast<double>(from) : v;
            });
        }

        T& random_to_(T& self, int64_t to, Gen gen) {
            return random_from_(self, 0, to, gen);
        }

        T& random_(T& self, Gen gen) {
            return random_from_(self, 0, std::nullopt, gen);
        }

        T& bernoulli_(T& self, double p, Gen gen) {
            TORCH_CHECK(
                0 <= p && p <= 1, "bernoulli_ expects p to be in [0, 1], but got p=", p
            );
            return drawn(self, RandomKind::uniform, gen, [&](Map&, Value u) {
                return u < p;
            });
        }

        T& bernoulli_tensor_(T& self, const T& p, Gen gen) {
            return drawn(self, RandomKind::uniform, gen, [&](Map& m, Value u) {
                return u < m.f(p);
            });
        }

        T& bernoulli_out(const T& p, Gen gen, T& out) {
            fit(out, p.sizes());
            return bernoulli_tensor_(out, p, gen);
        }

        T& exponential_(T& self, double rate, Gen gen) {
            real(self, "exponential_");
            TORCH_CHECK(
                rate > 0, "exponential_ expects lambda > 0.0, but found lambda=", rate
            );
            return drawn(self, RandomKind::uniform, gen, [&](Map&, Value u) {
                return log1p(-u) * (-1 / rate);
            });
        }

        T& cauchy_(T& self, double median, double sigma, Gen gen) {
            real(self, "cauchy_");
            return drawn(self, RandomKind::uniform, gen, [&](Map&, Value u) {
                return tan((u - 0.5) * M_PI) * sigma + median;
            });
        }

        T& log_normal_(T& self, double mean, double std, Gen gen) {
            real(self, "log_normal_");
            return drawn(self, RandomKind::normal, gen, [&](Map&, Value z) {
                return exp(z * std + mean);
            });
        }

        T& geometric_(T& self, double p, Gen gen) {
            TORCH_CHECK(
                0 < p && p < 1, "geometric_ expects p to be in (0, 1), but got p=", p
            );
            return drawn(self, RandomKind::uniform, gen, [&](Map&, Value u) {
                return max(ceil(log1p(-u) / std::log1p(-p)), 1);
            });
        }

        T& randperm_out(int64_t n, Gen gen, T& out) {
            fit(out, {n});
            if (n) {
                const Tensor keys = draw(RandomKind::bits, DType::i32, out, gen);
                settle(out, bridge().sort(keys, 0, false, n).second);
            }
            return out;
        }

        // Without replacement: the largest of log(u) / weight are such a sample.
        T multinomial(const T& p, int64_t count, bool replacement, Gen gen) {
            TORCH_CHECK(
                p.dim() == 1 || p.dim() == 2,
                "prob_dist must be 1 or 2 dim, got ",
                p.sizes()
            );
            TORCH_CHECK(count > 0, "cannot sample n_sample <= 0 samples");
            TORCH_CHECK(
                p.is_floating_point(), "multinomial only supports floating-point dtypes"
            );
            TORCH_CHECK(
                replacement || count <= p.size(-1),
                "cannot sample n_sample > prob_dist.size(-1) "
                "samples without replacement"
            );
            const T w = p.to(at::kFloat);
            if (replacement) {
                auto sizes = p.sizes().vec();
                sizes.back() = count;
                const T sums = at::cumsum(w, -1);
                T u = blank(sizes, at::kFloat);
                uniform_(u, 0, 1, gen);
                // The first place whose sum is above the draw: never one of weight 0.
                const T at = (
                    at::searchsorted(
                        sums, u * sums.narrow(-1, p.size(-1) - 1, 1), false, true
                    )
                );
                return at.clamp_max(p.size(-1) - 1);
            }
            Map m(p.sizes());
            const Tensor u = draw(RandomKind::uniform, DType::fp32, p, gen);
            const Value weight = m.f(w);
            const T keys = (
                m.result(
                    at::kFloat, where(weight == 0, -INFINITY, log1p(-m(u)) / weight)
                )
            );
            return std::get<1>(at::topk(keys, count, -1));
        }

        std::tuple<T, T> native_dropout(
            const T& x, double p, std::optional<bool> train
        ) {
            if (!train.value_or(true) || p == 0 || x.numel() == 0) {
                return {x.clone(), at::ones(x.sizes(), x.options().dtype(at::kBool))};
            }
            const double keep = 1 - p;
            const Tensor u = draw(RandomKind::uniform, DType::fp32, x, std::nullopt);
            Map m(x.sizes());
            const Value kept = m(u) < keep;
            const T y = (
                m.make(x.scalar_type(), where(kept, m.f(x) * (keep ? 1 / keep : 0), 0))
            );
            const T mask = m.make(at::kBool, kept);
            m.run();
            return {y, mask};
        }

        // Slopes below 0 drawn in training, their mean otherwise; `noise` keeps them.
        T& rrelu_(
            T& x,
            T& noise,
            const at::Scalar& low,
            const at::Scalar& high,
            bool training,
            Gen gen
        ) {
            const double a = low.toDouble(), b = high.toDouble();
            if (!training) {
                return at::leaky_relu_(x, (a + b) / 2);
            }
            uniform_(noise, a, b, gen);
            Map m(x.sizes());
            const Value v = m.f(x), slope = where(v > 0, 1, m.f(noise));
            m.to(noise, slope);
            m.to(x, v * slope);
            m.run();
            return x;
        }

        T rrelu(
            const T& x,
            T& noise,
            const at::Scalar& low,
            const at::Scalar& high,
            bool training,
            Gen gen
        ) {
            T y = x.clone();
            return rrelu_(y, noise, low, high, training, gen);
        }

        T native_dropout_backward(const T& grad, const T& mask, double scale) {
            Map m(grad.sizes());
            return m.result(grad.scalar_type(), where(m(mask), m.f(grad) * scale, 0));
        }

    }  // namespace

    KNN_OPS(m) {
        op(m, "normal_", &normal_);
        op(m, "uniform_", &uniform_);
        op(m, "normal.Tensor_Tensor", &normal_tensors);
        op(m, "normal.Tensor_Tensor_out", &normal_tensors_out);
        op(m, "normal.Tensor_float", &normal_mean);
        op(m, "normal.Tensor_float_out", &normal_mean_out);
        op(m, "normal.float_Tensor", &normal_std);
        op(m, "normal.float_Tensor_out", &normal_std_out);
        op(m, "random_", &random_);
        op(m, "random_.from", &random_from_);
        op(m, "random_.to", &random_to_);
        op(m, "bernoulli_.float", &bernoulli_);
        op(m, "bernoulli_.Tensor", &bernoulli_tensor_);
        op(m, "bernoulli.out", &bernoulli_out);
        op(m, "exponential_", &exponential_);
        op(m, "cauchy_", &cauchy_);
        op(m, "log_normal_", &log_normal_);
        op(m, "geometric_", &geometric_);
        op(m, "randperm.generator_out", &randperm_out);
        op(m, "multinomial", &multinomial);
        op_out(m, "multinomial.out", &multinomial);
        op(m, "rrelu_with_noise", &rrelu);
        op(m, "rrelu_with_noise_", &rrelu_);
        op(m, "native_dropout", &native_dropout);
        op(m, "native_dropout_backward", &native_dropout_backward);
    }

}  // namespace knn::face
