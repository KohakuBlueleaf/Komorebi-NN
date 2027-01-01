// Random numbers: draws of the bridge, turned into torch's distributions.
#include "face/random.hpp"

#include <bit>

#include <ATen/ExpandUtils.h>
#include <ATen/ops/dropout_native.h>
#include <torch/csrc/autograd/custom_function.h>

#include "bridge/recorder.hpp"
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

    Draw Generator::take(uint64_t count) {
        const std::lock_guard<std::mutex> hold(mutex_);
        // a draw starts at a pair, and the low word of its counter does not wrap
        uint64_t from = used + (used & 1);
        if ((from >> 1 & 0xFFFFFFFF) + count / 2 > uint64_t{1} << 32) {
            from = ((from >> 33) + 1) << 33;
        }
        used = from + count;
        return {key, from};
    }

    void tell(const Draw& draw, const int64_t* seed, const int64_t* offset) {
        Recorder* const recorder = Recorder::current();
        if (recorder == nullptr) {
            return;
        }
        const int number = recorder->number_of(draw);
        if (number < 0) {
            return Recorder::breaks("random numbers");
        }
        recorder->told.insert_or_assign(seed, Recorder::Told{number, false});
        recorder->told.insert_or_assign(offset, Recorder::Told{number, true});
    }

    Draw told(const int64_t* seed, const int64_t* offset) {
        const Draw draw{static_cast<uint64_t>(*seed), static_cast<uint64_t>(*offset)};
        Recorder* const recorder = Recorder::current();
        if (recorder == nullptr || recorder->told.contains(seed)) {
            return draw;  // drawn in the same list
        }
        const auto a = recorder->known.find(seed), b = recorder->known.find(offset);
        if (a == recorder->known.end() || b == recorder->known.end()) {
            Recorder::breaks("random numbers");
        } else {
            recorder->draws({draw, 0, a->second, b->second});
        }
        return draw;
    }

    Changing::Changing(std::initializer_list<double> values) {
        std::vector<uint64_t> pairs((values.size() + 1) / 2);
        size_t k = 0;
        for (const double value : values) {
            const uint64_t bits = std::bit_cast<uint32_t>(static_cast<float>(value));
            pairs[k / 2] |= bits << (k % 2 * 32);
            ++k;
        }
        for (const uint64_t pair : pairs) {
            seeds_.push_back(at::empty({1}, at::kLong));
            *seeds_.back().data_ptr<int64_t>() = static_cast<int64_t>(pair);
        }
    }

    const at::Tensor& Changing::offset() {
        static const at::Tensor none = at::zeros({1}, at::kLong);
        return none;
    }

    Draw next_draw(
        const Dims& shape, const std::optional<at::Generator>& gen, bool shares
    ) {
        const at::Generator& g = gen && gen->defined() ? *gen : default_generator();
        TORCH_CHECK(
            g.device().type() == c10::DeviceType::PrivateUse1,
            "Expected a 'tt' device type for generator but found '",
            g.device().type(),
            "'; make it with torch.Generator('tt')"
        );
        auto* own = static_cast<Generator*>(g.unsafeGetGeneratorImpl());
        const uint64_t count = Bridge::random_count(shape, shares);
        Draw draw = own->take(count);
        draw.shares = shares;
        if (own != default_generator().unsafeGetGeneratorImpl()) {
            Recorder::breaks("numbers of a generator of its own");
        } else if (Recorder* const recorder = Recorder::current()) {
            recorder->draws({draw, count});
        }
        return draw;
    }

    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;

        // A number for each element of the map, from `gen`.
        Value draw(Map& m, RandomKind kind, const Gen& gen, bool halves = false) {
            Draw how = next_draw(m.shape(), gen);
            how.halves = halves;
            return m.draw(kind, how);
        }

        // A draw has so many numbers: its counter's low word does not wrap.
        constexpr uint64_t kDrawn = uint64_t{1} << 33;

        // self = fn(draws), written through any view; in parts where it has more than a
        // draw, unless fn reads tensors of self's shape.
        template <class F>
        T& drawn(
            T& self,
            RandomKind kind,
            const Gen& gen,
            F fn,
            bool halves = false,
            bool reads = false
        ) {
            if (!reads && Bridge::random_count(dims(self.sizes())) > kDrawn) {
                const auto sizes = self.sizes();
                int64_t d = 0;  // the outermost: each part is in one piece
                while (sizes[d] == 1) {
                    ++d;
                }
                const int64_t half = sizes[d] / 2;
                T first = self.narrow(d, 0, half);
                T second = self.narrow(d, half, sizes[d] - half);
                drawn(first, kind, gen, fn, halves);
                drawn(second, kind, gen, fn, halves);
            } else if (self.numel()) {
                Map m(self.sizes());
                m.to(self, fn(m, draw(m, kind, gen, halves)));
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
            const auto spread = [&](Map&, Value z) {
                return mean == 0 && std == 1 ? z : z * std + mean;
            };
            const bool halves = held_as(self.scalar_type()) == DType::bf16;
            return drawn(self, RandomKind::normal, gen, spread, halves);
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
            // rounded to nearest, a bf16 in [0, 1) would be 1 now and then
            const bool unit = from == 0 && to == 1;
            const auto spread = [&](Map&, Value u) {
                return unit ? u : u * (to - from) + from;
            };
            const bool halves = unit && held_as(self.scalar_type()) == DType::bf16;
            return drawn(self, RandomKind::uniform, gen, spread, halves);
        }

        T& normal_tensors_out(const T& mean, const T& std, Gen gen, T& out) {
            const auto sizes = at::infer_size(mean.sizes(), std.sizes());
            fit(out, sizes, at::kFloat);
            const auto spread = [&](Map& m, Value z) {
                return z * m.f(std) + m.f(mean);
            };
            const bool halves = held_as(out.scalar_type()) == DType::bf16;
            return drawn(out, RandomKind::normal, gen, spread, halves, true);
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
            const auto below = [&](Map& m, Value u) {
                return u < m.f(p);
            };
            return drawn(self, RandomKind::uniform, gen, below, false, true);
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
                Map m(out);
                const Input keys = m.held(DType::i32, draw(m, RandomKind::bits, gen));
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
            if (replacement && count > 1) {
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
            const Value u = draw(m, RandomKind::uniform, gen), weight = m.f(w);
            const T keys = (
                m.result(at::kFloat, where(weight == 0, -INFINITY, log1p(-u) / weight))
            );
            return std::get<1>(at::topk(keys, count, -1));
        }

        // Whether a dropout's numbers share words: a card counts its elements in 32
        // bits.
        bool shared(const T& x) {
            return Bridge::random_count(dims(x.sizes()), true) <= uint64_t{1} << 31;
        }

        Draw dropout_draw(const T& x) {
            return next_draw(dims(x.sizes()), std::nullopt, shared(x));
        }

        std::tuple<T, T> native_dropout(
            const T& x, double p, std::optional<bool> train
        ) {
            if (!train.value_or(true) || p == 0 || x.numel() == 0) {
                return {x.clone(), at::ones(x.sizes(), x.options().dtype(at::kBool))};
            }
            const double keep = 1 - p;
            Map m(x.sizes());
            const Value kept = m.draw(RandomKind::uniform, dropout_draw(x)) < keep;
            const T y = (
                m.make(x.scalar_type(), where(kept, m.f(x) * (keep ? 1 / keep : 0), 0))
            );
            const T mask = m.make(at::kBool, kept);
            m.run();
            return {y, mask};
        }

        // `x` with the share dropped by the numbers of `how`, the others scaled up.
        T dropped(const T& x, double share, Draw how) {
            how.shares = shared(x);
            const double keep = 1 - share;
            Map m(x.sizes());
            const Value kept = m.draw(RandomKind::uniform, how) < keep;
            return m.result(x.scalar_type(), where(kept, m.f(x) * (1 / keep), 0));
        }

        // It is linear, so its gradient is the same of the gradient: no mask is kept.
        struct Dropped : torch::autograd::Function<Dropped> {
            static T forward(
                torch::autograd::AutogradContext* ctx,
                const T& x,
                double share,
                int64_t seed,
                int64_t offset
            ) {
                ctx->saved_data["share"] = share;
                ctx->saved_data["seed"] = seed;
                ctx->saved_data["offset"] = offset;
                return dropped(
                    x,
                    share,
                    {static_cast<uint64_t>(seed), static_cast<uint64_t>(offset)}
                );
            }

            static std::vector<T> backward(
                torch::autograd::AutogradContext* ctx, const std::vector<T>& grads
            ) {
                auto& kept = ctx->saved_data;
                return {
                    apply(
                        grads[0],
                        kept["share"].toDouble(),
                        kept["seed"].toInt(),
                        kept["offset"].toInt()
                    ),
                    T(),
                    T(),
                    T()
                };
            }
        };

        // The same in a graph, which holds operators: which numbers were drawn is a
        // result of the first, two int64 on the host.
        std::tuple<T, T> dropout_drawn(const T& x, double p) {
            const Draw how = dropout_draw(x);
            const T numbers = at::empty({2}, at::kLong);
            auto* const at = numbers.data_ptr<int64_t>();
            at[0] = static_cast<int64_t>(how.seed);
            at[1] = static_cast<int64_t>(how.offset);
            tell(how, at, at + 1);
            return {dropped(x, p, how), numbers};
        }

        T dropout_again(const T& x, double p, const T& numbers) {
            const auto* const at = numbers.data_ptr<int64_t>();
            return dropped(x, p, told(at, at + 1));
        }

        struct TracedDropout : torch::autograd::Function<TracedDropout> {
            static T forward(
                torch::autograd::AutogradContext* ctx, const T& x, double share
            ) {
                static const auto drawn = (
                    c10::Dispatcher::singleton()
                        .findSchemaOrThrow("komorebi_nn::dropout_drawn", "")
                        .typed<std::tuple<T, T>(const T&, double)>()
                );
                auto [y, numbers] = drawn.call(x, share);
                ctx->saved_data["share"] = share;
                ctx->saved_data["numbers"] = numbers;
                return y;
            }

            static std::vector<T> backward(
                torch::autograd::AutogradContext* ctx, const std::vector<T>& grads
            ) {
                static const auto again = (
                    c10::Dispatcher::singleton()
                        .findSchemaOrThrow("komorebi_nn::dropout_again", "")
                        .typed<T(const T&, double, const T&)>()
                );
                auto& kept = ctx->saved_data;
                return {
                    again.call(
                        grads[0], kept["share"].toDouble(), kept["numbers"].toTensor()
                    ),
                    T()
                };
            }
        };

        T dropout(const T& x, double p, bool train) {
            // Traced by torch.compile, on tensors that hold nothing. Their sizes may be
            // symbols.
            const bool traced = x.key_set().has(c10::DispatchKey::Python);
            if (traced && train && p > 0 && p < 1 && x.is_floating_point()) {
                return TracedDropout::apply(x, p);
            }
            const bool some = p > 0 && p < 1 && x.is_floating_point();
            if (!train || traced || !some || x.numel() == 0) {
                return at::native::dropout(x, p, train);
            }
            const Draw how = dropout_draw(x);
            return (
                Dropped::apply(
                    x,
                    p,
                    static_cast<int64_t>(how.seed),
                    static_cast<int64_t>(how.offset)
                )
            );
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

    TORCH_LIBRARY(komorebi_nn, m) {
        m.def(
            "dropout_drawn(Tensor x, float p) -> (Tensor, Tensor)",
            {at::Tag::nondeterministic_seeded}
        );
        m.def("dropout_again(Tensor x, float p, Tensor numbers) -> Tensor");
    }

    TORCH_LIBRARY_IMPL(komorebi_nn, PrivateUse1, m) {
        op(m, "dropout_drawn", &dropout_drawn);
        op(m, "dropout_again", &dropout_again);
    }

    // for a trace: shapes alone
    TORCH_LIBRARY_IMPL(komorebi_nn, Meta, m) {
        m.impl("dropout_drawn", [](const T& x, double) {
            return std::make_tuple(
                at::empty_like(x), at::empty({2}, x.options().dtype(at::kLong))
            );
        });
        m.impl("dropout_again", [](const T& x, double, const T&) {
            return at::empty_like(x);
        });
    }

    TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
        op(m, "dropout", &dropout);
    }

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
