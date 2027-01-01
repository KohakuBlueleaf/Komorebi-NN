// Pooling, resizing, padding and patches: small matrices, indices and views along the
// spatial dims, handed to the bridge's families.
#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>

#include <ATen/ExpandUtils.h>
#include <ATen/ops/pixel_shuffle_compositeexplicitautogradnonfunctional_dispatch.h>
#include <ATen/ops/pixel_unshuffle_compositeexplicitautogradnonfunctional_dispatch.h>

#include "bridge/placing.hpp"
#include "face/convolution.hpp"
#include "kernels/plan/recent.hpp"
#include "queue/recording.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;
        using Sizes = std::vector<int64_t>;
        using Factor = std::optional<double>;

        int64_t at_dim(Ints v, int64_t k, int64_t none) {
            return v.empty() ? none : v.size() == 1 ? v[0] : v[k];
        }

        Sizes with_spatial(const T& x, Ints spatial) {
            Sizes s = x.sizes().vec();
            std::copy(spatial.begin(), spatial.end(), s.end() - spatial.size());
            return s;
        }

        T indices(const std::vector<int32_t>& v, const T& like) {
            const auto n = static_cast<int64_t>(v.size());
            const T host = at::empty({n}, at::kInt);
            std::copy(v.begin(), v.end(), host.data_ptr<int32_t>());
            return host.to(like.device());
        }

        // ---- what each place takes ----

        // Kinds of lists, the first of a key.
        enum Taken : int64_t {
            kAverages,
            kAdaptive,
            kResized,
            kNearest,
            kShuffled,
            kUnshuffled
        };

        // What `make` lists, once a key: the calls of a model ask for the same again.
        std::shared_ptr<const Weighing> weighing(
            const Sizes& key,
            const std::function<std::vector<Weighing::Axis>()>& make,
            int64_t each = 0
        ) {
            using Kept = nn::plan::Recent<Sizes, std::shared_ptr<const Weighing>>;
            constexpr size_t kBytes = 32 << 20;  // of a generation
            static std::mutex lock;
            static Kept made({kBytes});
            static int64_t last = 0;
            std::vector<Kept::Generation> dropped;  // freed after the lock is
            const std::lock_guard hold(lock);
            const auto* const found = made.find(key);
            if (found != nullptr) {
                dropped = made.dropped();
                return *found;
            }
            const auto how = std::make_shared<Weighing>(Weighing{++last, make(), each});
            size_t bytes = held_by(key) + sizeof(Weighing) + held_by(how->axes);
            for (const Weighing::Axis& axis : how->axes) {
                bytes += held_by(axis.from) + held_by(axis.weight);
            }
            made.put(key, how, {bytes});
            dropped = made.dropped();
            return how;
        }

        T batched(const T& x, int64_t n);

        // The gradient's list: what an element gives to is what its gradient takes
        // from.
        Weighing::Axis turned(const Weighing::Axis& given) {
            std::vector<int64_t> count(given.in);
            for (const int32_t j : given.from) {
                if (j >= 0) {
                    ++count[j];
                }
            }
            const int64_t most = *std::max_element(count.begin(), count.end());
            const int64_t taps = std::max<int64_t>(most, 1);
            Weighing::Axis axis{given.out, given.in, taps, {}, {}};
            axis.from.assign(given.in * taps, -1);
            axis.weight.assign(given.in * taps, 0);
            for (size_t at = given.from.size(); at-- > 0;) {
                const int32_t j = given.from[at];
                if (j >= 0) {
                    const int64_t place = j * taps + --count[j];
                    axis.from[place] = static_cast<int32_t>(at / given.taps);
                    axis.weight[place] = given.weight.empty() ? 1 : given.weight[at];
                }
            }
            return axis;
        }

        // Writes `out`, whose sizes fit, from the last `n` dims of x where the device
        // does it by such a list; else false.
        bool by_taps(
            const T& x,
            int64_t n,
            const Sizes& key,
            const T& out,
            const std::function<std::vector<Weighing::Axis>()>& make
        ) {
            constexpr auto kHeld = at::kBFloat16;
            if (
                x.scalar_type() != kHeld || out.scalar_type() != kHeld || !out.numel()
            ) {
                return false;
            }
            const Input made = (
                bridge().weigh(input(batched(x, n)), *weighing(key, make))
            );
            if (!made) {
                return false;
            }
            const T a = face::make(made, kHeld);
            settle(out, input(x.dim() == n + 1 ? a.squeeze(0) : a));
            return true;
        }

        // ---- fixed windows ----

        struct Pool {
            Dims kernel;
            Window window;
            Sizes out;
        };

        // The last window may reach past the low padding's twin when ceil_mode is set.
        Pool pooling(
            const T& x,
            Ints kernel,
            Ints stride,
            Ints padding,
            Ints dilation,
            bool ceil,
            int64_t n
        ) {
            TORCH_CHECK(
                x.dim() == n + 1 || x.dim() == n + 2,
                "expected ",
                n + 1,
                " or ",
                n + 2,
                " dims for a pooling over ",
                n,
                " of them, got ",
                x.sizes()
            );
            Pool p;
            for (int64_t k = 0; k < n; ++k) {
                const int64_t size = x.size(x.dim() - n + k), w = at_dim(kernel, k, 1);
                const int64_t s = at_dim(stride, k, w);
                const int64_t pad = at_dim(padding, k, 0);
                const int64_t d = at_dim(dilation, k, 1);
                const int64_t span = d * (w - 1) + 1;
                TORCH_CHECK(
                    w > 0 && s > 0 && d > 0,
                    "kernel, stride and dilation must be positive"
                );
                TORCH_CHECK(
                    pad >= 0 && pad <= span / 2,
                    "pad should be at most half of effective kernel "
                    "size, but got pad=",
                    pad,
                    ", kernel_size=",
                    w,
                    " and dilation=",
                    d
                );
                const int64_t room = size + 2 * pad - span;
                int64_t out = (room + (ceil ? s - 1 : 0)) / s + 1;
                if (ceil && (out - 1) * s >= size + pad) {
                    --out;
                }
                TORCH_CHECK(
                    room >= 0 && out > 0,
                    "Given input size ",
                    x.sizes(),
                    ", the pooled output size is too small"
                );
                p.kernel.push_back(w);
                p.window.stride.push_back(s);
                p.window.pad_low.push_back(pad);
                p.window.pad_high.push_back(
                    std::max<int64_t>(0, (out - 1) * s + span - size - pad)
                );
                p.window.dilation.push_back(d);
                p.out.push_back(out);
            }
            return p;
        }

        T batched(const T& x, int64_t n) {
            return x.dim() == n + 1 ? x.unsqueeze(0) : x;
        }

        // A kernel of ones for each channel of x.
        T ones_for(const T& x, const Dims& kernel) {
            Sizes sizes{x.size(1), 1};
            sizes.insert(sizes.end(), kernel.begin(), kernel.end());
            return at::ones(sizes, x.options());
        }

        // 1 over the count of dim k's window i: a factor of the average's.
        float factor(
            const T& x,
            const Pool& p,
            bool count_pad,
            std::optional<int64_t> divisor,
            int k,
            int64_t i
        ) {
            const auto n = static_cast<int64_t>(p.out.size());
            const int64_t size = x.size(x.dim() - n + k), pad = p.window.pad_low[k];
            const int64_t low = i * p.window.stride[k] - pad, high = low + p.kernel[k];
            const int64_t count = (
                count_pad
                    ? std::min(high, size + pad) - low
                    : std::min(high, size) - std::max<int64_t>(low, 0)
            );
            return (
                divisor
                    ? (k ? 1.f : 1.f / static_cast<float>(*divisor))
                    : 1.f / static_cast<float>(count)
            );
        }

        // 1 over each average's count, one factor a spatial dim.
        std::vector<T> divisors(
            const T& x, const Pool& p, bool count_pad, std::optional<int64_t> divisor
        ) {
            const auto n = static_cast<int64_t>(p.out.size());
            std::vector<T> all;
            for (int k = 0; k < static_cast<int>(n); ++k) {
                Sizes shape(n, 1);
                shape[k] = p.out[k];
                const T one = at::empty({p.out[k]}, at::kFloat);
                for (int64_t i = 0; i < p.out[k]; ++i) {
                    one.data_ptr<float>()[i] = factor(x, p, count_pad, divisor, k, i);
                }
                all.push_back(one.to(x.device()).view(shape));
            }
            return all;
        }

        // What each place of an average takes. 1 over the count is a product of the
        // dims'.
        std::vector<Weighing::Axis> averaging(
            const T& x, const Pool& p, bool count_pad, std::optional<int64_t> divisor
        ) {
            const auto n = static_cast<int>(p.out.size());
            std::vector<Weighing::Axis> axes;
            for (int k = 0; k < n; ++k) {
                const int64_t in = x.size(x.dim() - n + k), taps = p.kernel[k];
                Weighing::Axis axis{in, p.out[k], taps, {}, {}};
                for (int64_t i = 0; i < p.out[k]; ++i) {
                    const float w = factor(x, p, count_pad, divisor, k, i);
                    const int64_t low = i * p.window.stride[k] - p.window.pad_low[k];
                    for (int64_t t = low; t < low + taps; ++t) {
                        const bool there = t >= 0 && t < in;
                        axis.from.push_back(there ? static_cast<int32_t>(t) : -1);
                        axis.weight.push_back(there ? w : 0);
                    }
                }
                axes.push_back(std::move(axis));
            }
            return axes;
        }

        Sizes averages_key(
            const T& x,
            const Pool& p,
            bool count_pad,
            std::optional<int64_t> divisor,
            bool back
        ) {
            const auto n = static_cast<int>(p.out.size());
            Sizes key{kAverages, n, back, count_pad, divisor.value_or(0)};
            for (int k = 0; k < n; ++k) {
                key.insert(
                    key.end(),
                    {
                        x.size(x.dim() - n + k),
                        p.out[k],
                        p.kernel[k],
                        p.window.stride[k],
                        p.window.pad_low[k]
                    }
                );
            }
            return key;
        }

        // By weights, or the sum under each window as a convolution with ones.
        template <int n>
        T& avg_pool_out(
            const T& x,
            Ints kernel,
            Ints stride,
            Ints padding,
            bool ceil,
            bool count_pad,
            std::optional<int64_t> divisor,
            T& out
        ) {
            const Pool p = pooling(x, kernel, stride, padding, {}, ceil, n);
            const Sizes sizes = with_spatial(x, p.out);
            fit(out, sizes);
            if (out.numel() == 0) {
                return out;
            }
            const T in = batched(x, n);
            if (by_taps(x, n, averages_key(x, p, count_pad, divisor, false), out, [&] {
                return averaging(x, p, count_pad, divisor);
            })) {
                return out;
            }
            const T w = ones_for(in, p.kernel);
            const T sum = make(
                bridge().conv(
                    input(in), input(w), {}, p.window, in.size(1), DType::fp32
                ),
                at::kFloat
            );
            Map m(out);
            Value v = m(x.dim() == n + 1 ? sum.squeeze(0) : sum);
            for (const T& f : divisors(x, p, count_pad, divisor)) {
                v = v * m.f(f);
            }
            m.to(out, v);
            m.run();
            return out;
        }

        template <int n>
        T& avg_pool_backward_out(
            const T& grad,
            const T& x,
            Ints kernel,
            Ints stride,
            Ints padding,
            bool ceil,
            bool count_pad,
            std::optional<int64_t> divisor,
            T& out
        ) {
            const Pool p = pooling(x, kernel, stride, padding, {}, ceil, n);
            fit(out, x.sizes(), x.scalar_type());
            if (x.numel() == 0) {
                return out;
            }
            if (by_taps(
                grad, n, averages_key(x, p, count_pad, divisor, true), out, [&] {
                    std::vector<Weighing::Axis> axes;
                    for (const auto& axis : averaging(x, p, count_pad, divisor)) {
                        axes.push_back(turned(axis));
                    }
                    return axes;
                }
            )) {
                return out;
            }
            Map m(grad.sizes());
            Value v = m.f(grad);
            for (const T& f : divisors(x, p, count_pad, divisor)) {
                v = v * m.f(f);
            }
            const T each = batched(m.result(x.scalar_type(), v), n), in = batched(x, n);
            const T w = ones_for(in, p.kernel);
            const T g = (
                input_grad(each, w, in.sizes(), p.window, in.size(1), x.scalar_type())
            );
            settle(out, input(x.dim() == n + 1 ? g.squeeze(0) : g));
            return out;
        }

        template <int n>
        std::tuple<T&, T&> max_pool_out(
            const T& x,
            Ints kernel,
            Ints stride,
            Ints padding,
            Ints dilation,
            bool ceil,
            T& out,
            T& places
        ) {
            const Pool p = pooling(x, kernel, stride, padding, dilation, ceil, n);
            const Sizes sizes = with_spatial(x, p.out);
            fit(out, sizes, x.scalar_type());
            fit(places, sizes, at::kLong);
            if (out.numel()) {
                const bool one = x.dim() == n + 1;
                const T in = batched(x, n);
                const auto [v, i] = (
                    bridge().max_pool(input(in), p.kernel, p.window, dims(p.out))
                );
                const T a = make(v, x.scalar_type()), b = make(i, at::kInt);
                settle(out, input(one ? a.squeeze(0) : a));
                settle(places, input(one ? b.squeeze(0) : b));
            }
            return {out, places};
        }

        template <int n>
        std::tuple<T, T> max_pool(
            const T& x, Ints kernel, Ints stride, Ints padding, Ints dilation, bool ceil
        ) {
            T out = blank({0}, x.scalar_type()), places = blank({0}, at::kLong);
            max_pool_out<n>(x, kernel, stride, padding, dilation, ceil, out, places);
            return {out, places};
        }

        // The largest alone: their places only where a gradient will ask for them, or
        // torch.compile, on tensors that hold nothing (its _drop_places).
        template <int n>
        T largest(
            const T& x, Ints kernel, Ints stride, Ints padding, Ints dilation, bool ceil
        ) {
            const bool traced = x.key_set().has(c10::DispatchKey::Python);
            if (traced || (at::GradMode::is_enabled() && x.requires_grad())) {
                const auto both = (
                    n == 3
                        ? at::max_pool3d_with_indices(
                            x, kernel, stride, padding, dilation, ceil
                        )
                        : n == 2
                            ? at::max_pool2d_with_indices(
                                x, kernel, stride, padding, dilation, ceil
                            )
                            : at::max_pool1d_with_indices(
                                x, kernel, stride, padding, dilation, ceil
                            )
                );
                return std::get<0>(both);
            }
            const Pool p = pooling(x, kernel, stride, padding, dilation, ceil, n);
            const Sizes sizes = with_spatial(x, p.out);
            if (c10::multiply_integers(sizes) == 0) {
                return blank(sizes, x.scalar_type());
            }
            const auto made = (
                bridge().max_pool(
                    input(batched(x, n)), p.kernel, p.window, dims(p.out), false
                )
            );
            const T a = make(made.first, x.scalar_type());
            return x.dim() == n + 1 ? a.squeeze(0) : a;
        }

        // Each value back to the place it was taken from.
        T& unpool(const T& grad, const T& places, int64_t n, T& out) {
            out.zero_();
            if (grad.numel()) {
                T flat = (
                    out.is_contiguous() ? out : at::zeros(out.sizes(), out.options())
                );
                T to = flat.flatten(-n);
                to.scatter_add_(-1, places.flatten(-n), grad.flatten(-n));
                if (!flat.is_same(out)) {
                    out.copy_(flat);
                }
            }
            return out;
        }

        template <int n>
        T& max_pool_backward_out(
            const T& grad,
            const T& x,
            Ints,
            Ints,
            Ints,
            Ints,
            bool,
            const T& places,
            T& out
        ) {
            fit(out, x.sizes(), x.scalar_type());
            return unpool(grad, places, n, out);
        }

        template <int n>
        T& adaptive_max_backward_out(
            const T& grad, const T& x, const T& places, T& out
        ) {
            fit(out, x.sizes(), x.scalar_type());
            return unpool(grad, places, n, out);
        }

        // The last of the values given for a place stays.
        T& max_unpool_to(const T& x, const T& places, Ints size, T& out) {
            const auto n = static_cast<int64_t>(size.size());
            fit(out, with_spatial(x, size), x.scalar_type());
            T flat = at::zeros(out.sizes(), out.options());
            T to = flat.flatten(-n);
            to.scatter_(-1, places.flatten(-n), x.flatten(-n));
            return out.copy_(flat);
        }

        T& max_unpool3d_out(
            const T& x, const T& places, Ints size, Ints, Ints, T& out
        ) {
            return max_unpool_to(x, places, size, out);
        }

        // ---- windows of unequal size ----

        int64_t window_start(int64_t i, int64_t in, int64_t out) {
            return i * in / out;
        }

        int64_t window_end(int64_t i, int64_t in, int64_t out) {
            return ((i + 1) * in + out - 1) / out;
        }

        template <int n>
        std::tuple<T&, T&> adaptive_max_out(const T& x, Ints size, T& out, T& places) {
            Sizes kernel;
            bool even = true;
            for (int k = 0; k < n; ++k) {
                const int64_t in = x.size(x.dim() - n + k), o = at_dim(size, k, 1);
                even = even && o && in % o == 0;
                int64_t wide = 0;
                for (int64_t i = 0; i < o; ++i) {
                    wide = (
                        std::max(wide, window_end(i, in, o) - window_start(i, in, o))
                    );
                }
                kernel.push_back(wide);
            }
            if (even) {
                return max_pool_out<n>(x, kernel, kernel, {0}, {1}, false, out, places);
            }
            // Every window laid out on its own, shorter ones repeating their last
            // element.
            fit(out, with_spatial(x, size), x.scalar_type());
            fit(places, out.sizes());
            T laid = x;
            const int64_t lead = x.dim() - n;
            std::vector<T> at;
            for (int k = 0; k < n; ++k) {
                const int64_t in = x.size(lead + k), o = at_dim(size, k, 1);
                std::vector<int32_t> from;
                for (int64_t i = 0; i < o; ++i) {
                    for (int64_t j = 0; j < kernel[k]; ++j) {
                        from.push_back(
                            static_cast<int32_t>(std::min(
                                window_start(i, in, o) + j, window_end(i, in, o) - 1
                            ))
                        );
                    }
                }
                at.push_back(indices(from, x).view({o, kernel[k]}));
                laid = laid.index_select(lead + 2 * k, at.back().view({-1}))
                           .unflatten(lead + 2 * k, {o, kernel[k]});
            }
            Sizes order(lead);
            std::iota(order.begin(), order.end(), 0);
            for (int step : {0, 1}) {
                for (int k = 0; k < n; ++k) {
                    order.push_back(lead + 2 * k + step);
                }
            }
            const auto [v, best] = laid.permute(order).flatten(-n).max(-1);
            // The place of the best in its window, as one in x.
            T place = at::zeros_like(best, at::kInt), left = best.to(at::kInt);
            for (int k = n - 1; k >= 0; --k) {
                Sizes shape(n, 1);
                shape[k] = at[k].size(0);
                const T inside = left.remainder(kernel[k]);
                left = at::floor_divide(left, kernel[k]);
                const T row = (
                    at::arange(at[k].size(0), left.options()).view(shape) * kernel[k]
                );
                int64_t under = 1;
                for (int j = k + 1; j < n; ++j) {
                    under *= x.size(lead + j);
                }
                place = place + at::take(at[k], row + inside) * under;
            }
            out.copy_(v);
            places.copy_(place);
            return {out, places};
        }

        // ---- weighted sums along each spatial dim ----

        // [size in, size out], fp32 on the host.
        T weights(int64_t in, int64_t out) {
            return at::zeros({in, out}, at::kFloat);
        }

        // A resizing: a matrix [in, out] a dim, made when needed. `back`: its gradient,
        // the matrices turned. key: all that they follow from.
        struct Resizing {
            Sizes key, to;
            std::function<std::vector<T>()> make;
            bool back = false;

            std::vector<T> matrices() const {
                std::vector<T> all = make();
                for (T& w : all) {
                    w = back ? w.t() : w;
                }
                return all;
            }
        };

        // The places of each column that are not 0.
        Weighing::Axis taps_of(const T& matrix) {
            const T w = matrix.t().contiguous();
            const int64_t out = w.size(0), in = w.size(1);
            const float* p = w.data_ptr<float>();
            Weighing::Axis axis{in, out, 1, {}, {}};
            for (int64_t i = 0; i < out; ++i) {
                axis.taps = (
                    std::max<int64_t>(
                        axis.taps, in - std::count(p + i * in, p + (i + 1) * in, 0.f)
                    )
                );
            }
            axis.from.assign(out * axis.taps, -1);
            axis.weight.assign(out * axis.taps, 0);
            for (int64_t i = 0; i < out; ++i) {
                int64_t at = i * axis.taps;
                for (int64_t j = 0; j < in; ++j) {
                    if (p[i * in + j] != 0) {
                        axis.from[at] = static_cast<int32_t>(j);
                        axis.weight[at++] = p[i * in + j];
                    }
                }
            }
            return axis;
        }

        // x's last dims weighed at once, or one product with a matrix a dim.
        void resample(const T& x, const Resizing& by, const T& out) {
            fit(out, with_spatial(x, by.to), x.scalar_type());
            Sizes key = by.key;
            key.push_back(by.back);
            if (by_taps(x, static_cast<int64_t>(by.to.size()), key, out, [&] {
                std::vector<Weighing::Axis> axes;
                for (const T& w : by.matrices()) {
                    axes.push_back(taps_of(w));
                }
                return axes;
            })) {
                return;
            }
            if (out.numel() == 0) {
                return;
            }
            const std::vector<T> matrices = by.matrices();
            const auto n = static_cast<int>(matrices.size());
            const bool whole = !out.is_floating_point();
            const DType last_type = whole ? DType::fp32 : held_as(out.scalar_type());
            Input now = whole ? cast(x, DType::fp32) : input(x);
            Input held;
            for (int k = 0; k < n; ++k) {
                const int last = static_cast<int>(x.dim()) - 1, d = last - k;
                std::swap(now.view.sizes[d], now.view.sizes[last]);
                std::swap(now.view.strides[d], now.view.strides[last]);
                const T w = matrices[n - 1 - k].to(x.device());
                held = bridge().matmul(
                    now, input(w), {}, k == n - 1 ? last_type : DType::fp32
                );
                now = held;
                std::swap(now.view.sizes[d], now.view.sizes[last]);
                std::swap(now.view.strides[d], now.view.strides[last]);
            }
            if (whole) {
                // uint8 images: to the nearest value they hold.
                Map m(out);
                m.to(out, min(max(round(m(now)), 0), 255));
                m.run();
            } else {
                settle(out, now);
            }
        }

        std::vector<T> adaptive_weights(const Sizes& from, const Sizes& to) {
            std::vector<T> all;
            for (size_t k = 0; k < to.size(); ++k) {
                const int64_t in = from[k], out = to[k];
                const T w = weights(in, out);
                for (int64_t i = 0; i < out; ++i) {
                    const int64_t a = window_start(i, in, out);
                    const int64_t b = window_end(i, in, out);
                    w.select(1, i)
                        .narrow(0, a, b - a)
                        .fill_(1.0 / static_cast<double>(b - a));
                }
                all.push_back(w);
            }
            return all;
        }

        // Of the averages from `in` to `out`, spatial sizes; `back`: their gradient's.
        Resizing adaptive(Ints in, Ints out, bool back) {
            const Sizes from = in.vec(), to = out.vec();
            Sizes key{kAdaptive};
            key.insert(key.end(), from.begin(), from.end());
            key.insert(key.end(), to.begin(), to.end());
            return {
                key,
                back ? from : to,
                [=] {
                    return adaptive_weights(from, to);
                },
                back
            };
        }

        T& adaptive_avg_out(const T& x, Ints size, T& out) {
            const auto n = static_cast<int64_t>(size.size());
            if (std::all_of(
                size.begin(),
                size.end(),
                [](int64_t s) {
                    return s == 1;
                }
            ) &&
                x.numel()) {
                Sizes over(n);
                std::iota(over.begin(), over.end(), x.dim() - n);
                return at::mean_out(out, x, over, true);
            }
            resample(x, adaptive(x.sizes().slice(x.dim() - n), size, false), out);
            return out;
        }

        template <int n>
        T& adaptive_avg_backward_out(const T& grad, const T& x, T& out) {
            const auto size = grad.sizes().slice(grad.dim() - n);
            resample(grad, adaptive(x.sizes().slice(x.dim() - n), size, true), out);
            return out;
        }

        // ---- interpolation ----

        enum class Kind2 { linear, cubic };

        double scale_of(int64_t in, int64_t out, bool corners, Factor factor) {
            if (corners) {
                return (
                    out > 1
                        ? static_cast<double>(in - 1) / static_cast<double>(out - 1)
                        : 0
                );
            }
            return (
                factor && *factor > 0
                    ? 1 / *factor
                    : static_cast<double>(in) / static_cast<double>(out)
            );
        }

        double cubic(double x, double a) {
            x = std::abs(x);
            return (
                x < 1
                    ? ((a + 2) * x - (a + 3)) * x * x + 1
                    : x < 2
                        ? ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
                        : 0
            );
        }

        // Linear, a dim that keeps its size stays as it is, whatever the factor; cubic,
        // it goes by the factor. Both as torch does.
        T interpolation(
            Kind2 kind, int64_t in, int64_t out, bool corners, Factor factor
        ) {
            if (kind == Kind2::linear && in == out) {
                return at::eye(in, at::kFloat);
            }
            const T w = weights(in, out);
            float* p = w.data_ptr<float>();
            const double scale = scale_of(in, out, corners, factor);
            for (int64_t i = 0; i < out; ++i) {
                double x = (
                    corners
                        ? static_cast<double>(i) * scale
                        : (static_cast<double>(i) + 0.5) * scale - 0.5
                );
                x = kind == Kind2::linear ? std::max(x, 0.0) : x;
                const auto base = static_cast<int64_t>(std::floor(x));
                const double t = x - static_cast<double>(base);
                const int first = kind == Kind2::linear ? 0 : -1;
                const int last = kind == Kind2::linear ? 1 : 2;
                for (int j = first; j <= last; ++j) {
                    const double v = (
                        kind == Kind2::linear ? (j ? t : 1 - t) : cubic(t - j, -0.75)
                    );
                    p[
                        std::clamp<int64_t>(base + j, 0, in - 1) * out + i
                    ] += static_cast<float>(v);
                }
            }
            return w;
        }

        // The antialiased form: the filter as wide as the step between outputs. A dim
        // that keeps its size stays as it is, whatever the factor.
        T smoothed(Kind2 kind, int64_t in, int64_t out, bool corners, Factor factor) {
            if (in == out) {
                return at::eye(in, at::kFloat);
            }
            const T w = weights(in, out);
            float* p = w.data_ptr<float>();
            const double scale = scale_of(in, out, corners, factor);
            const double wide = std::max(scale, 1.0);
            const double support = (kind == Kind2::linear ? 1 : 2) * wide;
            for (int64_t i = 0; i < out; ++i) {
                const double center = (static_cast<double>(i) + 0.5) * scale;
                const auto a = (
                    std::max<int64_t>(static_cast<int64_t>(center - support + 0.5), 0)
                );
                const auto b = (
                    std::min<int64_t>(static_cast<int64_t>(center + support + 0.5), in)
                );
                double sum = 0;
                std::vector<double> v;
                for (int64_t j = a; j < b; ++j) {
                    const double x = (static_cast<double>(j) + 0.5 - center) / wide;
                    v.push_back(
                        kind == Kind2::linear
                            ? std::max(0.0, 1 - std::abs(x))
                            : cubic(x, -0.5)
                    );
                    sum += v.back();
                }
                for (int64_t j = a; j < b; ++j) {
                    p[j * out + i] = (
                        static_cast<float>(sum ? v[j - a] / sum : v[j - a])
                    );
                }
            }
            return w;
        }

        using Maker = T (*)(Kind2, int64_t, int64_t, bool, Factor);

        // `in`: with the batch and the channels. `back`: the gradient's.
        Resizing resizing(
            Maker make,
            Kind2 kind,
            Ints in,
            Ints out,
            bool corners,
            const std::vector<Factor>& by,
            bool back = false
        ) {
            const Sizes from = in.slice(in.size() - out.size()).vec(), to = out.vec();
            Sizes key{
                kResized, make == Maker(smoothed), static_cast<int64_t>(kind), corners
            };
            for (size_t k = 0; k < to.size(); ++k) {
                const double factor = by[k].value_or(0);
                key.insert(key.end(), {from[k], to[k], c10::bit_cast<int64_t>(factor)});
            }
            return {
                key,
                back ? from : to,
                [=] {
                    std::vector<T> all;
                    for (size_t k = 0; k < to.size(); ++k) {
                        all.push_back(make(kind, from[k], to[k], corners, by[k]));
                    }
                    return all;
                },
                back
            };
        }

        template <Kind2 kind, Maker make>
        T& upsample2d_out(
            const T& x, Ints size, bool corners, Factor h, Factor w, T& out
        ) {
            resample(x, resizing(make, kind, x.sizes(), size, corners, {h, w}), out);
            return out;
        }

        template <Kind2 kind, Maker make>
        T& upsample2d_backward_out(
            const T& grad, Ints size, Ints in, bool corners, Factor h, Factor w, T& out
        ) {
            resample(grad, resizing(make, kind, in, size, corners, {h, w}, true), out);
            return out;
        }

        // Of 1 and 3 dims, linear.
        Resizing linear(
            Ints in, Ints out, bool corners, const std::vector<Factor>& by, bool back
        ) {
            return resizing(interpolation, Kind2::linear, in, out, corners, by, back);
        }

        T& linear1d_out(const T& x, Ints size, bool corners, Factor w, T& out) {
            resample(x, linear(x.sizes(), size, corners, {w}, false), out);
            return out;
        }

        T& linear1d_backward_out(
            const T& grad, Ints size, Ints in, bool corners, Factor w, T& out
        ) {
            resample(grad, linear(in, size, corners, {w}, true), out);
            return out;
        }

        T& trilinear_out(
            const T& x, Ints size, bool corners, Factor d, Factor h, Factor w, T& out
        ) {
            resample(x, linear(x.sizes(), size, corners, {d, h, w}, false), out);
            return out;
        }

        T& trilinear_backward_out(
            const T& grad,
            Ints size,
            Ints in,
            bool corners,
            Factor d,
            Factor h,
            Factor w,
            T& out
        ) {
            resample(grad, linear(in, size, corners, {d, h, w}, true), out);
            return out;
        }

        // ---- one element for each place ----

        // x's last dims read at indices.
        void pick(const T& x, const std::vector<T>& at, const T& out) {
            // In the order x lies in, so that an image stays channels last.
            const Dims order = order_of(input(x).view), back = inverse(order);
            T t = x.permute(sizes_of(order));
            const int64_t lead = x.dim() - static_cast<int64_t>(at.size());
            for (size_t k = 0; k < at.size(); ++k) {
                const int64_t d = (
                    back[static_cast<int>(lead + static_cast<int64_t>(k))]
                );
                t = at[k].defined() ? t.index_select(d, at[k]) : t;
            }
            t = t.permute(sizes_of(back));
            fit(out, t.sizes(), t.scalar_type());
            t.is_alias_of(x) ? void(out.copy_(t)) : settle(out, input(t));
        }

        // Its gradient: summed back, from the last dim to the first.
        void give_back(
            const T& grad, const std::vector<T>& at, Ints sizes, const T& out
        ) {
            const Dims order = order_of(input(grad).view), back = inverse(order);
            T t = grad.permute(sizes_of(order));
            const int64_t lead = grad.dim() - static_cast<int64_t>(at.size());
            for (size_t k = at.size(); k-- > 0;) {
                if (at[k].defined()) {
                    const int64_t d = (
                        back[static_cast<int>(lead + static_cast<int64_t>(k))]
                    );
                    Sizes s = t.sizes().vec();
                    s[d] = sizes[sizes.size() - at.size() + k];
                    t = at::zeros(s, t.options()).index_add(d, at[k], t);
                }
            }
            t = t.permute(sizes_of(back));
            fit(out, t.sizes(), t.scalar_type());
            t.is_alias_of(grad) ? void(out.copy_(t)) : settle(out, input(t));
        }

        // For each of the last dims, the element each place of the output shows. As in
        // torch one of two dims that keeps or doubles its size goes by it, not `exact`.
        template <bool exact>
        std::vector<std::vector<int32_t>> nearest(
            Ints in, Ints out, const std::vector<Factor>& by
        ) {
            std::vector<std::vector<int32_t>> all(out.size());
            for (size_t k = 0; k < out.size(); ++k) {
                const int64_t n = in[in.size() - out.size() + k];
                const bool sized = (
                    !exact && out.size() == 2 && (out[k] == n || out[k] == 2 * n)
                );
                const auto scale = static_cast<float>(
                    scale_of(n, out[k], false, sized ? Factor{} : by[k])
                );
                for (int64_t i = 0; i < out[k]; ++i) {
                    const float x = (
                        (static_cast<float>(i) + (exact ? 0.5f : 0.f)) * scale
                    );
                    all[k].push_back(
                        static_cast<int32_t>(
                            std::min(static_cast<int64_t>(std::floor(x)), n - 1)
                        )
                    );
                }
            }
            return all;
        }

        // How often each place shows in turn; empty when they do not all show equally
        // or a copy with two dims for each of the image's has too many.
        Sizes repeats(const std::vector<std::vector<int32_t>>& at, Ints in) {
            Sizes times;
            if (2 * in.size() > kMaxRank) {
                return {};
            }
            for (size_t k = 0; k < at.size(); ++k) {
                const int64_t n = in[in.size() - at.size() + k];
                const auto size = static_cast<int64_t>(at[k].size());
                if (!n || !size || size % n) {
                    return {};
                }
                times.push_back(size / n);
                for (int64_t i = 0; i < size; ++i) {
                    if (at[k][i] != i / times[k]) {
                        return {};
                    }
                }
            }
            return times;
        }

        std::vector<T> uploaded(
            const std::vector<std::vector<int32_t>>& at, const T& like
        ) {
            std::vector<T> all;
            for (const auto& v : at) {
                all.push_back(indices(v, like));
            }
            return all;
        }

        // sizes in `order`, each of the last dims as (size, times).
        Sizes apart(Ints sizes, const Sizes& times, const Dims& order) {
            Sizes all;
            const auto lead = static_cast<int64_t>(sizes.size() - times.size());
            for (int64_t d : order) {
                all.insert(all.end(), {sizes[d], d < lead ? 1 : times[d - lead]});
            }
            return all;
        }

        // by_taps for the nearest elements of x or, `back`, the sums of a gradient over
        // the places that show one. in, size: of the image and the enlarged one.
        template <bool exact>
        bool shown_by_taps(
            const T& x,
            Ints in,
            Ints size,
            const std::vector<Factor>& by,
            bool back,
            const T& out
        ) {
            const size_t n = size.size();
            Sizes key{kNearest, exact, back};
            for (size_t k = 0; k < n; ++k) {
                const double factor = by[k].value_or(0);
                key.insert(
                    key.end(),
                    {in[in.size() - n + k], size[k], c10::bit_cast<int64_t>(factor)}
                );
            }
            return by_taps(x, static_cast<int64_t>(n), key, out, [&] {
                const auto at = nearest<exact>(in, size, by);
                std::vector<Weighing::Axis> axes;
                for (size_t k = 0; k < n; ++k) {
                    const int64_t from = in[in.size() - n + k];
                    const Weighing::Axis shown{from, size[k], 1, at[k], {}};
                    axes.push_back(back ? turned(shown) : shown);
                }
                return axes;
            });
        }

        template <bool exact>
        T& enlarge(const T& x, Ints size, const std::vector<Factor>& by, T& out) {
            fit(out, with_spatial(x, size), x.scalar_type());
            if (shown_by_taps<exact>(x, x.sizes(), size, by, false, out)) {
                return out;
            }
            const auto at = nearest<exact>(x.sizes(), size, by);
            const Sizes times = repeats(at, x.sizes());
            if (times.empty() || !x.numel()) {
                pick(x, uploaded(at, x), out);
                return out;
            }
            // One copy, in the order x lies in, into a tensor that is an image from the
            // start: with the channels last a row a pixel.
            const Dims order = order_of(input(x).view), back = inverse(order);
            const Sizes wide = apart(x.sizes(), times, order);
            Sizes one = wide, joined, lies;
            const bool pixels = order.size() > 2 && order[order.size() - 1] == 1;
            for (size_t i = 0; i < wide.size(); i += 2) {
                one[i + 1] = 1;
                joined.push_back(wide[i] * wide[i + 1]);
                if (pixels && i > 2 && i + 2 < wide.size()) {
                    lies.back() *= joined.back();
                } else {
                    lies.push_back(joined.back());
                }
            }
            const T made = at::empty(lies, x.options());
            const T shown = x.permute(sizes_of(order)).reshape(one).expand(wide);
            place_of(made);  // stored as `lies`, not as the view that is written
            write_into(made.view(wide), WriteOp::put, input(shown));
            const T t = made.view(joined).permute(sizes_of(back));
            fit(out, t.sizes(), t.scalar_type());
            settle(out, input(t));
            return out;
        }

        template <bool exact>
        T& enlarge_backward(
            const T& grad, Ints size, Ints in, const std::vector<Factor>& by, T& out
        ) {
            fit(out, in);
            if (shown_by_taps<exact>(grad, in, size, by, true, out)) {
                return out;
            }
            const auto at = nearest<exact>(in, size, by);
            const Sizes times = repeats(at, in);
            if (times.empty() || !grad.numel()) {
                give_back(grad, uploaded(at, grad), in, out);
                return out;
            }
            // One sum over the places that show an element.
            const Dims order = order_of(input(grad).view), back = inverse(order);
            const Sizes wide = apart(in, times, order);
            Sizes shown;
            for (size_t i = 1; i < wide.size(); i += 2) {
                shown.push_back(static_cast<int64_t>(i));
            }
            const T t = (
                grad.permute(sizes_of(order))
                               .reshape(wide)
                               .sum(shown)
                .permute(sizes_of(back))
            );
            fit(out, t.sizes(), t.scalar_type());
            settle(out, input(t));
            return out;
        }

        template <bool exact>
        T& nearest1d_out(const T& x, Ints size, Factor w, T& out) {
            return enlarge<exact>(x, size, {w}, out);
        }

        template <bool exact>
        T& nearest1d_backward_out(const T& grad, Ints size, Ints in, Factor w, T& out) {
            return enlarge_backward<exact>(grad, size, in, {w}, out);
        }

        template <bool exact>
        T& nearest2d_out(const T& x, Ints size, Factor h, Factor w, T& out) {
            return enlarge<exact>(x, size, {h, w}, out);
        }

        template <bool exact>
        T& nearest2d_backward_out(
            const T& grad, Ints size, Ints in, Factor h, Factor w, T& out
        ) {
            return enlarge_backward<exact>(grad, size, in, {h, w}, out);
        }

        template <bool exact>
        T& nearest3d_out(const T& x, Ints size, Factor d, Factor h, Factor w, T& out) {
            return enlarge<exact>(x, size, {d, h, w}, out);
        }

        template <bool exact>
        T& nearest3d_backward_out(
            const T& grad, Ints size, Ints in, Factor d, Factor h, Factor w, T& out
        ) {
            return enlarge_backward<exact>(grad, size, in, {d, h, w}, out);
        }

        // ---- padding ----

        // Where each element of the padded dims comes from; pads from the last dim on.
        std::vector<T> padded(const T& x, Ints pads, bool reflect) {
            const auto n = static_cast<int64_t>(pads.size()) / 2;
            std::vector<T> all(n);
            for (int64_t k = 0; k < n; ++k) {
                const int64_t in = x.size(x.dim() - 1 - k);
                const int64_t low = pads[2 * k];
                const int64_t high = pads[2 * k + 1];
                TORCH_CHECK(
                    !reflect || (low < in && high < in),
                    "Padding size should be less than the "
                    "corresponding input dimension, but got: padding (",
                    low,
                    ", ",
                    high,
                    ") at dimension ",
                    x.dim() - 1 - k,
                    " of input ",
                    x.sizes()
                );
                TORCH_CHECK(
                    in + low + high > 0 && in > 0,
                    "a padding of ",
                    pads,
                    " leaves nothing of ",
                    x.sizes()
                );
                std::vector<int32_t> at;
                for (int64_t i = -low; i < in + high; ++i) {
                    const int64_t j = (
                        !reflect
                            ? std::clamp<int64_t>(i, 0, in - 1)
                            : i < 0
                                ? -i
                                : i >= in
                                    ? 2 * (in - 1) - i
                                    : i
                    );
                    at.push_back(static_cast<int32_t>(j));
                }
                all[n - 1 - k] = low || high ? indices(at, x) : T();
            }
            return all;
        }

        template <bool reflect>
        T& pad_out(const T& x, Ints pads, T& out) {
            pick(x, padded(x, pads, reflect), out);
            return out;
        }

        template <bool reflect>
        T& pad_backward_out(const T& grad, const T& x, Ints pads, T& out) {
            give_back(grad, padded(x, pads, reflect), x.sizes(), out);
            return out;
        }

        // ---- patches ----

        // The patches of [N, C, H, W] as a view: [N, C, kh, kw, rows, columns].
        T patches(const T& x, Ints kernel, Ints dilation, Ints stride) {
            const int64_t kh = at_dim(kernel, 0, 1);
            const int64_t kw = at_dim(kernel, 1, 1);
            const int64_t dh = at_dim(dilation, 0, 1);
            const int64_t dw = at_dim(dilation, 1, 1);
            return x.unfold(2, dh * (kh - 1) + 1, at_dim(stride, 0, 1))
                .unfold(3, dw * (kw - 1) + 1, at_dim(stride, 1, 1))
                .slice(4, std::nullopt, std::nullopt, dh)
                .slice(5, std::nullopt, std::nullopt, dw)
                .permute({0, 1, 4, 5, 2, 3});
        }

        T& im2col_out(
            const T& x, Ints kernel, Ints dilation, Ints padding, Ints stride, T& out
        ) {
            TORCH_CHECK(
                x.dim() == 3 || x.dim() == 4,
                "Expected 3D or 4D (batch mode) tensor, got ",
                x.sizes()
            );
            T t = x.dim() == 3 ? x.unsqueeze(0) : x;
            const int64_t h = at_dim(padding, 0, 0), w = at_dim(padding, 1, 0);
            t = h || w ? at::constant_pad_nd(t, {w, w, h, h}) : t;
            t = patches(t, kernel, dilation, stride).flatten(4, 5).flatten(1, 3);
            t = x.dim() == 3 ? t.squeeze(0) : t;
            fit(out, t.sizes());
            return out.copy_(t);
        }

        T& col2im_out(
            const T& x,
            Ints size,
            Ints kernel,
            Ints dilation,
            Ints padding,
            Ints stride,
            T& out
        ) {
            const T t = x.dim() == 2 ? x.unsqueeze(0) : x;
            const int64_t kh = at_dim(kernel, 0, 1);
            const int64_t kw = at_dim(kernel, 1, 1);
            const int64_t h = at_dim(padding, 0, 0);
            const int64_t w = at_dim(padding, 1, 0);
            TORCH_CHECK(
                t.size(1) % (kh * kw) == 0,
                "Expected size of input's dimension 1 to be divisible by "
                "the product of kernel_size, but got ",
                x.sizes(),
                " and kernel_size=",
                kernel
            );
            const T whole = at::zeros(
                {t.size(0), t.size(1) / (kh * kw), size[0] + 2 * h, size[1] + 2 * w},
                x.options()
            );
            const T places = patches(whole, kernel, dilation, stride);
            TORCH_CHECK(
                places.size(4) * places.size(5) == t.size(2),
                "Given output_size=",
                size,
                ", expected size of input's dimension 2 to be ",
                places.size(4) * places.size(5),
                ", but got ",
                t.size(2)
            );
            const T values = t.reshape(places.sizes());
            write_into(places, WriteOp::add, input(values));
            T r = whole.narrow(2, h, size[0]).narrow(3, w, size[1]);
            r = x.dim() == 2 ? r.squeeze(0) : r;
            fit(out, r.sizes());
            return out.copy_(r);
        }

        T channel_shuffle(const T& x, int64_t groups) {
            TORCH_CHECK(
                groups > 0 && x.size(1) % groups == 0,
                "Number of channels must be divisible by "
                "groups. Got ",
                x.size(1),
                " channels and ",
                groups,
                " groups."
            );
            return x.unflatten(1, {groups, x.size(1) / groups})
                .transpose(1, 2)
                .flatten(1, 2)
                .contiguous();
        }

        // ---- an image of several, and back ----

        // Whether the image of `channels` channels, and `side`^2 with as many each,
        // are made of one another by the device: whole tiles, bf16.
        bool shuffles(const T& x, int64_t channels, int64_t side) {
            return (
                x.scalar_type() == at::kBFloat16 && (x.dim() == 3 || x.dim() == 4) &&
                x.numel() != 0 && side > 1 && side < 256 && channels % 32 == 0
            );
        }

        T pixel_shuffle(const T& x, int64_t side) {
            const int64_t all = side * side;
            if (
                side > 0 && x.dim() >= 3 && x.size(-3) % all == 0 &&
                shuffles(x, x.size(-3) / all, side)
            ) {
                const T whole = batched(x, 2);
                const int64_t high = whole.size(2), wide = whole.size(3);
                const Input made = shuffled(
                    [&] {
                        return bridge().dealt(input(whole), all, false);
                    },
                    {high, wide},
                    {whole.size(0), whole.size(1) / all, high * side, wide * side},
                    {0, 0},
                    {1, 1, {side, side}, {side, side}},
                    32
                );
                if (made) {
                    const T y = face::make(made, x.scalar_type());
                    return x.dim() == 3 ? y.squeeze(0) : y;
                }
            }
            return at::compositeexplicitautogradnonfunctional::pixel_shuffle(x, side);
        }

        T pixel_unshuffle(const T& x, int64_t side) {
            if (
                side > 0 && x.dim() >= 3 && x.size(-1) % side == 0 &&
                x.size(-2) % side == 0 && shuffles(x, x.size(-3), side)
            ) {
                const T whole = batched(x, 2);
                const auto how = weighing(
                    {kUnshuffled, whole.size(2), whole.size(3), side},
                    [&] {
                        std::vector<Weighing::Axis> axes;
                        for (const int64_t size : {whole.size(2), whole.size(3)}) {
                            Weighing::Axis axis{size, size, 1, {}, {}, 1, side};
                            axis.from.resize(size);
                            std::iota(axis.from.begin(), axis.from.end(), 0);
                            axes.push_back(std::move(axis));
                        }
                        return axes;
                    },
                    32
                );
                if (const Input dealt = bridge().weigh(input(whole), *how)) {
                    const T y = (
                        face::make(
                            bridge().dealt(dealt, side * side, true), x.scalar_type()
                        )
                    );
                    return x.dim() == 3 ? y.squeeze(0) : y;
                }
            }
            return at::compositeexplicitautogradnonfunctional::pixel_unshuffle(x, side);
        }

        // ---- sampling at a grid ----

        // One coordinate in elements, brought inside as the padding mode asks.
        T coordinate(const T& g, int64_t n, int64_t padding, bool corners) {
            const auto size = static_cast<double>(n);
            T x = corners ? (g + 1) * ((size - 1) / 2) : ((g + 1) * size - 1) / 2;
            if (padding == 1) {
                return x.clamp(0, size - 1);
            }
            if (padding == 2) {
                const double low = corners ? 0 : -0.5, span = corners ? size - 1 : size;
                if (span == 0) {
                    return at::zeros_like(x);
                }
                const T at = (x - low).abs().remainder(2 * span);
                x = at::where(at > span, 2 * span - at, at) + low;
                return x.clamp(0, size - 1);
            }
            return x;
        }

        // x [N, C, *in] at grid [N, *out, dims]: the corners around each point, each
        // read by one index, times its weight.
        T grid_sample(
            const T& x, const T& grid, int64_t mode, int64_t padding, bool corners
        ) {
            const int64_t n = x.dim() - 2;
            if (mode == 2) {
                unsupported("grid_sample with mode='bicubic'");
            }
            const T flat = x.flatten(2);
            const T g = grid.flatten(1, -2).to(at::kFloat);
            std::vector<T> low, part;
            for (int64_t k = 0; k < n; ++k) {
                // The grid's last dim names x's last dim first.
                const T c = (
                    coordinate(g.select(-1, n - 1 - k), x.size(2 + k), padding, corners)
                );
                low.push_back(mode == 1 ? c.round() : c.floor());
                part.push_back(c - low.back());
            }
            T sum;
            for (int corner = 0; corner < (mode == 1 ? 1 : 1 << n); ++corner) {
                T index, weight, inside;
                for (int64_t k = 0; k < n; ++k) {
                    const bool upper = corner >> k & 1;
                    const T at = (upper ? low[k] + 1 : low[k]).detach();
                    const auto last = static_cast<double>(x.size(2 + k) - 1);
                    const T in = at.ge(0).logical_and(at.le(last));
                    const T i = at.clamp(0, last).to(at::kInt);
                    index = k ? index * x.size(2 + k) + i : i;
                    inside = k ? inside.logical_and(in) : in;
                    if (mode == 0) {
                        const T w = upper ? part[k] : 1 - part[k];
                        weight = k ? weight * w : w;
                    }
                }
                const T kept = inside.to(at::kFloat);
                weight = weight.defined() ? weight * kept : kept;
                const T v = flat.gather(
                    2, index.unsqueeze(1).expand({x.size(0), x.size(1), index.size(1)})
                );
                const T term = v * weight.unsqueeze(1);
                sum = sum.defined() ? sum + term : term;
            }
            Sizes sizes{x.size(0), x.size(1)};
            sizes.insert(sizes.end(), grid.sizes().begin() + 1, grid.sizes().end() - 1);
            return sum.view(sizes).to(x.scalar_type());
        }

    }  // namespace

    Input shuffled(
        const std::function<Input()>& made,
        const Dims& lies,
        const Dims& sizes,
        const Dims& first,
        const Phases& by,
        int64_t each
    ) {
        const int n = first.size();
        Sizes key{kShuffled, each};
        for (int d = 0; d < n; ++d) {
            const int64_t s = by.stride[d], count = by.count[d];
            key.insert(key.end(), {lies[d], sizes[d + 2], first[d], s, count});
        }
        const auto how = weighing(
            key,
            [&] {
                std::vector<Weighing::Axis> axes;
                for (int d = 0; d < n; ++d) {
                    const int64_t count = by.count[d], s = by.stride[d];
                    Weighing::Axis axis{
                        lies[d] * count, sizes[d + 2], 1, {}, {}, count
                    };
                    for (int64_t j = first[d]; j < first[d] + axis.out; ++j) {
                        const bool there = j % s < count;
                        axis.from.push_back(there ? j / s * count + j % s : -1);
                    }
                    axes.push_back(std::move(axis));
                }
                return axes;
            },
            each
        );
        Bridge& b = bridge();
        return b.device().weighs(DType::bf16, *how) ? b.weigh(made(), *how) : Input{};
    }

    KNN_OPS(m) {
        op(m, "avg_pool2d.out", &avg_pool_out<2>);
        op(m, "avg_pool2d_backward.grad_input", &avg_pool_backward_out<2>);
        op(m, "avg_pool3d.out", &avg_pool_out<3>);
        op(m, "avg_pool3d_backward.grad_input", &avg_pool_backward_out<3>);
        op(m, "max_pool2d_with_indices.out", &max_pool_out<2>);
        op(m, "max_pool2d_with_indices_backward.grad_input", &max_pool_backward_out<2>);
        op(m, "max_pool3d_with_indices", &max_pool<3>);
        op(m, "max_pool3d_with_indices.out", &max_pool_out<3>);
        op(m, "max_pool3d_with_indices_backward.grad_input", &max_pool_backward_out<3>);
        op_new(m, "max_pool3d_with_indices_backward", &max_pool_backward_out<3>);
        op(m, "max_unpool2d.out", &max_unpool_to);
        op_new(m, "max_unpool2d", &max_unpool_to);
        op(m, "max_unpool3d.out", &max_unpool3d_out);
        op_new(m, "max_unpool3d", &max_unpool3d_out);
        op(m, "adaptive_max_pool2d.out", &adaptive_max_out<2>);
        op(m, "adaptive_max_pool3d.out", &adaptive_max_out<3>);
        op(m, "adaptive_max_pool2d_backward.grad_input", &adaptive_max_backward_out<2>);
        op(m, "adaptive_max_pool3d_backward.grad_input", &adaptive_max_backward_out<3>);
        op(m, "adaptive_avg_pool2d.out", &adaptive_avg_out);
        op(m, "adaptive_avg_pool3d.out", &adaptive_avg_out);
        op_new(m, "_adaptive_avg_pool2d", &adaptive_avg_out);
        op_new(m, "_adaptive_avg_pool3d", &adaptive_avg_out);
        op_new(m, "_adaptive_avg_pool2d_backward", &adaptive_avg_backward_out<2>);
        op_new(m, "_adaptive_avg_pool3d_backward", &adaptive_avg_backward_out<3>);
        op(m, "adaptive_avg_pool3d_backward.grad_input", &adaptive_avg_backward_out<3>);

        constexpr auto line = Kind2::linear, cube = Kind2::cubic;
        op(m, "upsample_linear1d.out", &linear1d_out);
        op(m, "upsample_linear1d_backward.grad_input", &linear1d_backward_out);
        op(m, "upsample_bilinear2d.out", &upsample2d_out<line, interpolation>);
        op(
            m,
            "upsample_bilinear2d_backward.grad_input",
            &upsample2d_backward_out<line, interpolation>
        );
        op(m, "upsample_bicubic2d.out", &upsample2d_out<cube, interpolation>);
        op(
            m,
            "upsample_bicubic2d_backward.grad_input",
            &upsample2d_backward_out<cube, interpolation>
        );
        op(m, "_upsample_bilinear2d_aa.out", &upsample2d_out<line, smoothed>);
        op(
            m,
            "_upsample_bilinear2d_aa_backward.grad_input",
            &upsample2d_backward_out<line, smoothed>
        );
        op(m, "_upsample_bicubic2d_aa.out", &upsample2d_out<cube, smoothed>);
        op(
            m,
            "_upsample_bicubic2d_aa_backward.grad_input",
            &upsample2d_backward_out<cube, smoothed>
        );
        op(m, "upsample_trilinear3d.out", &trilinear_out);
        op(m, "upsample_trilinear3d_backward.grad_input", &trilinear_backward_out);
        op(m, "upsample_nearest1d.out", &nearest1d_out<false>);
        op(m, "upsample_nearest1d_backward.grad_input", &nearest1d_backward_out<false>);
        op(m, "upsample_nearest2d.out", &nearest2d_out<false>);
        op(m, "upsample_nearest2d_backward.grad_input", &nearest2d_backward_out<false>);
        op(m, "upsample_nearest3d.out", &nearest3d_out<false>);
        op(m, "upsample_nearest3d_backward.grad_input", &nearest3d_backward_out<false>);
        op(m, "_upsample_nearest_exact1d.out", &nearest1d_out<true>);
        op(
            m,
            "_upsample_nearest_exact1d_backward.grad_input",
            &nearest1d_backward_out<true>
        );
        op(m, "_upsample_nearest_exact2d.out", &nearest2d_out<true>);
        op(
            m,
            "_upsample_nearest_exact2d_backward.grad_input",
            &nearest2d_backward_out<true>
        );
        op(m, "_upsample_nearest_exact3d.out", &nearest3d_out<true>);
        op(
            m,
            "_upsample_nearest_exact3d_backward.grad_input",
            &nearest3d_backward_out<true>
        );

        op(m, "reflection_pad1d.out", &pad_out<true>);
        op(m, "reflection_pad1d_backward.grad_input", &pad_backward_out<true>);
        op(m, "reflection_pad2d.out", &pad_out<true>);
        op_new(m, "reflection_pad2d", &pad_out<true>);
        op(m, "reflection_pad2d_backward.grad_input", &pad_backward_out<true>);
        op_new(m, "reflection_pad2d_backward", &pad_backward_out<true>);
        op(m, "reflection_pad3d.out", &pad_out<true>);
        op(m, "reflection_pad3d_backward.grad_input", &pad_backward_out<true>);
        op(m, "replication_pad1d.out", &pad_out<false>);
        op(m, "replication_pad1d_backward.grad_input", &pad_backward_out<false>);
        op(m, "replication_pad2d.out", &pad_out<false>);
        op(m, "replication_pad2d_backward.grad_input", &pad_backward_out<false>);
        op_new(m, "replication_pad2d_backward", &pad_backward_out<false>);
        op(m, "replication_pad3d.out", &pad_out<false>);
        op(m, "replication_pad3d_backward.grad_input", &pad_backward_out<false>);
        op_new(m, "replication_pad3d_backward", &pad_backward_out<false>);

        op(m, "im2col.out", &im2col_out);
        op_new(m, "im2col", &im2col_out);
        op(m, "col2im.out", &col2im_out);
        op_new(m, "col2im", &col2im_out);
        op(m, "channel_shuffle", &channel_shuffle);
        op(m, "pixel_shuffle", &pixel_shuffle);
        op(m, "pixel_unshuffle", &pixel_unshuffle);
    }

    KNN_COMPOSED(m) {
        op(m, "max_pool1d", &largest<1>);
        op(m, "max_pool2d", &largest<2>);
        op(m, "max_pool3d", &largest<3>);
        op(m, "grid_sampler_2d", &grid_sample);
        op(m, "grid_sampler_3d", &grid_sample);
    }

}  // namespace knn::face
