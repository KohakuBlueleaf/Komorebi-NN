// Pooling, resizing, padding and patches: small matrices, indices and views along the
// spatial dims, handed to the bridge's families.
#include <algorithm>
#include <functional>
#include <numeric>

#include <ATen/ExpandUtils.h>
#include <ATen/ops/pixel_shuffle_compositeexplicitautogradnonfunctional_dispatch.h>
#include <ATen/ops/pixel_unshuffle_compositeexplicitautogradnonfunctional_dispatch.h>

#include "bridge/placing.hpp"
#include "face/convolution.hpp"
#include "face/pooling.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;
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

        Sizes key_of(Taken what, std::initializer_list<int64_t> more) {
            Sizes key{static_cast<int64_t>(what)};
            key.insert(key.end(), more);
            return key;
        }

        // ---- fixed windows ----

        struct Pool {
            Dims kernel;
            Window window;
            Sizes out;
        };

        // Of the spatial dims `in`.
        std::vector<Spans> spans_of(const Pool& p, Ints in) {
            std::vector<Spans> all;
            for (size_t k = 0; k < p.out.size(); ++k) {
                const int64_t s = p.window.stride[k], pad = p.window.pad_low[k];
                const int64_t d = p.window.dilation[k], w = p.kernel[k];
                Spans one{in[k], d, {}, {}, {0, w, s, pad, p.out[k]}};
                for (int64_t i = 0; i < p.out[k]; ++i) {
                    one.first.push_back(i * s - pad);
                }
                one.count.assign(p.out[k], w);
                all.push_back(std::move(one));
            }
            return all;
        }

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

        // Whether all dims at once are few taps of an image that is not bf16, and its
        // channels whole tiles: as a product, those of other counts take 40 times as
        // long.
        bool at_once(const T& x, const Pool& p) {
            const auto n = static_cast<int64_t>(p.out.size());
            int64_t taps = 1, sum = 0;
            for (const int64_t k : p.kernel) {
                taps *= k;
                sum += k > 1 ? k : 0;
            }
            return (
                x.scalar_type() != at::kBFloat16 && x.size(x.dim() - n - 1) % 32 == 0 &&
                taps <= std::max<int64_t>(3 * sum, 1)
            );
        }

        // An average so, by one product: larger images take its planner long, and gain
        // little by it.
        bool as_product(const T& x, const Pool& p) {
            constexpr int64_t kPixels = 1 << 16;
            const auto n = static_cast<int64_t>(p.out.size());
            const auto in = x.sizes().slice(x.dim() - n);
            return at_once(x, p) && c10::multiply_integers(in) <= kPixels;
        }

        // The largest so, by the kernel of dense rows, where a core holds the lines
        // under a window. Windows side by side may be larger: it reads each element
        // once.
        bool as_rows(const T& x, const Pool& p) {
            constexpr int64_t kHeld = 3 << 16;  // elements
            const auto n = static_cast<int64_t>(p.out.size());
            int64_t lines = 1;
            bool apart = x.size(x.dim() - n - 1) % 32 == 0;
            for (int64_t k = 0; k < n; ++k) {
                lines *= k + 1 < n ? p.kernel[k] : 1;
                apart = apart && p.kernel[k] == p.window.stride[k];
            }
            const int64_t line = x.size(x.dim() - n - 1) * x.size(x.dim() - 1);
            return (
                x.scalar_type() != at::kBFloat16 && (apart || at_once(x, p)) &&
                (lines == 1 || lines * line <= kHeld)
            );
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

        // torch divides integers as such, which no weight does.
        void no_integers(const T& x) {
            if (!x.is_floating_point()) {
                unsupported("an average pool of integers");
            }
        }

        // What each place of an average takes. 1 over the count is a product of the
        // dims'.
        Axes averaging(
            const T& x, const Pool& p, bool count_pad, std::optional<int64_t> divisor
        ) {
            const auto n = static_cast<int>(p.out.size());
            Axes axes;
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
            Sizes key = key_of(
                Taken::averages, {n, back, count_pad, divisor.value_or(0)}
            );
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
            no_integers(x);
            const Pool p = pooling(x, kernel, stride, padding, {}, ceil, n);
            const Sizes sizes = with_spatial(x, p.out);
            fit(out, sizes);
            if (out.numel() && as_product(x, p)) {  // a convolution with ones
                const T in = batched(x, n), w = ones_for(in, p.kernel);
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
            weigh_onto(
                x,
                n,
                averages_key(x, p, count_pad, divisor, false),
                [&] {
                    return averaging(x, p, count_pad, divisor);
                },
                out
            );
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
            no_integers(x);
            const Pool p = pooling(x, kernel, stride, padding, {}, ceil, n);
            fit(out, x.sizes(), x.scalar_type());
            if (x.numel() && as_product(x, p)) {
                Map m(grad.sizes());
                Value v = m.f(grad);
                for (const T& f : divisors(x, p, count_pad, divisor)) {
                    v = v * m.f(f);
                }
                const T each = batched(m.result(x.scalar_type(), v), n);
                const T in = batched(x, n), w = ones_for(in, p.kernel);
                const T g = (
                    input_grad(
                        each, w, in.sizes(), p.window, in.size(1), x.scalar_type()
                    )
                );
                settle(out, input(x.dim() == n + 1 ? g.squeeze(0) : g));
                return out;
            }
            const auto taken = [&] {
                Axes axes;
                for (const auto& axis : averaging(x, p, count_pad, divisor)) {
                    axes.push_back(turned(axis));
                }
                return axes;
            };
            const Sizes key = averages_key(x, p, count_pad, divisor, true);
            weigh_onto(grad, n, key, taken, out);
            return out;
        }

        // The pooling by one call of the device with all dims at once, for few taps and
        // channels that fill tiles; else one dim at a time. Without `places` a bf16
        // one is a list of taps as any other.
        std::pair<T, T> pooled(const T& x, const Pool& p, bool places) {
            const auto n = static_cast<int64_t>(p.out.size());
            int64_t taps = 1, sum = 0;
            bool all = true;  // every window is as large as the image
            for (int64_t k = 0; k < n; ++k) {
                taps *= p.kernel[k];
                sum += p.kernel[k] > 1 ? p.kernel[k] : 0;
                all = all && p.out[k] == 1;
            }
            const bool half = x.scalar_type() == at::kBFloat16;
            const bool once = (
                half
                    ? places && x.size(x.dim() - n - 1) >= 16 && taps <= 3 * sum
                    : as_rows(x, p)
            );
            if (once && !all) {
                const bool one = x.dim() == n + 1;
                const auto [v, i] = (
                    bridge().max_pool(
                        input(batched(x, n)), p.kernel, p.window, dims(p.out)
                    )
                );
                if (v) {
                    const T a = make(v, x.scalar_type()), b = make(i, at::kInt);
                    return {one ? a.squeeze(0) : a, one ? b.squeeze(0) : b};
                }
            }
            return largest_of(x, spans_of(p, x.sizes().slice(x.dim() - n)), places);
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
                const auto [v, i] = pooled(x, p, true);
                settle(out, input(v));
                settle(places, input(i));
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
            return pooled(x, p, false).first;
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
            Pool even;
            std::vector<Spans> by;
            bool fixed = true;
            for (int k = 0; k < n; ++k) {
                const int64_t in = x.size(x.dim() - n + k), o = at_dim(size, k, 1);
                Spans one{in, 1, {}, {}, {1, o}};
                for (int64_t i = 0; i < o; ++i) {
                    const int64_t from = window_start(i, in, o);
                    one.first.push_back(from);
                    one.count.push_back(window_end(i, in, o) - from);
                }
                by.push_back(std::move(one));
                fixed = fixed && o && in % o == 0;
                even.out.push_back(o);
                even.kernel.push_back(fixed ? in / o : 0);
                even.window.stride.push_back(fixed ? in / o : 0);
                even.window.pad_low.push_back(0);
                even.window.pad_high.push_back(0);
                even.window.dilation.push_back(1);
            }
            fit(out, with_spatial(x, size), x.scalar_type());
            fit(places, out.sizes());
            if (out.numel()) {
                const auto
                    [v, i] = (fixed ? pooled(x, even, true) : largest_of(x, by, true));
                settle(out, input(v));
                settle(places, input(i));
            }
            return {out, places};
        }

        // ---- weighted sums along each spatial dim ----

        // A resizing: an axis a dim, made when needed. `back`: its gradient, the axes
        // turned. key: all that they follow from.
        struct Resizing {
            Sizes key, to;
            std::function<Axes()> make;
            bool back = false;
        };

        void resample(const T& x, const Resizing& by, const T& out) {
            fit(out, with_spatial(x, by.to), x.scalar_type());
            Sizes key = by.key;
            key.push_back(by.back);
            weigh_onto(
                x,
                static_cast<int64_t>(by.to.size()),
                key,
                [&] {
                    Axes axes = by.make();
                    for (Weighing::Axis& axis : axes) {
                        axis = by.back ? turned(axis) : axis;
                    }
                    return axes;
                },
                out
            );
        }

        // Of the averages from `in` to `out`, spatial sizes; `back`: their gradient's.
        Resizing adaptive(Ints in, Ints out, bool back) {
            const Sizes from = in.vec(), to = out.vec();
            Sizes key = key_of(Taken::adaptive, {});
            key.insert(key.end(), from.begin(), from.end());
            key.insert(key.end(), to.begin(), to.end());
            const auto make = [=] {
                Axes all;
                for (size_t k = 0; k < to.size(); ++k) {
                    all.push_back(axis_of(from[k], to[k], [&](int64_t i, Row& row) {
                        const int64_t a = window_start(i, from[k], to[k]);
                        const int64_t b = window_end(i, from[k], to[k]);
                        for (int64_t j = a; j < b; ++j) {
                            row.push_back({j, 1.0 / static_cast<double>(b - a)});
                        }
                    }));
                }
                return all;
            };
            return {key, back ? from : to, make, back};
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
        Weighing::Axis interpolation(
            Kind2 kind, int64_t in, int64_t out, bool corners, Factor factor
        ) {
            const bool stays = kind == Kind2::linear && in == out;
            const double scale = scale_of(in, out, corners, factor);
            return axis_of(in, out, [&](int64_t i, Row& row) {
                if (stays) {
                    row.push_back({i, 1});
                    return;
                }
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
                    row.push_back({
                        std::clamp<int64_t>(base + j, 0, in - 1),
                        static_cast<float>(v)
                    });
                }
            });
        }

        // The antialiased form: the filter as wide as the step between outputs. A dim
        // that keeps its size stays as it is, whatever the factor.
        Weighing::Axis smoothed(
            Kind2 kind, int64_t in, int64_t out, bool corners, Factor factor
        ) {
            const double scale = scale_of(in, out, corners, factor);
            const double wide = std::max(scale, 1.0);
            const double support = (kind == Kind2::linear ? 1 : 2) * wide;
            return axis_of(in, out, [&](int64_t i, Row& row) {
                if (in == out) {
                    row.push_back({i, 1});
                    return;
                }
                const double center = (static_cast<double>(i) + 0.5) * scale;
                const auto a = (
                    std::max<int64_t>(static_cast<int64_t>(center - support + 0.5), 0)
                );
                const auto b = (
                    std::min<int64_t>(static_cast<int64_t>(center + support + 0.5), in)
                );
                const auto weight = [&](int64_t j) {
                    const double x = (static_cast<double>(j) + 0.5 - center) / wide;
                    return (
                        kind == Kind2::linear
                            ? std::max(0.0, 1 - std::abs(x))
                            : cubic(x, -0.5)
                    );
                };
                double sum = 0;
                for (int64_t j = a; j < b; ++j) {
                    sum += weight(j);
                }
                for (int64_t j = a; j < b; ++j) {
                    const double v = weight(j);
                    row.push_back({j, static_cast<float>(sum ? v / sum : v)});
                }
            });
        }

        using Maker = Weighing::Axis (*)(Kind2, int64_t, int64_t, bool, Factor);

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
            Sizes key = key_of(
                Taken::resized,
                {make == Maker(smoothed), static_cast<int64_t>(kind), corners}
            );
            for (size_t k = 0; k < to.size(); ++k) {
                const double factor = by[k].value_or(0);
                key.insert(key.end(), {from[k], to[k], c10::bit_cast<int64_t>(factor)});
            }
            return {
                key,
                back ? from : to,
                [=] {
                    Axes all;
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

        // sizes in `order`, each of the last dims as (size, times).
        Sizes apart(Ints sizes, const Sizes& times, const Dims& order) {
            Sizes all;
            const auto lead = static_cast<int64_t>(sizes.size() - times.size());
            for (int64_t d : order) {
                all.insert(all.end(), {sizes[d], d < lead ? 1 : times[d - lead]});
            }
            return all;
        }

        // The nearest elements of x or, `back`, the sums of a gradient over the places
        // that show one. in, size: of the image and the enlarged one.
        template <bool exact>
        void show(
            const T& x,
            Ints in,
            Ints size,
            const std::vector<Factor>& by,
            bool back,
            const T& out
        ) {
            const size_t n = size.size();
            Sizes key = key_of(Taken::nearest, {exact, back});
            for (size_t k = 0; k < n; ++k) {
                const double factor = by[k].value_or(0);
                key.insert(
                    key.end(),
                    {in[in.size() - n + k], size[k], c10::bit_cast<int64_t>(factor)}
                );
            }
            weigh_onto(
                x,
                static_cast<int64_t>(n),
                key,
                [&] {
                    const auto at = nearest<exact>(in, size, by);
                    Axes axes;
                    for (size_t k = 0; k < n; ++k) {
                        const int64_t from = in[in.size() - n + k];
                        const Weighing::Axis shown{from, size[k], 1, at[k], {}};
                        axes.push_back(back ? turned(shown) : shown);
                    }
                    return axes;
                },
                out
            );
        }

        template <bool exact>
        T& enlarge(const T& x, Ints size, const std::vector<Factor>& by, T& out) {
            fit(out, with_spatial(x, size), x.scalar_type());
            const Sizes times =

                x.scalar_type() == at::kBFloat16
                ? Sizes{}
                : repeats(nearest<exact>(x.sizes(), size, by), x.sizes());
            if (times.empty() || !x.numel()) {
                show<exact>(x, x.sizes(), size, by, false, out);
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
            const Sizes times =

                grad.scalar_type() == at::kBFloat16
                ? Sizes{}
                : repeats(nearest<exact>(in, size, by), in);
            if (times.empty() || !grad.numel()) {
                show<exact>(grad, in, size, by, true, out);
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
                const auto how = weighings(
                    key_of(Taken::unshuffled, {whole.size(2), whole.size(3), side}),
                    [&] {
                        Axes axes;
                        for (const int64_t size : {whole.size(2), whole.size(3)}) {
                            Weighing::Axis axis{size, size, 1, {}, {}, 1, side};
                            axis.from.resize(size);
                            std::iota(axis.from.begin(), axis.from.end(), 0);
                            axes.push_back(std::move(axis));
                        }
                        return std::vector<Axes>{axes};
                    },
                    32
                );
                if (const Input dealt = bridge().weigh(input(whole), how->front())) {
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
        Sizes key = key_of(Taken::shuffled, {each});
        for (int d = 0; d < n; ++d) {
            const int64_t s = by.stride[d], count = by.count[d];
            key.insert(key.end(), {lies[d], sizes[d + 2], first[d], s, count});
        }
        const auto how = weighings(
            key,
            [&] {
                Axes axes;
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
                return std::vector<Axes>{axes};
            },
            each
        );
        Bridge& b = bridge();
        const Weighing& one = how->front();
        return b.device().weighs(DType::bf16, one) ? b.weigh(made(), one) : Input{};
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
