// Convolutions, transposed ones, and their gradients: by the device's kernels, or made
// of convolutions and matrix products where it has none.
#include "face/convolution.hpp"

#include "bridge/placing.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;
        using Mask3 = std::array<bool, 3>;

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

        T product(
            const T& x,
            const Input& w,
            const OptTensor& bias,
            const Window& win,
            int64_t groups,
            at::ScalarType dtype
        ) {
            const DType held = held_as(dtype);
            return (
                make(bridge().conv(image(x), w, input(bias), win, groups, held), dtype)
            );
        }

        // ---- gradients made of convolutions and matrix products ----

        // The kernel covers the image with no overlap and no padding: a product of
        // patches.
        bool tiles(const Window& win, Ints w, int64_t groups) {
            bool all = groups == 1;
            for (int i = 0; i < win.stride.size(); ++i) {
                all = (
                    all && win.stride[i] == w[i + 2] && win.pad_low[i] == 0 &&
                    (win.dilation[i] == 1 || w[i + 2] == 1)
                );
            }
            return all;
        }

        // The order that takes [N, C, h, p, w, q] to [N, h, w, C, p, q].
        std::vector<int64_t> by_patch(int64_t n) {
            std::vector<int64_t> order{0};
            for (int64_t i = 0; i < n; ++i) {
                order.push_back(2 + 2 * i);
            }
            order.push_back(1);
            for (int64_t i = 0; i < n; ++i) {
                order.push_back(3 + 2 * i);
            }
            return order;
        }

        // [N, C, ..] as [N, .., C].
        T channels_last(const T& t) {
            return t.movedim(1, -1);
        }

        // The gradient of `x_sizes` for a convolution's `grad`; a transposed one's
        // result.
        T composed_input_grad(
            const T& grad,
            const T& w,
            Ints x_sizes,
            const Window& win,
            int64_t groups,
            at::ScalarType dtype
        ) {
            const int64_t n = w.dim() - 2, out = w.size(0), in = w.size(1) * groups;
            const bool one = c10::multiply_integers(w.sizes().slice(2)) == 1;
            if (!one && tiles(win, w.sizes(), groups)) {
                std::vector<int64_t> apart{grad.size(0)}, back(2 * n + 2),
                    whole{grad.size(0), in};
                for (int64_t i = 0; i < n; ++i) {
                    apart.push_back(grad.size(i + 2));
                    whole.push_back(grad.size(i + 2) * w.size(i + 2));
                }
                apart.push_back(in);
                for (int64_t i = 0; i < n; ++i) {
                    apart.push_back(w.size(i + 2));
                }
                const auto order = by_patch(n);
                for (size_t i = 0; i < order.size(); ++i) {
                    back[order[i]] = static_cast<int64_t>(i);
                }
                const T rows = channels_last(grad).reshape({-1, out});
                const T dx = at::mm(rows, w.reshape({out, -1}))
                                 .reshape(apart)
                                 .permute(back)
                                 .reshape(whole)
                                 .to(dtype);
                if (dx.sizes() == x_sizes) {
                    return dx;
                }
                T all = at::zeros(x_sizes, dx.options()), covered = all;
                for (int64_t i = 2; i < all.dim(); ++i) {
                    covered = covered.narrow(i, 0, whole[i]);
                }
                covered.copy_(dx);
                return all;
            }
            // The gradient spread by the stride, under the kernel turned round.
            Window under = win;
            auto sizes = grad.sizes().vec();
            for (int i = 0; i < n; ++i) {
                sizes[i + 2] = win.stride[i] * (grad.size(i + 2) - 1) + 1;
                under.stride[i] = 1;
            }
            T spread = grad;
            if (grad.sizes() != Ints(sizes)) {
                auto last = sizes;  // zeros [N, .., C], the order images lie in
                last.erase(last.begin() + 1);
                last.push_back(out);
                spread = at::zeros(last, grad.options()).movedim(-1, 1);
                T places = spread;
                for (int i = 0; i < n; ++i) {
                    places = places.slice(i + 2, 0, std::nullopt, win.stride[i]);
                }
                places.copy_(grad);
            }
            for (int i = 0; i < n; ++i) {
                const int64_t reach = win.dilation[i] * (w.size(i + 2) - 1);
                const int64_t low = reach - win.pad_low[i];
                const int64_t high = x_sizes[i + 2] - sizes[i + 2] + win.pad_low[i];
                const int64_t first = std::max<int64_t>(-low, 0);
                const int64_t end = sizes[i + 2] - std::max<int64_t>(-high, 0);
                if (first >= end) {  // all of it lies over padding
                    return at::zeros(x_sizes, grad.options().dtype(dtype));
                }
                spread = spread.narrow(i + 2, first, end - first);
                under.pad_low[i] = std::max<int64_t>(low, 0);
                under.pad_high[i] = std::max<int64_t>(high, 0);
            }
            T kernel = w.transpose(0, 1);
            if (groups > 1) {
                auto split = w.sizes().vec(), joined = split;
                split[0] /= groups;
                split.insert(split.begin(), groups);
                joined[0] = in;
                joined[1] = out / groups;
                kernel = w.reshape(split).transpose(1, 2).reshape(joined);
            }
            Input turned = input(kernel);
            for (int d = 2; d < n + 2; ++d) {
                turned.view
                    .offset += ((turned.view.sizes[d] - 1) * turned.view.strides[d]);
                turned.view.strides[d] *= -1;
            }
            return product(spread, turned, {}, under, groups, dtype);
        }

        // The gradient of a weight of `w_sizes`: a product of `grad` and, for each of
        // its elements, the inputs that every weight met there.
        T composed_weight_grad(
            const T& grad,
            const T& x,
            Ints w_sizes,
            const Window& win,
            int64_t groups,
            at::ScalarType dtype
        ) {
            const int64_t n = x.dim() - 2, out = w_sizes[0], in = w_sizes[1];
            const Ints window = w_sizes.slice(2);
            const int64_t taps = c10::multiply_integers(window);
            const int64_t rows = grad.numel() / out;
            const bool patches = tiles(win, w_sizes, groups);
            T met;
            if (patches) {
                T covered = x;
                std::vector<int64_t> apart{x.size(0), in};
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t steps = grad.size(i + 2);
                    covered = covered.narrow(i + 2, 0, steps * window[i]);
                    apart.insert(apart.end(), {steps, window[i]});
                }
                met = covered.reshape(apart).permute(by_patch(n));
                met = met.reshape({1, rows, in * taps});
            } else {
                T padded = channels_last(x);
                std::vector<int64_t> last = padded.sizes().vec();
                bool pads = false;
                for (int i = 0; i < n; ++i) {
                    const int64_t reach = (
                        win.stride[i] * (grad.size(i + 2) - 1) +
                        win.dilation[i] * (window[i] - 1) + 1
                    );
                    pads = pads || win.pad_low[i] > 0 || reach > last[i + 1];
                    last[i + 1] = std::max(reach, x.size(i + 2) + win.pad_low[i]);
                }
                if (pads) {
                    const T zeros = at::zeros(last, x.options());
                    T inside = zeros;
                    for (int i = 0; i < n; ++i) {
                        inside = inside.narrow(i + 1, win.pad_low[i], x.size(i + 2));
                    }
                    inside.copy_(padded);
                    padded = zeros;
                }
                // every window at once, [N, .., C, ..window], a view of the image
                T windows = padded;
                for (int i = 0; i < n; ++i) {
                    const int64_t reach = win.dilation[i] * (window[i] - 1) + 1;
                    windows = (
                        windows.narrow(
                            i + 1, 0, win.stride[i] * (grad.size(i + 2) - 1) + reach
                        )
                    );
                    windows = windows.unfold(i + 1, reach, win.stride[i]);
                    windows = windows.slice(-1, 0, std::nullopt, win.dilation[i]);
                }
                // it lies as the product reads it, not as the image, on the cards that
                // have the images
                Bridge& b = bridge();
                const Lies now = lies(elements(x), b.cards());
                const bool images = (
                    now.kept && now.at == Placement::split(0) &&
                    x.size(0) % b.cards() == 0
                );
                const Placement at = images ? Placement::split(1) : Placement::same();
                const Dims lines{groups, rows, taps * in};
                met = (
                    make(b.empty(held_as(x.scalar_type()), lines, at), x.scalar_type())
                );
                const auto write = [&](const T& to, const T& from) {
                    write_into(to.view(from.sizes()), WriteOp::put, elements(from));
                };
                if (n < 3) {  // as [groups, N, .., ..window, C / groups]
                    windows = windows.unflatten(n + 1, {groups, in});
                    write(met, windows.movedim(n + 1, 0).movedim(n + 2, -1));
                } else {  // that has a dim more than a tensor may: a group at a time
                    for (int64_t g = 0; g < groups; ++g) {
                        const T some = windows.narrow(n + 1, g * in, in);
                        write(met.select(0, g), some.movedim(n + 1, -1));
                    }
                }
            }
            const T sums = channels_last(grad)
                               .reshape({rows, groups, out / groups})
                               .permute({1, 2, 0});
            T dw = at::matmul(sums, met);
            if (!patches) {
                dw = dw.reshape({out, taps, in}).transpose(1, 2);
            }
            return dw.reshape(w_sizes).to(dtype);
        }

    }  // namespace

    T input_grad(
        const T& grad,
        const T& w,
        Ints x_sizes,
        const Window& win,
        int64_t groups,
        at::ScalarType dtype
    ) {
        Bridge& b = bridge();
        if (!b.device().runs(Call::conv_input_grad)) {
            return composed_input_grad(grad, w, x_sizes, win, groups, dtype);
        }
        const DType held = held_as(dtype);
        const Dims sizes = dims(x_sizes);
        return (
            make(
                b.conv_input_grad(input(grad), input(w), sizes, win, groups, held), dtype
            )
        );
    }

    namespace {

        T weight_grad(
            const T& grad,
            const T& x,
            Ints w_sizes,
            const Window& win,
            int64_t groups,
            at::ScalarType dtype
        ) {
            Bridge& b = bridge();
            // of patches: a product of two whole matrices
            if (
                !b.device().runs(Call::conv_weight_grad) || tiles(win, w_sizes, groups)
            ) {
                return composed_weight_grad(grad, x, w_sizes, win, groups, dtype);
            }
            const DType held = held_as(dtype);
            const Dims sizes = dims(w_sizes);
            return (
                make(
                    b.conv_weight_grad(
                        input(grad), input(x), sizes, win, groups, held, true
                    ),
                    dtype
                )
            );
        }

        // ---- the operators ----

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
            if (c10::multiply_integers(sizes) == 0) {
                return blank(sizes, dtype);
            }
            if (!transposed) {
                return product(x, input(w), bias, win, groups, dtype);
            }
            if (!given(bias)) {
                return input_grad(x, w, sizes, win, groups, dtype);
            }
            const T y = input_grad(x, w, sizes, win, groups, at::kFloat);
            std::vector<int64_t> channel(x.dim(), 1);
            channel[1] = -1;
            Map m(sizes);
            return m.result(dtype, m.f(y) + m.f(bias->reshape(channel)));
        }

        // `type`: of the weight's gradient and the bias', else w's and `grad`'s.
        std::tuple<T, T, T> convolution_backward_as(
            const T& grad,
            const T& x,
            const T& w,
            Ints stride,
            Ints padding,
            Ints dilation,
            bool transposed,
            int64_t groups,
            Mask3 wanted,
            std::optional<at::ScalarType> type
        ) {
            const auto made = type.value_or(w.scalar_type());
            const Window win = window(w, stride, padding, dilation);
            T dx, dw, db;
            if (grad.numel() == 0 || x.numel() == 0) {
                return {
                    wanted[0] ? at::zeros_like(x) : dx,
                    wanted[1] ? at::zeros_like(w, made) : dw,
                    wanted[2] ? at::zeros({grad.size(1)}, w.options().dtype(made)) : db
                };
            }
            const auto dtype = x.scalar_type();
            if (wanted[0]) {
                dx = transposed ? product(grad, input(w), {}, win, groups, dtype)
                                : input_grad(grad, w, x.sizes(), win, groups, dtype);
                // An output_padding of a stride or more reaches past x.
                for (int64_t i = 2; i < x.dim(); ++i) {
                    dx = dx.narrow(i, 0, x.size(i));
                }
            }
            if (wanted[1]) {
                const T &of = transposed ? x : grad, &with = transposed ? grad : x;
                dw = weight_grad(of, with, w.sizes(), win, groups, made);
            }
            if (wanted[2]) {
                std::vector<int64_t> others{0};
                for (int64_t i = 2; i < grad.dim(); ++i) {
                    others.push_back(i);
                }
                db = grad.sum(others, false, type);
            }
            return {dx, dw, db};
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
            return convolution_backward_as(
                grad, x, w, stride, padding, dilation, transposed, groups, wanted, {}
            );
        }

    }  // namespace

    std::tuple<T, T, T> convolution_gradients(
        const T& grad,
        const T& x,
        const T& w,
        at::IntArrayRef stride,
        at::IntArrayRef padding,
        at::IntArrayRef dilation,
        bool transposed,
        int64_t groups,
        std::array<bool, 3> wanted,
        at::ScalarType type
    ) {
        return (
            convolution_backward_as(
                grad, x, w, stride, padding, dilation, transposed, groups, wanted, type
            )
        );
    }

    T conv_plus(
        const T& x,
        const T& w,
        const std::optional<T>& bias,
        const T& plus,
        at::IntArrayRef stride,
        at::IntArrayRef padding,
        at::IntArrayRef dilation,
        int64_t groups,
        std::optional<at::ScalarType> type
    ) {
        const Window win = window(w, stride, padding, dilation);
        const auto made = type.value_or(x.scalar_type());
        const DType held = held_as(made);
        return (
            make(
                bridge().conv(
                    image(x), input(w), input(bias), win, groups, held, image(plus)
                ),
                made
            )
        );
    }

    KNN_OPS(m) {
        op(m, "convolution_overrideable", &convolution);
        op(m, "convolution_backward_overrideable", &convolution_backward);
    }

}  // namespace knn::face
