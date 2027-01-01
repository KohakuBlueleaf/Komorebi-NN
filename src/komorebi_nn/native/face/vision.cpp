// torchvision's operators, registered by name and boxed: it need not be there, and its
// own declaration, of whatever version, is read at a call.
#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;

        // ---- nms ----

        // Which of `boxes` [n, 4], in order, stay: their places.
        T staying(const T& boxes, double threshold) {
            const T flags = make(bridge().nms(input(boxes.t()), threshold), at::kInt);
            return at::nonzero(flags).select(1, 0);
        }

        T nms(const T& boxes, const T& scores, double threshold) {
            TORCH_CHECK(
                boxes.dim() == 2 && boxes.size(1) == 4 && scores.dim() == 1 &&
                    scores.size(0) == boxes.size(0),
                "nms: boxes [n, 4] and scores [n] are needed, not ",
                boxes.sizes(),
                " and ",
                scores.sizes()
            );
            constexpr int64_t kMost = 32768;  // at once: kMostBoxes (nms/nms.h)
            const int64_t n = boxes.size(0);
            if (n == 0) {
                return at::empty({0}, boxes.options().dtype(at::kLong));
            }
            const T order = std::get<1>(at::sort(scores, true, 0, true));
            const T sorted = boxes.to(at::kFloat).index_select(0, order);
            T kept = staying(sorted.narrow(0, 0, std::min(n, kMost)), threshold);
            // more of them after those that stay, none of which another one ends
            for (int64_t next = kMost; next < n;) {
                const int64_t count = std::min(n - next, kMost - kept.size(0));
                if (count <= 0) {
                    unsupported("nms of which over 32768 boxes stay");
                }
                const T from = at::arange(
                    next, next + count, at::kLong, {}, boxes.device(), {}
                );
                const T all = at::cat({kept, from});
                const T stay = staying(sorted.index_select(0, all), threshold);
                kept = all.index_select(0, stay);
                next += count;
            }
            return order.index_select(0, kept);
        }

        // ---- roi_align ----

        struct Align {
            T rois;
            double scale;
            int64_t high, wide, samples;
            bool aligned;
        };

        // The samples along one axis of every box: [taps, boxes, bins] places of `size`
        // elements and what each weighs, the lower neighbours first.
        std::pair<T, T> taps_of(
            const Align& a, int64_t axis, int64_t bins, int64_t size
        ) {
            const double off = a.aligned ? 0.5 : 0;
            const T low = a.rois.select(1, 1 + axis) * a.scale - off;
            T length = a.rois.select(1, 3 + axis) * a.scale - off - low;
            length = a.aligned ? length : length.clamp_min(1);
            const T bin = length / bins;
            const auto options = low.options();
            T count, in;  // a box's samples a bin: one number, or by its size
            int64_t most = a.samples;
            if (most <= 0) {
                count = bin.ceil().view({-1, 1, 1});
                most = std::max<int64_t>(1, count.max().item<double>());
                count = count.clamp_min(1);
                in = at::arange(most, options) < bin.ceil().view({-1, 1, 1});
            }
            const T half = at::arange(most, options) + 0.5;
            const T part = count.defined() ? half / count : half / double(most);
            const T at = low.view({-1, 1, 1}) +
                bin.view({-1, 1, 1}) *
                    (at::arange(bins, options).view({1, -1, 1}) + part);
            T weight = at.ge(-1).logical_and(at.le(double(size))).to(at::kFloat);
            weight = (
                count.defined()
                    ? weight * in.to(at::kFloat) / count
                    : weight / double(most)
            );
            const double last = size - 1;
            const T inside = at.clamp(0, last);
            const T lower = inside.floor(), upper = (lower + 1).clamp_max(last);
            const T above = (inside - lower) * weight;
            const auto tap_first = [](const T& a, const T& b) {
                return at::cat({a, b}, 2).permute({2, 0, 1}).contiguous();
            };
            return {
                tap_first(lower, upper).to(at::kInt), tap_first(weight - above, above)
            };
        }

        // Of n boxes from `first` on: the rows of [N H W, C] that they take, [taps,
        // n bins] in one, and what each weighs, [taps, n bins, 1].
        std::pair<T, T> rows_of(
            const Align& a,
            const std::pair<T, T>& down,
            const std::pair<T, T>& across,
            int64_t first,
            int64_t n,
            at::IntArrayRef image
        ) {
            // [taps down, taps across, n, high, wide]
            const auto of = [&](const T& t, bool rows) {
                const T some = t.narrow(1, first, n);
                return (
                    rows
                        ? some.unsqueeze(1).unsqueeze(4)
                        : some.unsqueeze(0).unsqueeze(3)
                );
            };
            const T batch = a.rois.select(1, 0).narrow(0, first, n).to(at::kInt);
            const T from = (batch * image[2]).view({1, 1, -1, 1, 1});
            const T rows = (
                (from + of(down.first, true)) * image[3] + of(across.first, false)
            );
            const T weight = of(down.second, true) * of(across.second, false);
            return {rows.reshape({-1}), weight.reshape({-1, n * a.high * a.wide, 1})};
        }

        // some(first, n, rows, weight) for as many boxes at once as 512 MB of rows
        // hold; n a multiple of 32, so that a tap's rows are whole tiles.
        template <class F>
        void by_boxes(const Align& a, at::IntArrayRef image, F some) {
            const auto down = taps_of(a, 1, a.high, image[2]);
            const auto across = taps_of(a, 0, a.wide, image[3]);
            const int64_t each = (
                down.first.size(0) * across.first.size(0) * a.high * a.wide
            );
            const int64_t n = a.rois.size(0);
            const int64_t step = (
                std::max<int64_t>(1, (int64_t(1) << 22) / (each * image[1])) * 32
            );
            for (int64_t first = 0; first < n; first += step) {
                const int64_t count = std::min(step, n - first);
                const auto [rows, weight] = (
                    rows_of(a, down, across, first, count, image)
                );
                some(first, count, rows, weight);
            }
        }

        // The boxes and empty ones after them, to a multiple of 32.
        Align padded(Align a) {
            const int64_t n = a.rois.size(0);
            a.rois = at::constant_pad_nd(a.rois, {0, 0, 0, (n + 31) / 32 * 32 - n});
            return a;
        }

        // x [N, C, H, W]: the mean of bilinear samples in each of high x wide bins.
        T roi_align(const T& x, const Align& a) {
            const int64_t n = a.rois.size(0), channels = x.size(1);
            const int64_t bins = a.high * a.wide;
            if (n == 0 || x.numel() == 0) {
                return at::zeros({n, channels, a.high, a.wide}, x.options());
            }
            const T table = x.permute({0, 2, 3, 1}).reshape({-1, channels});
            std::vector<T> made;
            by_boxes(
                padded(a),
                x.sizes(),
                [&](int64_t, int64_t count, const T& rows, const T& weight) {
                    const at::DimVector sizes{weight.size(0), count * bins, channels};
                    const T taken = table.index_select(0, rows).view(sizes);
                    Map m(sizes);
                    const Input sum = (
                        bridge().reduce(
                            ReduceOp::sum,
                            m.held(DType::fp32, m(taken) * m(weight)),
                            1,
                            false,
                            DType::fp32
                        )
                    );
                    made.push_back(make(sum, at::kFloat));
                }
            );
            const T all = made.size() == 1 ? made[0] : at::cat(made);
            return all.view({-1, bins, channels})
                .narrow(0, 0, n)
                .transpose(1, 2)
                .reshape({n, channels, a.high, a.wide})
                .to(x.scalar_type());
        }

        T roi_align_backward(const T& grad, const Align& a, at::IntArrayRef image) {
            const int64_t channels = image[1], bins = a.high * a.wide;
            T sum = at::zeros(
                {image[0] * image[2] * image[3], channels},
                grad.options().dtype(at::kFloat)
            );
            if (a.rois.size(0) != 0 && sum.numel() != 0) {
                const Align all = padded(a);
                const T g = at::constant_pad_nd(
                    grad.flatten(2).transpose(1, 2).reshape({-1, channels}),
                    {0, 0, 0, (all.rois.size(0) - a.rois.size(0)) * bins}
                );
                by_boxes(
                    all,
                    image,
                    [&](int64_t first, int64_t count, const T& rows, const T& weight) {
                        const T some = g.narrow(0, first * bins, count * bins);
                        sum.index_add_(
                            0, rows, (some.to(at::kFloat) * weight).view({-1, channels})
                        );
                    }
                );
            }
            return sum.view({image[0], image[2], image[3], channels})
                .permute({0, 3, 1, 2})
                .to(grad.scalar_type());
        }

        // ---- as torchvision declares them ----

        // f(arguments) in their place on the stack.
        template <T (*f)(const Arguments&)>
        void boxed(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
            const size_t n = op.schema().arguments().size();
            const T made = f({op.schema(), torch::jit::last(*stack, n)});
            torch::jit::drop(*stack, n);
            torch::jit::push(*stack, made);
        }

        Align align_of(const Arguments& a) {
            const T rois = a["rois"].toTensor();
            TORCH_CHECK(
                rois.dim() == 2 && rois.size(1) == 5,
                "roi_align: rois [n, 5] are needed, not ",
                rois.sizes()
            );
            return {
                rois.to(at::kFloat),
                a["spatial_scale"].toDouble(),
                a["pooled_height"].toInt(),
                a["pooled_width"].toInt(),
                a["sampling_ratio"].toInt(),
                a["aligned"].toBool()
            };
        }

        T nms_named(const Arguments& a) {
            return (
                nms(
                    a["dets"].toTensor(),
                    a["scores"].toTensor(),
                    a["iou_threshold"].toDouble()
                )
            );
        }

        T roi_align_named(const Arguments& a) {
            return roi_align(a["input"].toTensor(), align_of(a));
        }

        T roi_align_backward_named(const Arguments& a) {
            return roi_align_backward(
                a["grad"].toTensor(),
                align_of(a),
                {
                    a["batch_size"].toInt(),
                    a["channels"].toInt(),
                    a["height"].toInt(),
                    a["width"].toInt()
                }
            );
        }

    }  // namespace

    TORCH_LIBRARY_IMPL(torchvision, PrivateUse1, m) {
        m.impl("nms", torch::CppFunction::makeFromBoxedFunction<&boxed<nms_named>>());
        m.impl(
            "roi_align",
            torch::CppFunction::makeFromBoxedFunction<&boxed<roi_align_named>>()
        );
        m.impl(
            "_roi_align_backward",
            torch::CppFunction::makeFromBoxedFunction<
                &boxed<roi_align_backward_named>>()
        );
    }

}  // namespace knn::face
