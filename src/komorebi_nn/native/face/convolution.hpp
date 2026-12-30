// What pooling takes of the convolutions.
#pragma once

#include <functional>

#include "face/op.hpp"

namespace knn::face {

    // The gradient [N, C, ..] of a convolution's input of `x_sizes`, by the device's
    // kernel or, where it has none, by a convolution or a matrix product.
    at::Tensor input_grad(
        const at::Tensor& grad,
        const at::Tensor& w,
        at::IntArrayRef x_sizes,
        const Window& win,
        int64_t groups,
        at::ScalarType dtype
    );

    // One image of those of `made`, `lies` large: pixel i is j / stride of image
    // j % stride, j = i + first, or 0. Null, and `made` not asked: not on this device.
    Input shuffled(
        const std::function<Input()>& made,
        const Dims& lies,
        const Dims& sizes,
        const Dims& first,
        const Phases& by,
        int64_t each
    );

}  // namespace knn::face
