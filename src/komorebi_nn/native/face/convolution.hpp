// What pooling takes of the convolutions.
#pragma once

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

}  // namespace knn::face
