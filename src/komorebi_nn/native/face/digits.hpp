// Products of integer matrices, made of products of their digits.
#pragma once

#include <ATen/core/Tensor.h>

namespace knn::face {

    // alpha a b + beta more, modulo 2 to the bits of `type`: a [.., m, k] and b [k, n]
    // or
    // [.., k, n], integers or bools of one dtype; more (undefined: none) broadcasts
    // with the result.
    at::Tensor integer_product(
        const at::Tensor& a,
        const at::Tensor& b,
        const at::Tensor& more,
        int64_t alpha,
        int64_t beta,
        at::ScalarType type
    );

}  // namespace knn::face
