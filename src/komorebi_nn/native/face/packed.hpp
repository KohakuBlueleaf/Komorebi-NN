// Attention over sequences packed back to back: q [Tq, H, D], k and v [Tk, Hk, D], the
// sequences' offsets [0, .., total].
#pragma once

#include "face/op.hpp"

namespace knn::face {

    // (out [Tq, H, D], the scores' log sums [H, Tq]). mask (or none) [Tk]: the keys kept,
    // or what is added to their scores.
    std::tuple<at::Tensor, at::Tensor> packed_attention(
        const at::Tensor& q,
        const at::Tensor& k,
        const at::Tensor& v,
        const OptTensor& mask,
        std::vector<int64_t> at_q,
        std::vector<int64_t> at_k,
        bool causal,
        double scale
    );

    // The gradients of q, k and v.
    std::tuple<at::Tensor, at::Tensor, at::Tensor> packed_attention_backward(
        const at::Tensor& grad,
        const at::Tensor& q,
        const at::Tensor& k,
        const at::Tensor& v,
        const at::Tensor& out,
        const at::Tensor& lse,
        const OptTensor& mask,
        std::vector<int64_t> at_q,
        std::vector<int64_t> at_k,
        bool causal,
        double scale
    );

}  // namespace knn::face
