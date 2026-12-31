// Functions of reals that several operators share, as expressions.
#pragma once

#include <ATen/core/Tensor.h>

#include "bridge/expr.hpp"
#include "bridge/hints.hpp"
#include "bridge/numerics.hpp"

namespace knn {

    // Whether a function of `x` written to `out` takes its short form.
    inline bool shortens(const at::Tensor& x, const at::Tensor& out) {
        const bool half = (
            x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16
        );
        return (half || hints().shortens) && numerics::shortens();
    }

    inline Value sigmoid(Value x) {
        return recip(exp(-x) + 1.0);
    }

    inline Value sigmoid(Value x, bool half) {
        return half ? sigmoid_short(x) : sigmoid(x);
    }

    inline Value silu(Value x) {
        return x / (exp(-x) + 1.0);
    }

    // log(1 + exp(x)), without overflow.
    inline Value softplus(Value x) {
        return max(x, 0) + log1p(exp(-abs(x)));
    }

    // log(1 + exp(-|x|)) to 2^-12: log1p(e) / e is a polynomial of degree 4 in 0..1.
    inline Value log1p_short(Value x) {
        const Value e = exp_short(abs(x) * -1.0);
        const Value high = (e * 0.041347309947 - 0.157427236438) * e + 0.306300967932;
        return e * ((high * e - 0.496977806091) * e + 0.999943256378);
    }

    inline Value softplus_short(Value x) {
        const Value line = max(x, 0);
        return line + log1p_short(x);
    }

    // -softplus(-x)
    inline Value log_sigmoid_short(Value x) {
        const Value line = min(x, 0);
        return line - log1p_short(x);
    }

    inline Value softplus(Value x, bool half) {
        return half ? softplus_short(x) : softplus(x);
    }

    inline Value mish(Value x) {
        return x * tanh(softplus(x));
    }

    inline Value mish_short(Value x) {
        return x * tanh_short(softplus_short(x));
    }

    // x times the normal distribution's integral; relative accuracy in the lower tail.
    inline Value gelu(Value x) {
        return x * erfc(x * -0.70710678118654752) * 0.5;
    }

    inline Value gelu_tanh(Value x) {
        // (1 + tanh(t)) / 2 is sigmoid(2 t).
        const Value t = (x + x * x * x * 0.044715) * 0.79788456080286536;
        return x * sigmoid(t * 2.0);
    }

}  // namespace knn
