// Functions of reals that several operators share, as expressions.
#pragma once

#include "bridge/expr.hpp"

namespace knn {

    inline Value sigmoid(Value x) {
        return recip(exp(-x) + 1.0);
    }

    inline Value silu(Value x) {
        return x / (exp(-x) + 1.0);
    }

    // log(1 + exp(x)), without overflow.
    inline Value softplus(Value x) {
        return max(x, 0) + log1p(exp(-abs(x)));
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
