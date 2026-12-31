// Pack's part of ends.h: it drives the vector unit on its half of Dst.
#pragma once

#include <stdint.h>

#include "../map/short.hpp"
#include "ends.h"

#if defined(TRISC_PACK)

namespace nn {

    // The formula at `at` in L1, of the first `results` results.
    __attribute__((noinline)) void run_ends(uint32_t at, uint32_t results) {
        const auto* const ends = reinterpret_cast<const Ends*>(uintptr_t(at));
        const auto* const scalars = reinterpret_cast<const uint32_t*>(ends + 1);
        const auto* step = reinterpret_cast<const MapStep*>(scalars + ends->scalars);
        for (uint32_t left = results * ends->steps; left != 0; --left, ++step) {
            const uint32_t code = step->code, dst = step->dst * kVectors;
            const Operand a(step->a, scalars);
            if (code == kSiluShort) {
                silu_short(dst, a, false);
            } else if (code == kGeluShort) {
                gelu_short(dst, a, step->c * kVectors, false);
            } else if (code == kReluHere) {
                relu_short(dst);
            } else if (code == kTimesGelu) {
                times_gelu(dst, a.at);
            } else {
                const Operand b(step->b, scalars);
                if (code <= kMulF) {
                    arithmetic(code, dst, a, b, false);
                    continue;
                }
                const Operand c(step->c, scalars);
                if (code == kTanhShort) {
                    tanh_short(dst, a, b, c, false);
                } else if (scaled_step(code)) {
                    exp_short(dst, a, b, c, false, code == kSigmoidShort);
                } else {
                    multiply_add(code, dst, a, b, c, false);
                }
            }
        }
    }

}  // namespace nn

#endif
