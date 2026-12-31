// The steps of a formula behind a Product in its command: what each result is of its
// sum, or of its pair of sums.
#pragma once

#include <stdint.h>

#include "../map/codes.h"

namespace nn {

    // Then the scalars, then the steps of each result that half of Dst holds, one after
    // the other, on Dst's tiles: result i of i, or of 2 i and 2 i + 1.
    struct Ends {
        uint8_t steps, scalars;  // of one result
        uint8_t zeros[2];
    };

    constexpr uint32_t kEndsUnit = 100;  // cycles, of Product::ends

    // Steps that only a product has: max(a, 0) in its place, and dst times gelu(a) in
    // dst's, which takes no tile but a's: so half of Dst holds two pairs, not one.
    constexpr uint8_t kReluHere = kCodes, kTimesGelu = kCodes + 1;

    // The steps of a map that a product can end with: pack has no others.
    constexpr bool ends_step(uint8_t code) {
        return (
            (code >= kAddF && code <= kMulF) || (code >= kMulAdd && code <= kSubMul) ||
            scaled_step(code) || code == kSiluShort || code == kGeluShort
        );
    }

}  // namespace nn
