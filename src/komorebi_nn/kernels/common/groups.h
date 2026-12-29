// How many groups of a convolution are computed as one, whose channels are whole tiles.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>

namespace nn {

    // Of `groups` of `inputs` to `outputs` channels each: 1 where they stay apart.
    inline int64_t groups_as_one(int64_t groups, int64_t inputs, int64_t outputs) {
        const auto up = [](int64_t n) {
            return (n + 31) / 32;
        };
        const int64_t count = (
            std::min(
                groups, std::max(32 / std::gcd(inputs, 32), 32 / std::gcd(outputs, 32))
            )
        );
        // a last one of fewer groups: only where each is one tile of x and the result
        const bool even = groups % count == 0;
        const bool one = count * inputs == 32 && count * outputs == 32;
        const int64_t tiles = up(count * inputs) * up(count * outputs);
        const bool dear = tiles > 3 * count * up(inputs) * up(outputs);
        return dear || !(even || one) ? 1 : count;
    }

}  // namespace nn
