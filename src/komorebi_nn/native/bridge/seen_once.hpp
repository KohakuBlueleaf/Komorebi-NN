// Which calls have come before, by their hashes: what is kept is kept at a call's
// second time, for many come once.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace knn {

    // The last few of each row. With one a row, two calls of every step that share it
    // would drive each other out and never be kept.
    class SeenOnce {
    public:
        // Whether `hash` has been here; it has from now on.
        bool again(uint64_t hash) {
            auto& row = rows_[hash % kRows];
            if (std::find(row.begin(), row.end(), hash) != row.end()) {
                return true;
            }
            std::copy_backward(row.begin(), row.end() - 1, row.end());
            row[0] = hash;
            return false;
        }

    private:
        static constexpr size_t kRows = 1024, kEach = 4;

        std::array<std::array<uint64_t, kEach>, kRows> rows_{};
    };

}  // namespace knn
