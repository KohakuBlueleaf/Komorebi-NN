// What kernels/attention/vector.hpp makes of Dst's tiles, in floats: takes its place in
// test_grid.py. A row's v is in column 0 of the state tile, its lanes' maximum in
// column 1, whether any row's v moved at row 0, column 17.
#pragma once

#if CPU == 1 || CPU == 2

namespace nn::vec {
    constexpr float kUnity = 639, kLeast = 512, kUnseen = 1e20f;
    inline float largest_ = 0;

    template <typename Part>
    void rows(Part part, uint32_t bands = kBands) {
        for (uint32_t r = 0; r < 4 * bands; ++r) {
            part(r * 32);
        }
    }

    inline float power_of(float x) {
        return std::exp2(std::max(x, kLeast) - kUnity);
    }

    inline void begin(uint32_t factor) {
        mine->scale = std::bit_cast<float>(factor);
    }

    inline void set_steps() {
    }

    inline void end() {
    }

    inline void hide(uint32_t tile, uint32_t head, uint32_t tail, bool later) {
        for (uint32_t i = 0; i < 1024; ++i) {
            const uint32_t r = i / 32, c = i % 32;
            if (c < head || (tail != 0 && c >= tail) || (later && c > r)) {
                grid::dst()[tile][i] = -1e30f;
            }
        }
    }

    inline void lay_mask(uint32_t count, uint32_t rise, uint32_t per) {
        for (uint32_t i = 0; i < count * 1024; ++i) {
            float& x = grid::dst()[i / 1024][i % 1024];
            const float less = x + grid::dst()[rise][i % 1024];
            x = std::max(less * std::bit_cast<float>(per), -1e30f);
        }
        grid::dst()[rise][17] = 0;
    }

    inline void fill_tail(uint32_t tile, uint32_t tail, uint32_t bits, uint32_t bands) {
        rows(
            [&](uint32_t row) {
                for (uint32_t c = tail; c < 32; ++c) {
                    grid::dst()[tile][row + c] = std::bit_cast<float>(bits);
                }
            },
            bands
        );
    }

    template <uint32_t tiles>
    void lane_maxima(uint32_t bands) {
        rows(
            [](uint32_t row) {
                float most = -INFINITY;
                for (uint32_t t = 0; t < tiles; ++t) {
                    for (uint32_t c = 0; c < 32; ++c) {
                        most = std::max(most, grid::dst()[t][row + c]);
                    }
                }
                grid::dst()[3][row + 1] = most;
            },
            bands
        );
    }

    template <bool first>
    void move_state(uint32_t bands) {
        bool any = false;
        rows(
            [&](uint32_t row) {
                float* const state = grid::dst()[3] + row;
                const bool moves = (
                    first || state[1] * mine->scale + state[0] > kUnity + 16
                );
                state[0] = moves ? kUnity - state[1] * mine->scale : state[0];
                any |= moves;
            },
            bands
        );
        grid::dst()[3][17] = !first && any;
    }

    template <bool bounded, bool fixed = false>
    void power(uint32_t tile, uint32_t, uint32_t bands = kBands) {
        for (uint32_t i = 0; i < 128 * bands; ++i) {
            const float v = fixed ? kUnity : grid::dst()[3][i / 32 * 32];
            float& s = grid::dst()[tile][i];
            // as the kernel's two ways: only that of few rows has a bound above
            const bool most = bounded || bands <= kBands / 2;
            s = power_of(std::min(s * mine->scale + v, most ? 700.0f : INFINITY));
        }
    }

    template <bool bounded, bool fixed = false>
    void powers(uint32_t tiles, uint32_t bands = kBands) {
        for (uint32_t t = 0; t < tiles; ++t) {
            power<bounded, fixed>(t, tiles, bands);
        }
    }

    inline void rescale(uint32_t bands) {
        for (uint32_t i = 0; i < 128 * bands; ++i) {
            const uint32_t row = i / 32 * 32;
            const float way = grid::dst()[2][row] - grid::dst()[3][row];
            grid::dst()[0][i] = grid::dst()[1][i] *
                (way < 0 ? power_of(way + kUnity) : 1);
        }
    }

    inline void join(uint32_t bands) {
        rows(
            [](uint32_t row) {
                const float x = grid::dst()[2][row], y = grid::dst()[3][row];
                const float v = std::min(x, y);
                for (uint32_t i = row; i < row + 32; ++i) {
                    grid::dst()[0][i] =
                        (
                            grid::dst()[0][i] * power_of(v - x + kUnity) +
                            grid::dst()[1][i] * power_of(v - y + kUnity)
                        );
                }
                grid::dst()[2][row] = v;
            },
            bands
        );
    }

    inline void divide(uint32_t tiles, uint32_t times, bool masked, uint32_t bands) {
        for (uint32_t t = 0; t < tiles; ++t) {
            for (uint32_t i = 0; i < 128 * bands; ++i) {
                const uint32_t row = i / 32 * 32;
                const bool unseen = masked && grid::dst()[2][row] > kUnseen;
                float& x = grid::dst()[t][i];
                x = unseen ? 0 : x * std::bit_cast<float>(times) / grid::dst()[3][row];
            }
        }
    }

    inline void logarithms() {
        rows([](uint32_t row) {
            const float sum = grid::dst()[0][row], v = grid::dst()[1][row];
            grid::dst()[0][row] =
                (v > kUnseen ? 1e30f : std::log(2.0f) * (std::log2(sum) + kUnity - v));
        });
    }

    inline void constants() {
        for (uint32_t i = 0; i < 1024; ++i) {
            grid::dst()[0][i] = 1;
            grid::dst()[1][i] = kUnity;
        }
    }

    inline void state_of_sum() {
        rows([](uint32_t row) {
            grid::dst()[1][row] = grid::dst()[0][row] < 7.7e-34f ? 1e30f : kUnity;
            grid::dst()[1][row + 1] = 0;
        });
    }

    inline void clear_largest() {
        largest_ = 0;
    }

    inline void largest(uint32_t rest) {
        const uint32_t count = rest == 0 ? 32 : rest;
        for (uint32_t i = 0; i < 1024; ++i) {
            const float x = std::fabs(grid::dst()[0][i]);
            if (i / 32 < count && i % 32 < count && !(largest_ >= x)) {
                largest_ = x;  // a NaN too, and then it stays
            }
        }
    }

    inline void keep_largest() {
        grid::dst()[0][0] = grid::dst()[0][32] = largest_;
        grid::dst()[0][64] = grid::dst()[0][96] = largest_;
    }

    inline void drop(uint32_t, uint32_t, const Weights&) {
    }

    // ---- the gradients; a row's m is in the state's column 1 ----

    inline void fill_kept(uint32_t bits) {
        std::fill_n(grid::dst()[2], 1024, std::bit_cast<float>(bits));
    }

    template <bool first>
    void add_dots() {
        for (uint32_t i = 0; i < 1024; ++i) {
            float& sum = grid::dst()[2][i / 32 * 32];
            sum = (
                (first && i % 32 == 0 ? 0 : sum) + grid::dst()[0][i] * grid::dst()[1][i]
            );
        }
    }

    inline void set_rows() {
        rows([](uint32_t row) {
            float* const state = grid::dst()[3] + row;
            state[0] = kUnity - state[0] * 1.44269504f;
            state[1] = grid::dst()[2][row];
        });
    }

    inline void cut_left(uint32_t count) {
        for (uint32_t i = 0; i < count * 1024; ++i) {
            float& x = grid::dst()[i / 1024][i % 1024];
            x = std::bit_cast<float>(std::bit_cast<uint32_t>(x) & 0xFFFE0000);
        }
    }

    inline void add_shares(uint32_t scale) {
        for (uint32_t i = 0; i < 1024; ++i) {
            grid::dst()[0][i] = std::bit_cast<float>(scale) *
                (grid::dst()[0][i] + grid::dst()[1][i] * grid::dst()[2][i]);
        }
    }

    inline void move_mean() {
        rows([](uint32_t row) {
            grid::dst()[3][row + 1] -= grid::dst()[0][row];
        });
    }

    template <bool drops>
    void differences(uint32_t scale) {
        for (uint32_t i = 0; i < 1024; ++i) {
            float &p = grid::dst()[0][i], &d = grid::dst()[1][i];
            const float kept = drops ? grid::dst()[2][i] : 1;
            const float mean = grid::dst()[3][i / 32 * 32 + 1];
            d = std::bit_cast<float>(scale) * p * (d * kept - mean);
            p *= kept;
        }
    }
}  // namespace nn::vec

#endif
