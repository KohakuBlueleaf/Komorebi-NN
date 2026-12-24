// The vector unit's part of a normalisation of rows. A vector is 8 columns, even or
// odd, of 4 rows (a band): 8 bands to a tile, 4 vectors of columns to a band.
#pragma once

#include <stdint.h>

#include "../map/ops.hpp"

#if defined(TRISC_MATH)

namespace nn::rows {

    constexpr uint32_t kFactors = 6, kState = 7;  // registers, x's are before them
    constexpr uint32_t kNextTile = ADDR_MOD_6, kNextBand = ADDR_MOD_5;
    constexpr uint32_t kTile = kVectors * kRows;  // rows of a register
    constexpr uint32_t kColumns[4] = {0, 2, 16, 18};
    constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t kBits = sfpi::SFPLOAD_MOD0_FMT_INT32;

    // The state register, by band: while tiles are added the pivot and the sums of the
    // distances from it and of their squares; then the factors and the statistics.
    constexpr uint32_t kPivot = 0, kSum = 2, kSquares = 16;
    constexpr uint32_t kTimes = 0, kPlus = 2, kMean = 16, kRstd = 18;

    inline void set_steps() {
        addr_mod_t{
            .srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = kTile}
        }.set(kNextTile);
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(
            kNextBand
        );
    }

    // `body` for the first band's place of each band, the counter at it.
    template <typename Body>
    [[gnu::always_inline]] inline void each_band(Body body) {
#pragma GCC unroll 0
        for (uint32_t band = 0; band < 8; ++band) {
            body();
            TTI_INCRWC(0, 4, 0, 0);
            if (band == 3) {
                TTI_INCRWC(0, 8, 0, 0);
                TTI_INCRWC(0, 8, 0, 0);
            }
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // The sum of the 8 columns, in each of them.
    sfpi_inline vFloat across(vFloat x) {
        vFloat turned = sfpi::subvec_shflror1(x);
        x = x + turned;
        turned = sfpi::subvec_shflror1(x);
        turned = sfpi::subvec_shflror1(turned);
        x = x + turned;
        turned = sfpi::subvec_shflror1(x);
        turned = sfpi::subvec_shflror1(turned);
        turned = sfpi::subvec_shflror1(turned);
        turned = sfpi::subvec_shflror1(turned);
        return x + turned;
    }

    constexpr uint32_t state(uint32_t row) {  // as an index of the vector library
        return kState * kVectors + row / kRows;
    }

    // The sums at 0, the pivot the mean of 8 of the first tile's elements.
    template <bool half>
    __attribute__((noinline)) void begin(bool centred) {
        each_band([&]() __attribute__((always_inline)) {
            vFloat pivot = 0.0f;
            if (centred) {
                vInt bits = load_i(0);
                if constexpr (half) {
                    bits = bits << 16;
                }
                pivot = across(sfpi::as<vFloat>(bits)) * 0.125f;
            }
            store(state(kPivot), pivot);
            store(state(kSum), vFloat(0.0f));
            store(state(kSquares), vFloat(0.0f));
        });
    }

    // One vector of columns of a tile: d = x - pivot, squares += d d, sum += d.
    template <bool half, uint32_t row, uint32_t i>
    [[gnu::always_inline]] inline void add_vector() {
        constexpr uint32_t step = i == 3 ? kNextTile : ADDR_MOD_7;
        TTI_SFPLOAD(0, (half ? kBits : kFp32), step, row + kColumns[i]);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
        }
        TTI_SFPMAD(0, p_sfpu::LCONST_1, 1, 0, 2);
        TTI_SFPMAD(0, 0, 3, 3, 0);
        TTI_SFPMAD(0, p_sfpu::LCONST_1, 2, 2, 0);
    }

    template <bool half, uint32_t row>
    [[gnu::always_inline]] inline void add_band(uint32_t tiles) {
        constexpr uint32_t at = kState * kTile + row, length = half ? 20 : 16;
        TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, at + kPivot);
        TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, at + kSum);
        TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, at + kSquares);
        TTI_REPLAY(0, length, 1, 1);
        add_vector<half, row, 0>();
        add_vector<half, row, 1>();
        add_vector<half, row, 2>();
        add_vector<half, row, 3>();
#pragma GCC unroll 0
        for (uint32_t tile = 1; tile < tiles; ++tile) {
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
        TTI_SFPSTORE(2, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, at + kSum);
        TTI_SFPSTORE(3, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, at + kSquares);
    }

    // Tiles 0 .. tiles - 1 into the sums.
    template <bool half>
    __attribute__((noinline)) void add(uint32_t tiles) {
        add_band<half, 0>(tiles);
        add_band<half, 4>(tiles);
        add_band<half, 8>(tiles);
        add_band<half, 12>(tiles);
        add_band<half, 32>(tiles);
        add_band<half, 36>(tiles);
        add_band<half, 40>(tiles);
        add_band<half, 44>(tiles);
    }

    // Register 0, a tile of fp32, with the pivot in columns `columns` and on: they add
    // nothing.
    __attribute__((noinline)) void pad(int32_t columns) {
        const auto one = [](auto pivot, int32_t left) __attribute__((always_inline)) {
            const vInt column = vInt(sfpi::vConstTileId) & 14;
            v_if(column >= left) {
                store(0, load_f(decltype(pivot)::value));
            }
            v_endif;
            sfpi::dst_reg++;
        };
#pragma GCC unroll 0
        for (uint32_t face = 0; face < 4; ++face) {
            // the band's pivot, from this vector's place
#pragma GCC unroll 0
            for (uint32_t band = 0; band < 4; ++band) {
                if ((face & 1) == 0) {
                    one(std::integral_constant<uint32_t, state(0)>{}, columns);
                    one(std::integral_constant<uint32_t, state(0) - 1>{}, columns - 1);
                } else {
                    one(std::integral_constant<uint32_t, state(0) - 8>{}, columns - 16);
                    one(std::integral_constant<uint32_t, state(0) - 9>{}, columns - 17);
                }
            }
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // The sums made the statistics, and y = x times + plus.
    __attribute__((noinline)) void end(bool centred, float over, float eps) {
        lib::sqrt_init<false>();
        each_band([&]() __attribute__((always_inline)) {
            vFloat var = across(load_f(state(kSquares))) * over;
            if (centred) {
                const vFloat away = across(load_f(state(kSum))) * over;
                var = var - away * away;
                v_if(var < 0.0f) {
                    var = 0.0f;
                }
                v_endif;
                store(state(kMean), load_f(state(kPivot)) + away);
            } else {
                store(state(kMean), vFloat(0.0f));
            }
            const vFloat rstd = lib::_calculate_sqrt_body_<false, true>(var + eps);
            store(state(kRstd), rstd);
            store(state(kPlus), -(load_f(state(kMean)) * rstd));
            store(state(kTimes), rstd);
        });
    }

    // One vector of columns of tile `tile`, for all bands: y in x's place, a bf16 as
    // the packer takes it, rounded to nearest. L3 and L4 hold the weight and the bias.
    template <bool half, bool scaled>
    [[gnu::always_inline]] inline void apply_columns(uint32_t x) {
        constexpr uint32_t length = 5 + 3 * half + scaled;
        constexpr uint32_t row = kState * kTile;
        TTI_REPLAY(0, length, 1, 1);
        TT_SFPLOAD(0, (half ? kBits : kFp32), ADDR_MOD_7, x);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
        }
        TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, row + kTimes);
        TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, row + kPlus);
        TTI_SFPMAD(0, 1, 2, 0, 0);
        if constexpr (scaled) {
            TTI_SFPMAD(0, 3, 4, 0, 0);
        }
        if constexpr (half) {
            TTI_SFPNOP;  // the sum does not wait for the product by itself
            TTI_SFPIADD(0, 5, 0, sfpi::SFPIADD_MOD1_CC_NONE);
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_HI16, kNextBand, x);
        } else {
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_FP32, kNextBand, x);
        }
#pragma GCC unroll 7
        for (uint32_t band = 1; band < 8; ++band) {
            if (band == 4) {
                TTI_INCRWC(0, 8, 0, 0);
                TTI_INCRWC(0, 8, 0, 0);
            }
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // Tiles 0 .. tiles - 1 made y.
    template <bool half, bool scaled>
    __attribute__((noinline)) void apply(uint32_t tiles) {
        if constexpr (half) {
            TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_USHORT, 0x8000);
        }
#pragma GCC unroll 0
        for (uint32_t tile = 0; tile < tiles; ++tile) {
#pragma GCC unroll 0
            for (uint32_t i = 0; i < 4; ++i) {
                if constexpr (scaled) {
                    const uint32_t at = (
                        kFactors * kTile + tile * 16 + (i >> 1) * 8 + (i & 1) * 2
                    );
                    TT_SFPLOAD(3, kFp32, ADDR_MOD_7, at);
                    TT_SFPLOAD(4, kFp32, ADDR_MOD_7, at + 4);
                }
                apply_columns<half, scaled>(tile * kTile + kColumns[i]);
            }
        }
    }

}  // namespace nn::rows

#endif
