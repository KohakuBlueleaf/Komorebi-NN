// The vector unit's part of a normalisation of rows. A vector is 8 columns, even or
// odd, of 4 rows (a band): 8 bands to a tile, 4 vectors of columns to a band.
#pragma once

#include <stdint.h>

#include "../map/ops.hpp"

#if defined(TRISC_MATH)

namespace nn::rows {

    // Registers, x's are before them; the weight and the bias are pages as DRAM has
    // them.
    constexpr uint32_t kFactors = 4, kWeight = 5, kBias = 6, kState = 7;
    constexpr uint32_t kNextTile = ADDR_MOD_6, kNextBand = ADDR_MOD_5;
    constexpr uint32_t kTile = kVectors * kRows;  // rows of a register
    constexpr uint32_t kColumns[4] = {0, 2, 16, 18};
    constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t kBits = sfpi::SFPLOAD_MOD0_FMT_INT32;

    // The state register, by band: while tiles are added the pivot and the sums of the
    // distances from it and of their squares; then the factors and the statistics.
    constexpr uint32_t kSum = 0, kSquares = 2, kPivot = 16;
    constexpr uint32_t kTimes = 0, kPlus = 2, kMean = 16, kRstd = 18;

    inline void set_steps() {
        addr_mod_t{
            .srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = kTile}
        }.set(kNextTile);
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(
            kNextBand
        );
    }

    // `body` for the first band's place of each of the first `bands`, the counter at
    // it.
    template <typename Body>
    [[gnu::always_inline]] inline void each_band(uint32_t bands, Body body) {
#pragma GCC unroll 0
        for (uint32_t band = 0; band < bands; ++band) {
            body();
            // one step that the compiler knows, or it takes the next band's load for
            // this one's and leaves it out
            sfpi::dst_reg += 2;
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
    __attribute__((noinline)) void begin(bool centred, uint32_t bands) {
        each_band(bands, [&]() __attribute__((always_inline)) {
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
    __attribute__((noinline)) void add(uint32_t tiles, uint32_t bands) {
        add_band<half, 0>(tiles);
        if (bands == 1) {  // a row alone, a token's, is a case of its own
            return;
        }
        add_band<half, 4>(tiles);
        add_band<half, 8>(tiles);
        add_band<half, 12>(tiles);
        if (bands <= 4) {
            return;
        }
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
                    one(std::integral_constant<uint32_t, state(kPivot)>{}, columns);
                    one(
                        std::integral_constant<uint32_t, state(kPivot) - 1>{},
                        columns - 1
                    );
                } else {
                    one(
                        std::integral_constant<uint32_t, state(kPivot) - 8>{},
                        columns - 16
                    );
                    one(
                        std::integral_constant<uint32_t, state(kPivot) - 9>{},
                        columns - 17
                    );
                }
            }
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // What a core tells the others of its row is two vectors, each with a value for
    // each of the tile's 32 rows: that of row i of band b in row i of column b. Core
    // m's are band m of register kParts, whose 16 are a page; what is made of them, of
    // kJoined.
    constexpr uint32_t kParts = kFactors, kJoined = kWeight;

    constexpr uint32_t vector_of(uint32_t reg, uint32_t which) {  // for the library
        return reg * kVectors + which;
    }

    // One value of each row, `from` in the state register, there the same in all
    // columns, or (`sums`) their sum, to such a vector.
    __attribute__((noinline)) void gather(
        uint32_t from, uint32_t to, bool sums, uint32_t bands
    ) {
        vFloat all = 0.0f;
        int32_t lane = 0;
        each_band(bands, [&]() __attribute__((always_inline)) {
            vFloat x = load_f(from);
            if (sums) {
                x = across(x);
            }
            const vInt column = vInt(sfpi::vConstTileId) & 14;
            v_if(column == lane) {
                all = x;
            }
            v_endif;
            lane += 2;
        });
        store(to, all);
    }

    // Back: each row's value in its own column, 0 in the others, or in `all`.
    __attribute__((noinline)) void spread(
        uint32_t from, uint32_t to, bool all, uint32_t bands
    ) {
        const vFloat lanes = load_f(from);
        int32_t lane = 0;
        each_band(bands, [&]() __attribute__((always_inline)) {
            vFloat x = 0.0f;
            const vInt column = vInt(sfpi::vConstTileId) & 14;
            v_if(column == lane) {
                x = lanes;
            }
            v_endif;
            if (all) {
                x = across(x);
            }
            store(to, x);
            lane += 2;
        });
    }

    // The sums of the row's cores added up; the pivot is the same in all.
    __attribute__((noinline)) void join(uint32_t parts) {
        constexpr uint32_t from = kParts * kTile, to = kJoined * kTile;
        TTI_SFPMOV(0, p_sfpu::LCONST_0, 2, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, 3, 0);
        TTI_REPLAY(0, 4, 1, 1);
        TTI_SFPLOAD(0, kFp32, ADDR_MOD_7, from);
        TTI_SFPLOAD(1, kFp32, kNextBand, from + 2);
        TTI_SFPMAD(0, p_sfpu::LCONST_1, 2, 2, 0);
        TTI_SFPMAD(1, p_sfpu::LCONST_1, 3, 3, 0);
#pragma GCC unroll 0
        for (uint32_t i = 1; i < parts; ++i) {
            TTI_REPLAY(0, 4, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
        TTI_SFPSTORE(2, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to);
        TTI_SFPSTORE(3, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + 2);
    }

    // The sums made the statistics, and y = x times + plus.
    __attribute__((noinline)) void end(
        bool centred, float over, float eps, uint32_t bands
    ) {
        lib::sqrt_init<false>();
        each_band(bands, [&]() __attribute__((always_inline)) {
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
        sfpi::vConstIntPrgm0 = 0x8000;  // the square root is done with it
    }

    // Four values that stand below one another in L`to` .. L`to + 3`, each: 8 columns
    // of rows `at` .. `at + 3` of a register, 1 more with `ones`; `none` where there is
    // no weight, or no bias.
    template <uint32_t to>
    [[gnu::always_inline]] inline void load_four(
        bool there, bool half, uint32_t at, uint32_t none, bool ones = false
    ) {
        if (there) {
            TT_SFPLOAD(to, half ? kBits : kFp32, ADDR_MOD_7, at);
            if (half) {
                TTI_SFPSHFT(16, 0, to, 1);
            }
            if (ones) {
                TTI_SFPADDI(0x3F80, to, 0);
                TTI_SFPNOP;  // the sum takes two
            }
        } else {
            TT_SFPLOADI(to, sfpi::SFPLOADI_MOD0_FLOATB, none);
        }
        TTI_SFPMOV(0, to, to + 1, 0);
        TTI_SFPMOV(0, to, to + 2, 0);
        TTI_SFPMOV(0, to, to + 3, 0);
    }

    // For tiles 0 .. tiles - 1, tile `first` and on of the 32 of a page of values: the
    // weight's 16 values of each half in 4 equal rows, then the bias'. Of four equal
    // registers the transpose of rows and registers makes each row four times.
    __attribute__((noinline)) void spread_factors(
        uint32_t first, uint32_t tiles, uint32_t there, uint32_t halves
    ) {
#pragma GCC unroll 0
        for (uint32_t i = 0; i < (tiles + 1) / 2 * 4; i += 2) {  // two tiles' even, odd
                                                                 // columns
            const uint32_t pair = i >> 2 << 1, odd = i & 2;
            const uint32_t row = (first + pair) * 2 + odd;
            load_four<0>(
                there & 1, halves & 1, kWeight * kTile + row, 0x3F80, there & 4
            );
            load_four<4>(there & 2, halves & 2, kBias * kTile + row, 0);
            TTI_SFPTRANSP(0, 0, 0, 0);
            const uint32_t to = kFactors * kTile + pair * 16 + odd;
            TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to);
            TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + 8);
            TT_SFPSTORE(2, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + 16);
            TT_SFPSTORE(3, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + 24);
            TT_SFPSTORE(4, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + 4);
            TT_SFPSTORE(5, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + 12);
            TT_SFPSTORE(6, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + 20);
            TT_SFPSTORE(7, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, to + 28);
        }
    }

    // The even and the odd columns of a tile's half from row `x` on, for `bands`: y
    // in x's place, a bf16 as the packer takes it, rounded to nearest. L4 and L5 hold
    // the even ones' weight and bias, L6 and L7 the odd ones'. Neither waits for its
    // sums: the other's instruction is between.
    template <bool half, bool to_half>
    [[gnu::always_inline]] inline void apply_columns(uint32_t x, uint32_t bands) {
        constexpr uint32_t length = 10 + 2 * half + 2 * to_half;
        constexpr uint32_t row = kState * kTile;
        constexpr uint32_t rounding = p_sfpu::LREG12;  // vConstIntPrgm0
        TTI_REPLAY(0, length, 1, 1);
        TT_SFPLOAD(0, (half ? kBits : kFp32), ADDR_MOD_7, x);
        TT_SFPLOAD(1, (half ? kBits : kFp32), ADDR_MOD_7, x + 2);
        if constexpr (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
            TTI_SFPSHFT(16, 0, 1, 1);
        }
        TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, row + kTimes);
        TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, row + kPlus);
        TTI_SFPMAD(0, 2, 3, 0, 0);
        TTI_SFPMAD(1, 2, 3, 1, 0);
        TTI_SFPMAD(0, 4, 5, 0, 0);
        TTI_SFPMAD(1, 6, 7, 1, 0);
        if constexpr (to_half) {
            TTI_SFPIADD(0, rounding, 0, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(0, rounding, 1, sfpi::SFPIADD_MOD1_CC_NONE);
        }
        constexpr uint32_t format = (
            to_half ? sfpi::SFPSTORE_MOD0_FMT_HI16 : sfpi::SFPSTORE_MOD0_FMT_FP32
        );
        TT_SFPSTORE(0, format, ADDR_MOD_7, x);
        TT_SFPSTORE(1, format, kNextBand, x + 2);
#pragma GCC unroll 0
        for (uint32_t band = 1; band < bands; ++band) {
            if (band == 4) {
                TTI_INCRWC(0, 8, 0, 0);
                TTI_INCRWC(0, 8, 0, 0);
            }
            TTI_REPLAY(0, length, 0, 0);
        }
        ckernel::math::clear_dst_reg_addr();
    }

    // Tiles `first` .. `first + tiles - 1` made y.
    template <bool half, bool to_half>
    __attribute__((noinline)) void apply(
        uint32_t first, uint32_t tiles, uint32_t bands
    ) {
#pragma GCC unroll 0
        for (uint32_t side = 2 * first; side < 2 * (first + tiles); ++side) {
            const uint32_t at = kFactors * kTile + side * 8;
            TT_SFPLOAD(4, kFp32, ADDR_MOD_7, at);
            TT_SFPLOAD(5, kFp32, ADDR_MOD_7, at + 4);
            TT_SFPLOAD(6, kFp32, ADDR_MOD_7, at + 2);
            TT_SFPLOAD(7, kFp32, ADDR_MOD_7, at + 6);
            apply_columns<half, to_half>((side >> 1) * kTile + (side & 1) * 16, bands);
        }
    }

}  // namespace nn::rows

#endif
