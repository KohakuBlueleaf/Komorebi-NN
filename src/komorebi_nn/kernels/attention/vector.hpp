// The vector unit's part of an attention, on Dst's four fp32 tiles: a row's running
// maximum, the exponential, the rescaling and the division. After Kohaku-TT's ktt_flash
// (Apache-2.0), with another exponential.
//
// Addresses are 32-bit rows of Dst: tile t at 64 t; of four rows of a face the even
// columns at + 0, the odd at + 2; the right face at + 16. The state tile holds, for
// each four rows, v at the even columns: a score s becomes 2^(s scale + v - 639). Its
// left odd columns take the lanes' maxima, the first right odd ones whether any v
// moved.
#pragma once

#include <stdint.h>

#if defined(TRISC_MATH) || defined(TRISC_PACK)

#include "../common/threefry.hpp"
#include "attention.h"
#include "ckernel.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_load_config.h"

namespace nn::vec {

    using namespace ckernel;

    constexpr uint32_t L0 = p_sfpu::LREG0, L1 = p_sfpu::LREG1, L2 = p_sfpu::LREG2;
    constexpr uint32_t L3 = p_sfpu::LREG3, L4 = p_sfpu::LREG4, L5 = p_sfpu::LREG5;
    constexpr uint32_t L6 = p_sfpu::LREG6, L7 = p_sfpu::LREG7;
    constexpr uint32_t kZero = p_sfpu::LCONST_0, kOne = p_sfpu::LCONST_1;
    constexpr uint32_t kFloor = 11, kFactor = 12, kCube = 13,
                       kLinear = 14;                            // constants
    constexpr uint32_t kStay = ADDR_MOD_7, kNext = ADDR_MOD_6;  // four rows on
    constexpr uint32_t kState = 192;                            // tile 3

    // 2^(m - 1) for m in 1 .. 2 is c0 + m (c1 + c3 m m) within 9.6e-5, and in 1 .. 2.
    constexpr float kC0 = 0.45805403f, kC1 = 0.46569932f, kC3 = 0.07629461f;
    // u in 512 .. 768 has the power's exponent and mantissa in its own: 2^(u - 639).
    constexpr float kLeast = 512.0f, kUnity = 639.0f;
    constexpr float kMoves = kUnity + 16;  // v moves when a power is above 2^16
    // A row whose keys so far are all masked, their scores -1e30, has a v above this.
    constexpr float kUnseen = 1e20f;

    inline void load_bits(uint32_t to, uint32_t bits) {
        TT_SFPLOADI(to, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
        TT_SFPLOADI(to, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xFFFF);
    }

    inline void load_const(uint32_t to, float x) {
        load_bits(to, __builtin_bit_cast(uint32_t, x));
    }

    inline void set_const(uint32_t which, uint32_t bits) {
        load_bits(L0, bits);
        TT_SFPCONFIG(0, which, 0);
        TTI_SFPNOP;
    }

    // The constants and the load macros: 2 for lane_maxima (a load, and the maximum),
    // 0 and 1 for the power's loads (kFactor x + L7, then the floor).
    inline void begin(uint32_t factor) {
        set_const(kFloor, __builtin_bit_cast(uint32_t, kLeast));
        set_const(kFactor, factor);
        set_const(kCube, __builtin_bit_cast(uint32_t, kC3));
        set_const(kLinear, __builtin_bit_cast(uint32_t, kC1));
        TTI_SFPSWAP(0, L0, 12, 1);
        TTI_SFPNOP;
        set_const(4 + 2, 0x84);
        TTI_SFPMAD(kFactor, 0, L7, 12 + 1, 0);  // template 1
        TTI_SFPSWAP(0, kFloor, 12 + 2, 9);      // template 2: VD the larger
        TTI_SFPNOP;
        set_const(4 + 0, 0x8596);
        set_const(4 + 1, 0x859E);
        // the floors wait for instructions issued, not for cycles, which may have gaps
        TTI_SFPCONFIG(0x300, 8, 1);
        TTI_SFPNOP;
    }

    // What the other kernels expect of the constants and the lanes.
    inline void end() {
        ckernel::sfpu::_restore_lconst_neg1_();
        TTI_SFPENCC(3, 0, 0, 10);
        TTI_SFPCONFIG(0, 8, 1);  // the load macros' delays in cycles again
        TTI_SFPNOP;
    }

    inline void set_steps() {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(
            kStay
        );
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(
            kNext
        );
    }

    // `part` on each four rows of a tile, Dst's counter at them; of the first `bands`
    // fours, where the rows after them hold no query.
    template <typename Part>
    [[gnu::always_inline]] inline void each_band(Part&& part, uint32_t bands = kBands) {
        math::clear_dst_reg_addr();
#pragma GCC unroll 1
        for (uint32_t band = 0; band < bands; ++band) {
            if (band > 0) {
                math::inc_dst_addr<4>();
            }
            if (band == 4) {
                math::inc_dst_addr<8>();
                math::inc_dst_addr<8>();
            }
            part();
        }
        math::clear_dst_reg_addr();
    }

    // The largest of each lane over score tiles 0 .. tiles - 1, into the state tile.
    template <uint32_t tiles>
    inline void lane_maxima(uint32_t bands) {
        each_band(
            [] {
                constexpr uint32_t offsets[4] = {0, 2, 16, 18};
                TTI_SFPLOAD(L0, 0, kStay, 0);
#pragma GCC unroll 12
                for (uint32_t i = 1; i < 4 * tiles; ++i) {
                    TT_SFPLOADMACRO(
                        (2 << 2) | (1 + (i & 1)),
                        0,
                        kStay,
                        64 * (i / 4) + offsets[i % 4]
                    );
                    TTI_SFPNOP;
                }
                TTI_SFPNOP;
                TTI_SFPSTORE(L0, 0, kStay, kState + 2);
            },
            bands
        );
    }

    // `bits`, an fp32, in tile `tile`'s columns from `tail` on.
    inline void fill_tail(uint32_t tile, uint32_t tail, uint32_t bits, uint32_t bands) {
        {
            const sfpi::vInt place = sfpi::vConstTileId;  // 16 row + column, even
            sfpi::l_reg[sfpi::LRegs::LReg3] = place;
        }
        load_bits(L4, 15);
        TTI_SFPAND(0, L4, L3, 0);         // the lane's column
        load_bits(L1, 0u - (tail & 15));  // + column: not negative where it is filled,
        load_bits(L2, 1u - (tail & 15));  // of the even columns and of the odd
        TTI_SFPIADD(0, L3, L1, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0, L3, L2, sfpi::SFPIADD_MOD1_CC_NONE);
        load_bits(L5, bits);
        const uint32_t at = 64 * tile + (tail >> 4) * 16;
        each_band(
            [&] {
                TTI_SFPSETCC(0, L1, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
                TT_SFPSTORE(L5, 0, kStay, at);
                TTI_SFPENCC(3, 0, 0, 10);
                TTI_SFPSETCC(0, L2, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
                TT_SFPSTORE(L5, 0, kStay, at + 2);
                TTI_SFPENCC(3, 0, 0, 10);
                if (tail < 16) {
                    TT_SFPSTORE(L5, 0, kStay, at + 16);
                    TT_SFPSTORE(L5, 0, kStay, at + 18);
                }
            },
            bands
        );
    }

    // The largest magnitude of each lane over the elements of tile 0, kept in L6 over
    // calls: a NaN of either sign stays the largest.
    inline void clear_largest() {
        TTI_SFPMOV(0, kZero, L6, 0);
    }

    // `rest`: only its first so many rows and columns count; 0: all.
    inline void largest(uint32_t rest) {
        const uint32_t part = rest & 3;  // rows of the last four
        uint32_t left = bands_of(rest);
        if (rest != 0) {
            fill_tail(0, rest, 0, left);
            const sfpi::vInt place = sfpi::vConstTileId;
            sfpi::l_reg[sfpi::LRegs::LReg3] = place;
            TTI_SFPSHFT(-4 & 0xFFF, L3, L3, 5);  // the lane's row of four
            load_bits(L4, 0u - part);
            TTI_SFPIADD(0, L4, L3, sfpi::SFPIADD_MOD1_CC_NONE);
        }
        each_band(
            [&] {
                --left;
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 4; ++i) {
                    TT_SFPLOAD(L0, 0, kStay, (i >> 1) * 16 + (i & 1) * 2);
                    TTI_SFPSETSGN(0, 0, 0, 1);  // the sign off
                    if (left == 0 && part != 0) {
                        TTI_SFPSETCC(0, L3, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
                        TTI_SFPMOV(0, kZero, L0, 0);
                        TTI_SFPENCC(3, 0, 0, 10);
                    }
                    TTI_SFPSWAP(0, L6, L0, 1);  // L6 the larger
                    TTI_SFPNOP;
                }
            },
            left
        );
    }

    // L0 = the largest of its eight lanes of a row, in all of them.
    inline void row_maximum() {
        TTI_SFPSHFT2(0, L0, L1, 3);
        TTI_SFPSWAP(0, L0, L1, 1);
        TTI_SFPSHFT2(0, L0, L1, 3);
        TTI_SFPSHFT2(0, L1, L1, 3);
        TTI_SFPSWAP(0, L0, L1, 1);
        TTI_SFPSHFT2(0, L0, L1, 3);
        TTI_SFPSHFT2(0, L1, L1, 3);
        TTI_SFPSHFT2(0, L1, L1, 3);
        TTI_SFPSHFT2(0, L1, L1, 3);
        TTI_SFPSWAP(0, L0, L1, 1);
    }

    // Row r of the first four of tile 0, column 0 = the largest L6 holds of rows r
    // mod 4; their largest is the largest of all.
    inline void keep_largest() {
        math::clear_dst_reg_addr();
        TTI_SFPMOV(0, L6, L0, 0);
        row_maximum();
        TTI_SFPSTORE(L0, 0, kStay, 0);
    }

    // Tile 0 = ones, tile 1 = kUnity.
    inline void constants() {
        load_const(L5, 1.0f);
        load_const(L7, kUnity);
        each_band([] {
            TTI_SFPSTORE(L5, 0, kStay, 0);
            TTI_SFPSTORE(L5, 0, kStay, 2);
            TTI_SFPSTORE(L5, 0, kStay, 16);
            TTI_SFPSTORE(L5, 0, kStay, 18);
            TTI_SFPSTORE(L7, 0, kStay, 64);
            TTI_SFPSTORE(L7, 0, kStay, 66);
            TTI_SFPSTORE(L7, 0, kStay, 80);
            TTI_SFPSTORE(L7, 0, kStay, 82);
        });
    }

    // Tile 1 = a state tile for rows whose sums, the same in every column, are in tile
    // 0: v at no shift, or 1e30 where the sum is 0; no lane moved.
    inline void state_of_sum() {
        load_const(L5, 7.7e-34f);  // 2^-110: a row that sees a key has 2^-64 or more
        load_const(L4, 1e30f);
        load_const(L3, kUnity);
        each_band([] {
            TTI_SFPLOAD(L0, 0, kStay, 0);
            TTI_SFPMOV(0, L5, L1, 0);
            TTI_SFPGT(0, L0, L1, 8);  // all ones where the sum is below
            TTI_SFPMOV(0, L1, L2, 0);
            TTI_SFPAND(0, L4, L2, 0);
            TTI_SFPNOT(0, L1, L7, 0);
            TTI_SFPAND(0, L3, L7, 0);
            TTI_SFPOR(0, L7, L2, 0);
            TTI_SFPSTORE(L2, 0, kStay, 64);
            TTI_SFPSTORE(L2, 0, kStay, 64 + 16);
            TTI_SFPSTORE(kZero, 0, kStay, 64 + 2);
            TTI_SFPSTORE(kZero, 0, kStay, 64 + 18);
        });
    }

    // A vector of a mask's at `at`: plus what lies `rise` past it, times L4, and at
    // least L5.
    template <uint32_t at>
    [[gnu::always_inline]] inline void lay_eight(uint32_t rise) {
        TTI_SFPLOAD(L0, 0, kStay, at);
        TT_SFPLOAD(L1, 0, kStay, rise + at);
        TTI_SFPMAD(L0, kOne, L1, L0, 0);
        TTI_SFPMUL(L0, L4, kZero, L0, 0);
        TTI_SFPMOV(0, L5, L1, 0);
        TTI_SFPSWAP(0, L1, L0, 9);  // L0 the larger
        TTI_SFPNOP;
        TTI_SFPSTORE(L0, 0, kStay, at);
    }

    // Tiles 0 .. count - 1, a mask's, as the scores take them: each plus tile `rise`,
    // times `per`, and at least -1e30. Of tile `rise` what flag_of() reads is left 0,
    // as a row's first state has it.
    inline void lay_mask(uint32_t count, uint32_t rise, uint32_t per) {
        load_bits(L4, per);
        TTI_SFPLOADI(L5, sfpi::SFPLOADI_MOD0_FLOATB, 0xF149);
#pragma GCC unroll 1
        for (uint32_t tile = 0; tile < count; ++tile) {
            math::set_dst_write_addr<
                DstTileShape::Tile32x32,
                UnpackDestination::SrcRegs>(tile);
            each_band([past = (rise - tile) * 64] {
                lay_eight<0>(past);
                lay_eight<2>(past);
                lay_eight<16>(past);
                lay_eight<18>(past);
            });
        }
        TTI_SFPLOADI(L0, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        TT_SFPSTORE(L0, 0, kStay, (rise - count + 1) * 64 + 18);
    }

    // The rows' v from the lanes' maxima m: 639 - m scale for the first keys; later
    // only where a power would be too large, else v stays.
    template <bool first>
    inline void move_state(uint32_t bands) {
        load_const(L7, kUnity);
        if constexpr (!first) {
            TTI_SFPMOV(0, kZero, L6, 0);  // the lanes that moved
            load_const(L5, kMoves);
        }
        each_band(
            [] {
                TTI_SFPLOAD(L0, 0, kStay, kState + 2);
                row_maximum();
                if constexpr (first) {
                    TTI_SFPMAD(L0, kFactor, L7, L1, 1);
                } else {
                    // as for the first keys, not by a difference: v may be 1e30
                    TTI_SFPLOAD(L1, 0, kStay, kState);
                    TTI_SFPMAD(L0, kFactor, L1, L4, 0);
                    TTI_SFPMAD(L0, kFactor, L7, L3, 1);
                    TTI_SFPGT(0, L5, L4, 8);
                    TTI_SFPOR(0, L4, L6, 0);
                    TTI_SFPAND(0, L4, L3, 0);
                    TTI_SFPNOT(0, L4, L4, 0);
                    TTI_SFPAND(0, L4, L1, 0);
                    TTI_SFPOR(0, L3, L1, 0);
                }
                TTI_SFPNOP;
                TTI_SFPSTORE(L1, 0, kStay, kState);
                TTI_SFPSTORE(L1, 0, kStay, kState + 16);
            },
            bands
        );
        if constexpr (!first) {  // 1.0 or 0 where moved() reads it
            TTI_SFPMOV(0, L6, L0, 0);
            TTI_SFPMOV(0, kZero, L1, 0);
            TTI_SFPMOV(0, kZero, L2, 0);
            TTI_SFPMOV(0, kZero, L3, 0);
            TTI_SFPTRANSP(0, 0, 0, 0);
            TTI_SFPOR(0, L1, L0, 0);
            TTI_SFPOR(0, L2, L0, 0);
            TTI_SFPOR(0, L3, L0, 0);
            TTI_SFPLOADI(L1, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F80);
            TTI_SFPAND(0, L1, L0, 0);
            TTI_SFPSTORE(L0, 0, kStay, kState + 18);
        }
    }

    // As free_tile, on the first `bands` fours of rows and at most 2^61, for few rows
    // and where v is too large to be exact: each vector's steps one after the other.
    __attribute__((noinline)) inline void plain_tile(
        uint32_t tile, uint32_t bands, bool fixed
    ) {
        math::clear_dst_reg_addr();
#pragma GCC unroll 1
        for (uint32_t i = 0; i < 2 * bands; ++i) {
            const uint32_t row = (i >> 3) * 32 + (i >> 1 & 3) * 4 + (i & 1) * 16;
            const uint32_t at = 64 * tile + row;
            if (!fixed) {
                TT_SFPLOAD(L7, 0, kStay, kState + row);
            }
            TT_SFPLOAD(L0, 0, kStay, at);
            TT_SFPLOAD(L3, 0, kStay, at + 2);
            constexpr uint32_t body = 20;
            if (i != 0) {
                TTI_REPLAY(0, body, 0, 0);
            } else {
                load_replay_buf<Exec>(0, body, [] {
                    TTI_SFPMAD(L0, kFactor, L7, L0, 0);
                    TTI_SFPMAD(L3, kFactor, L7, L3, 0);
                    TTI_SFPLOADI(L1, sfpi::SFPLOADI_MOD0_FLOATB, 0x442F);  // 700
                    TTI_SFPLOADI(L4, sfpi::SFPLOADI_MOD0_FLOATB, 0x442F);
                    TTI_SFPSWAP(0, L1, L0, 1);
                    TTI_SFPSWAP(0, L4, L3, 1);
                    TTI_SFPSWAP(0, L0, kFloor, 1);
                    TTI_SFPSWAP(0, L3, kFloor, 1);
                    TTI_SFPSHFT(9, L0, L0, 5);
                    TTI_SFPSHFT(9, L3, L3, 5);
                    TTI_SFPSETEXP(127, L0, L1, 1);
                    TTI_SFPSETEXP(127, L3, L4, 1);
                    TTI_SFPMUL(L1, L1, kZero, L2, 0);
                    TTI_SFPMUL(L4, L4, kZero, L5, 0);
                    TTI_SFPMAD(L2, kCube, kLinear, L2, 0);
                    TTI_SFPMAD(L5, kCube, kLinear, L5, 0);
                    TTI_SFPMAD(L2, L1, L6, L2, 0);
                    TTI_SFPMAD(L5, L4, L6, L5, 0);
                    TTI_SFPSETEXP(0, L2, L0, 2);
                    TTI_SFPSETEXP(0, L5, L3, 2);
                });
            }
            TT_SFPSTORE(L0, 0, kStay, at);
            TT_SFPSTORE(L3, 0, kStay, at + 2);
        }
    }

    // Four rows of power_body, 18 issued instructions. Their two vectors' chains
    // overlap: the second's ends at the start of the next four rows' turn.
    constexpr uint32_t kLoadA = 0 << 2 | 0, kLoadB = 1 << 2 | 3;  // macro, then LReg

    template <uint32_t t, bool fixed>
    inline void power_body() {
        constexpr uint32_t v = 64 * (3 - t) + 4;  // of the next four rows
        TTI_SFPSHFT(9, L0, L0, 5);
        TTI_SFPSETEXP(127, L0, L1, 1);
        if constexpr (fixed) {
            TTI_SFPNOP;  // v stays in L7: the steps keep their places
        } else {
            TTI_SFPLOAD(L7, 0, kStay, v);
        }
        TTI_SFPMUL(L1, L1, kZero, L2, 0);
        TTI_SFPSHFT(9, L3, L3, 5);
        TTI_SFPMAD(L2, kCube, kLinear, L2, 0);
        TTI_SFPSETEXP(127, L3, L4, 1);
        TTI_SFPMAD(L2, L1, L6, L2, 0);
        TTI_SFPMUL(L4, L4, kZero, L5, 0);
        TTI_SFPSETEXP(0, L2, L0, 2);
        TTI_SFPMAD(L5, kCube, kLinear, L5, 0);
        TTI_SFPSTORE(L0, 0, kStay, 0);
        TTI_SFPMAD(L5, L4, L6, L5, 0);
    }

    // Score tile t in place as 2^(s scale + v - 639), two vectors at a time, a load's
    // macro doing its multiply-add and floor. `fixed`: v is in L7, not in tile 3.
    template <uint32_t t, bool fixed>
    inline void free_tile() {
        if constexpr (!fixed) {
            TTI_SFPLOAD(L7, 0, kStay, 64 * (3 - t));
        }
        TT_SFPLOADMACRO(kLoadA, 0, kStay, 0);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TT_SFPLOADMACRO(kLoadB, 0, kStay, 2);
        TTI_SFPNOP;
        power_body<t, fixed>();
        // The address is four rows behind, and moves on with the second vector's load.
        // The last turn's load of v is past the tile and not used.
        load_replay_buf<Exec>(0, 18, [] {
            TT_SFPLOADMACRO(kLoadA, 0, kStay, 4);
            TTI_SFPSETEXP(0, L5, L3, 2);  // of the four rows before
            TTI_SFPSTORE(L3, 0, kStay, 2);
            TT_SFPLOADMACRO(kLoadB, 0, kNext, 6);
            TTI_SFPNOP;
            power_body<t, fixed>();
        });
#pragma GCC unroll 1
        for (uint32_t i = 2; i < 16; ++i) {
            TTI_REPLAY(0, 18, 0, 0);
        }
        TTI_SFPSETEXP(0, L5, L3, 2);
        TTI_SFPSTORE(L3, 0, kNext, 2);
    }

    // Tile `tile` of the `count` that hold a step's scores, made in turn, as powers:
    // free_tile's address walks through them. `bounded`: at most 2^61, where v is too
    // large to be exact; `fixed`: v is kUnity, not in tile 3.
    template <bool bounded, bool fixed = false>
    inline void power(uint32_t tile, uint32_t count, uint32_t bands = kBands) {
        load_const(L6, kC0);
        if constexpr (fixed) {
            load_const(L7, kUnity);
        }
        if (bounded || bands <= kBands / 2) {
            plain_tile(tile, bands, fixed);
            return;
        }
        if (tile == 0) {
            math::clear_dst_reg_addr();
            free_tile<0, fixed>();
        } else if (tile == 1) {
            free_tile<1, fixed>();
        } else {
            free_tile<2, fixed>();
        }
        if (tile + 1 == count) {
            math::clear_dst_reg_addr();
        }
    }

    template <bool bounded, bool fixed = false>
    inline void powers(uint32_t tiles, uint32_t bands = kBands) {
#pragma GCC unroll 1
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            power<bounded, fixed>(tile, tiles, bands);
        }
    }

    // Tile 0 = tile 1 times 2^(v - v before), v in tile 2, the one before in tile 3.
    inline void rescale(uint32_t bands) {
        each_band(
            [] {
                TTI_SFPLOAD(L1, 0, kStay, 128);
                TTI_SFPLOAD(L2, 0, kStay, kState);
                TTI_SFPMAD(L1, kOne, L2, L4, 2);
                TTI_SFPMOV(0, kZero, L3, 0);
                TTI_SFPGT(0, L4, L3, 8);  // where v moved: it only falls
                load_const(L5, kUnity);
                TTI_SFPMAD(L4, kOne, L5, L5, 0);
                TTI_SFPNOP;  // the swap's first cycle reads L5
                TTI_SFPSWAP(0, L5, kFloor, 1);
                TTI_SFPSHFT(9, L5, L5, 5);
                TTI_SFPSETEXP(127, L5, L2, 1);
                TTI_SFPMUL(L2, L2, kZero, L4, 0);
                TTI_SFPMAD(L4, kCube, kLinear, L4, 0);
                load_const(L0, kC0);
                TTI_SFPMAD(L4, L2, L0, L4, 0);
                TTI_SFPSETEXP(0, L4, L5, 2);
                TTI_SFPAND(0, L3, L5, 0);
                TTI_SFPLOADI(L7, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F80);
                TTI_SFPNOT(0, L3, L4, 0);
                TTI_SFPAND(0, L4, L7, 0);
                TTI_SFPOR(0, L5, L7, 0);
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t at = (i >> 1) * 16 + (i & 1) * 2;
                    TT_SFPLOAD(L1, 0, kStay, 64 + at);
                    TTI_SFPMUL(L1, L7, kZero, L0, 0);
                    TTI_SFPNOP;
                    TT_SFPSTORE(L0, 0, kStay, at);
                }
            },
            bands
        );
    }

    // `x` = 2^(x - 639), a floor under it; `y` and `z` are used.
    template <uint32_t x, uint32_t y, uint32_t z>
    [[gnu::always_inline]] inline void power_of() {
        TTI_SFPNOP;  // the swap's first cycle reads x
        TTI_SFPSWAP(0, x, kFloor, 1);
        TTI_SFPSHFT(9, x, x, 5);
        TTI_SFPSETEXP(127, x, y, 1);
        TTI_SFPMUL(y, y, kZero, z, 0);
        TTI_SFPMAD(z, kCube, kLinear, z, 0);
        TTI_SFPMAD(z, y, L6, z, 0);
        TTI_SFPSETEXP(0, z, x, 2);
    }

    // Tile 0 = the sum of tiles 0 and 1 at the smaller of their v, in tiles 2 and 3;
    // tile 2 = that v.
    inline void join(uint32_t bands) {
        load_const(L6, kC0);
        load_const(L7, kUnity);
        each_band(
            [] {
                TTI_SFPLOAD(L1, 0, kStay, 128);
                TTI_SFPLOAD(L2, 0, kStay, kState);
                TTI_SFPMOV(0, L1, L3, 0);
                TTI_SFPMOV(0, L2, L4, 0);
                TTI_SFPSWAP(0, L3, L4, 1);  // L4 the smaller
                TTI_SFPNOP;
                TTI_SFPMAD(L4, kOne, L1, L1, 2);  // each v's way down to it
                TTI_SFPMAD(L4, kOne, L2, L2, 2);
                TTI_SFPMAD(L1, kOne, L7, L1, 0);
                TTI_SFPMAD(L2, kOne, L7, L2, 0);
                TTI_SFPSTORE(L4, 0, kStay, 128);
                TTI_SFPSTORE(L4, 0, kStay, 128 + 16);
                power_of<L1, L3, L5>();
                power_of<L2, L3, L5>();
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t at = (i >> 1) * 16 + (i & 1) * 2;
                    TT_SFPLOAD(L3, 0, kStay, at);
                    TT_SFPLOAD(L5, 0, kStay, 64 + at);
                    TTI_SFPMUL(L3, L1, kZero, L3, 0);
                    TTI_SFPMAD(L5, L2, L3, L3, 0);
                    TTI_SFPNOP;
                    TT_SFPSTORE(L3, 0, kStay, at);
                }
            },
            bands
        );
    }

    // -1e30, in L5, at `at` in the lanes where `lane` + `more` is not negative.
    template <uint32_t lane>
    inline void hide_from(uint32_t at, int32_t more) {
        load_bits(L4, static_cast<uint32_t>(more));
        TTI_SFPMOV(0, lane, L2, 0);
        TTI_SFPIADD(0, L4, L2, sfpi::SFPIADD_MOD1_CC_GTE0);
        TT_SFPSTORE(L5, 0, kStay, at);
        TTI_SFPENCC(3, 0, 0, 10);
    }

    // -1e30 in tile `tile`'s columns before `head`, from `tail` on (0: none), and with
    // `later` past a row's own.
    __attribute__((noinline)) inline void hide(
        uint32_t tile, uint32_t head, uint32_t tail, bool later
    ) {
        constexpr uint32_t kLess = (
            sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE
        );
        math::clear_dst_reg_addr();
        {
            const sfpi::vInt place = sfpi::vConstTileId;  // 16 row + column, even
            sfpi::l_reg[sfpi::LRegs::LReg3] = place;
        }
        TTI_SFPSHFT(-4 & 0xFFF, L3, L6, 5);  // the lane's row of four
        load_bits(L4, 15);
        TTI_SFPAND(0, L4, L3, 0);       // its column
        TTI_SFPIADD(0, L3, L6, kLess);  // L6 = column - row
        TTI_SFPMOV(0, L3, L7, 0);
        TTI_SFPIADD(0, kZero, L7, kLess);  // L7 = - column
        load_const(L5, -1e30f);
#pragma GCC unroll 1
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t band = i >> 2, right = i >> 1 & 1, odd = i & 1;
            const uint32_t row = (band & 3) * 4 + (band >> 2) * 16;
            const uint32_t at = (
                64 * tile + (band >> 2) * 32 + (band & 3) * 4 + right * 16 + odd * 2
            );
            const int32_t column = right * 16 + odd;
            if (tail != 0) {
                hide_from<L3>(at, column - int32_t(tail));
            }
            if (later) {
                hide_from<L6>(at, column - int32_t(row) - 1);
            }
            if (head != 0) {
                hide_from<L7>(at, int32_t(head) - 1 - column);
            }
        }
    }

    // Tile t of divide(), four rows: times L7.
    template <uint32_t t>
    [[gnu::always_inline]] inline void times_shared() {
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t at = 64 * t + (i >> 1) * 16 + (i & 1) * 2;
            TT_SFPLOAD(L0, 0, kStay, at);
            TTI_SFPMUL(L0, L7, kZero, L0, 0);
            TT_SFPSTORE(L0, 0, kStay, at);
        }
    }

    // Tiles 0 .. tiles - 1 times `times` over tile 3, whose columns are all alike;
    // `masked`: 0 in rows that saw no key, their v in tile 2.
    inline void divide(uint32_t tiles, uint32_t times, bool masked, uint32_t bands) {
        load_bits(L6, times);
        load_const(L5, kUnseen);
        each_band(
            [&] {
                TTI_SFPLOAD(L7, 0, kStay, kState);
                TTI_SFPARECIP(0, L7, L1, 0);
                TTI_SFPMAD(L7, L1, kOne, L2, 1);
                TTI_SFPMAD(L1, L2, L1, L1, 0);
                TTI_SFPMAD(L7, L1, kOne, L2, 1);
                TTI_SFPMAD(L1, L2, L1, L7, 0);
                TTI_SFPMUL(L7, L6, kZero, L7, 0);
                if (masked) {
                    TTI_SFPLOAD(L3, 0, kStay, 128);
                    TTI_SFPMOV(0, L5, L4, 0);
                    TTI_SFPGT(0, L3, L4, 8);  // all ones where v is below
                    TTI_SFPAND(0, L4, L7, 0);
                }
                times_shared<0>();
                if (tiles > 1) {
                    times_shared<1>();
                }
                if (tiles > 2) {
                    times_shared<2>();
                }
            },
            bands
        );
    }

    // Tile 0 = ln2 (log2(sum of powers in tile 0) + 639 - v), v in tile 1; 1e30 in rows
    // that saw no key: their weights are then 0 in the gradients.
    inline void logarithms() {
        each_band([] {
            constexpr float series[] = {
                0.04392863f,
                -0.40947559f,
                1.61017755f,
                -3.52021884f,
                5.06975632f,
                -2.79415368f
            };
            TTI_SFPLOAD(L0, 0, kStay, 0);
            TTI_SFPLOAD(L7, 0, kStay, 64);
            TTI_SFPEXEXP(0, L0, L1, 1);  // with its bias of 127
            TTI_SFPCAST(L1, L1, 0);
            TTI_SFPSETEXP(127, L0, L2, 1);
            load_const(L5, series[0]);
#pragma GCC unroll 5
            for (uint32_t i = 1; i < 6; ++i) {
                load_const(L6, series[i]);
                TTI_SFPMAD(L5, L2, L6, L5, 0);
            }
            TTI_SFPMAD(L1, kOne, L5, L5, 0);
            load_const(L6, kUnity - 127);
            TTI_SFPMAD(L5, kOne, L6, L5, 0);
            TTI_SFPMAD(L5, kOne, L7, L5, 2);
            load_const(L6, 0.69314718f);
            TTI_SFPMUL(L5, L6, kZero, L5, 0);
            load_const(L6, kUnseen);
            TTI_SFPGT(0, L6, L7, 8);  // where v is above
            load_const(L6, 1e30f);
            TTI_SFPAND(0, L7, L6, 0);
            TTI_SFPNOT(0, L7, L7, 0);
            TTI_SFPAND(0, L7, L5, 0);
            TTI_SFPOR(0, L6, L5, 0);
            TTI_SFPSTORE(L5, 0, kStay, 0);
        });
    }

    // Zero at `at` in the lanes whose half of a word, low or high, is not below the
    // bound whose negative is in L4.
    template <uint32_t word, bool high>
    inline void zero_dropped(uint32_t at) {
        if constexpr (high) {
            TTI_SFPSHFT(-16 & 0xFFF, word, L2, 5);
        } else {
            TTI_SFPSHFT(16, word, L2, 5);
            TTI_SFPSHFT(-16 & 0xFFF, L2, L2, 5);
        }
        TTI_SFPIADD(0, L4, L2, sfpi::SFPIADD_MOD1_CC_GTE0);
        TT_SFPSTORE(kZero, 0, kStay, at);
        TTI_SFPENCC(3, 0, 0, 10);
    }

    // Tile `to` zeroed where dropout takes the weights, from number `first` on. A left
    // face's pair's counter decides it (low halves) and the pair 16 columns on (high).
    __attribute__((noinline)) inline void drop(
        uint32_t to, uint32_t first, const Weights& w
    ) {
        const uint32_t row_pairs = w.row_step / 2;
        {
            const sfpi::vInt place = sfpi::vConstTileId;  // 16 row + column, even
            sfpi::vInt pair = sfpi::shft(place & 14, -1);
            v_if((place & 16) != 0) {
                pair = pair + static_cast<int>(row_pairs);
            }
            v_endif;
            v_if((place & 32) != 0) {
                pair = pair + static_cast<int>(2 * row_pairs);
            }
            v_endif;
            sfpi::l_reg[sfpi::LRegs::LReg3] = pair;
        }
        load_bits(L4, 0 - w.below);
        load_bits(L5, w.key[0]);
        load_bits(L6, w.key[1]);
        load_bits(L7, third_key(w.key[0], w.key[1]));
#pragma GCC unroll 1
        for (uint32_t band = 0; band < 8; ++band) {  // four rows of a left face each
            const uint32_t row = (band & 3) * 4 + (band >> 2) * 16;
            const uint32_t pair = first / 2 + row * row_pairs;
            load_bits(L0, pair + w.counter[0]);
            TTI_SFPIADD(0, L3, L0, kSame);
            load_bits(L1, w.counter[1]);
            threefry<L5>();
            const uint32_t at = 64 * to + (band >> 2) * 32 + (band & 3) * 4;
            zero_dropped<L0, false>(at);
            zero_dropped<L1, false>(at + 2);
            zero_dropped<L0, true>(at + 16);
            zero_dropped<L1, true>(at + 18);
        }
    }

    // ---- the gradients ----

    // `bits`, an fp32, in every element of tile 2.
    inline void fill_kept(uint32_t bits) {
        load_bits(L0, bits);
        each_band([] {
            TTI_SFPSTORE(L0, 0, kStay, 128);
            TTI_SFPSTORE(L0, 0, kStay, 130);
            TTI_SFPSTORE(L0, 0, kStay, 144);
            TTI_SFPSTORE(L0, 0, kStay, 146);
        });
    }

    // Tile 2 += tile 0 times tile 1, over the columns of each half face; the first time
    // =, as these loads see what Dst held before.
    template <bool first>
    inline void add_dots() {
        each_band([] {
            if constexpr (first) {
                TTI_SFPMOV(0, kZero, L0, 0);
            } else {
                TTI_SFPLOAD(L0, 0, kStay, 128);
            }
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t at = (i >> 1) * 16 + (i & 1) * 2;
                TT_SFPLOAD(L1, 0, kStay, at);
                TT_SFPLOAD(L2, 0, kStay, 64 + at);
                TTI_SFPMAD(L1, L2, L0, L0, 0);
            }
            TTI_SFPNOP;
            TTI_SFPSTORE(L0, 0, kStay, 128);
        });
    }

    // Tile 3, rows' logarithms in one column among -1e30s, made their state: v = 639 -
    // log2(e) of it in the even columns, tile 2's sum in the left odd ones.
    inline void set_rows() {
        each_band([] {
            TTI_SFPLOAD(L0, 0, kStay, 128);
#pragma GCC unroll 3
            for (uint32_t turns = 1; turns < 8; turns *= 2) {
                TTI_SFPSHFT2(0, L0, L1, 3);
                TTI_SFPNOP;
#pragma GCC unroll 3
                for (uint32_t i = 1; i < turns; ++i) {
                    TTI_SFPSHFT2(0, L1, L1, 3);
                    TTI_SFPNOP;
                }
                TTI_SFPMAD(L0, kOne, L1, L0, 0);
                TTI_SFPNOP;
            }
            TTI_SFPMOV(0, L0, L4, 0);
            TTI_SFPLOAD(L0, 0, kStay, kState);
            row_maximum();
            load_const(L5, 1.44269504f);
            load_const(L7, kUnity);
            TTI_SFPMAD(L0, L5, L7, L2, 1);
            TTI_SFPNOP;
            TTI_SFPSTORE(L2, 0, kStay, kState);
            TTI_SFPSTORE(L2, 0, kStay, kState + 16);
            TTI_SFPSTORE(L4, 0, kStay, kState + 2);
        });
    }

    // Tiles 0 .. count - 1 of Dst, bf16's values, cut to 7 significant bits toward 0:
    // what HiFi2 takes of a matmul's left operand.
    inline void cut_left(uint32_t count) {
        load_bits(L4, 0xFFFE0000);
        for (uint32_t tile = 0; tile < count; ++tile) {
            each_band([tile] {
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t at = tile * 64 + (i >> 1) * 16 + (i & 1) * 2;
                    TT_SFPLOAD(L0, 0, kStay, at);
                    TTI_SFPAND(0, L4, L0, 0);
                    TT_SFPSTORE(L0, 0, kStay, at);
                }
            });
        }
    }

    // Tile 0 = scale (tile 0 + tile 1 times tile 2), whose columns are all alike.
    inline void add_shares(uint32_t scale) {
        load_bits(L6, scale);
        each_band([] {
            TTI_SFPLOAD(L7, 0, kStay, 128);
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t at = (i >> 1) * 16 + (i & 1) * 2;
                TT_SFPLOAD(L0, 0, kStay, at);
                TT_SFPLOAD(L1, 0, kStay, 64 + at);
                TTI_SFPMAD(L1, L7, L0, L0, 0);
                TTI_SFPMUL(L0, L6, kZero, L0, 0);
                TTI_SFPNOP;
                TT_SFPSTORE(L0, 0, kStay, at);
            }
        });
    }

    // The state's m less tile 0, whose columns are all alike.
    inline void move_mean() {
        each_band([] {
            TTI_SFPLOAD(L0, 0, kStay, kState + 2);
            TTI_SFPLOAD(L1, 0, kStay, 0);
            TTI_SFPMAD(L0, kOne, L1, L0, 2);
            TTI_SFPNOP;
            TTI_SFPSTORE(L0, 0, kStay, kState + 2);
        });
    }

    // Tile 1 = scale times tile 0 times (tile 1 - m), m in the state's left odd
    // columns; `drops`: tile 1 times tile 2 before, tile 0 times it after.
    template <bool drops>
    inline void differences(uint32_t scale) {
        load_bits(L6, scale);
        each_band([] {
            TTI_SFPLOAD(L7, 0, kStay, kState + 2);
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t at = (i >> 1) * 16 + (i & 1) * 2;
                TT_SFPLOAD(L0, 0, kStay, at);
                TT_SFPLOAD(L1, 0, kStay, 64 + at);
                if constexpr (drops) {
                    TT_SFPLOAD(L2, 0, kStay, 128 + at);
                    TTI_SFPMAD(L1, L2, L7, L1, 2);
                    TTI_SFPMUL(L0, L2, kZero, L2, 0);
                } else {
                    TTI_SFPMAD(L1, kOne, L7, L1, 2);
                }
                TTI_SFPMUL(L0, L6, kZero, L0, 0);
                TTI_SFPMUL(L0, L1, kZero, L0, 0);
                if constexpr (drops) {
                    TT_SFPSTORE(L2, 0, kStay, at);
                } else {
                    TTI_SFPNOP;
                }
                TT_SFPSTORE(L0, 0, kStay, 64 + at);
            }
        });
    }

}  // namespace nn::vec

#endif
