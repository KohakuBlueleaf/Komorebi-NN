// The vector unit's part of a window's largest: a tap's tile into the largest so far.
// The low half of a register, empty in a bf16, holds which tap it was.
#pragma once

#include <stdint.h>

#include "../map/short.hpp"

#if defined(TRISC_MATH)

namespace nn {

    namespace largest {
        // Vectors that a tap or an end holds for all lanes.
        constexpr uint32_t kFirst = 3, kLow = 4, kNan = 5, kLastNan = 6, kMinusInf = 7;
        constexpr uint32_t kTile = 64;          // rows, as addresses
        constexpr uint32_t kLeastNan = 0x7F81;  // of a bf16, without its sign

        // Loads and stores of bits: as a float a denormal would come out as 0.
        constexpr uint32_t kBits = sfpi::SFPLOAD_MOD0_FMT_INT32;

        // `body` for each vector of a tile, instructions that the CPU issues.
        template <typename Body>
        inline __attribute__((always_inline)) void each(Body body) {
#pragma GCC unroll 1
            for (uint32_t i = 0; i < kVectors; ++i) {
                body();
                TTI_INCRWC(0, kRows, 0, 0);
            }
            ckernel::math::clear_dst_reg_addr();
        }

        inline void begin() {
            TTI_SFPENCC(3, 0, 0, 10);  // every lane
            load_value(kNan, 0u - (kLeastNan << 16));
        }

        // Tile 1 into tile 0, or as the first of them there: numbers in the order of
        // their bits, a NaN of either sign above all.
        template <bool kBegins>
        inline void take_values() {
            each([]() __attribute__((always_inline)) {
                TTI_SFPLOAD(0, kBits, ADDR_MOD_7, kTile);
                TTI_SFPSETSGN(0, 0, 1, 1);   // 1 = |x|
                TTI_SFPIADD(0, kNan, 1, 8);  // where that is a NaN
                TTI_SFPSETSGN(0, 0, 0, 1);
                TTI_SFPENCC(0, 0, 0, 0);
                if constexpr (kBegins) {
                    TTI_SFPSTORE(0, kBits, ADDR_MOD_7, 0);
                } else {
                    TTI_SFPLOAD(2, kBits, ADDR_MOD_7, 0);
                    TTI_SFPSWAP(0, 2, 0, 1);  // 2 = the larger
                    TTI_SFPNOP;
                    TTI_SFPSTORE(2, kBits, ADDR_MOD_7, 0);
                }
            });
        }

        // The same with `offset`, what the tap adds to a place, in the low half, so
        // that of equal numbers the first wins, and of NaN the last.
        template <bool kBegins>
        inline void take_places(uint32_t offset) {
            load_value(kFirst, 0xFFFF - offset);
            load_value(kLastNan, 0x7FFF0000 | offset);
            each([]() __attribute__((always_inline)) {
                TTI_SFPLOAD(0, kBits, ADDR_MOD_7, kTile);
                TTI_SFPOR(0, kFirst, 0, 0);
                TTI_SFPSETCC(0, 0, 0, 0);  // below 0 a smaller size is more
                TTI_SFPXOR(0, kLow, 0, 0);
                TTI_SFPENCC(0, 0, 0, 0);
                TTI_SFPSETSGN(0, 0, 1, 1);
                TTI_SFPIADD(0, kNan, 1, 8);
                TTI_SFPMOV(0, kLastNan, 0, 0);
                TTI_SFPENCC(0, 0, 0, 0);
                if constexpr (kBegins) {
                    TTI_SFPSTORE(0, kBits, ADDR_MOD_7, 0);
                } else {
                    TTI_SFPLOAD(2, kBits, ADDR_MOD_7, 0);
                    TTI_SFPSWAP(0, 2, 0, 1);
                    TTI_SFPNOP;
                    TTI_SFPSTORE(2, kBits, ADDR_MOD_7, 0);
                }
            });
        }

        inline void begin_places() {
            load_value(kLow, 0xFFFF);
        }

        // Tile 0 into its values, tile 1 into places: `place`, the tap's and tile 2's.
        // kEdges: -inf alone, with taps outside, has tile 3's, the first inside.
        template <bool kEdges>
        inline void end_places(int32_t place) {
            load_value(kLastNan, place);
            load_value(kMinusInf, 0xFF800000);
            each([]() __attribute__((always_inline)) {
                TTI_SFPLOAD(0, kBits, ADDR_MOD_7, 0);
                TTI_SFPMOV(0, 0, 1, 0);
                TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0);
                TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_UPPER, 0);
                TTI_SFPSTORE(0, kBits, ADDR_MOD_7, 0);
                TTI_SFPSETCC(0, 0, 0, 4);  // from 0 on, NaN too
                TTI_SFPXOR(0, kLow, 1, 0);
                TTI_SFPENCC(0, 0, 0, 0);
                TTI_SFPSETSGN(0, 0, 2, 1);
                TTI_SFPIADD(0, kNan, 2, 8);  // NaN: as it was
                TTI_SFPXOR(0, kLow, 1, 0);
                TTI_SFPENCC(0, 0, 0, 0);
                TTI_SFPLOAD(2, kBits, ADDR_MOD_7, 2 * kTile);
                TTI_SFPSHFT(-16 & 0xFFF, 0, 2, 1);
                TTI_SFPIADD(0, 2, 1, 4);
                if constexpr (kEdges) {
                    TTI_SFPLOAD(2, kBits, ADDR_MOD_7, 3 * kTile);
                    TTI_SFPSHFT(-16 & 0xFFF, 0, 2, 1);
                    TTI_SFPXOR(0, kMinusInf, 0, 0);
                    TTI_SFPSETCC(0, 0, 0, 6);
                    TTI_SFPMOV(0, 2, 1, 0);
                    TTI_SFPENCC(0, 0, 0, 0);
                }
                TTI_SFPIADD(0, kLastNan, 1, 4);
                TTI_SFPSTORE(1, kBits, ADDR_MOD_7, kTile);
            });
        }
    }  // namespace largest

}  // namespace nn

#endif
