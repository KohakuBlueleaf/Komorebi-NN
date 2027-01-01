// Compute's part of a triangular system: one row after the other, the multiples of the
// rows already solved taken off it. The vector unit has a row of four tiles in four
// vectors; math's CPU reads the factors in L1 and gives each as an immediate. The
// multiples are added up before they meet B, which is mostly larger: so fewer bits are
// lost.
#pragma once

#include <stdint.h>

#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "../map/short.hpp"
#include "solve.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_MATH)
    namespace solving {

        constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
        constexpr uint32_t kTile = kVectors * kRows;  // rows of a register
        constexpr uint32_t kNextBand = ADDR_MOD_5;
        // Vectors 0 to 3: what is taken off the row at hand, a tile each.
        constexpr uint32_t kSolved = 4, kFactor = 5;
        // Where a band of four rows has its four vectors: as unpack brings a tile,
        // columns; turned, rows.
        constexpr uint32_t kPlaces[4] = {0, 2, 16, 18};
        constexpr uint32_t kSteps = 2 * kSolveColumns;  // recorded, for a factor

        // The first register's face with row `row`, and the row's place in it.
        constexpr uint32_t face_of(uint32_t row) {
            return (row >> 5) * kSolveColumns * kTile + (row & 16) * 2;
        }

        constexpr uint32_t place_of(uint32_t row) {
            return face_of(row) + (row & 12) + kPlaces[row & 3];
        }

        // Every band of the tiles: four vectors of columns become four rows, and back.
        __attribute__((noinline)) void turn(uint32_t tall, uint32_t columns) {
            for (uint32_t i = 0; i < tall * columns; ++i) {
                _llk_math_eltwise_sfpu_start_(
                    i / columns * kSolveColumns + i % columns
                );
#pragma GCC unroll 1
                for (uint32_t band = 0; band < 8; ++band) {
                    TTI_SFPLOAD(0, kFp32, ADDR_MOD_7, kPlaces[0]);
                    TTI_SFPLOAD(1, kFp32, ADDR_MOD_7, kPlaces[1]);
                    TTI_SFPLOAD(2, kFp32, ADDR_MOD_7, kPlaces[2]);
                    TTI_SFPLOAD(3, kFp32, ADDR_MOD_7, kPlaces[3]);
                    TTI_SFPTRANSP(0, 0, 0, 0);
                    TTI_SFPSTORE(0, kFp32, ADDR_MOD_7, kPlaces[0]);
                    TTI_SFPSTORE(1, kFp32, ADDR_MOD_7, kPlaces[1]);
                    TTI_SFPSTORE(2, kFp32, ADDR_MOD_7, kPlaces[2]);
                    TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, kPlaces[3]);
                    TTI_INCRWC(0, 4, 0, 0);
                    if (band == 3) {  // to the lower faces
                        TTI_INCRWC(0, 8, 0, 0);
                        TTI_INCRWC(0, 8, 0, 0);
                    }
                }
                math::clear_dst_reg_addr();
            }
        }

        // kFactor times row `place` of the band at the counter, taken off.
        template <uint32_t place>
        [[gnu::always_inline]] inline void less() {
            constexpr uint32_t at = kPlaces[place];
            constexpr uint32_t last = place == 3 ? kNextBand : ADDR_MOD_7;
            TTI_SFPLOAD(kSolved, kFp32, ADDR_MOD_7, at);
            TTI_SFPMAD(kSolved, kFactor, 0, 0, 1);
            TTI_SFPLOAD(kSolved, kFp32, ADDR_MOD_7, at + kTile);
            TTI_SFPMAD(kSolved, kFactor, 1, 1, 1);
            TTI_SFPLOAD(kSolved, kFp32, ADDR_MOD_7, at + 2 * kTile);
            TTI_SFPMAD(kSolved, kFactor, 2, 2, 1);
            TTI_SFPLOAD(kSolved, kFp32, last, at + 3 * kTile);
            TTI_SFPMAD(kSolved, kFactor, 3, 3, 1);
        }

        inline void record() {
            addr_mod_t{
                .srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}
            }.set(kNextBand);
            TTI_REPLAY(0, 4 * kSteps, 0, 1);
            less<0>();
            less<1>();
            less<2>();
            less<3>();
        }

        // A factor to the vector unit, and the steps with the band's row `place`. This is
        // what takes the time: the vector unit needs 10 cycles for it, and so many
        // instructions of this CPU are soon more than that.
        template <uint32_t place>
        [[gnu::always_inline]] inline void take_off(uint32_t bits) {
            constexpr uint32_t kUpper = (
                TT_OP_SFPLOADI(kFactor, sfpi::SFPLOADI_MOD0_UPPER, 0)
            );
            constexpr uint32_t kLower = (
                TT_OP_SFPLOADI(kFactor, sfpi::SFPLOADI_MOD0_LOWER, 0)
            );
            uint32_t lower;  // kLower | bits & 0xFFFF
            asm("pack %0, %1, %2" : "=r"(lower) : "r"(bits), "r"(kLower >> 16));
            ckernel::instrn_buffer[0] = kUpper + (bits >> 16);
            ckernel::instrn_buffer[0] = lower;
            ckernel::instrn_buffer[0] = TT_OP_REPLAY(place * kSteps, kSteps, 0, 0);
        }

        // Of a band rows `first` to `end` - 1; the factor of its first row at `from`, the
        // next `step` words behind. All four are loaded: one alone is waited for.
        template <uint32_t step>
        [[gnu::always_inline]] inline void take_off_some(
            const uint32_t* from, uint32_t first, uint32_t end
        ) {
            const uint32_t a = from[0], b = from[step];
            const uint32_t c = from[2 * step], d = from[3 * step];
            if (first == 0) {
                take_off<0>(a);
            }
            if (first <= 1 && end > 1) {
                take_off<1>(b);
            }
            if (first <= 2 && end > 2) {
                take_off<2>(c);
            }
            if (end > 3) {
                take_off<3>(d);
            }
        }

        // 16 rows: the instruction that leads to them in Dst, and how far behind a row's
        // first factor those for them lie, in words.
        struct Face {
            uint32_t base, factors;
        };

        // What is taken off a row: the multiples of rows `k` to `end` - 1, whose first
        // factors are at `own`. Alone, so that all it needs stays in registers.
        template <uint32_t step>
        __attribute__((noinline)) void take_off_rows(
            const uint32_t* own, const Face* face, uint32_t k, uint32_t end
        ) {
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 0, 0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 2, 0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 3, 0);
            if (k >= end) {
                return;
            }
            face += k >> 4;
            end -= k & ~15u;  // from here on both are counted from the face
            k &= 15;
            for (;; ++face) {
                ckernel::instrn_buffer[0] = face->base;
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                const uint32_t* from = own + face->factors;
                const uint32_t stop = end < 16 ? end : 16;
                if (k != 0) {  // the first one, of rows from the last on
                    const uint32_t band = k & 12;
                    TT_INCRWC(0, band, 0, 0);
                    from += band * step;
                    if (k != band) {
                        take_off_some<step>(from, k - band, stop - band);
                        from += 4 * step;
                        k = band + 4;
                    }
                }
#pragma GCC unroll 0
                for (; k + 4 <= stop; k += 4, from += 4 * step) {
                    const uint32_t a = from[0], b = from[step];
                    const uint32_t c = from[2 * step], d = from[3 * step];
                    take_off<0>(a);
                    take_off<1>(b);
                    take_off<2>(c);
                    take_off<3>(d);
                }
                if (k < stop) {
                    take_off_some<step>(from, 0, stop - k);
                }
                if (end <= 16) {
                    return;
                }
                end -= 16;
                k = 0;
            }
        }

        // 1 / x to nearest, of an fp32's bits, by long division, eight bits a step: this
        // CPU has no floats. Of a subnormal inf, and a subnormal result is 0.
        inline uint32_t reciprocal(uint32_t x) {
            const uint32_t sign = x & 0x80000000, e = x >> 23 & 0xFF;
            const uint32_t rest = x & 0x7FFFFF, m = rest | 0x800000;
            if (e == 0) {
                return sign | 0x7F800000;
            }
            if (e == 255) {
                return rest ? 0x7FC00000 : sign;
            }
            uint32_t left = 0x800000, q = 0;
#pragma GCC unroll 3
            for (uint32_t i = 0; i < 3; ++i) {
                left *= 256;
                const uint32_t some = left / m;
                left -= some * m;
                q = q * 256 + some;
            }
            q += 2 * left >= m;
            // q is 2^23 to 2^24, the latter of a power of two: its upper bit adds to e
            const int32_t y = (252 - static_cast<int32_t>(e)) * 0x800000 + q;
            return sign | (y < 0x800000 ? 0 : y);
        }

        // Where in tiles, by rows, the word of row `row` and column 0 lies, and what
        // column `column` is behind it; `tall` tiles a side.
        constexpr uint32_t row_at(uint32_t row, uint32_t tall) {
            return (row >> 5) * tall * 1024 + (row >> 4 & 1) * 512 + (row & 15) * 16;
        }

        constexpr uint32_t column_at(uint32_t column) {
            return (column >> 5) * 1024 + (column >> 4 & 1) * 256 + (column & 15);
        }

        // B's row at the counter, of tile `tile`.
        template <uint32_t tile>
        [[gnu::always_inline]] inline void plus() {
            TTI_SFPLOAD(kSolved, kFp32, ADDR_MOD_7, tile * kTile);
            TTI_SFPMAD(kSolved, p_sfpu::LCONST_1, tile, tile, 0);
        }

        template <bool turned>
        __attribute__((noinline)) void solve(const TileSolve& block, uint32_t at) {
            set_l1_data_cache<true>();  // it is off elsewhere
            invalidate_l1_cache();
            const TileSolve p = block;  // in registers
            const uint32_t tall = p.tall();
            Face faces[kSolveMost / 16];
#pragma GCC unroll 0
            for (uint32_t i = 0; i < kSolveMost / 16; ++i) {
                faces[i] = {
                    TT_OP_SETC16(
                        DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, face_of(16 * i)
                    ),
                    turned ? row_at(16 * i, tall) : column_at(16 * i)
                };
            }
            const auto* const factors = reinterpret_cast<const uint32_t*>(at);
#pragma GCC unroll 0
            for (uint32_t turn = 0; turn < p.rows; ++turn) {
                const uint32_t i = p.backwards ? p.rows - 1 - turn : turn;
                const uint32_t* const own = (
                    factors + (turned ? column_at(i) : row_at(i, tall))
                );
                take_off_rows<turned ? 16 : 1>(
                    own, faces, p.backwards ? i + 1 : 0, p.backwards ? p.rows : i
                );
                TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, place_of(i));
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                plus<0>();
                plus<1>();
                plus<2>();
                plus<3>();
                if (!p.unit) {
                    const uint32_t other = turned ? row_at(i, tall) : column_at(i);
                    load_value(kFactor, reciprocal(own[other]));
                    TTI_SFPMAD(0, kFactor, p_sfpu::LCONST_0, 0, 0);
                    TTI_SFPMAD(1, kFactor, p_sfpu::LCONST_0, 1, 0);
                    TTI_SFPMAD(2, kFactor, p_sfpu::LCONST_0, 2, 0);
                    TTI_SFPMAD(3, kFactor, p_sfpu::LCONST_0, 3, 0);
                }
                TTI_SFPNOP;
                TTI_SFPSTORE(0, kFp32, ADDR_MOD_7, 0);
                TTI_SFPSTORE(1, kFp32, ADDR_MOD_7, kTile);
                TTI_SFPSTORE(2, kFp32, ADDR_MOD_7, 2 * kTile);
                TTI_SFPSTORE(3, kFp32, ADDR_MOD_7, 3 * kTile);
            }
            set_l1_data_cache<false>();
        }

    }  // namespace solving
#endif

    class SolveCompute : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;

    public:
        explicit SolveCompute(const TileSolve& p) : p_(p) {
#if defined(TRISC_MATH)
            math::_configure_preserve_zero_flag_state_();  // NaN and -0 pass
            TTI_SFPENCC(3, 0, 0, 10);                      // every lane
            solving::record();
#endif
        }

        bool run(km::Compute& compute, const SolvePart& part, uint32_t done) {
            const uint32_t tiles = part.tall * part.columns;
            const auto place = [&](uint32_t i) {  // the register of tile i
                return i / part.columns * kSolveColumns + i % part.columns;
            };
#if defined(TRISC_UNPACK)
            for (uint32_t i = 0; i < tiles; ++i) {
                bring(part.values + i * 4096, true);
            }
#elif defined(TRISC_MATH)
            _llk_math_wait_for_dest_available_<kSync>();
            for (uint32_t i = 0; i < tiles; ++i) {
                brought(place(i), true);
            }
            solving::turn(part.tall, part.columns);
            p_.turned ? solving::solve<true>(p_, part.factors)
                      : solving::solve<false>(p_, part.factors);
            solving::turn(part.tall, part.columns);
            _llk_math_dest_section_done_<kSync, true>();
#elif defined(TRISC_PACK)
            _llk_packer_wait_for_math_done_();
            for (uint32_t i = 0; i < tiles; ++i) {
                pack_page(place(i), part.values + i * 4096, true);
            }
            _llk_pack_dest_section_done_<kSync, true>();
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            ckernel::tensix_sync();
            return give(compute, done, reinterpret_cast<uint32_t>(&part));
#endif
            return true;
        }

        // The registers as the next handler has them.
        void finish() {
            MATH((math::_configure_default_zero_flag_state_()));
            leave();
        }

    private:
        const TileSolve& p_;
    };

    inline void solve(km::Compute& compute, uint32_t work, uint32_t done) {
        NN_PART();
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        SolveCompute parts(*reinterpret_cast<const TileSolve*>(arena));
        while (take(compute, work, word) && word != kEnd) {
            invalidate_l1_cache();
            if (!parts.run(compute, *reinterpret_cast<const SolvePart*>(word), done)) {
                break;
            }
        }
        parts.finish();
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
