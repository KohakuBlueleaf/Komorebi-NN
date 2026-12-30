// Compute's part of a topk over tiles: the vector unit sorts each tile, merges it into
// the best so far, kept in Dst, and at a line's end parts values from places.
#pragma once

#include <stdint.h>

#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "../map/short.hpp"
#include "best_tiles.h"

#if defined(COMPILE_FOR_TRISC)

#if defined(TRISC_MATH)
#include "llk_math_transpose_dest.h"
#elif defined(TRISC_PACK)
#include <riscv_vector.h>
#endif

namespace nn {

    // Dst: the best so far in its first two tiles, then the tile to sort. At a line's
    // end its values and its places, a row of each for each row of the line.
    constexpr uint32_t kNewTile = 2, kValuesTile = 2, kPlacesTile = 4;

#if defined(TRISC_MATH)
    // Eight vectors hold 32 elements of 8 rows, as four rows of lanes each. Element i
    // of what is sorted lies in vector i & 7, lanes' row i >> 3.
    namespace network {

        constexpr uint32_t kBase = 11;   // what a word is more by than its lane's part
        constexpr uint32_t kLanes = 15;  // 2 i in lane i
        constexpr uint32_t kNew = kNewTile * 64;
        constexpr uint32_t kInt32 = 3;  // SFPCAST: sign and magnitude to two's, and back
        constexpr uint32_t kPlain = sfpi::SFPIADD_MOD1_CC_NONE;

        constexpr uint32_t kAll = 1;       // `low` gets the less in all lanes
        constexpr uint32_t kByHalves = 2;  // in the lanes' rows 0 and 1, else the more
        constexpr uint32_t kByTurns = 3;   // in 0 and 2

        // The row of Dst of vector i of a tile's quarter.
        constexpr uint32_t row_of(uint32_t i) {
            return (i & 3) * 4 + (i >> 2) * 32;
        }

        template <uint32_t low, uint32_t high, uint32_t mode = kAll>
        [[gnu::always_inline]] inline void order() {
            TTI_SFPSWAP(0, high, low, mode);
        }

        template <uint32_t vector, uint32_t row>
        [[gnu::always_inline]] inline void load() {
            TTI_SFPLOAD(vector, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, row);
        }

        // As it is: stored as an fp32, a word of the value 0 would lose its place.
        template <uint32_t vector, uint32_t row>
        [[gnu::always_inline]] inline void store() {
            TTI_SFPSTORE(vector, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, row);
        }

        template <uint32_t from>
        [[gnu::always_inline]] inline void load_all() {
            load<0, from + row_of(0)>();
            load<1, from + row_of(1)>();
            load<2, from + row_of(2)>();
            load<3, from + row_of(3)>();
            load<4, from + row_of(4)>();
            load<5, from + row_of(5)>();
            load<6, from + row_of(6)>();
            load<7, from + row_of(7)>();
        }

        template <uint32_t to>
        [[gnu::always_inline]] inline void store_all() {
            store<0, to + row_of(0)>();
            store<1, to + row_of(1)>();
            store<2, to + row_of(2)>();
            store<3, to + row_of(3)>();
            store<4, to + row_of(4)>();
            store<5, to + row_of(5)>();
            store<6, to + row_of(6)>();
            store<7, to + row_of(7)>();
        }

        // Two vectors in order; `down`: the more goes to the first.
        template <bool down, uint32_t a, uint32_t b, uint32_t mode>
        [[gnu::always_inline]] inline void place() {
            if constexpr (down) {
                order<b, a, mode>();
            } else {
                order<a, b, mode>();
            }
        }

        // Vectors two apart, then neighbours, in both fours.
        template <bool down, uint32_t mode>
        [[gnu::always_inline]] inline void order_fours() {
            place<down, 0, 2, mode>();
            place<down, 1, 3, mode>();
            place<down, 4, 6, mode>();
            place<down, 5, 7, mode>();
            place<down, 0, 1, mode>();
            place<down, 2, 3, mode>();
            place<down, 4, 5, mode>();
            place<down, 6, 7, mode>();
        }

        // The fours with each other, and then each.
        template <bool down, uint32_t mode>
        [[gnu::always_inline]] inline void order_eights() {
            place<down, 0, 4, mode>();
            place<down, 1, 5, mode>();
            place<down, 2, 6, mode>();
            place<down, 3, 7, mode>();
            order_fours<down, mode>();
        }

        // 32 elements that go up and then down, or down and then up, in order.
        template <bool down>
        [[gnu::always_inline]] inline void merge() {
            TTI_SFPTRANSP(0, 0, 0, 0);
            order_fours<down, kAll>();
            TTI_SFPTRANSP(0, 0, 0, 0);
            order_eights<down, kAll>();
        }

        // Any 32 elements, the worst first.
        [[gnu::always_inline]] inline void sort_down() {
            // twos, up and down in turns
            order<0, 1>();
            order<3, 2>();
            order<4, 5>();
            order<7, 6>();
            // fours
            order<0, 2>();
            order<1, 3>();
            order<6, 4>();
            order<7, 5>();
            order<0, 1>();
            order<2, 3>();
            order<5, 4>();
            order<7, 6>();
            // eights, a lanes' row each
            order_eights<false, kByTurns>();
            // sixteens
            TTI_SFPTRANSP(0, 0, 0, 0);
            order<0, 1>();
            order<3, 2>();
            order<4, 5>();
            order<7, 6>();
            TTI_SFPTRANSP(0, 0, 0, 0);
            order_eights<false, kByHalves>();
            merge<true>();
        }

        // Vector i of the new tile's quarter, made of values and places: 1 is added to
        // a value's bits, or a -0 would be the least number there is.
        template <bool largest, uint32_t i>
        [[gnu::always_inline]] inline void make_word() {
            load<i, kNew + row_of(i)>();
            TTI_SFPIADD(1, i, i, kPlain | sfpi::SFPIADD_MOD1_ARG_IMM);
            TTI_SFPCAST(i, i, kInt32);
            TTI_SFPIADD(
                0,
                kLanes,
                i,
                kPlain |
                    (
                        largest
                            ? sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST
                            : sfpi::SFPIADD_MOD1_ARG_LREG_DST
                    )
            );
            TTI_SFPIADD(0, kBase, i, kPlain);
            if constexpr (i != 0) {
                TTI_SFPIADD(64 * i, i, i, kPlain | sfpi::SFPIADD_MOD1_ARG_IMM);
            }
            TTI_SFPCAST(i, i, kInt32);
        }

        // Vector i gets the better of itself and of the tile's at `best`; `spare` the
        // other, which goes to the tile at `worse` where it is `kept`.
        template <uint32_t i, uint32_t spare, uint32_t best, bool kept, uint32_t worse>
        [[gnu::always_inline]] inline void keep_better() {
            load<spare, best + row_of(i)>();
            order<i, spare>();
            if constexpr (kept) {
                store<spare, worse + row_of(i)>();
            }
        }

        // The best 32 of the vectors, the worst first, and of the tile at `best`, the
        // best first. The new tile's place has what finds no vector meanwhile.
        template <uint32_t best, bool kept, uint32_t worse>
        [[gnu::always_inline]] inline void keep_bests() {
            store<4, kNew + row_of(4)>();
            store<5, kNew + row_of(5)>();
            store<6, kNew + row_of(6)>();
            store<7, kNew + row_of(7)>();
            keep_better<0, 4, best, kept, worse>();
            keep_better<1, 5, best, kept, worse>();
            keep_better<2, 6, best, kept, worse>();
            keep_better<3, 7, best, kept, worse>();
            load<4, kNew + row_of(4)>();
            keep_better<4, 5, best, kept, worse>();
            load<5, kNew + row_of(5)>();
            keep_better<5, 6, best, kept, worse>();
            load<6, kNew + row_of(6)>();
            keep_better<6, 7, best, kept, worse>();
            store<6, kNew + row_of(6)>();
            load<7, kNew + row_of(7)>();
            keep_better<7, 6, best, kept, worse>();
            load<6, kNew + row_of(6)>();
        }

        // From a tile's even columns to the odd ones, then to the right faces.
        inline void next_quarter(uint32_t quarter) {
            if (quarter == 1) {
                TTI_INCRWC(0, 14, 0, 0);
            } else {
                TTI_INCRWC(0, 2, 0, 0);
            }
        }

        // The new tile into the best 32 or 64 so far.
        template <bool largest, bool two>
        __attribute__((noinline)) void take_tile() {
#pragma GCC unroll 1
            for (uint32_t quarter = 0; quarter < 4; ++quarter) {
                make_word<largest, 0>();
                make_word<largest, 1>();
                make_word<largest, 2>();
                make_word<largest, 3>();
                make_word<largest, 4>();
                make_word<largest, 5>();
                make_word<largest, 6>();
                make_word<largest, 7>();
                sort_down();
                if constexpr (two) {
                    keep_bests<64, false, 0>();
                    merge<true>();
                    keep_bests<0, true, 64>();
                    merge<false>();
                    store_all<0>();
                    load_all<64>();
                    merge<false>();
                    store_all<64>();
                } else {
                    keep_bests<0, false, 0>();
                    merge<false>();
                    store_all<0>();
                }
                next_quarter(quarter);
            }
        }

        // Vector `q`, words: the values go to one tile, the places to another.
        template <bool largest, uint32_t from, uint32_t half, uint32_t q>
        [[gnu::always_inline]] inline void part() {
            constexpr uint32_t kBy = 5;  // SFPSHFT: VC by a number of bits
            constexpr uint32_t kPlace = 4, kRow = from + row_of(2 * q + half);
            TTI_SFPCAST(q, q, kInt32);
            TTI_SFPIADD(0, kBase, q, kPlain);
            TTI_SFPSHFT(16, q, kPlace, kBy);
            TTI_SFPSHFT(-20 & 0xFFF, kPlace, kPlace, kBy);
            store<kPlace, kPlacesTile * 64 + kRow>();
            TTI_SFPSHFT(-16 & 0xFFF, q, q, kBy);
            TTI_SFPSHFT(16, q, q, kBy);
            if constexpr (largest) {
                TTI_SFPIADD(
                    0,
                    p_sfpu::LCONST_0,
                    q,
                    kPlain | sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST
                );
            }
            TTI_SFPCAST(q, q, kInt32);
            TTI_SFPSTORE(
                q, sfpi::SFPSTORE_MOD0_FMT_HI16, ADDR_MOD_7, kValuesTile * 64 + kRow
            );
        }

        // Half the vectors of a quarter: turned, vector q has elements 8 q + 4 half on.
        template <bool largest, uint32_t from, uint32_t half>
        [[gnu::always_inline]] inline void part_half() {
            load<0, from + row_of(4 * half)>();
            load<1, from + row_of(4 * half + 1)>();
            load<2, from + row_of(4 * half + 2)>();
            load<3, from + row_of(4 * half + 3)>();
            TTI_SFPTRANSP(0, 0, 0, 0);
            part<largest, from, half, 0>();
            part<largest, from, half, 1>();
            part<largest, from, half, 2>();
            part<largest, from, half, 3>();
        }

        // The best 32 or 64 as values and places, element i in a tile's row i.
        template <bool largest, bool two>
        __attribute__((noinline)) void part_all() {
#pragma GCC unroll 1
            for (uint32_t quarter = 0; quarter < 4; ++quarter) {
                part_half<largest, 0, 0>();
                part_half<largest, 0, 1>();
                if constexpr (two) {
                    part_half<largest, 64, 0>();
                    part_half<largest, 64, 1>();
                }
                next_quarter(quarter);
            }
        }

        // Dst's first tile, or two, of words that any other goes before.
        inline void begin(bool two) {
            load_value(0, 0x7FFFFFFF);
            for (uint32_t row = 0; row < (two ? 128 : 64); row += 4) {
                TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, row);
                TT_SFPSTORE(0, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, row + 2);
            }
        }

        // What tile `t` of a line adds to its words: a lane's own 2 x column is taken
        // off again, and 2 more keep the lower half above 0.
        inline void number(uint32_t t, uint32_t shift) {
            load_value(1, shift + t * 512 + 2);
            TTI_SFPMOV(0, kLanes, 0, 0);
            TTI_SFPIADD(0, 1, 0, kPlain | sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST);
            TTI_SFPCONFIG(0, kBase, 0);
            TTI_SFPNOP;
        }

        // What `part` adds: it takes the shift off.
        inline void unshift(uint32_t shift) {
            load_value(0, -shift);
            TTI_SFPCONFIG(0, kBase, 0);
            TTI_SFPNOP;
        }

        // The new tile's elements from `n` on are behind a row's end: worse than all
        // before them.
        inline void end_rows(uint32_t n, bool largest) {
            load_value(0, largest ? 0xFF800000 : 0xFF810000);  // -inf, the last NaN
            for (uint32_t quarter = 0; quarter < 4; ++quarter) {
                const uint32_t to = kNew + (quarter & 1) * 2 + (quarter >> 1) * 16;
                if (n & 3) {
                    const uint32_t row = to + row_of(n >> 2);
                    TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, row);
                    TT_SFPIADD(
                        -16 * (n & 3) & 0xFFF,
                        kLanes,
                        2,
                        sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0
                    );
                    TTI_SFPMOV(0, 0, 1, 0);
                    TTI_SFPENCC(3, 0, 0, 10);
                    TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, row);
                }
                for (uint32_t i = (n + 3) >> 2; i < 8; ++i) {
                    TT_SFPSTORE(
                        0, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, to + row_of(i)
                    );
                }
            }
        }

        struct Steps {
            void (*take)();
            void (*part)();
        };

        template <bool largest>
        inline Steps steps_of(bool two) {
            return two ? Steps{take_tile<largest, true>, part_all<largest, true>}
                       : Steps{take_tile<largest, false>, part_all<largest, false>};
        }

    }  // namespace network
#endif

    class TileBestsCompute : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;

    public:
        TileBestsCompute(const TileBests& p, uint32_t arena) :
            p_(p),
            packed_(arena + kBestPackedAt)
#if defined(TRISC_MATH)
            ,
            steps_(
                p.largest
                    ? network::steps_of<true>(p.k > 32)
                    : network::steps_of<false>(p.k > 32)
            )
#endif
        {
#if defined(TRISC_UNPACK)
            unpack_halves_init(true);
#elif defined(TRISC_MATH)
            copy_halves_init();
            _llk_math_transpose_dest_init_<true, true>();
            TTI_SFPENCC(3, 0, 0, 10);  // every lane
#endif
        }

        // The next tiles of `line`, which mover A has brought.
        bool run(km::Compute& compute, const BestLine& line, uint32_t done) {
            const uint32_t count = least(kBestTogether, p_.length - at_);
            const bool ends = at_ + count == p_.length;
            [[maybe_unused]] const uint32_t made = p_.made_wide();
#if defined(TRISC_UNPACK)
            for (uint32_t i = at_; i < at_ + count; ++i) {
                unpack_halves(line.from + i * 2048);
            }
            // a turn in Dst goes by way of SrcA and SrcB, which it waits for
            for (uint32_t i = 0; ends && i < 2 * made; ++i) {
                _llk_unpack_set_srcb_dummy_valid_();
            }
#elif defined(TRISC_MATH)
            if (at_ == 0) {
                _llk_math_wait_for_dest_available_<kSync>();
                _llk_math_eltwise_sfpu_start_(0);
                network::begin(made == 2);
            }
            for (uint32_t t = at_; t < at_ + count; ++t) {
                TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
                copy_halves(kNewTile);
                _llk_math_eltwise_sfpu_start_(0);
                if (t + 1 == p_.length && p_.n % 32 != 0) {
                    network::end_rows(p_.n % 32, p_.largest);
                }
                network::number(t, p_.shift());
                steps_.take();
                math::clear_dst_reg_addr();
            }
            if (ends) {
                network::unshift(p_.shift());
                steps_.part();
                math::clear_dst_reg_addr();
                for (uint32_t i = 0; i < made; ++i) {
                    _llk_math_transpose_dest_<true, true>(kValuesTile + i);
                    _llk_math_transpose_dest_<true, true>(kPlacesTile + i);
                }
                _llk_math_dest_section_done_<kSync, true>();
            }
#elif defined(TRISC_PACK)
            if (ends && !finish_line(compute, line, made, done)) {
                return false;
            }
#endif
            at_ = ends ? 0 : at_ + count;
            return true;
        }

        // What the next handler counts on.
        void finish() {
            UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0)));
            MATH((math::_configure_default_zero_flag_state_()));
            MATH((TTI_SFPCONFIG(0, network::kBase, 1)));  // -1 again
            leave();
        }

    private:
#if defined(TRISC_PACK)
        bool finish_line(
            km::Compute& compute, const BestLine& line, uint32_t made, uint32_t done
        ) {
            const uint32_t values = p_.tiled ? line.values : packed_;
            const uint32_t places = packed_ + 2 * 2048;
            _llk_packer_wait_for_math_done_();
            for (uint32_t i = 0; i < made; ++i) {
                pack_page(kValuesTile + i, values + i * 2048, false);
            }
            for (uint32_t i = 0; i < made; ++i) {
                pack_page(kPlacesTile + i, places + i * 4096, true);
            }
            _llk_pack_dest_section_done_<kSync, true>();
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            ckernel::tensix_sync();
            invalidate_l1_cache();
            lay_rows<uint32_t>(places, line.places, line.rows);
            if (!p_.tiled) {
                lay_rows<uint16_t>(values, line.values, line.rows);
            }
            return give(compute, done, reinterpret_cast<uint32_t>(&line));
        }

        // The first k elements of each row of the tiles at `from`, row after row.
        template <typename Item>
        __attribute__((noinline)) void lay_rows(
            uint32_t from, uint32_t to, uint32_t rows
        ) const {
            const uint32_t k = p_.k;
            Item* at = reinterpret_cast<Item*>(to);
            for (uint32_t row = 0; row < rows; ++row) {
                const Item* face = (
                    reinterpret_cast<const Item*>(from) + (row >> 4) * 512 +
                    (row & 15) * 16
                );
                for (uint32_t i = 0; i < k; i += 16) {
                    const uint32_t n = least(16, k - i);
                    lay(face + (i >> 5) * 1024 + (i >> 4 & 1) * 256, at, n);
                    at += n;
                }
            }
        }

        static void lay(const uint32_t* from, uint32_t* to, uint32_t n) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            __riscv_vse32_v_u32m4(to, __riscv_vle32_v_u32m4(from, vl), vl);
        }

        static void lay(const uint16_t* from, uint16_t* to, uint32_t n) {
            const size_t vl = __riscv_vsetvl_e16m2(n);
            __riscv_vse16_v_u16m2(to, __riscv_vle16_v_u16m2(from, vl), vl);
        }
#endif

        const TileBests p_;
        const uint32_t packed_;
        uint32_t at_ = 0;  // tiles taken of the line at hand
#if defined(TRISC_MATH)
        const network::Steps steps_;
#endif
    };

    inline void topk_tiles(km::Compute& compute, uint32_t work, uint32_t done) {
        NN_PART();
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        TileBestsCompute tiles(*reinterpret_cast<const TileBests*>(arena), arena);
        while (take(compute, work, word) && word != kEnd) {
            invalidate_l1_cache();
            if (!tiles.run(compute, *reinterpret_cast<const BestLine*>(word), done)) {
                break;
            }
        }
        tiles.finish();
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
