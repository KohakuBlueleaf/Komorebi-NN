// Compute's part of a window: tiles of weights times the image's, or the image's rows
// moved and the largest kept.
#pragma once

#include <stdint.h>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "vector.hpp"
#include "window.h"

namespace nn {

    struct WindowBuffers {
        uint32_t work, orders, done, drained;
        uint32_t done_a;       // results for mover A to write
        uint32_t left, right;  // bf16's format: what SrcB takes, and SrcA
    };

    class WindowMaker {
    public:
        WindowMaker(
            km::Compute& compute,
            const Window& p,
            uint32_t block,
            uint32_t arena,
            uint32_t rank,
            const WindowBuffers& with
        ) :
            compute_(compute),
            p_(p),
            here_(p, rank),
            rows_(p, block, arena, here_),
            turns_(p),
            arena_(arena),
            line_(here_.columns * kWindowPage),
            with_(with) {
        }

        bool run() {
            reconfig_data_format<SrcOrder::Reverse>(with_.left, with_.right);
            pack_reconfig_data_format(with_.left);
            pack_reconfig_l1_acc(0);
            UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(with_.right, 1)));
            if (p_.way == kMoves) {
                start(1);
                MATH((begin_moves()));
                PACK((pack_values()));
            }
            for (uint32_t row = here_.first; row < here_.end; ++row) {
                uint32_t word = 0, pattern = 0;
                if (
                    !take(compute_, with_.work, word) ||
                    !take(compute_, with_.orders, pattern)
                ) {
                    return false;
                }
                invalidate_l1_cache();
                const WindowRow& at = rows_.at(row);
                base_ = (rows_.tall() + at.base) % p_.ring;
                for (uint32_t g = 0; g < here_.groups; ++g) {
                    if (!make(g, pattern, at.place)) {
                        return false;
                    }
                }
                PACK((give(compute_, with_.drained, 1)));
            }
#if defined(TRISC_PACK)
            // a product counts on the first of these places: on to it, round the ring
            for (uint32_t i = WindowTurns::left_of(p_, here_); i != 0; --i) {
                if (!give(compute_, with_.done_a, 0)) {
                    return false;
                }
            }
#endif
            // what a product after this one counts on
            MATH((ckernel::math::_configure_default_zero_flag_state_()));
            return true;
        }

    private:
        // The matrix unit's part set for `wide` tiles of SrcA to one of SrcB.
        void start(uint32_t wide) {
            if (wide == shape_) {
                return;
            }
            shape_ = wide;
            UNPACK((llk_unpack_AB_matmul_init(with_.left, with_.right, 0, wide, 1, 1)));
            MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE>(
                with_.left, with_.right, 0, wide, 1
            )));
        }

        // Unpack's: the tile at `left` to SrcB, those from `right` on to SrcA.
        void bring(uint32_t left, uint32_t right, uint32_t wide) {
            UNPACK(({
                get_local_cb_interface(with_.left).fifo_rd_ptr = left >> cb_addr_shift;
                get_local_cb_interface(with_.right)
                    .fifo_rd_ptr = (right >> cb_addr_shift);
                llk_unpack_AB_matmul(with_.left, with_.right, 0, 0, wide, 1, 1);
            }));
        }

        // Where channel tile `column` of a source's tile row lies.
        uint32_t source_at(uint32_t source, uint32_t column) const {
            if (source == kFillTile) {
                return arena_ + p_.at_fill;
            }
            uint32_t row = base_ + source;
            while (row >= p_.ring) {
                row -= p_.ring;
            }
            return arena_ + p_.at_ring + row * line_ + column * kWindowPage;
        }

        // Group `g` of a result tile row.
        bool make(uint32_t g, uint32_t pattern, int32_t place) {
            const uint32_t first = g * p_.wide, left = here_.columns - first;
            const uint32_t wide = left < p_.wide ? left : p_.wide;
            tile_regs_acquire();
            if (p_.way == kWeighs) {
                weigh(pattern, first, wide);
            } else {
                move(pattern, first, wide, place);
            }
            tile_regs_commit();
            tile_regs_wait();
#if defined(TRISC_PACK)
            const uint32_t bytes = p_.wide * kWindowPage * (p_.located ? 3 : 1);
            const uint32_t to = arena_ + p_.at_made + made_ * bytes;
            get_local_cb_interface(with_.left).fifo_wr_ptr = to >> cb_addr_shift;
            for (uint32_t i = 0; i < wide; ++i) {
                pack_tile<true>(i, with_.left, i);
            }
            if (p_.located) {
                pack_places(to + p_.wide * kWindowPage);
            }
            made_ = made_ + 1 == p_.made * here_.groups ? 0 : made_ + 1;
#endif
            tile_regs_release();
#if defined(TRISC_PACK)
            // the token follows the tiles into L1
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            ckernel::tensix_sync();
            return give(compute_, turns_.reader() ? with_.done_a : with_.done, to);
#else
            return true;
#endif
        }

        void weigh(uint32_t pattern, uint32_t first, uint32_t wide) {
            const WeighPattern& p = *reinterpret_cast<const WeighPattern*>(pattern);
            start(wide);
            for (uint32_t k = 0; k < p.count; ++k) {
                bring(
                    pattern + p_.header + k * kWindowPage,
                    source_at(p.source[k], first),
                    wide
                );
                MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE>(0, wide, 1)));
            }
        }

        void move(uint32_t pattern, uint32_t first, uint32_t wide, int32_t place) {
            const MovePattern& p = *reinterpret_cast<const MovePattern*>(pattern);
            const uint32_t taps = p_.taps;
            const auto* pieces = (
                reinterpret_cast<const WindowPiece*>(
                    pattern + offsetof(MovePattern, offset) + (taps + 1) / 2 * 4
                )
            );
            const auto* all = reinterpret_cast<const uint16_t*>(pieces + p.pieces);
            if (taps == 1 && !p_.located) {
                for (uint32_t c = 0; c < wide; ++c) {
                    const uint16_t* runs = all;
                    for (uint32_t i = 0; i < p.pieces; ++i) {
                        move_piece(pieces[i], first + c, c, runs);
                    }
                }
                return;
            }
            const uint16_t* runs = all;
            uint32_t tap = 0;
            for (uint32_t i = 0; i < p.pieces; ++i) {
                move_piece(pieces[i], first, 1, runs);
                if (pieces[i].last) {
                    MATH((take_tap(tap, p.offset[tap])));
                    ++tap;
                }
            }
            if (p_.located) {
                bring(pattern + p_.header, pattern + p_.header, 1);
                MATH((move_tile(2)));
                if (p.edges) {
                    const uint32_t inside = pattern + p_.header + kWindowPage;
                    bring(inside, inside, 1);
                    MATH((move_tile(3)));
                }
                MATH((end_taps(p.edges, place)));
            }
        }

        // One source tile's rows into register `to`; `runs` goes on past them.
        void move_piece(
            const WindowPiece& piece,
            uint32_t column,
            uint32_t to,
            const uint16_t*& runs
        ) {
            const uint32_t from = source_at(piece.source, column);
            bring(from, from, 1);
            MATH((move_runs(runs, piece.runs, to)));
            runs += piece.runs;
        }

#if defined(TRISC_MATH)
        static constexpr uint32_t kEach = 8;  // rows of a recording, of both halves

        // Rows of both halves of a tile, SrcB's and Dst's a step on after each: from
        // the upper faces, and from the lower ones.
        void begin_moves() {
            namespace math = ckernel::math;
            _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();  // ADDR_MOD_7: 0
            // addr_mod_t::set() takes constants alone
            ckernel::addr_mod_t step;
            step.srcb.incr = p_.from_step;
            step.dest.incr = p_.to_step;
            using Mod = ckernel::addr_mod_t;
            TT_SETC16(Mod::addr_mod_src_reg_addr[ADDR_MOD_6], step.src_val());
            TT_SETC16(Mod::addr_mod_dest_reg_addr[ADDR_MOD_6], step.dest.val());
            ckernel::load_replay_buf(0, 4 * kEach, [] {
#pragma GCC unroll 8
                for (uint32_t i = 0; i < kEach; ++i) {
                    TTI_MOVB2D(0, 0, ADDR_MOD_7, p_movb2d::MOV_1_ROW, 0);
                    TTI_MOVB2D(0, 16, ADDR_MOD_6, p_movb2d::MOV_1_ROW, 16);
                }
#pragma GCC unroll 8
                for (uint32_t i = 0; i < kEach; ++i) {
                    TTI_MOVB2D(0, 32, ADDR_MOD_7, p_movb2d::MOV_1_ROW, 0);
                    TTI_MOVB2D(0, 48, ADDR_MOD_6, p_movb2d::MOV_1_ROW, 16);
                }
            });
            math::_configure_src_zero_flag_(!p_.located);
            largest::begin();
            if (p_.located) {
                largest::begin_places();
            }
        }

        static void aim(uint32_t row) {
            TT_SETC16(
                DEST_TARGET_REG_CFG_MATH_Offset_ADDR32,
                ckernel::get_dest_buffer_base() + row
            );
        }

        // SrcB's tile is done with, and what came to SrcA beside it.
        static void drop() {
            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCA_VLD);
            TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
        }

        void move_runs(const uint16_t* runs, uint32_t count, uint32_t to) {
            uint32_t aimed = 0xFFFFFFFF;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t run = runs[i], row = run & 31, from = run >> 5 & 31;
                const uint32_t half = to * 64 + (row & 16) * 2;
                if (half != aimed) {
                    aim(half);
                    aimed = half;
                }
                TT_SETRWC(
                    p_setrwc::CLR_NONE, 0, row & 15, from & 15, 0, p_setrwc::SET_BD
                );
                const uint32_t at = (from >> 4) * 2 * kEach;
                uint32_t left = (run >> 10) + 1;
                for (; left >= kEach; left -= kEach) {
                    TT_REPLAY(at, 2 * kEach, 0, 0);
                }
                if (left != 0) {
                    TT_REPLAY(at, 2 * left, 0, 0);
                }
            }
            drop();
        }

        // All of SrcB's tile as it is, 16 bits an element.
        void move_tile(uint32_t to) {
            ckernel::math::_configure_src_zero_flag_(true);
            aim(to * 64);
#pragma GCC unroll 1
            for (uint32_t row = 0; row < 64; row += 4) {
                TT_MOVB2D(0, row, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, row);
            }
            drop();
            ckernel::math::_configure_src_zero_flag_(false);
        }

        // The vector unit's turn: what was moved is in, and moves wait for it.
        template <typename Body>
        static __attribute__((always_inline)) void on_vectors(Body body) {
            TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
            aim(0);
            body();
            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
        }

        void take_tap(uint32_t tap, uint32_t offset) {
            on_vectors([&]() __attribute__((always_inline)) {
                if (p_.located) {
                    if (tap == 0) {
                        largest::take_places<true>(offset);
                    } else {
                        largest::take_places<false>(offset);
                    }
                } else if (tap == 0) {
                    largest::take_values<true>();
                } else {
                    largest::take_values<false>();
                }
            });
        }

        void end_taps(bool edges, int32_t place) {
            on_vectors([&]() __attribute__((always_inline)) {
                if (edges) {
                    largest::end_places<true>(place);
                } else {
                    largest::end_places<false>(place);
                }
            });
        }
#elif defined(TRISC_PACK)
        // Register 1, integers, to `to`; then the packer takes bf16 again.
        void pack_places(uint32_t to) {
            const uint32_t format = format_of(true);
            _llk_pack_reconfig_data_format_<true>(format, format, page_words(true));
            _llk_pack_<DstSync::SyncHalf, true>(1, (to >> 4) - 1);
            pack_values();
        }

        // From fp32: taken for bf16 in the registers a NaN would become an infinity.
        void pack_values() {
            _llk_pack_reconfig_data_format_<true>(
                static_cast<uint32_t>(DataFormat::Float32),
                static_cast<uint32_t>(DataFormat::Float16_b),
                page_words(false)
            );
        }
#endif

        km::Compute& compute_;
        const Window& p_;
        const WindowSeat here_;
        WindowRows rows_;
        WindowTurns turns_;  // pack's
        const uint32_t arena_, line_;
        const WindowBuffers with_;
        uint32_t shape_ = 0, base_ = 0;  // the ring's place of the row's first source
        uint32_t made_ = 0;
    };

    // `rank`: the core's number in the command.
    __attribute__((noinline)) inline bool make_window(
        km::Compute& compute, uint32_t rank, const WindowBuffers& with
    ) {
        NN_PART();
        uint32_t block = 0, arena = 0;
        if (!take(compute, with.work, block) || !take(compute, with.work, arena)) {
            return false;
        }
        invalidate_l1_cache();
        const Window p = *reinterpret_cast<const Window*>(block);
        return WindowMaker(compute, p, block, arena, rank, with).run();
    }

}  // namespace nn
