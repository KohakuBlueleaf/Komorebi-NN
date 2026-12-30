// Compute's part of a move by blocks: pages in L1 to pages in L1. Pack's vectors copy
// runs, and unpack, math and pack turn tiles.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "blocks.hpp"
#include "runs.hpp"

#if defined(COMPILE_FOR_TRISC)

#if defined(TRISC_MATH)
#include "llk_math_transpose_dest.h"
#endif

namespace nn {

    // Tiles from L1 to L1, rows for columns, bit for bit: a 16-bit element by the
    // source registers, 32 bits in two halves inside Dst.
    class Turner : public Registers<DstSync::SyncHalf> {
        static constexpr DstSync kSync = DstSync::SyncHalf;
        static constexpr uint32_t kTogether = 4;  // tiles of half of Dst

    public:
        explicit Turner(bool wide) : wide_(wide), bytes_(wide ? 4096 : 2048) {
            changes(wide);
            const uint32_t format = format_of(wide);
#if defined(TRISC_UNPACK)
            _llk_unpack_reconfig_data_format_srca_impl_<
                true,
                p_dim_stride_target::FACE_ROW_MAJOR>(format, format, page_words(wide));
            if (wide) {
                _llk_unpack_A_init_<
                    BroadcastType::NONE,
                    false,
                    EltwiseBinaryReuseDestType::NONE,
                    true>(0, 0, ckernel::DEFAULT_TENSOR_SHAPE, format, format);
            } else {
                _llk_unpack_A_init_<
                    BroadcastType::NONE,
                    false,
                    EltwiseBinaryReuseDestType::NONE,
                    false>(1, 1, ckernel::DEFAULT_TENSOR_SHAPE, format, format);
            }
#elif defined(TRISC_MATH)
            _llk_math_reconfig_data_format_srca_<true>(format);
            math::_configure_preserve_zero_flag_state_();
            if (wide) {
                _llk_math_transpose_dest_init_<true, true>();
            }
#elif defined(TRISC_PACK)
            _llk_pack_reconfig_data_format_<true>(format, format, page_words(wide));
#endif
        }

        __attribute__((noinline)) void turn(
            uint32_t from, uint32_t to, uint32_t pages
        ) {
            for (; pages != 0;) {
                const uint32_t n = pages < kTogether ? pages : kTogether;
#if defined(TRISC_UNPACK)
                for (uint32_t i = 0; i < n; ++i) {
                    bring(from + i * bytes_);
                }
                for (uint32_t i = 0; i < n && wide_; ++i) {
                    _llk_unpack_set_srcb_dummy_valid_();
                }
#elif defined(TRISC_MATH)
                _llk_math_wait_for_dest_available_<kSync>();
                for (uint32_t i = 0; i < n; ++i) {
                    this->brought(i);
                }
                for (uint32_t i = 0; i < n && wide_; ++i) {
                    _llk_math_transpose_dest_<true, true>(i);
                }
                _llk_math_dest_section_done_<kSync, true>();
#elif defined(TRISC_PACK)
                _llk_packer_wait_for_math_done_();
                for (uint32_t i = 0; i < n; ++i) {
                    _llk_pack_<kSync, true>(i, ((to + i * bytes_) >> 4) - 1);
                }
                _llk_pack_dest_section_done_<kSync, true>();
#endif
                from += n * bytes_;
                to += n * bytes_;
                pages -= n;
            }
        }

        // The unpacker turns no face of the next handler's.
        void leave() {
            UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0)));
        }

    private:
#if defined(TRISC_UNPACK)
        void bring(uint32_t at) {
            const uint32_t format = format_of(wide_);
            if (wide_) {
                _llk_unpack_A_<
                    BroadcastType::NONE,
                    false,
                    EltwiseBinaryReuseDestType::NONE,
                    true>((at >> 4) - 1, format, format);
            } else {
                _llk_unpack_A_<
                    BroadcastType::NONE,
                    false,
                    EltwiseBinaryReuseDestType::NONE,
                    false>((at >> 4) - 1, format, format);
            }
        }
#elif defined(TRISC_MATH)
        void brought(uint32_t to) {
            const uint32_t format = format_of(wide_);
            if (wide_) {
                _llk_math_eltwise_unary_datacopy_<
                    DataCopyType::A2D,
                    kSync,
                    true,
                    BroadcastType::NONE,
                    true>(to, format, format);
            } else {
                _llk_math_eltwise_unary_datacopy_<
                    DataCopyType::A2D,
                    kSync,
                    true,
                    BroadcastType::NONE,
                    false>(to, format, format);
            }
        }
#endif

        const bool wide_;  // 32 bits an element
        const uint32_t bytes_;
    };

    // The tokens' words are the blocks' numbers in this core + 1. kTables: the copies
    // are Runs' tables, else loops around a run.
    template <bool kTables>
    inline void move_blocks(
        km::Compute& compute, uint32_t work, uint32_t done, uint32_t drained
    ) {
        uint32_t arena = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        const Blocks& p = *reinterpret_cast<const Blocks*>(arena);
        const uint8_t way = p.way;
        Turner turner(p.from.side.item == 2);
#if defined(TRISC_PACK)
        const auto copies = [&] {
            if constexpr (kTables) {
                return (
                    Runs(
                        p, arena + p.at_tables, way == kTurnThenCopy, way == kCopyThenTurn
                    )
                );
            } else {
                return 0;
            }
        }();
        const auto copy = [&](uint32_t from, uint32_t to) {
            if constexpr (kTables) {
                return copies.copy(from, to);
            } else {
                return copy_nests(p, from, to);
            }
        };
#endif
        for (uint32_t word = 0; take(compute, work, word) && word != kEnd;) {
            uint32_t from = block_at(p.from, arena, word - 1);
            uint32_t to = block_at(p.to, arena, word - 1);
            const uint32_t stage = (
                arena + p.at_stage + (word - 1) % p.stages * p.stage_bytes
            );
#if defined(TRISC_PACK)
            if (way == kCopyRuns || way == kCopyThenTurn) {
                if (way == kCopyThenTurn && p.stages == 1) {
                    ckernel::tensix_sync();
                }
                invalidate_l1_cache();
                settle_stores(copy(from, way == kCopyRuns ? to : stage));
            }
#endif
            if (way == kCopyThenTurn) {
#if defined(TRISC_PACK)
                // the tiles before these are out of their stage, free for the next ones
                ckernel::tensix_sync();
                compute.hand(ckernel::ThreadId::UnpackThreadId, word);
#endif
                UNPACK(((void)compute.handed(ckernel::ThreadId::PackThreadId)));
                turner.turn(stage, to, p.to.slots);
            } else if (way != kCopyRuns) {
                turner.turn(from, way == kTurnTiles ? to : stage, p.from.slots);
            }
#if defined(TRISC_PACK)
            if (way == kTurnThenCopy) {
                ckernel::tensix_sync();
                invalidate_l1_cache();
                settle_stores(copy(stage, to));
            }
            if (!give(compute, drained, 1) || !give(compute, done, word)) {
                break;
            }
#endif
        }
        turner.leave();
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
