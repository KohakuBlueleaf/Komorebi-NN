// Compute's part of a normalisation's gradients: a tile row's sums, then its dx, while
// the columns' sums grow in L1; at the end those go to the cores that write them.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/lists.hpp"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "affine.hpp"
#include "grad_vector.hpp"
#include "row_grad.h"
#include "sums.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    // Every strip: the weight in four equal rows, sums of 0.
    __attribute__((noinline)) void make_strips(const RowGrad& p, uint32_t arena) {
        const uint32_t from = p.flags & kGradWeighted ? arena + p.at_weight : 0;
        const auto none = __riscv_vmv_v_x_u32m4(0, 16);
        uint32_t last = 0;
        for (uint32_t half = 0; half < 2 * p.wide; ++half) {
            const uint32_t tile = half >> 1, first = half * 16;
            uint32_t* const strip = (
                reinterpret_cast<uint32_t*>(
                    arena + p.at_strips + (tile >> 1) * kStripBytes
                )
            );
            for (uint32_t which = 0; which < kStripBands; ++which) {
                uint32_t* to = strip + (half & 1) * 256;
                to += band_word((tile & 1) * kStripBands + which);
                auto values = none;
                if (which == 0) {  // nothing is known of what follows the weight
                    const auto there = (
                        __riscv_vmsltu_vx_u32m4_b8(
                            __riscv_vid_v_u32m4(16),
                            first < p.width ? p.width - first : 0,
                            16
                        )
                    );
                    values = (
                        __riscv_vmerge_vvm_u32m4(
                            none, affine(from, p.weight_type, first, 1.0f), there, 16
                        )
                    );
                }
                for (uint32_t row = 0; row < 4; ++row, to += 16) {
                    __riscv_vse32_v_u32m4(to, values, 16);
                }
                last = reinterpret_cast<uint32_t>(to) - 4;
            }
        }
        settle_stores(last);
    }

    // The strips' sums, a value a column, where the cores' sums begin.
    __attribute__((noinline)) void fold_strips(const RowGrad& p, uint32_t arena) {
        ckernel::tensix_sync();
        invalidate_l1_cache();
        float* to = reinterpret_cast<float*>(arena + p.sums.at_own);
        for (uint32_t which = 1; which < kStripBands; ++which) {
            if (!(p.flags & (which == 1 ? kGradWeight : kGradBias))) {
                continue;
            }
            for (uint32_t half = 0; half < 2 * p.wide; ++half, to += 16) {
                const uint32_t tile = half >> 1;
                const float* from = (
                    reinterpret_cast<const float*>(
                        arena + p.at_strips + (tile >> 1) * kStripBytes
                    )
                );
                from += (half & 1) * 256;
                from += band_word((tile & 1) * kStripBands + which);
                auto sum = __riscv_vle32_v_f32m4(from, 16);
                for (uint32_t row = 1; row < 4; ++row) {
                    sum = (
                        __riscv_vfadd_vv_f32m4(
                            sum, __riscv_vle32_v_f32m4(from + row * 16, 16), 16
                        )
                    );
                }
                __riscv_vse32_v_f32m4(to, sum, 16);
            }
        }
        settle_stores(reinterpret_cast<uint32_t>(to) - 4);
    }
#endif

    // The step: a piece's pages of g and x in L1 to its pages of dx, and what they add
    // to the strips.
    class GradStep : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;

    public:
        GradStep(const RowGrad& p, uint32_t arena) :
            p_(p),
            strips_(arena + p.at_strips),
            bytes_(p.page_bytes()),
            ragged_(p.width % 32),
            wide_(p.type != kBf16) {
#if defined(TRISC_MATH)
            rows::set_steps();
#endif
        }

        // `made(first, tiles)` on pack after each pair of dx's pages; false: gave up.
        template <typename Made>
        bool run(km::Compute& compute, const GradPiece& piece, Made made) {
            strips_whole(compute);
            const uint32_t bands = (piece.lines + 3) / 4;
            const bool summed = p_.summed(), dx = p_.flags & kGradX;
            const bool strip = summed || p_.flags & kGradWeighted;
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            wait_vectors();
            UNPACK((bring(piece.state, true)));
            MATH((brought(grads::kState, true)));
            MATH((_llk_math_eltwise_sfpu_start_(0)));
            MATH((grads::begin_row()));
            for (uint32_t first = 0; first < p_.wide; first += 2) {
                const uint32_t tiles = least(p_.wide - first, 2);
                if (summed && first != 0) {
                    MATH((_llk_math_wait_for_dest_available_<kSync>()));
                }
                bring_pair(piece, first, tiles, strip);
#if defined(TRISC_MATH)
                for (uint32_t i = 0; i < tiles; ++i) {
                    const bool last = ragged_ != 0 && first + i + 1 == p_.wide;
                    if (last || piece.lines % 4 != 0) {
                        grads::trim(i, last ? ragged_ : 32, piece.lines);
                    }
                }
                if (strip) {
                    wide_ ? grads::add<false, true>(tiles, bands)
                          : grads::add<true, true>(tiles, bands);
                } else {
                    wide_ ? grads::add<false, false>(tiles, bands)
                          : grads::add<true, false>(tiles, bands);
                }
#endif
                if (summed) {
                    MATH((_llk_math_dest_section_done_<kSync, true>()));
                    PACK((keep_strip(first / 2, !dx && first + tiles == p_.wide)));
                }
            }
            if (summed) {
                PACK((tell_strips(compute)));
                told_ = true;
            }
            if (!dx) {
                bool fine = true;
                PACK((fine = made(0, 0)));
                return fine;
            }
            if (summed) {
                MATH((_llk_math_wait_for_dest_available_<kSync>()));
            }
            NN_EVENT(kCame, piece.row);  // the row is added up: dx comes next
            MATH((grads::end_row(
                p_.flags & kGradCentred, __builtin_bit_cast(float, p_.over)
            )));
            for (uint32_t first = 0; first < p_.wide; first += 2) {
                const uint32_t tiles = least(p_.wide - first, 2);
                if (first != 0) {
                    MATH((_llk_math_wait_for_dest_available_<kSync>()));
                }
                if (p_.wide > 2) {  // else they are still there
                    bring_pair(piece, first, tiles, p_.flags & kGradWeighted);
                }
#if defined(TRISC_MATH)
                wide_ ? grads::apply<false>(tiles, bands, p_.flags & kGradWeighted)
                      : grads::apply<true>(tiles, bands, p_.flags & kGradWeighted);
                _llk_math_dest_section_done_<kSync, true>();
#elif defined(TRISC_PACK)
                _llk_packer_wait_for_math_done_();
                for (uint32_t i = 0; i < tiles; ++i) {
                    pack_page(i, piece.dx + (first + i) * bytes_, wide_);
                }
                section_packed(first + tiles == p_.wide);
                if (!made(first, tiles)) {
                    return false;
                }
#endif
            }
            return true;
        }

        // After the last piece: pack may read the strips.
        void finish(km::Compute& compute) {
            strips_whole(compute);
            leave();
        }

    private:
        // Unpack waits until the strips hold the piece before.
        void strips_whole(km::Compute& compute) {
            if (told_) {
                UNPACK(((void)compute.handed(ckernel::ThreadId::PackThreadId)));
                told_ = false;
            }
        }

        void wait_vectors() {
            MATH((TTI_STALLWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU
            )));
        }

        // Tiles from `first` on of x and g, and their strip.
        void bring_pair(
            const GradPiece& piece, uint32_t first, uint32_t tiles, bool strip
        ) {
            wait_vectors();
            if (strip) {
                UNPACK((bring(strips_ + first / 2 * kStripBytes, true)));
                MATH((brought(grads::kStrip, true)));
            }
            for (uint32_t i = 0; i < tiles; ++i) {
                UNPACK((bring(piece.x + (first + i) * bytes_, wide_)));
                MATH((brought(grads::kX + i, wide_)));
            }
            for (uint32_t i = 0; i < tiles; ++i) {
                UNPACK((bring(piece.g + (first + i) * bytes_, wide_)));
                MATH((brought(grads::kG + i, wide_)));
            }
            MATH((_llk_math_eltwise_sfpu_start_(0)));
        }

#if defined(TRISC_PACK)
        // The registers are math's again; the row's state stays in them but at its end.
        void section_packed(bool last) {
            if (last) {
                _llk_pack_dest_section_done_<kSync, true>();
            } else {
                _llk_pack_dest_section_done_<kSync, true, false>();
            }
        }

        void keep_strip(uint32_t pair, bool last) {
            _llk_packer_wait_for_math_done_();
            pack_page(6, strips_ + pair * kStripBytes, true);  // grads::kStrip
            section_packed(last);
        }

        void tell_strips(km::Compute& compute) {
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            ckernel::tensix_sync();
            compute.hand(ckernel::ThreadId::UnpackThreadId, 1);
        }
#endif

        const RowGrad& p_;
        const uint32_t strips_, bytes_;
        const uint32_t ragged_;  // columns of the last tile; 0: all
        const bool wide_;        // 32 bits an element
        bool told_ = false;      // pack has said, or will, that the strips are whole
    };

    __attribute__((noinline)) void make_gradients(
        km::Compute& compute, uint32_t core, uint32_t work, uint32_t done, uint32_t came
    ) {
        NN_PART();
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        const RowGrad& p = *reinterpret_cast<const RowGrad*>(arena);
        PACK((make_strips(p, arena)));
        PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, 1)));
        UNPACK(((void)compute.handed(ckernel::ThreadId::PackThreadId)));
        GradStep step(p, arena);
        while (take(compute, work, word)) {
            if (word == kEnd) {
                step.finish(compute);
                PACK((give(compute, done, kEnd)));
                if (p.sums.cores != 0) {
                    PACK((fold_strips(p, arena)));
                    add_sums(compute, p.sums, core, arena, done, came);
                }
                return;
            }
            invalidate_l1_cache();
            const GradPiece& piece = *reinterpret_cast<const GradPiece*>(word);
            const auto made = [&](uint32_t first, uint32_t tiles) {
#if defined(TRISC_PACK)
                Slot* slot = reinterpret_cast<Slot*>(arena + p.at_slots);
                slot += piece.seat * p.writes() + first / 2;
                const uint32_t used = p.used_bytes(piece.lines);
                *slot = {
                    piece.dx + first * p.page_bytes(),
                    p.dx_page + piece.row * p.wide + first,
                    tiles,
                    p.dx,
                    p.page_bytes(),
                    0,
                    used == p.page_bytes() ? 0 : used,
                    {}
                };
                return give(compute, done, reinterpret_cast<uint32_t>(slot));
#else
                return true;
#endif
            };
            NN_EVENT(kStarts, piece.row);
            if (!step.run(compute, piece, made)) {
                break;
            }
            NN_EVENT(kEnds, piece.row);
        }
        step.finish(compute);
    }

}  // namespace nn

#endif
