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

    // The step: a piece's pages of g and x in L1 to its pages of dx, and what they add
    // to the strips.
    class GradStep : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;

    public:
        GradStep(const RowGrad& p, uint32_t arena) :
            p_(p),
            arena_(arena),
            strips_(arena + p.at_strips),
            weights_(arena + p.at_weight),
            bytes_(p.page_bytes()),
            ragged_(p.width % 32),
            wide_(p.type != kBf16) {
#if defined(TRISC_MATH)
            rows::set_steps();
#endif
        }

        // `piece`: its first pair of tiles is here; `next()` waits for another one.
        // `made(first, tiles)` on pack after each pair of dx's pages; false: gave up.
        template <typename Next, typename Made>
        bool run(
            km::Compute& compute,
            const GradPiece& piece,
            uint32_t done,
            Next next,
            Made made
        ) {
            strips_whole(compute);
            const uint32_t bands = (piece.lines + 3) / 4, pairs = p_.pairs();
            const bool summed = p_.summed(), dx = p_.flags & kGradX;
            const bool strip = summed || p_.flags & kGradWeighted;
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            wait_vectors();
            UNPACK((bring(piece.state, true)));
            MATH((brought(grads::kState, true)));
            MATH((_llk_math_eltwise_sfpu_start_(0)));
            MATH((grads::begin_row()));
            for (uint32_t i = 0; i < pairs; ++i) {
                if (i != 0 && !next()) {
                    return false;
                }
                const uint32_t first = pair_of(p_, piece.start, i) * 2;
                const uint32_t tiles = least(p_.wide - first, 2);
                if (summed && i != 0) {
                    MATH((_llk_math_wait_for_dest_available_<kSync>()));
                }
                bring_pair(piece, first, tiles, strip, summed, piece.first);
#if defined(TRISC_MATH)
                for (uint32_t t = 0; t < tiles; ++t) {
                    const bool last = ragged_ != 0 && first + t + 1 == p_.wide;
                    if (last || piece.lines % 4 != 0) {
                        grads::trim(t, last ? ragged_ : 32, piece.lines);
                    }
                }
                if (strip) {
                    wide_ ? grads::add<false, true>(tiles, bands)
                          : grads::add<true, true>(tiles, bands);
                } else {
                    wide_ ? grads::add<false, false>(tiles, bands)
                          : grads::add<true, false>(tiles, bands);
                }
                if (summed && piece.last) {
                    grads::fold(first % 32 * 2);
                }
#endif
                if (summed) {
                    MATH((_llk_math_dest_section_done_<kSync, true>()));
                    PACK((keep_strip(piece, first, i + 1 == pairs, dx)));
                }
            }
            if (summed) {
                PACK((tell_strips(compute)));
                if (piece.last) {
                    PACK((give(compute, done, kSumsWhole)));
                }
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
            for (uint32_t i = 0; i < pairs; ++i) {
                const uint32_t first = pair_of(p_, piece.start, i) * 2;
                const uint32_t tiles = least(p_.wide - first, 2);
                if (i != 0) {
                    MATH((_llk_math_wait_for_dest_available_<kSync>()));
                }
                if (p_.wide > 2) {  // else they are still there
                    bring_pair(
                        piece, first, tiles, p_.flags & kGradWeighted, false, false
                    );
                }
#if defined(TRISC_MATH)
                wide_ ? grads::apply<false>(tiles, bands, p_.flags & kGradWeighted)
                      : grads::apply<true>(tiles, bands, p_.flags & kGradWeighted);
                _llk_math_dest_section_done_<kSync, true>();
#elif defined(TRISC_PACK)
                _llk_packer_wait_for_math_done_();
                pack_faces(4);
                for (uint32_t t = 0; t < tiles; ++t) {
                    pack_page(t, piece.dx + (first + t) * bytes_, wide_);
                }
                section_packed(i + 1 == pairs);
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
            PACK((pack_faces(4)));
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

        // Tiles from `first` on of x and g; with `weight` theirs, or 1, and with `sums`
        // their strip, which is not in L1 before the core's `fresh` row.
        void bring_pair(
            const GradPiece& piece,
            uint32_t first,
            uint32_t tiles,
            bool weight,
            bool sums,
            bool fresh
        ) {
            const bool weighted = p_.flags & kGradWeighted;
            wait_vectors();
            if (sums && !fresh) {  // below it other strips come along
                UNPACK((bring(strips_ + first / 2 * kStripBytes, true)));
                MATH((brought(grads::kStrip, true)));
            }
            if (weight) {
                if (weighted) {
                    const bool wide = p_.weight_type != kBf16;
                    UNPACK((bring(
                        weights_ +
                            first / 32 * (kPageItems << item_shift(p_.weight_type)),
                        wide
                    )));
                    MATH((brought(grads::kX, wide)));
                }
                MATH((_llk_math_eltwise_sfpu_start_(0)));
                MATH((grads::lay_weight(
                    first % 32 * 2,
                    weighted,
                    p_.weight_type == kBf16,
                    tiles,
                    first + tiles == p_.wide && ragged_ != 0 ? ragged_ : 32
                )));
                if (sums && fresh) {
                    MATH((grads::clear_strip()));
                }
                wait_vectors();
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
        // How much of a register the next pages are: 2 its upper half, 4 all.
        void pack_faces(uint32_t count) {
            if (count != faces_) {
                _llk_pack_mop_config_<>(16, 32, count, 1);
                faces_ = count;
            }
        }

        // The registers are math's again; the row's state stays in them but at its end.
        void section_packed(bool last) {
            if (last) {
                _llk_pack_dest_section_done_<kSync, true>();
            } else {
                _llk_pack_dest_section_done_<kSync, true, false>();
            }
        }

        // The strip of the pair from tile `first` on, `last`: of the row. Of the core's
        // last row the whole sums too: a row of one page of them begins anywhere, one
        // of several with the first tile.
        void keep_strip(const GradPiece& piece, uint32_t first, bool last, bool dx) {
            _llk_packer_wait_for_math_done_();
            pack_faces(2);
            pack_page(6, strips_ + first / 2 * kStripBytes, true);  // grads::kStrip
            if (piece.last && (last || (p_.wide > 32 && first % 32 == 30))) {
                pack_faces(4);
                uint32_t to = arena_ + p_.sums.at_own + first / 32 * 4096;
                for (uint32_t which = 0; which < 2; ++which) {  // grads::kFolded
                    if (p_.flags & (which == 0 ? kGradWeight : kGradBias)) {
                        pack_page(4 + which, to, true);
                        to += p_.sums.stride * kUnitBytes;
                    }
                }
            }
            section_packed(last && !dx);
        }

        void tell_strips(km::Compute& compute) {
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            ckernel::tensix_sync();
            compute.hand(ckernel::ThreadId::UnpackThreadId, 1);
        }
#endif

        const RowGrad& p_;
        const uint32_t arena_, strips_, weights_, bytes_;
        const uint32_t ragged_;  // columns of the last tile; 0: all
        const bool wide_;        // 32 bits an element
        uint8_t faces_ = 4;      // pack's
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
        GradStep step(p, arena);
        // a pair of tile columns has landed: its row
        const auto next = [&]() __attribute__((noinline)) {
            const bool here = take(compute, work, word);
            invalidate_l1_cache();
            return here;
        };
        bool any = false;  // rows
        while (next()) {
            if (word == kEnd) {
                step.finish(compute);
                if (p.sums.cores != 0) {
                    if (!any) {  // no row: its sums are 0
#if defined(TRISC_PACK)
                        clear_words(
                            arena + p.sums.at_own,
                            p.sums.stride * p.sums.results * kUnitBytes
                        );
                        give(compute, done, kSumsWhole);
#endif
                    }
                }
                PACK((give(compute, done, kEnd)));
                if (p.sums.cores != 0) {
                    add_sums(compute, p.sums, core, arena, done, came);
                }
                return;
            }
            any = true;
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
            if (!step.run(compute, piece, done, next, made)) {
                break;
            }
            NN_EVENT(kEnds, piece.row);
        }
        step.finish(compute);
    }

}  // namespace nn

#endif
