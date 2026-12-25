// The registers' work of a normalisation of groups and of its gradients: a batch's
// pages in L1 into the sums of its tile column, or to a result in x's place.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "group_norm.h"
#include "group_vector.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    // The buffers' numbers.
    struct GroupTokens {
        uint32_t work, done, drained, came;
    };

    // Register 7 keeps what a tile column has; the tiles come to 0 and on, those of g
    // after `batch` of x.
    class GroupStep : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;
        static constexpr uint32_t kStateAt = 7;  // rows::kState

    public:
        GroupStep(const GroupWork& p, uint32_t arena) :
            p_(p), arena_(arena), bytes_(p.page_bytes()), wide_(p.type != kBf16) {
#if defined(TRISC_MATH)
            groups::set_steps();
#endif
        }

        // Adds a batch up: `vectors()` on math, with `columns` (0: none) as the state
        // the tile column begins with. `whole()` on pack when the page at at_page holds
        // the column's sums; `added()` when the batch's place is free.
        template <typename Vectors, typename Whole, typename Added>
        void add(
            const GroupBatch& batch,
            uint32_t columns,
            Vectors vectors,
            Whole whole,
            Added added
        ) {
            if (!open_) {
                MATH((_llk_math_wait_for_dest_available_<kSync>()));
                open_ = true;
            }
            if (columns != 0 && batch.flags & kColumnBegins) {
                state_in(columns);
            }
            tiles_in(batch);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            vectors();
#endif
            const bool ends = batch.flags & kColumnEnds;
            const bool twice = batch.flags & kReadTwice;
            if (!ends && !twice) {
                return;
            }
            open_ = false;
            MATH((_llk_math_dest_section_done_<kSync, true>()));
#if defined(TRISC_PACK)
            _llk_packer_wait_for_math_done_();
            if (ends) {
                pack_page(kStateAt, arena_ + p_.at_page, true);
            }
            section_packed(ends);
            if (ends) {
                TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
                ckernel::tensix_sync();
                invalidate_l1_cache();
                whole();
            }
            if (twice) {
                added();
            }
#endif
        }

        // Makes the result of a batch: `vectors()` on math, `factors` as the state.
        template <typename Vectors>
        void make(const GroupBatch& batch, uint32_t factors, Vectors vectors) {
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            if (batch.flags & kColumnBegins) {
                state_in(factors);
            }
            tiles_in(batch);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            vectors();
            _llk_math_dest_section_done_<kSync, true>();
#elif defined(TRISC_PACK)
            _llk_packer_wait_for_math_done_();
            for (uint32_t i = 0; i < batch.count; ++i) {
                pack_page(i, batch.data + i * bytes_, wide_);
            }
            section_packed(batch.flags & kColumnEnds);
#endif
        }

    private:
        void vectors_done() {
            MATH((TTI_STALLWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU
            )));
        }

        void state_in(uint32_t page) {
            vectors_done();
            UNPACK((bring(page, true)));
            MATH((brought(kStateAt, true)));
        }

        void tiles_in(const GroupBatch& batch) {
            vectors_done();
            for (uint32_t t = 0; t < p_.tensors; ++t) {
                for (uint32_t i = 0; i < batch.count; ++i) {
                    UNPACK((bring(batch.data + (t * batch.count + i) * bytes_, wide_)));
                    MATH((brought(t * p_.batch + i, wide_)));
                }
            }
        }

#if defined(TRISC_PACK)
        // The registers are math's again; what a tile column keeps stays to its end.
        void section_packed(bool last) {
            if (last) {
                _llk_pack_dest_section_done_<kSync, true>();
            } else {
                _llk_pack_dest_section_done_<kSync, true, false>();
            }
        }
#endif

        const GroupWork& p_;
        const uint32_t arena_, bytes_;
        const bool wide_;    // 32 bits an element
        bool open_ = false;  // the registers are math's
    };

    // The cells this core shares, their parts joined over all their cores: `join(side,
    // from, count, self)` on pack, of the senders from place `from` on.
    template <typename Join>
    inline bool join_groups(
        km::Compute& compute,
        const GroupWork& p,
        const GroupTeams& teams,
        const GroupTokens& tokens,
        Join join
    ) {
        uint32_t word = 0;
        for (const auto& side : teams.sides) {
            if (side.shared) {
                PACK((give(compute, tokens.done, 1)));
            }
        }
        for (uint32_t hop = 0; hop < 2; ++hop) {
            for (uint32_t side = 0; side < 2; ++side) {
                const auto& [team, seat, shared] = teams.sides[side];
                if (!shared || (hop == 1 && seat.lines == 1)) {
                    continue;
                }
                if (!take(compute, tokens.came, word)) {
                    return false;
                }
#if defined(TRISC_PACK)
                if (hop == 0) {
                    join(side, 0, seat.length, seat.place);
                    give(compute, tokens.done, 1);
                } else {
                    join(side, p.senders - seat.lines, seat.lines, seat.line);
                }
#endif
            }
        }
        return true;
    }

    // What mover B is told of a batch's result.
    inline GroupNote note_of(const GroupWork& p, const GroupBatch& batch) {
        const uint32_t bytes = p.page_bytes(), page = p.y_page + p.page_of(batch.tile);
        return {batch.data, p.y, page, batch.count, p.grid.wide, bytes, 0, bytes};
    }

}  // namespace nn

#endif
