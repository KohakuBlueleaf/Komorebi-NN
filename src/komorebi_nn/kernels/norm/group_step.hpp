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
        uint32_t work, done, drained;
    };

    // Register 7 keeps the sums of a tile column, 6 what makes a result of one; the
    // tiles come to 0 and on, those of g after `batch` of x.
    class GroupStep : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;
        static constexpr uint32_t kStateAt = 7, kMadeAt = 6;  // groups::kState, kMade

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
                state_in(columns, kStateAt);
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
            _llk_pack_dest_section_done_<kSync, true, false>();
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
            if (!open_) {
                MATH((_llk_math_wait_for_dest_available_<kSync>()));
            }
            open_ = false;
            if (batch.flags & kColumnBegins) {
                state_in(factors, kMadeAt);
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
            _llk_pack_dest_section_done_<kSync, true, false>();
#endif
        }

        // After the last batch: the registers are 0, as the next handler takes them.
        void finish() {
            if (!open_) {
                MATH((_llk_math_wait_for_dest_available_<kSync>()));
            }
            MATH((_llk_math_dest_section_done_<kSync, true>()));
            PACK((_llk_packer_wait_for_math_done_()));
            PACK((_llk_pack_dest_section_done_<kSync, true>()));
            leave();
        }

    private:
        void vectors_done() {
            MATH((TTI_STALLWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU
            )));
        }

        void state_in(uint32_t page, uint32_t to) {
            vectors_done();
            UNPACK((bring(page, true)));
            MATH((brought(to, true)));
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

        const GroupWork& p_;
        const uint32_t arena_, bytes_;
        const bool wide_;    // 32 bits an element
        bool open_ = false;  // the registers are math's
    };

    // What a mover is told of a batch's result.
    inline GroupNote note_of(const GroupWork& p, const GroupBatch& batch) {
        const uint32_t bytes = p.page_bytes(), page = p.y_page + batch.page;
        return {batch.data, p.y, page, batch.count, p.grid.wide, bytes, 0, bytes};
    }

    // A core's part of a turn and who shares it, as mover A left them.
    inline const GroupTeams& teams_of(const GroupWork& p, uint32_t arena, uint32_t t) {
        return reinterpret_cast<const GroupTeams*>(arena + p.at_teams)[t];
    }

    // Pack's pages in L1 are whole before unpack reads them.
    inline void pages_made(km::Compute& compute) {
        PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, 1)));
        UNPACK(((void)compute.handed(ckernel::ThreadId::PackThreadId)));
    }

#if defined(TRISC_PACK)
    // The parts of a turn's shared cells joined, those of a line (hop 0) or of the
    // lines: `join(cell's place, where the others' are, count, self)`.
    template <typename Join>
    inline void join_turn(
        const GroupWork& p,
        uint32_t arena,
        const GroupTeams& teams,
        uint32_t t,
        uint32_t hop,
        Join join
    ) {
        for (uint32_t side = 0; side < 2; ++side) {
            const auto& [team, seat, shared] = teams.sides[side];
            if (!shared || (hop == 1 && seat.lines == 1)) {
                continue;
            }
            const uint32_t held = teams.here.held(teams.here.cell(side));
            const uint32_t from = arena + p.came(t, side);
            if (hop == 0) {
                join(held, from, seat.length, seat.place);
            } else {
                const uint32_t after = (p.senders - seat.lines) * p.share;
                join(held, from + after, seat.lines, seat.line);
            }
        }
    }
#endif

    // What a core does as mover A's words come: `begins(turn)` before its first batch,
    // `adds(batch)`, `joins(turn, hop)`, `ends(turn)` once its statistics are here,
    // `makes(batch)`. False: gave up.
    template <
        typename Begins,
        typename Adds,
        typename Joins,
        typename Ends,
        typename Makes>
    inline bool run_words(
        km::Compute& compute,
        uint32_t arena,
        const GroupTokens& tokens,
        const GroupWork& p,
        Begins begins,
        Adds adds,
        Joins joins,
        Ends ends,
        Makes makes
    ) {
        uint32_t word = 0;
        uint32_t begun = 0;  // turns
        for (;;) {
            if (!take(compute, tokens.work, word)) {
                return false;
            }
            if (word == kEnd) {
                return true;
            }
            invalidate_l1_cache();
            if (word < kPlaceWords) {
                const uint32_t t = word % 16;
                if (word < kTurnWhole) {
                    NN_EVENT(kStarts, t);
                    PACK((joins(t, 0)));
                    PACK((give(compute, tokens.drained, kTurnLine + t)));
                } else {
                    PACK((joins(t, 1)));
                    ends(t);
                    pages_made(compute);
                    NN_EVENT(kEnds, t);
                }
                continue;
            }
            const uint32_t at = word & ~15u;
            const GroupBatch batch = *reinterpret_cast<const GroupBatch*>(at);
            if ((word & kMakes) == 0) {
                if (batch.turn == begun) {
                    begins(begun++);
                }
                adds(batch);
                if (batch.flags & kTurnEnds) {
                    PACK((give(compute, tokens.drained, kTurnParts + batch.turn)));
                }
                continue;
            }
            makes(batch);
#if defined(TRISC_PACK)
            GroupNote* const note = (
                reinterpret_cast<GroupNote*>(arena + p.at_notes) +
                (at - (arena + p.at_batches)) / sizeof(GroupBatch)
            );
            *note = note_of(p, batch);
            if (!give(
                compute,
                word & kHelped ? tokens.drained : tokens.done,
                reinterpret_cast<uint32_t>(note)
            )) {
                return false;
            }
#endif
        }
    }

}  // namespace nn

#endif
