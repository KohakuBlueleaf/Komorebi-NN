// Compute's part of a normalisation of groups: each batch of the run added up as it
// lands, the parts of cells shared with other cores joined, then y in x's place.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "group_norm.h"
#include "group_parts.hpp"
#include "group_vector.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    // The buffers' numbers.
    struct GroupTokens {
        uint32_t work, done, drained, came;
    };

    // The steps: a batch's pages in L1 into the sums of its tile column, or to y.
    class GroupStep : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;
        static constexpr uint32_t kStateAt = 7;  // rows::kState

    public:
        GroupStep(const GroupNorm& p, uint32_t arena) :
            p_(p), arena_(arena), bytes_(p.page_bytes()), wide_(p.type != kBf16) {
#if defined(TRISC_MATH)
            groups::set_steps();
#endif
        }

        // Adds a batch up. `whole()` on pack when the page at at_page holds the sums of
        // the tile column; `added()` when the batch's place is free.
        template <typename Whole, typename Added>
        void add(const GroupBatch& batch, Whole whole, Added added) {
            if (!open_) {
                MATH((_llk_math_wait_for_dest_available_<kSync>()));
                open_ = true;
            }
            tiles_in(batch);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            const bool ragged = batch.flags & kRaggedRows;
            const bool half = !wide_ && !ragged;
            if (ragged && !wide_) {
                raise_half(0);
            }
            if (batch.flags & kColumnBegins) {
                const uint32_t lines = ragged ? p_.lines : 32;
                half ? groups::begin<true>(lines) : groups::begin<false>(lines);
            }
            if (ragged) {
                groups::pad(p_.lines);
            }
            half ? groups::add<true>(batch.count) : groups::add<false>(batch.count);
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

        void make(const GroupBatch& batch, uint32_t factors) {
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            if (batch.flags & kColumnBegins) {
                UNPACK((bring(factors, true)));
                MATH((brought(kStateAt, true)));
            }
            tiles_in(batch);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            wide_ ? groups::make<false>(batch.count) : groups::make<true>(batch.count);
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
        void tiles_in(const GroupBatch& batch) {
            MATH((TTI_STALLWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU
            )));
            for (uint32_t i = 0; i < batch.count; ++i) {
                UNPACK((bring(batch.data + i * bytes_, wide_)));
                MATH((brought(i, wide_)));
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

        const GroupNorm& p_;
        const uint32_t arena_, bytes_;
        const bool wide_;    // 32 bits an element
        bool open_ = false;  // the registers are math's
    };

    // The cells this core shares, their parts joined over all their cores.
    inline bool join_groups(
        km::Compute& compute,
        const GroupNorm& p,
        uint32_t arena,
        const GroupTeams& teams,
        const GroupTokens& tokens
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
                const GroupParts parts(p, arena, teams.here);
                if (hop == 0) {
                    parts.join(side, 0, seat.length, seat.place);
                    give(compute, tokens.done, 1);
                } else {
                    parts.join(side, p.senders - seat.lines, seat.lines, seat.line);
                }
#endif
            }
        }
        return true;
    }

    __attribute__((noinline)) void make_groups(
        km::Compute& compute, uint32_t core, const GroupTokens& tokens
    ) {
        uint32_t arena = 0, word = 0;
        if (!take(compute, tokens.work, arena)) {
            return;
        }
        invalidate_l1_cache();
        const GroupNorm& p = *reinterpret_cast<const GroupNorm*>(arena);
        const GroupTeams teams(p, p.grid.run_of(core));
        const uint32_t column = p.grid.column_of(teams.here.first);
#if defined(TRISC_PACK)
        const GroupParts parts(p, arena, teams.here);
        parts.clear();
        // the statistics' notes, then one for each batch's descriptor
        uint32_t note = arena + p.at_notes;
        const uint32_t notes = note + teams.here.notes(p) * sizeof(GroupNote);
        const auto tell = [&](const GroupNote& what) {
            *reinterpret_cast<GroupNote*>(note) = what;
            const uint32_t at = note;
            note += sizeof(GroupNote);
            return give(compute, tokens.done, at);
        };
#endif
        GroupStep step(p, arena);
        bool joined = false;
        while (take(compute, tokens.work, word) && word != kEnd) {
            invalidate_l1_cache();
            const GroupBatch batch = (
                *reinterpret_cast<const GroupBatch*>(word & ~kMakes)
            );
            if ((word & kMakes) == 0) {
                step.add(
                    batch,
                    [&] {
                        PACK((parts.fold(
                            p.grid.column_of(batch.tile), batch.tile + batch.count
                        )));
                    },
                    [&] {
                        PACK((give(compute, tokens.drained, 1)));
                    }
                );
                continue;
            }
            if (!joined) {
                if (!join_groups(compute, p, arena, teams, tokens)) {
                    break;
                }
#if defined(TRISC_PACK)
                parts.end();
                parts.make_factors();
                if (!parts.tell(tell)) {
                    break;
                }
                compute.hand(ckernel::ThreadId::UnpackThreadId, 1);
#elif defined(TRISC_UNPACK)
                (void)compute.handed(ckernel::ThreadId::PackThreadId);
#endif
                joined = true;
            }
            const uint32_t which = p.grid.column_of(batch.tile) - column;
            step.make(batch, arena + p.at_factors + which * 4096);
#if defined(TRISC_PACK)
            const uint32_t at = (word & ~kMakes) - (arena + p.at_batches);
            note = notes + at / sizeof(GroupBatch) * sizeof(GroupNote);
            if (!tell(
                GroupNote{
                    batch.data,
                    p.y,
                    p.y_page + p.page_of(batch.tile),
                    batch.count,
                    p.grid.wide,
                    p.page_bytes(),
                    0,
                    p.page_bytes()
                }
            )) {
                break;
            }
#endif
        }
        step.leave();
        PACK((give(compute, tokens.done, kEnd)));
    }

}  // namespace nn

#endif
