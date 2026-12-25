// Compute's part of a normalisation of groups: each batch of the run added up as it
// lands, the parts of cells shared with other cores joined, then y in x's place.
#pragma once

#include <stdint.h>

#include "group_parts.hpp"
#include "group_step.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_MATH)
    // A batch's part of its tile column's sums.
    inline void add_batch(const GroupNorm& p, const GroupBatch& batch) {
        const bool ragged = batch.flags & kRaggedRows;
        const bool half = p.type == kBf16 && !ragged;
        if (ragged && p.type == kBf16) {
            raise_half(0);
        }
        if (batch.flags & kColumnBegins) {
            const uint32_t lines = ragged ? p.lines : 32;
            half ? groups::begin<true>(lines) : groups::begin<false>(lines);
        }
        if (ragged) {
            groups::pad(p.lines);
        }
        half ? groups::add<true>(batch.count) : groups::add<false>(batch.count);
    }

    inline void make_batch(const GroupNorm& p, const GroupBatch& batch) {
        p.type == kBf16 ? groups::make<true>(batch.count)
                        : groups::make<false>(batch.count);
    }
#endif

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
                    0,
                    [&] {
                        MATH((add_batch(p, batch)));
                    },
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
                const auto join = [&](
                    uint32_t side, uint32_t from, uint32_t count, uint32_t self
                ) {
                    PACK((parts.join(side, from, count, self)));
                };
                if (!join_groups(compute, p, teams, tokens, join)) {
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
            step.make(batch, arena + p.at_factors + which * 4096, [&] {
                MATH((make_batch(p, batch)));
            });
#if defined(TRISC_PACK)
            const uint32_t at = (word & ~kMakes) - (arena + p.at_batches);
            note = notes + at / sizeof(GroupBatch) * sizeof(GroupNote);
            if (!tell(note_of(p, batch))) {
                break;
            }
#endif
        }
        step.leave();
        PACK((give(compute, tokens.done, kEnd)));
    }

}  // namespace nn

#endif
