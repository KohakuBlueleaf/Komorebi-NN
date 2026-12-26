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
        if (p.tail != Tail::None) {
            groups::make<true, true>(batch.count);
            groups::end_with(p.tail, batch.count);
        } else {
            p.type == kBf16 ? groups::make<true>(batch.count)
                            : groups::make<false>(batch.count);
        }
    }
#endif

#if defined(TRISC_PACK)
    // The sums of the tile column a batch ends.
    inline void fold_batch(
        const GroupNorm& p, uint32_t arena, const GroupBatch& batch
    ) {
        const GroupSeat& here = teams_of(p, arena, batch.turn).here;
        GroupParts(p, arena, here)
            .fold(here.column(batch.column), batch.tile + batch.count);
    }
#endif

    __attribute__((noinline)) void make_groups(
        km::Compute& compute, const GroupTokens& tokens
    ) {
        NN_PART();
        uint32_t arena = 0;
        if (!take(compute, tokens.work, arena)) {
            return;
        }
        invalidate_l1_cache();
        const GroupNorm& p = *reinterpret_cast<const GroupNorm*>(arena);
        // the statistics' notes stand after those of the batches
        uint32_t line = arena + p.at_lines;
        uint32_t note = arena + p.at_notes + (p.kept + p.places) * sizeof(GroupNote);
        PACK((clear_parts(p, arena)));
        GroupStep step(p, arena);
        (void)run_words(
            compute,
            arena,
            tokens,
            p,
            [](uint32_t) {},
            [&](const GroupBatch& batch) {
                step.add(
                    batch,
                    0,
                    [&] {
                        MATH((add_batch(p, batch)));
                    },
                    [&] {
                        PACK((fold_batch(p, arena, batch)));
                    },
                    [&] {
                        PACK((give(compute, tokens.drained, kAddedTwice)));
                    }
                );
            },
            [&](uint32_t t, uint32_t hop) {
#if defined(TRISC_PACK)
                const GroupTeams& teams = teams_of(p, arena, t);
                const GroupParts parts(p, arena, teams.here);
                join_turn(
                    p,
                    arena,
                    teams,
                    t,
                    hop,
                    [&](uint32_t held, uint32_t from, uint32_t count, uint32_t self) {
                        parts.join(held, from, count, self);
                    }
                );
#endif
            },
            [&](uint32_t t) {
#if defined(TRISC_PACK)
                const GroupParts parts(p, arena, teams_of(p, arena, t).here);
                parts.end();
                if (p.makes()) {
                    parts.make_factors();
                }
                (void)parts.tell(line, [&](const GroupNote& what) {
                    *reinterpret_cast<GroupNote*>(note) = what;
                    note += sizeof(GroupNote);
                    return give(compute, tokens.done, note - sizeof(GroupNote));
                });
#endif
            },
            [&](const GroupBatch& batch) {
                step.make(batch, arena + p.at_factors + batch.column * 4096, [&] {
                    MATH((make_batch(p, batch)));
                });
            }
        );
        step.finish();
        PACK((give(compute, tokens.done, kEnd)));
    }

}  // namespace nn

#endif
