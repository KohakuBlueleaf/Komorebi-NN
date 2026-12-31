// Mover A's part of a recode: the core's own pages of the source, a half at a time.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "recode.h"

namespace nn {

    template <typename Core>
    __attribute__((noinline)) bool read_recode(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(Recode)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Recode) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        const Recode& call = *reinterpret_cast<const Recode*>(arena);
        if (!give(core, work, arena)) {
            return false;
        }
        const uint32_t bytes = tile_bytes(call.from);
        const uint32_t each = call.pages / size, more = call.pages % size;
        uint32_t page = each * rank + least(rank, more);
        const uint32_t end = page + each + (rank < more);
        uint32_t half = 0, away = 0, word = 0;
        for (; page < end; half ^= 1) {
            const uint32_t count = least(end - page, kRecodedAtOnce);
            if (away == 2) {  // the half's pages are written
                if (!take(core, freed, word)) {
                    return false;
                }
                --away;
            }
            const uint32_t to = arena + kRecodeReadAt + half * kRecodeHalf;
            for (uint32_t i = 0; i < count; ++i) {
                noc_async_read(
                    page_noc(call.source, page + i, bytes, 0), to + i * bytes, bytes
                );
            }
            if (!core.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            const uint32_t at = arena + kRecodeTasksAt + half * sizeof(RecodeTask);
            RecodeTask& task = *reinterpret_cast<RecodeTask*>(at);
            task.page = page;
            task.count = count;
            task.half = half;
            invalidate_l1_cache();
            if (!give(core, work, at)) {
                return false;
            }
            ++away;
            page += count;
        }
        for (; away != 0; --away) {
            if (!take(core, freed, word)) {
                return false;
            }
        }
        return give(core, work, kEnd);
    }

}  // namespace nn
