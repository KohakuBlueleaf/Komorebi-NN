// Mover A's part of an nms: all boxes, or the pages of bits in order; and what pack
// makes next.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "nms.h"

namespace nn {

    // `count` pages side by side, no more than one transaction id counts.
    template <typename Core>
    inline bool read_pages(
        Core& core, uint32_t address, uint32_t first, uint32_t count, uint32_t to
    ) {
        constexpr uint32_t kAtOnce = 128;
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read(page_noc(address, first + i, 4096, 0), to + i * 4096, 4096);
            if (
                (i % kAtOnce == kAtOnce - 1 || i + 1 == count) &&
                !core.flushed(km::kFlushReads, km::kStReader)
            ) {
                return false;
            }
        }
        return true;
    }

    // Work for pack is a number over 0 and the half it uses; a half is free again by a
    // token of `freed`, of the second command by one of `drained`.
    template <typename Core>
    __attribute__((noinline)) bool read_nms(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t drained,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(Nms)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Nms) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        const Nms& call = *reinterpret_cast<const Nms*>(arena);
        const uint32_t pages = bit_pages(call);
        uint32_t half = 0, away = 0, word = 0;
        const auto settle = [&](uint32_t most) {
            for (; away > most; --away) {
                if (!take(core, call.decides ? drained : freed, word)) {
                    return false;
                }
            }
            return true;
        };
        const auto hand = [&](uint32_t number) {
            const bool given = give(core, work, (number + 1) << 1 | half);
            half ^= 1;
            ++away;
            return given;
        };
        if (call.decides) {
            if (!give(core, work, arena | kNmsBlock)) {
                return false;
            }
            for (uint32_t page = 0; page < pages; page += kNmsReadPages) {
                const uint32_t to = arena + kNmsReadAt + half * kNmsReadPages * 4096;
                if (
                    !settle(1) ||
                    !read_pages(
                        core, call.bits, page, least(pages - page, kNmsReadPages), to
                    ) ||
                    !hand(page)
                ) {
                    return false;
                }
            }
            // the flags are written
            return settle(0) && give(core, work, kEnd) && take(core, freed, word);
        }
        const uint32_t held = (call.count * 4 + kPageItems - 1) >> kPageShift;
        if (
            !read_pages(core, call.boxes, 0, held, arena + kNmsBoxesAt) ||
            !give(core, work, arena | kNmsBlock)
        ) {
            return false;
        }
        for (uint32_t page = rank; page < pages; page += size) {
            if (!settle(1) || !hand(page)) {
                return false;
            }
        }
        return give(core, work, kEnd) && settle(0);
    }

}  // namespace nn
