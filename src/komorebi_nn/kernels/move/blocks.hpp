// The movers' parts of a move by blocks: mover A reads blocks ahead, each with a tag of
// its own, and mover B writes the made ones.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "blocks.h"

namespace nn {

    // Calls visit(page, slot) for each page of block `number` on a side, from byte
    // `offset` of the page on.
    template <typename Visit>
    inline void block_pages(
        const Blocks& p, const BlockSide& s, uint32_t number, Visit visit
    ) {
        const bool from = &s == &p.from;
        const uint32_t each = p.count / p.parts;
        const BlockPart& part = p.part[number / each];
        number %= each;
        uint32_t at[3] = {
            uint32_t(s.side.at.m), uint32_t(s.side.at.r), uint32_t(s.side.at.c)
        };
        uint32_t last = 0;  // a bit for each loop whose last block this is
        for (uint32_t i = p.loops; i-- > 0;) {
            const BlockLoop& loop = p.loop[i];
            uint32_t turn = 0;
            if (loop.blocks > 1) {
                const uint32_t rest = number / loop.blocks;
                turn = number - rest * loop.blocks;
                number = rest;
            }
            const BlockStep& step = from ? loop.from : loop.to;
            at[step.axis] += turn * loop.each * step.step;
            last |= (turn + 1 == loop.blocks) << i;
        }
        uint32_t page = at[2] >> kPageShift, offset = 0;
        if (s.side.tiles) {
            page = at[0] * s.side.matrix + (at[1] >> 5) * s.side.wide + (at[2] >> 5);
            offset = (
                (at[1] & 16) != 0 && s.bytes != kPageItems << s.side.item ? s.bytes : 0
            );
        }
        page += from ? part.from : part.to;
        uint32_t counts[kMostSpans], turns[kMostSpans];
        for (uint32_t i = 0; i < s.spans; ++i) {
            const PageSpan& span = s.span[i];
            counts[i] = (last >> span.loop) & 1 ? span.last : span.count;
            turns[i] = 0;
        }
        uint32_t slot = 0;
        for (;;) {
            visit(page, slot, offset);
            uint32_t i = 0;
            for (; i < s.spans; ++i) {
                const PageSpan& span = s.span[i];
                page += span.pages;
                slot += span.slots;
                if (++turns[i] < counts[i]) {
                    break;
                }
                page -= counts[i] * span.pages;
                slot -= counts[i] * span.slots;
                turns[i] = 0;
            }
            if (i == s.spans) {
                return;
            }
        }
    }

    // Where block `index` of a core lies in L1.
    inline uint32_t block_at(const BlockSide& s, uint32_t arena, uint32_t index) {
        return arena + s.at + index % s.rings * s.slots * s.bytes;
    }

}  // namespace nn

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Mover A's part. Each block's number + 1 goes to compute, or for whole pages to
    // mover B (`ready`), once it is here and a place for what it makes is free.
    template <typename Core>
    __attribute__((noinline)) bool read_blocks(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t ready,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(Blocks)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Blocks) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        const Blocks& p = *reinterpret_cast<const Blocks*>(arena);
        const BlockSide& s = p.from;
        const uint32_t first = p.count * rank / size;
        const uint32_t count = p.count * (rank + 1) / size - first;
        if (!give(core, work, arena)) {
            return false;
        }
        const bool whole = p.way == kWholePages;
        const uint32_t next = whole ? ready : work;
        core.consume(drained);
        core.consume(freed);
        uint32_t asked = 0, given = 0, read = 0, written = 0;
        const auto step = [&] {
            bool moved = false;
            for (; read < given && unread(drained) != 0; ++read, moved = true) {
                cb_pop_front(drained, 1);
            }
            for (; written < given && unread(freed) != 0; ++written, moved = true) {
                cb_pop_front(freed, 1);
            }
            read = whole ? written : read;
            if (
                given < asked && given - written < p.to.rings &&
                ncrisc_noc_read_with_transaction_id_flushed(
                    noc_index, 1 + given % s.rings
                )
            ) {
                ++given;
                return give(core, next, given);
            }
            if (asked < count && asked - read < s.rings) {
                const uint32_t tag = 1 + asked % s.rings;
                noc_async_read_set_trid(tag);
                const uint32_t to = block_at(s, arena, asked);
                const uint32_t page_bytes = kPageItems << s.side.item;
                block_pages(
                    p,
                    s,
                    first + asked,
                    [&](uint32_t page, uint32_t slot, uint32_t offset) {
                        while (
                            s.slots > NOC_MAX_TRANSACTION_ID_COUNT &&
                            noc_available_transactions(noc_index, tag) == 0
                        ) {
                            // the tag's counter holds no more reads
                        }
                        noc_async_read_one_packet(
                            page_noc(s.side.address, page, page_bytes, offset),
                            to + slot * s.bytes,
                            s.bytes
                        );
                    }
                );
                ++asked;
                return true;
            }
            return moved;
        };
        while (written < count || read < count) {
            if (!core.wait(step)) {
                return false;
            }
        }
        noc_async_read_set_trid(0);
        return give(core, next, kEnd);
    }

    // Mover B's part.
    template <typename Core>
    __attribute__((noinline)) bool write_blocks(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t ready,
        uint32_t done,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(Blocks)) {
            return false;
        }
        const Blocks& p = (
            *reinterpret_cast<const Blocks*>(reinterpret_cast<uint32_t>(block.words))
        );
        const BlockSide& s = p.to;
        const uint32_t first = p.count * rank / size;
        const uint32_t made = p.way == kWholePages ? ready : done;
        for (uint32_t word = 0;;) {
            if (!take(core, made, word)) {
                return false;
            }
            if (word == kEnd) {
                return true;
            }
            const uint32_t from = block_at(s, arena, word - 1);
            block_pages(
                p, s, first + word - 1, [&](uint32_t page, uint32_t slot, uint32_t) {
                    noc_async_write_one_packet(
                        from + slot * s.bytes,
                        page_noc(s.side.address, page, s.bytes, 0),
                        s.bytes
                    );
                }
            );
            if (!core.flushed(km::kFlushSent, km::kStWriter) || !give(core, freed, 1)) {
                return false;
            }
        }
    }

}  // namespace nn

#endif
