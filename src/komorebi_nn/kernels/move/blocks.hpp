// The movers' parts of a move by blocks: mover A reads blocks ahead, each with a tag of
// its own, and mover B writes the made ones.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "blocks.h"

namespace nn {

    // The part of a move that block `number` is of.
    inline const BlockPart& part_of(const Blocks& p, uint32_t number) {
        return p.part[number / (p.count / p.parts)];
    }

    // Calls visit(page, slot, offset) for each slot of block `number` on a side: what
    // it holds begins at byte `offset` of the page.
    template <typename Visit>
    inline void block_pages(
        const Blocks& p, const BlockSide& s, uint32_t number, Visit visit
    ) {
        const bool from = &s == &p.from;
        const BlockPart& first = part_of(p, number);
        number %= p.count / p.parts;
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
        uint32_t page = at[2] >> kPageShift;
        uint32_t offset = at[2] & (kPageItems - s.part);
        if (s.side.tiles) {
            page = at[0] * s.side.matrix + (at[1] >> 5) * s.side.wide + (at[2] >> 5);
            const uint32_t row = at[1] & (32 - s.part);
            offset = (row & 16) << 5 | (row & 15) << 4;
        }
        page += from ? first.from : first.to;
        offset <<= s.side.item;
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

    // The buffers of a command's tokens.
    struct BlockTokens {
        uint32_t work, ready, drained, freed;
    };

    // Lays a command's packed block out as the Blocks at `arena`; false: it is not one.
    __attribute__((noinline)) inline bool lay_out(
        const km::Block& block, uint32_t arena
    ) {
        uint32_t taken = 0;
        each_part(
            *reinterpret_cast<const Blocks*>(arena), [&](uint32_t at, uint32_t bytes) {
                if (bytes > block.bytes - taken || at + bytes > sizeof(Blocks)) {
                    return;  // and the sum is another
                }
                for (uint32_t end = taken + bytes; taken != end; taken += 4, at += 4) {
                    *l1_words(arena + at) = block.words[taken / 4];
                }
                invalidate_l1_cache();  // the next part's count is among these
                asm volatile("" ::: "memory");
            }
        );
        return block.bytes != 0 && taken == block.bytes;
    }

    // Mover A's part. A block's number in this core + 1 goes to compute, whole pages'
    // to mover B (`ready`), once it is here and a place for what it makes is free.
    template <typename Core>
    __attribute__((noinline)) bool read_blocks(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        const BlockTokens& tokens,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes == sizeof(Blocks)) {
            for (uint32_t i = 0; i < sizeof(Blocks) / 4; ++i) {
                l1_words(arena)[i] = block.words[i];
            }
            invalidate_l1_cache();
        } else if (!lay_out(block, arena)) {
            return false;
        }
        const Blocks& p = *reinterpret_cast<const Blocks*>(arena);
        const BlockSide& s = p.from;
        if (!give(core, tokens.work, arena)) {
            return false;
        }
        const bool whole = p.way == kWholePages;
        const uint32_t next = whole ? tokens.ready : tokens.work;
        core.consume(tokens.drained);
        core.consume(tokens.freed);
        const BlockShare share(p, rank, size);
        uint32_t asked = 0, given = 0, read = 0, written = 0;
        // Room for a block's source, and for its target where that is read too.
        const auto has_room = [&] {
            return (
                asked - read < s.rings && (p.keep == 0 || asked - written < p.to.rings)
            );
        };
        // Whether a block has more reads than its tag's counter holds.
        const bool many = 2 * s.slots + p.to.slots > NOC_MAX_TRANSACTION_ID_COUNT;
        // Asks for the pages of block `asked` on a side.
        const auto bring = [&](
            const BlockSide& side, uint32_t tag
        ) __attribute__((noinline)) {
            // fewer rows than a face has lie in its two halves of the tile
            const uint32_t packets = side.side.tiles && side.part < 16 ? 2 : 1;
            const uint32_t bytes = side.bytes / packets, face = 256 << side.side.item;
            const uint32_t to = block_at(side, arena, asked);
            const uint32_t page_bytes = kPageItems << side.side.item;
            const uint32_t number = share.number(asked);
            const uint32_t address = (
                &side == &p.from ? part_of(p, number).address : side.side.address
            );
            block_pages(
                p, side, number, [&](uint32_t page, uint32_t slot, uint32_t offset) {
                    for (uint32_t i = 0; i < packets; ++i) {
                        while (
                            many && noc_available_transactions(noc_index, tag) <= 1
                        ) {
                            // the tag's counter holds no more reads, or one, which may
                            // be the last, not counted yet (ReadRoom in
                            // contract/pages.hpp)
                        }
                        noc_async_read_one_packet(
                            page_noc(address, page, page_bytes, offset + i * face),
                            to + slot * side.bytes + i * bytes,
                            bytes
                        );
                    }
                }
            );
        };
        const auto step = [&] {
            bool moved = false;
            for (; read < given && unread(tokens.drained) != 0; ++read, moved = true) {
                cb_pop_front(tokens.drained, 1);
            }
            for (; written < given && unread(tokens.freed) != 0; moved = true) {
                cb_pop_front(tokens.freed, 1);
                ++written;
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
            if (asked < share.count && has_room()) {
                const uint32_t tag = 1 + asked % s.rings;
                noc_async_read_set_trid(tag);
                bring(s, tag);
                if (p.keep != 0) {
                    bring(p.to, tag);
                }
                noc_async_read_set_trid(0);  // the last read is counted from here on
                ++asked;
                return true;
            }
            return moved;
        };
        while (written < share.count || read < share.count) {
            if (!core.wait(step)) {
                return false;
            }
        }
        noc_async_read_set_trid(0);
        return give(core, next, kEnd);
    }

    // Mover B's part. Of a packed block it reads what mover A laid out, which is there
    // when the first token is.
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
        const bool all = block.bytes == sizeof(Blocks);
        const auto begun = [&] {
            return unread(ready) != 0 || unread(done) != 0;
        };
        if (!all && !core.wait(begun)) {
            return false;
        }
        invalidate_l1_cache();
        const Blocks& p = (
            *reinterpret_cast<const Blocks*>(
                all ? reinterpret_cast<uint32_t>(block.words) : arena
            )
        );
        const BlockSide& s = p.to;
        const BlockShare share(p, rank, size);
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
                p,
                s,
                share.number(word - 1),
                [&](uint32_t page, uint32_t slot, uint32_t) {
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
