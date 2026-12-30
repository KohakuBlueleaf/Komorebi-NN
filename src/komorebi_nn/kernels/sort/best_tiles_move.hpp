// The movers' parts of a topk over tiles: A reads a core's lines of tiles, B writes the
// values and places of each.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "best_tiles.h"

namespace nn {

    template <typename Core>
    __attribute__((noinline)) bool read_topk_tiles(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        if (block.bytes != sizeof(TileBests)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(TileBests) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        const TileBests p = *reinterpret_cast<const TileBests*>(arena);
        if (!give(core, work, arena)) {
            return false;
        }
        uint32_t word = 0, begun = 0;
        const uint32_t end = p.first(rank + 1, size);
        for (uint32_t line = p.first(rank, size); line != end; ++line, ++begun) {
            if (begun >= p.held && !take(core, freed, word)) {
                return false;
            }
            const uint32_t held = begun % p.held;
            const uint32_t at = arena + kBestLinesAt + held * sizeof(BestLine);
            BestLine& words = *reinterpret_cast<BestLine*>(at);
            words.places = arena + kBestDataAt + held * best_line_bytes(p.length);
            words.values = words.places + 32 * kBestMost * 4;
            words.from = words.values + 32 * kBestMost * 2;
            words.line = line;
            words.rows = least(32, p.rows - line * 32);
            for (uint32_t t = 0; t < p.length;) {
                const uint32_t to = least(p.length, t + kBestTogether);
                for (; t < to; ++t) {
                    noc_async_read(
                        page_noc(p.x, line * p.length + t, 2048, 0),
                        words.from + t * 2048,
                        2048
                    );
                }
                if (
                    !NN_TIMED(kReads, core.flushed(km::kFlushReads, km::kStReader)) ||
                    !give(core, work, at)
                ) {
                    return false;
                }
            }
        }
        for (uint32_t i = least(begun, p.held); i != 0; --i) {  // the last are written
            if (!take(core, freed, word)) {
                return false;
            }
        }
        return give(core, work, kEnd);
    }

    // `n` elements of dense rows, 1 << shift bytes each, from element `first` on.
    inline void write_dense(
        uint32_t from, uint32_t to, uint32_t first, uint32_t n, uint32_t shift
    ) {
        while (n != 0) {
            const uint32_t at = first % kPageItems, some = least(n, kPageItems - at);
            noc_async_write(
                from,
                page_noc(to, first / kPageItems, kPageItems << shift, at << shift),
                some << shift
            );
            from += some << shift;
            first += some;
            n -= some;
        }
    }

    template <typename Core>
    __attribute__((noinline)) bool write_topk_tiles(
        Core& core, uint32_t arena, uint32_t done, uint32_t freed
    ) {
        NN_PART();
        const TileBests& p = *reinterpret_cast<const TileBests*>(arena);
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return true;
            }
            const BestLine& words = *reinterpret_cast<const BestLine*>(at);
            const uint32_t first = words.line * 32 * p.k, n = words.rows * p.k;
            const uint32_t wide = p.made_wide();
            write_dense(words.places, p.places, first, n, 2);
            if (p.tiled) {
                write_dense(
                    words.values, p.values, words.line * wide * 1024, wide * 1024, 1
                );
            } else {
                write_dense(words.values, p.values, first, n, 1);
            }
            if (
                !NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter)) ||
                !give(core, freed, 1)
            ) {
                return false;
            }
        }
    }

}  // namespace nn
