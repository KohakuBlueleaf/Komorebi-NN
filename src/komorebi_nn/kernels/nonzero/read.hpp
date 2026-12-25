// Mover A's part of a nonzero: the source's pages, all of them to count, or those that
// hold the places of a core's pages, found by the counts.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "nonzero.h"

namespace nn {

    template <typename Core>
    class NonzeroReader {
    public:
        NonzeroReader(
            Core& core,
            const Nonzero& call,
            uint32_t arena,
            uint32_t work,
            uint32_t freed
        ) :
            core_(core), call_(call), arena_(arena), work_(work), freed_(freed) {
        }

        bool run(uint32_t rank, uint32_t size) {
            const bool fine = call_.counts_only ? count(rank, size) : place(rank, size);
            return fine && give(core_, work_, kEnd) && settle(0);
        }

    private:
        bool count(uint32_t rank, uint32_t size) {
            const uint32_t units = (call_.pages + kCountedPages - 1) / kCountedPages;
            const uint32_t end = units * (rank + 1) / size;
            for (uint32_t unit = units * rank / size; unit < end; ++unit) {
                const uint32_t first = unit * kCountedPages;
                const uint32_t pages = least(call_.pages - first, kCountedPages);
                if (!settle(1)) {
                    return false;
                }
                for (uint32_t i = 0; i < pages; ++i) {
                    add(first + i);
                }
                if (!hand()) {
                    return false;
                }
            }
            return true;
        }

        bool place(uint32_t rank, uint32_t size) {
            // the core's words, and the places they are of
            const uint32_t words = call_.found * call_.rank;
            const uint32_t pages = (words + kPageItems - 1) >> kPageShift;
            const uint32_t begin = (pages * rank / size) << kPageShift;
            const uint32_t end = (
                least((pages * (rank + 1) / size) << kPageShift, words)
            );
            const uint32_t from = begin / call_.rank;
            const uint32_t to = (end + call_.rank - 1) / call_.rank;
            const uint32_t most = 8 / call_.rank;  // pages whose places fit a half
            const uint32_t counts = arena_ + kNonzeroCountsAt;
            uint32_t before = 0;
            for (uint32_t page = 0; page < call_.pages && before < to; ++page) {
                const uint32_t item = page & (kPageItems - 1);
                if (item == 0) {
                    noc_async_read(
                        page_noc(call_.counts, page >> kPageShift, 4096, 0),
                        counts,
                        4096
                    );
                    if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                        return false;
                    }
                    invalidate_l1_cache();
                }
                const uint32_t held = l1_words(counts)[item];
                if (held != 0 && before + held > from) {
                    if (task_.pages == 0 && !settle(1)) {
                        return false;
                    }
                    if (before < from) {
                        task_.skip = from - before;
                    }
                    add(page);
                    if (task_.pages == most && !hand()) {
                        return false;
                    }
                }
                before += held;
            }
            return task_.pages == 0 || hand();
        }

        void add(uint32_t page) {
            const uint32_t bytes = kPageItems << item_shift(call_.type);
            const uint32_t to = arena_ + kNonzeroReadAt + half_ * kNonzeroReadBytes;
            noc_async_read(
                page_noc(call_.source, call_.first + page, bytes, 0),
                to + task_.pages * 4096,
                bytes
            );
            task_.numbers[task_.pages++] = page;
        }

        bool hand() {
            if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            NonzeroTask* at = (
                reinterpret_cast<NonzeroTask*>(arena_ + kNonzeroTasksAt) + half_
            );
            task_.half = half_;
            *at = task_;
            task_.pages = task_.skip = 0;
            half_ ^= 1;
            ++away_;
            return give(core_, work_, reinterpret_cast<uint32_t>(at));
        }

        // At most `most` tasks are not written yet.
        bool settle(uint32_t most) {
            uint32_t word = 0;
            for (; away_ > most; --away_) {
                if (!take(core_, freed_, word)) {
                    return false;
                }
            }
            return true;
        }

        Core& core_;
        const Nonzero& call_;
        const uint32_t arena_, work_, freed_;
        uint32_t half_ = 0, away_ = 0;
        NonzeroTask task_ = {};
    };

    template <typename Core>
    __attribute__((noinline)) bool read_nonzero(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(Nonzero)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Nonzero) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        // the place in its pages that the core's first word has, for pack
        const Nonzero& call = *reinterpret_cast<const Nonzero*>(arena);
        const uint32_t words = call.found * call.rank;
        const uint32_t pages = (words + kPageItems - 1) >> kPageShift;
        if (
            !give(core, work, arena) || !give(core, work, pages * rank / size + 1) ||
            !give(core, work, pages * (rank + 1) / size + 1)
        ) {
            return false;
        }
        NonzeroReader<Core> reader(core, call, arena, work, freed);
        return reader.run(rank, size);
    }

}  // namespace nn
