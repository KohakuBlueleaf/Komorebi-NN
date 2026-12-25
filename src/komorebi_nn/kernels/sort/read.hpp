// Mover A's part of a sort: brings a run's values; of a merge: finds where each output
// page's keys lie in the two runs and brings them.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "sort.h"

namespace nn {

    template <typename Core>
    class SortReader {
    public:
        SortReader(
            Core& core, const Sort& call, uint32_t arena, uint32_t work, uint32_t freed
        ) :
            core_(core), call_(call), arena_(arena), work_(work), freed_(freed) {
        }

        bool run(uint32_t rank, uint32_t size) {
            const bool fine = call_.merge ? merges(rank, size) : sorts(rank, size);
            return fine && give(core_, work_, kEnd) && settle(0);
        }

    private:
        // ---- runs ----

        bool sorts(uint32_t rank, uint32_t size) {
            const uint32_t runs = (call_.n + call_.span - 1) / call_.span;
            const uint32_t units = (
                runs > 1
                    ? call_.lines * runs
                    : (call_.lines + call_.group - 1) / call_.group
            );
            const uint32_t end = units * (rank + 1) / size;
            for (uint32_t u = units * rank / size; u < end; ++u) {
                uint32_t line = u * call_.group, at = 0, lines = 1, items = 0;
                if (runs > 1) {
                    line = u / runs;
                    at = (u - line * runs) * call_.span;
                    items = least(call_.n - at, call_.span);
                } else {
                    lines = least(call_.lines - line, call_.group);
                    items = lines * call_.n;
                }
                const uint32_t from = call_.first + line * call_.n + at;
                // the source's place is free when the run before is written
                if (!settle(0)) {
                    return false;
                }
                const uint32_t shift = item_shift(call_.type);
                const uint32_t page = from >> kPageShift, bytes = kPageItems << shift;
                const uint32_t pages = ((from + items - 1) >> kPageShift) - page + 1;
                const uint32_t to = arena_ + kSortDataAt;
                for (uint32_t i = 0; i < pages; ++i) {
                    noc_async_read(
                        page_noc(call_.source, page + i, bytes, 0),
                        to + i * bytes,
                        bytes
                    );
                }
                const uint32_t a = to + ((from & (kPageItems - 1)) << shift);
                if (!hand({a, items, at, 0, u * call_.to_pages, lines, 0})) {
                    return false;
                }
            }
            return true;
        }

        // ---- merges ----

        bool merges(uint32_t rank, uint32_t size) {
            const uint32_t runs = (call_.n + call_.span - 1) / call_.span;
            const uint32_t pairs = (runs + 1) / 2, each = call_.to_pages;
            const uint32_t pages = call_.lines * pairs * each;
            uint32_t page = pages * rank / size;
            const uint32_t end = pages * (rank + 1) / size;
            while (page < end) {
                const uint32_t pair = page / each, line = pair / pairs;
                const uint32_t run = 2 * (pair - line * pairs);
                const uint32_t pair_end = least(end, (pair + 1) * each);
                const uint32_t from = (line * runs + run) * call_.from_pages;
                if (!merge(run, from, page, page - pair * each, pair_end)) {
                    return false;
                }
                page = pair_end;
            }
            return true;
        }

        // Output pages [page, end) of a pair, `skip` of its pages before them.
        bool merge(
            uint32_t run, uint32_t from, uint32_t page, uint32_t skip, uint32_t end
        ) {
            length_[0] = run_items(call_, run * call_.span);
            length_[1] = run_items(call_, (run + 1) * call_.span);
            page_[0] = from;
            page_[1] = from + call_.from_pages;
            const uint32_t all = least(length_[0] + length_[1], call_.keep);
            uint32_t done = skip * kPageItems;
            if (done >= all) {
                return true;
            }
            uint32_t a = 0;
            if (done != 0 && !split(0, 0, done, a, [&](uint32_t side, uint32_t i) {
                return probe(side, i);
            })) {
                return false;
            }
            uint32_t b = done - a;
            // the rings are free: nothing on its way reads them
            if (!settle(0)) {
                return false;
            }
            next_[0] = a >> kPageShift;
            next_[1] = b >> kPageShift;
            for (; page < end && done < all; ++page) {
                const uint32_t n = least(all - done, kPageItems);
                if (!settle(1) || !bring(0, a + n) || !bring(1, b + n)) {
                    return false;
                }
                if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                    return false;
                }
                invalidate_l1_cache();
                uint32_t of_a = 0;
                split(a, b, n, of_a, [&](uint32_t side, uint32_t i) {
                    return *l1_words(ring(side) + (i & (kRingItems - 1)) * 4);
                });
                if (!hand({a, of_a, b, n - of_a, page, 1, half_})) {
                    return false;
                }
                half_ = half_ + 1 == kMergeHalves ? 0 : half_ + 1;
                a += of_a;
                b += n - of_a;
                done += n;
            }
            return true;
        }

        // How many of the next n of the merged runs, from a and b on, are the first's:
        // of equal keys its own come first.
        template <typename Key>
        bool split(uint32_t a, uint32_t b, uint32_t n, uint32_t& of_a, Key key) {
            const uint32_t left_a = length_[0] - a, left_b = length_[1] - b;
            uint32_t low = n > left_b ? n - left_b : 0, high = least(n, left_a);
            while (low < high) {
                const uint32_t middle = (low + high) >> 1;
                const uint32_t x = key(0, a + middle), y = key(1, b + n - middle - 1);
                if (failed_) {
                    return false;
                }
                if (x <= y) {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            of_a = low;
            return true;
        }

        // One key from its bank.
        uint32_t probe(uint32_t side, uint32_t i) {
            const uint32_t item = i & (kPageItems - 1), at = arena_ + kProbeAt;
            noc_async_read(
                page_noc(
                    call_.source, page_[side] + (i >> kPageShift), 4096, item / 16 * 64
                ),
                at,
                64
            );
            if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                failed_ = true;
                return 0;
            }
            invalidate_l1_cache();
            return *l1_words(at + item % 16 * 4);
        }

        uint32_t ring(uint32_t side) const {
            return arena_ + kRingsAt + side * 2 * kRingBytes;
        }

        // A side's pages up to its element `end`, as far as it goes, in its rings.
        bool bring(uint32_t side, uint32_t end) {
            const uint32_t last = least(end, length_[side]) + kPageItems - 1;
            for (; next_[side] < last >> kPageShift; ++next_[side]) {
                const uint32_t to = ring(side) + (next_[side] & 3) * 4096;
                const uint32_t page = page_[side] + next_[side];
                noc_async_read(page_noc(call_.source, page, 4096, 0), to, 4096);
                noc_async_read(
                    page_noc(call_.source_places, page, 4096, 0), to + kRingBytes, 4096
                );
            }
            return true;
        }

        // ---- tokens ----

        // What was read has come; pack does `task`.
        bool hand(const SortTask& task) {
            SortTask* at = (
                reinterpret_cast<SortTask*>(arena_ + kSortTasksAt) + task.half
            );
            if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            *at = task;
            ++away_;
            return give(core_, work_, reinterpret_cast<uint32_t>(at));
        }

        // At most `most` tasks are not written yet: each comes back twice.
        bool settle(uint32_t most) {
            uint32_t word = 0;
            for (; away_ > most; --away_) {
                if (!take(core_, freed_, word) || !take(core_, freed_, word)) {
                    return false;
                }
            }
            return true;
        }

        Core& core_;
        const Sort& call_;
        const uint32_t arena_, work_, freed_;
        uint32_t away_ = 0, half_ = 0;
        bool failed_ = false;
        // the pair at hand: each run's elements, first page and next page to bring
        uint32_t length_[2] = {0, 0}, page_[2] = {0, 0}, next_[2] = {0, 0};
    };

    template <typename Core>
    __attribute__((noinline)) bool read_sort(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(Sort)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Sort) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        if (!give(core, work, arena)) {
            return false;
        }
        const Sort& call = *reinterpret_cast<const Sort*>(arena);
        return SortReader<Core>(core, call, arena, work, freed).run(rank, size);
    }

}  // namespace nn
