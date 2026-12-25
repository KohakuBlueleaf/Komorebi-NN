// Mover A's part of a scan: what the lines before a core's pages come to, then the
// source of its pages.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "scan.h"

namespace nn {

    template <typename Core>
    class ScanReader {
    public:
        ScanReader(
            Core& core,
            const Scan& call,
            uint32_t arena,
            uint32_t work,
            uint32_t drained,
            uint32_t freed
        ) :
            core_(core),
            call_(call),
            arena_(arena),
            work_(work),
            drained_(drained),
            freed_(freed) {
        }

        bool run(uint32_t rank, uint32_t size) {
            const uint32_t begin = first_of(rank, size);
            const uint32_t end = first_of(rank + 1, size);
            bool fine = true;
            if (call_.totals) {
                const uint32_t line = end - end % call_.n;
                if (rank + 1 != size && line != end) {  // the next core's line goes on
                    page_ = rank;
                    fine = pass(line > begin ? line : begin, end, kPass, kTotal);
                }
            } else {
                const uint32_t line = begin - begin % call_.n;
                if (line != begin) {
                    fine = (
                        call_.states != 0
                            ? carry(line, rank, size)
                            : pass(line, begin, kPass, kPass)
                    );
                }
                page_ = begin >> kPageShift;
                fine = fine && pass(begin, end, kWritten, kWritten);
            }
            return fine && give(core_, work_, kEnd) && settle(0);
        }

    private:
        // The first element of a core's pages.
        uint32_t first_of(uint32_t rank, uint32_t size) const {
            const uint32_t page = call_.pages * rank / size;
            return least(page << kPageShift, call_.count);
        }

        // The totals of the cores from the one that holds element `line` to this one.
        bool carry(uint32_t line, uint32_t rank, uint32_t size) {
            uint32_t from = rank - 1;
            while (first_of(from, size) > line) {
                --from;
            }
            const uint32_t at = arena_ + kScanStatesAt;
            for (uint32_t i = from; i < rank; ++i) {
                noc_async_read(
                    page_noc(call_.states, i, 64, 0), at + (i - from) * 64, 64
                );
            }
            return hand({kCarry, at, rank - from, 0, 0, half_});
        }

        // Elements [from, end) in tasks of `kind`, the last of them of `last`.
        bool pass(uint32_t from, uint32_t end, ScanKind kind, ScanKind last) {
            const uint32_t shift = item_shift(call_.type), bytes = kPageItems << shift;
            while (from < end) {
                const uint32_t items = least(end - from, kScanPages * kPageItems);
                if (!settle(1)) {
                    return false;
                }
                const uint32_t at = call_.first + from, page = at >> kPageShift;
                const uint32_t pages = ((at + items - 1) >> kPageShift) - page + 1;
                const uint32_t to = arena_ + kScanReadAt + half_ * kScanReadBytes;
                for (uint32_t i = 0; i < pages; ++i) {
                    noc_async_read(
                        page_noc(call_.source, page + i, bytes, 0),
                        to + i * bytes,
                        bytes
                    );
                }
                const uint32_t skew = (at & (kPageItems - 1)) << shift;
                const ScanKind now = from + items == end ? last : kind;
                if (!hand({now, to + skew, items, from, page_, half_})) {
                    return false;
                }
                from += items;
                page_ += now == kWritten ? kScanPages : 0;
            }
            return true;
        }

        bool hand(const ScanTask& task) {
            if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            ScanTask* at = (
                reinterpret_cast<ScanTask*>(arena_ + kScanTasksAt) + task.half
            );
            *at = task;
            away_[(oldest_ + count_++) & 1] = task.kind;
            half_ ^= 1;
            return give(core_, work_, reinterpret_cast<uint32_t>(at));
        }

        // At most `most` tasks are still read or written.
        bool settle(uint32_t most) {
            uint32_t word = 0;
            for (; count_ > most; --count_, oldest_ ^= 1) {
                const uint32_t kind = away_[oldest_];
                if (kind == kCarry || kind == kPass) {
                    if (!take(core_, drained_, word)) {
                        return false;
                    }
                    continue;
                }
                const bool two = kind == kWritten && call_.places != 0;
                if (!take(core_, freed_, word) || (two && !take(core_, freed_, word))) {
                    return false;
                }
            }
            return true;
        }

        Core& core_;
        const Scan& call_;
        const uint32_t arena_, work_, drained_, freed_;
        uint32_t page_ = 0, half_ = 0;
        uint32_t away_[2] = {0, 0}, oldest_ = 0, count_ = 0;  // the kinds, in order
    };

    template <typename Core>
    __attribute__((noinline)) bool read_scan(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(Scan)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Scan) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        if (!give(core, work, arena)) {
            return false;
        }
        const Scan& call = *reinterpret_cast<const Scan*>(arena);
        ScanReader<Core> reader(core, call, arena, work, drained, freed);
        return reader.run(rank, size);
    }

}  // namespace nn
