// Mover A's part of a max pooling: the rows of the source under each piece of a row of
// the result, in the order of the windows.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "pool.h"

namespace nn {

    template <typename Core>
    class PoolReader {
    public:
        PoolReader(
            Core& core,
            const Pool& call,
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
            freed_(freed),
            bytes_(kPageItems << item_shift(call.type)),
            room_(kPoolReadBytes / bytes_) {
        }

        bool run(uint32_t rank, uint32_t size) {
            const uint32_t width = call_.out[2] * call_.channels;
            const uint32_t end = call_.pages * (rank + 1) / size;
            for (uint32_t page = call_.pages * rank / size; page < end;) {
                task_.page = page;
                task_.pages = least(end - page, kPoolPages);
                const uint32_t begin = page << kPageShift;
                page += task_.pages;
                const uint32_t stop = least(page << kPageShift, call_.count);
                for (uint32_t at = begin; at < stop; at += task_.items) {
                    const uint32_t line = at / width;
                    task_.from = at - line * width;
                    task_.to = at - begin;
                    task_.items = least(stop - at, width - task_.from);
                    if (!fold(line, at, stop)) {
                        return false;
                    }
                }
                task_.made ^= 1;
            }
            return give(core_, work_, kEnd) && settle(0);
        }

    private:
        // The source's pixels under the task's elements.
        void span() {
            const int32_t stride = call_.stride[2], before = call_.before[2];
            const int32_t reach = (call_.kernel[2] - 1) * call_.dilation[2] + 1;
            const int32_t low = task_.from / call_.channels * stride - before;
            const int32_t high = (
                (task_.from + task_.items - 1) / call_.channels * stride - before +
                reach
            );
            const int32_t width = call_.in[2];
            task_.pixel = low < 0 ? 0 : low;
            task_.end = high > width ? width : high;
            if (high <= 0 || low >= width) {
                task_.pixel = task_.end = 0;
            }
        }

        uint32_t pages_of(uint32_t pixels) const {  // wherever they begin
            return (pixels * call_.channels >> kPageShift) + 2;
        }

        // Where row k of a window lies in dimension d; false: outside.
        bool inside(uint32_t d, uint32_t window, uint32_t k, uint32_t& at) const {
            at = window * call_.stride[d] - call_.before[d] + k * call_.dilation[d];
            return at < call_.in[d];  // a place before 0 is a large number
        }

        // The result's elements from `at` on, as many of the row as fit.
        bool fold(uint32_t line, uint32_t at, uint32_t stop) {
            const uint32_t tall = call_.kernel[0] * call_.kernel[1];
            span();
            while (
                task_.items > kPageItems &&
                tall * pages_of(task_.end - task_.pixel) > room_
            ) {
                task_.items >>= 1;
                span();
            }
            const uint32_t y = line % call_.out[1], deep = line / call_.out[1];
            const uint32_t z = deep % call_.out[0], image = deep / call_.out[0];
            const uint32_t pixel = task_.pixel, end = task_.end;
            // a row too wide comes in pieces, each a task
            const uint32_t most = ((room_ - 2) << kPageShift) / call_.channels;
            const uint32_t piece = least(end - pixel, most);
            const uint32_t rows = (
                piece < end - pixel ? 1 : least(room_ / pages_of(piece), kPoolRows)
            );
            task_.begins = 1;
            task_.ends = 0;
            task_.place = kNoPlace;
            for (uint32_t a = 0; a < call_.kernel[0]; ++a) {
                uint32_t from_z = 0, from_y = 0;
                if (!inside(0, z, a, from_z)) {
                    continue;
                }
                for (uint32_t b = 0; b < call_.kernel[1]; ++b) {
                    if (!inside(1, y, b, from_y)) {
                        continue;
                    }
                    const uint32_t row = from_z * call_.in[1] + from_y;
                    const uint32_t place = row * call_.in[2];
                    if (task_.place == kNoPlace) {
                        task_.place = place;
                    }
                    const uint32_t first = (
                        image * call_.in[0] * call_.in[1] * call_.in[2] + place
                    );
                    for (uint32_t i = pixel; i < end; i += piece) {
                        if (task_.rows == rows && !hand()) {
                            return false;
                        }
                        task_.pixel = i;
                        task_.end = least(i + piece, end);
                        if (!add(first, place)) {
                            return false;
                        }
                    }
                }
            }
            task_.ends = at + task_.items == stop;
            return hand();
        }

        // Pixels [pixel, end) of the row whose pixel 0 is the source's pixel `first`.
        bool add(uint32_t first, uint32_t place) {
            if (task_.rows == 0 && !settle(1)) {
                return false;
            }
            const uint32_t channels = call_.channels;
            const uint32_t from = call_.first + (first + task_.pixel) * channels;
            const uint32_t last = from + (task_.end - task_.pixel) * channels - 1;
            const uint32_t half = arena_ + kPoolReadAt + half_ * kPoolReadBytes;
            task_.row[task_.rows++] = {
                half + used_ * bytes_ +
                    ((from & (kPageItems - 1)) << item_shift(call_.type)),
                place
            };
            for (
                uint32_t page = from >> kPageShift; page <= last >> kPageShift; ++page
            ) {
                noc_async_read(
                    page_noc(call_.source, page, bytes_, 0),
                    half + used_++ * bytes_,
                    bytes_
                );
            }
            return true;
        }

        bool hand() {
            if (!settle(1) || !core_.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            PoolTask* at = reinterpret_cast<PoolTask*>(arena_ + kPoolTasksAt) + half_;
            const uint32_t words = (
                (sizeof(PoolTask) - (kPoolRows - task_.rows) * sizeof(PoolRow)) / 4
            );
            const uint32_t* from = reinterpret_cast<const uint32_t*>(&task_);
            for (uint32_t i = 0; i < words; ++i) {
                reinterpret_cast<uint32_t*>(at)[i] = from[i];
            }
            ends_[(oldest_ + away_++) & 1] = task_.ends;
            half_ ^= 1;
            task_.rows = used_ = task_.begins = 0;
            return give(core_, work_, reinterpret_cast<uint32_t>(at));
        }

        // At most `most` tasks are still folded or written.
        bool settle(uint32_t most) {
            uint32_t word = 0;
            for (; away_ > most; --away_, oldest_ ^= 1) {
                const bool fine = (
                    ends_[oldest_]
                        ? take(core_, freed_, word) && take(core_, freed_, word)
                        : take(core_, drained_, word)
                );
                if (!fine) {
                    return false;
                }
            }
            return true;
        }

        Core& core_;
        const Pool& call_;
        const uint32_t arena_, work_, drained_, freed_;
        const uint32_t bytes_, room_;   // a page's, and the pages of a half
        uint32_t half_ = 0, used_ = 0;  // where rows go, and its pages taken
        uint32_t ends_[2] = {0, 0}, oldest_ = 0, away_ = 0;
        PoolTask& task_ = *reinterpret_cast<PoolTask*>(arena_ + kPoolDraftAt);
    };

    template <typename Core>
    __attribute__((noinline)) bool read_pool(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(Pool)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Pool) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        l1_words(arena + kPoolDraftAt)[0] = 0;  // made
        l1_words(arena + kPoolDraftAt)[offsetof(PoolTask, rows) / 4] = 0;
        invalidate_l1_cache();
        if (!give(core, work, arena)) {
            return false;
        }
        const Pool& call = *reinterpret_cast<const Pool*>(arena);
        PoolReader<Core> reader(core, call, arena, work, drained, freed);
        return reader.run(rank, size);
    }

}  // namespace nn
