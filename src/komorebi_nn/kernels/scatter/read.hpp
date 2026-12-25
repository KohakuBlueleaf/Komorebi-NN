// Mover A's part of a scatter: scans the index for the updates of its windows and
// brings the target's pages they touch and their sources.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "scatter.h"

namespace nn {

    template <typename Core>
    class ScatterReader {
    public:
        ScatterReader(
            Core& core,
            const Scatter& call,
            uint32_t arena,
            uint32_t work,
            uint32_t drained,
            uint32_t freed,
            uint64_t outside
        ) :
            core_(core),
            call_(call),
            arena_(arena),
            work_(work),
            drained_(drained),
            freed_(freed),
            item_(item_shift(call.type)),
            outside_(outside) {
            begin();
        }

        // Windows [first, end).
        bool run(uint32_t first, uint32_t end) {
            const uint32_t bands = (call_.wide + call_.columns - 1) / call_.columns;
            // the core's own range, in windows of whole rows
            low_ = first / bands * call_.rows * (call_.tiles ? 32 : call_.wide << 10);
            high_ = (
                (end + bands - 1) / bands * call_.rows *
                (call_.tiles ? 32 : call_.wide << 10)
            );
            again_ = end - first > bands;
            for (uint32_t w = first; w < end; ++w) {
                if (!open(w) || !(call_.tiles ? tiles() : dense()) || !close()) {
                    return false;
                }
            }
            return (
                give(core_, work_, kEnd) && settle(owed_[0] + owed_[1]) &&
                (filled_ == 0 || drain())
            );
        }

    private:
        // ---- windows ----

        bool open(uint32_t number) {
            half_ ^= 1;
            if (!settle(owed_[half_])) {
                return false;
            }
            owed_[half_] = 0;
            window_ = (
                reinterpret_cast<ScatterWindow*>(
                    arena_ + kScatterWindowsAt + half_ * sizeof(ScatterWindow)
                )
            );
            const uint32_t bands = (call_.wide + call_.columns - 1) / call_.columns;
            const uint32_t turn = number / bands;
            first_row_ = turn * call_.rows;
            first_column_ = (number - turn * bands) * call_.columns;
            data_ = arena_ + kWindowsAt + half_ * kWindowPages * 4096;
            page_ = first_row_ * call_.wide + first_column_;
            touched_[0] = touched_[1] = 0;
            return true;
        }

        // The window ends with the tasks at hand.
        bool close() {
            if ((touched_[0] | touched_[1]) == 0) {
                half_ ^= 1;  // nothing landed: its place stays free
                return true;
            }
            *window_ = {
                data_,
                page_,
                arena_ + kScatterSlotsAt + half_ * kWindowPages * 64,
                {touched_[0], touched_[1]},
                {}
            };
            return flush(reinterpret_cast<uint32_t>(window_));
        }

        // Mover B has written `count` more pages.
        bool settle(uint32_t count) {
            uint32_t word = 0;
            for (; count != 0; --count) {
                if (!take(core_, freed_, word)) {
                    return false;
                }
            }
            return true;
        }

        // ---- the updates that land in the window ----

        // A target in rows: places are runs of its elements in order.
        bool dense() {
            const uint32_t low = page_ << kPageShift;
            const uint32_t high = low + (call_.rows * call_.columns << kPageShift);
            const uint32_t run = call_.run, line = call_.size * run;
            for (uint32_t l = low / line; l * line < high && l < call_.lines; ++l) {
                const uint32_t start = l * line;
                const uint32_t from = low > start ? (low - start) / run : 0;
                const uint32_t to = least((high - start + run - 1) / run, call_.size);
                const bool fine = scan(l, from, to, [&](uint32_t i, uint32_t x) {
                    uint32_t at = start + x * run, end = at + run, skip = 0;
                    if (at < low) {
                        skip = low - at;
                        at = low;
                    }
                    end = end > high ? high : end;
                    while (at < end) {
                        const uint32_t slot = (at >> kPageShift) - page_;
                        const uint32_t item = at & (kPageItems - 1);
                        const uint32_t n = least(end - at, kPageItems - item);
                        if (
                            !touch(slot) ||
                            !task(l, i, skip, n, slot * 4096 + item * 4, kOneRun)
                        ) {
                            return false;
                        }
                        at += n;
                        skip += n;
                    }
                    return true;
                });
                if (!fine) {
                    return false;
                }
            }
            return true;
        }

        // A target in tiles: places are rows of it, or columns of row l.
        bool tiles() {
            const uint32_t padded = (call_.height + 31) / 32 * 32;
            const uint32_t low = first_row_ * 32, high = low + call_.rows * 32;
            const uint32_t left = first_column_ * 32;
            if (call_.within) {
                const uint32_t right = left + call_.columns * 32;
                for (uint32_t r = low; r < high; ++r) {
                    const uint32_t matrix = r / padded, row = r - matrix * padded;
                    const uint32_t l = matrix * call_.height + row;
                    if (row >= call_.height || l >= call_.lines) {
                        continue;
                    }
                    const uint32_t to = least(right, call_.size);
                    const bool fine = scan(l, left, to, [&](uint32_t i, uint32_t x) {
                        const uint32_t c = x - left, tr = (r - low) >> 5;
                        const uint32_t slot = tr * call_.columns + (c >> 5);
                        const uint32_t item = row_item(r) + ((c & 16) << 4) + (c & 15);
                        return (
                            touch(slot) &&
                            task(l, i, 0, 1, slot * 4096 + item * 4, kOneRun)
                        );
                    });
                    if (!fine) {
                        return false;
                    }
                }
                return true;
            }
            const uint32_t n = least(call_.run - left, call_.columns * 32);
            for (uint32_t l = low / padded; l * padded < high && l < call_.lines; ++l) {
                const uint32_t start = l * padded;
                const uint32_t from = low > start ? low - start : 0;
                const uint32_t to = least(high - start, call_.size);
                const bool fine = scan(l, from, to, [&](uint32_t i, uint32_t x) {
                    const uint32_t r = start + x - low;
                    const uint32_t slot = (r >> 5) * call_.columns;
                    for (uint32_t c = 0; c < n; c += 32) {
                        if (!touch(slot + (c >> 5))) {
                            return false;
                        }
                    }
                    return task(l, i, left, n, slot * 4096 + row_item(r) * 4, kTileRow);
                });
                if (!fine) {
                    return false;
                }
            }
            return true;
        }

        static uint32_t row_item(uint32_t r) {
            return (r & 16) << 5 | (r & 15) << 4;
        }

        // `land(i, x)` for each update i of line l whose place x is in [from, to). Of a
        // long index that later windows ask again the core's own part is kept.
        template <typename Land>
        [[gnu::always_inline]] bool scan(
            uint32_t l, uint32_t from, uint32_t to, Land land
        ) {
            if (again_ && !call_.within && call_.per >= kPageItems) {
                if (l != hits_of_ && !gather(l)) {
                    return false;
                }
                if (hits_ <= kMostHits) {
                    const uint32_t* hit = (
                        reinterpret_cast<const uint32_t*>(arena_ + kHitsAt)
                    );
                    for (uint32_t k = 0; k < hits_; ++k, hit += 2) {
                        if (hit[1] - from < to - from && !land(hit[0], hit[1])) {
                            return false;
                        }
                    }
                    return true;
                }
            }
            return search(l, from, to, land);
        }

        // The updates of line l in the core's range into the list, if they fit.
        __attribute__((noinline)) bool gather(uint32_t l) {
            const uint32_t place = call_.tiles ? 1 : call_.run;
            const uint32_t line = (
                call_.tiles ? (call_.height + 31) / 32 * 32 : call_.size * place
            );
            const uint32_t start = l * line;
            const uint32_t from = low_ > start ? (low_ - start) / place : 0;
            const uint32_t to = least((high_ - start + place - 1) / place, call_.size);
            uint32_t* const hits = reinterpret_cast<uint32_t*>(arena_ + kHitsAt);
            hits_of_ = l;
            hits_ = 0;
            return search(l, from, to, [&](uint32_t i, uint32_t x) {
                if (hits_ < kMostHits) {
                    hits[2 * hits_] = i;
                    hits[2 * hits_ + 1] = x;
                }
                ++hits_;
                return true;
            });
        }

        template <typename Land>
        [[gnu::always_inline]] bool search(
            uint32_t l, uint32_t from, uint32_t to, Land land
        ) {
            const uint32_t begin = (
                call_.index_first + (call_.shared ? 0 : l * call_.per)
            );
            const uint32_t span = to > from ? to - from : 0;
            uint32_t largest = 0;
            for (uint32_t i = 0; i < call_.per;) {
                uint32_t at = 0, count = 0;
                if (!indices(begin + i, call_.per - i, at, count)) {
                    return false;
                }
                const auto see = [&](uint32_t k, uint32_t x)
                                     __attribute__((always_inline)) {
                                         largest = x > largest ? x : largest;
                                         return x - from >= span || land(i + k, x);
                                     };
                const uint32_t* x = reinterpret_cast<const uint32_t*>(at);
                uint32_t k = 0;
                // eight loads under way together hide their latency
                for (; k + 8 <= count; k += 8, x += 8) {
                    const uint32_t a = x[0], b = x[1], c = x[2], d = x[3];
                    const uint32_t e = x[4], f = x[5], g = x[6], h = x[7];
                    asm volatile("" : : "r"(a), "r"(b), "r"(c), "r"(d));
                    asm volatile("" : : "r"(e), "r"(f), "r"(g), "r"(h));
                    if (
                        !(
                            see(k, a) && see(k + 1, b) && see(k + 2, c) && see(k + 3, d) &&
                            see(k + 4, e) && see(k + 5, f) && see(k + 6, g) && see(k + 7, h)
                        )
                    ) {
                        return false;
                    }
                }
                for (; k < count; ++k, ++x) {
                    if (!see(k, *x)) {
                        return false;
                    }
                }
                if (largest >= call_.size && outside_ != 0) {  // it landed nowhere
                    tell_outside(outside_, arena_, largest, call_.size);
                    outside_ = 0;
                }
                i += count;
            }
            return true;
        }

        // Elements of the index from `first` on, at most `most`, in L1.
        bool indices(uint32_t first, uint32_t most, uint32_t& at, uint32_t& count) {
            if (first < held_ || first >= held_end_) {
                const uint32_t page = first >> kPageShift;
                const uint32_t all = (
                    call_.index_first + (call_.shared ? 1 : call_.lines) * call_.per
                );
                const uint32_t last = (all + kPageItems - 1) >> kPageShift;
                const uint32_t pages = least(last - page, kIndexItems / kPageItems);
                for (uint32_t i = 0; i < pages; ++i) {
                    noc_async_read(
                        page_noc(call_.index, page + i, 4096, 0),
                        arena_ + kIndexAt + i * 4096,
                        4096
                    );
                }
                if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                    return false;
                }
                invalidate_l1_cache();
                held_ = page << kPageShift;
                held_end_ = held_ + (pages << kPageShift);
            }
            at = arena_ + kIndexAt + (first - held_) * 4;
            count = least(most, held_end_ - first);
            return true;
        }

        // ---- tasks ----

        // The window's page `slot` is in L1, or will be with these tasks.
        bool touch(uint32_t slot) {
            const uint32_t bit = 1u << (slot & 31);
            uint32_t& touched = touched_[slot >> 5];
            if (touched & bit) {
                return true;
            }
            if (count_ == kMostTasks && !flush(0)) {
                return false;
            }
            touched |= bit;
            ++owed_[half_];
            const uint32_t to = data_ + slot * 4096, bytes = kPageItems << item_;
            const uint32_t page = (
                page_ + slot / call_.columns * call_.wide + slot % call_.columns
            );
            noc_async_read(
                page_noc(call_.target, page, bytes, 0), to + 4096 - bytes, bytes
            );
            if (item_ != 2) {
                add({0, to, 0, kWidenPage});
            }
            return true;
        }

        // `n` elements of update i of line l, from its element `skip` on.
        bool task(
            uint32_t l,
            uint32_t i,
            uint32_t skip,
            uint32_t n,
            uint32_t to,
            uint16_t kind
        ) {
            uint32_t place = (
                call_.source_first +
                (call_.constant ? 0 : (l * call_.per + i) * call_.run + skip)
            );
            if (count_ == kMostTasks && !flush(0)) {
                return false;
            }
            const uint32_t end = place + n;
            // kTileRow is one task: its elements side by side in L1
            const uint32_t bytes = n << item_;
            if (bytes >= 1024 || (place ^ (end - 1)) >> kPageShift != 0) {
                const uint32_t room = bytes + 128;
                if (used_ + room > kBroughtBytes && !flush(0)) {
                    return false;
                }
                const uint32_t skew = (place << item_) & 63;
                uint32_t at = brought_ + used_ + skew;
                add({at, data_ + to, static_cast<uint16_t>(n), kind});
                used_ += (bytes + skew + 63) / 64 * 64;
                while (place < end) {
                    const uint32_t item = place & (kPageItems - 1);
                    const uint32_t part = least(end - place, kPageItems - item);
                    noc_async_read(
                        page_noc(
                            call_.source,
                            place >> kPageShift,
                            kPageItems << item_,
                            item << item_
                        ),
                        at,
                        part << item_
                    );
                    at += part << item_;
                    place += part;
                }
                return true;
            }
            const uint32_t page = place >> kPageShift, size = kPageItems << item_;
            if (page != kept_) {
                if (used_ + size > kBroughtBytes && !flush(0)) {
                    return false;
                }
                kept_ = page;
                kept_at_ = brought_ + used_;
                used_ += size;
                noc_async_read(page_noc(call_.source, page, size, 0), kept_at_, size);
            }
            const uint32_t from = kept_at_ + ((place & (kPageItems - 1)) << item_);
            add({from, data_ + to, static_cast<uint16_t>(n), kind});
            return true;
        }

        void add(const Task& task) {
            tasks_[count_++] = task;
        }

        void begin() {
            const uint32_t at = (
                arena_ + kTasksAt + (filled_ & 1) * (kTaskBytes + kBroughtBytes)
            );
            head_ = reinterpret_cast<Tasks*>(at);
            tasks_ = reinterpret_cast<Task*>(head_ + 1);
            brought_ = at + kTaskBytes;
            count_ = used_ = 0;
            kept_ = 0xFFFFFFFFu;
        }

        // What the tasks need awaited, they and the window's end given to pack.
        bool flush(uint32_t window) {
            *head_ = {count_, window};
            if (
                !core_.flushed(km::kFlushReads, km::kStReader) ||
                !give(core_, work_, reinterpret_cast<uint32_t>(head_))
            ) {
                return false;
            }
            ++filled_;
            if (filled_ >= 2 && !drain()) {
                return false;
            }
            begin();
            return true;
        }

        bool drain() {
            uint32_t word = 0;
            return take(core_, drained_, word);
        }

        Core& core_;
        const Scatter& call_;
        const uint32_t arena_, work_, drained_, freed_, item_;
        uint64_t outside_;  // where an index outside is told; 0: it is
        // the window at hand
        ScatterWindow* window_ = nullptr;
        uint32_t half_ = 0, data_ = 0, page_ = 0, first_row_ = 0, first_column_ = 0;
        uint32_t touched_[2] = {0, 0}, owed_[2] = {0, 0};
        // the core's own range: rows of tiles, or elements; whether it has more windows
        // than one for a line, and the updates of one line kept for them
        uint32_t low_ = 0, high_ = 0;
        bool again_ = false;
        uint32_t hits_ = 0, hits_of_ = 0xFFFFFFFFu;
        // the index in L1
        uint32_t held_ = 1, held_end_ = 0;
        // the tasks at hand
        Tasks* head_ = nullptr;
        Task* tasks_ = nullptr;
        uint32_t count_ = 0, used_ = 0, brought_ = 0, filled_ = 0;
        uint32_t kept_ = 0, kept_at_ = 0;  // a page of the source, whole
    };

    template <typename Core>
    __attribute__((noinline)) bool read_scatter(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank,
        uint32_t size,
        uint64_t outside
    ) {
        if (block.bytes != sizeof(Scatter)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Scatter) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        const Scatter& call = *reinterpret_cast<const Scatter*>(arena);
        if (!give(core, work, arena)) {
            return false;
        }
        ScatterReader<Core> reader(core, call, arena, work, drained, freed, outside);
        return reader.run(call.windows * rank / size, call.windows * (rank + 1) / size);
    }

}  // namespace nn
