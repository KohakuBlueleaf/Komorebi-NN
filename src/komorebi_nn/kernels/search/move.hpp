// The movers' parts of a search: mover A brings keys and elements and leads; both read
// the blocks that elements fall in; mover B writes.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "search.h"

namespace nn {

    constexpr uint32_t kSearchAsked = 192;  // reads under way: an id's count ends at 255

    // Elements `from` to `to` of dense pages into L1, by lines of 64: where `from` lies.
    inline uint32_t ask_items(
        uint32_t address, uint32_t from, uint32_t to, uint32_t shift, uint32_t at
    ) {
        const uint32_t begin = from & ~63u, end = (to + 63) & ~63u;
        for (uint32_t i = begin; i < end;) {
            const uint32_t in = i & (kPageItems - 1);
            const uint32_t n = least(end - i, kPageItems - in);
            noc_async_read(
                page_noc(address, i >> kPageShift, kPageItems << shift, in << shift),
                at + ((i - begin) << shift),
                n << shift
            );
            i += n;
        }
        return at + ((from - begin) << shift);
    }

    // The blocks of a batch's elements `from` to `to`.
    template <typename Core>
    __attribute__((noinline)) bool ask_blocks(
        Core& core,
        const Search& call,
        const SearchTask& task,
        uint32_t batch,
        uint32_t from,
        uint32_t to,
        uint32_t stage
    ) {
        const uint32_t shift = call.shift, bytes = 4u << shift;
        const uint32_t page = task.line * pages_for(call.n);
        const auto* const places = (
            reinterpret_cast<const uint32_t*>(uintptr_t(batch + kBatchPlacesAt))
        );
        uint32_t at = batch + kBatchBlocksAt + from * bytes, asked = 0;
        for (uint32_t i = from; i < to; ++i, at += bytes) {
            const uint32_t key = (places[i] & kBlockMask) << shift;
            noc_async_read(
                page_noc(
                    call.keys,
                    page + (key >> kPageShift),
                    kPageItems * 4,
                    (key & (kPageItems - 1)) * 4
                ),
                at,
                bytes
            );
            if (++asked == kSearchAsked) {
                asked = 0;
                if (!core.flushed(km::kFlushReads, stage)) {
                    return false;
                }
            }
        }
        return core.flushed(km::kFlushReads, stage);
    }

    template <typename Core>
    class Searcher {
    public:
        Searcher(
            Core& core,
            const Search& call,
            uint32_t rank,
            uint32_t size,
            uint32_t arena,
            uint32_t work,
            uint32_t drained,
            uint32_t freed
        ) :
            core_(core),
            call_(call),
            rank_(rank),
            size_(size),
            arena_(arena),
            work_(work),
            drained_(drained),
            freed_(freed),
            slots_(call.turn || call.walk ? 1 : slots_of(call)) {
        }

        bool run() {
            const bool fine = call_.turn ? turn() : call_.walk ? walk() : find();
            // every word of mover B's: one left behind is the next command's
            return fine && until(begun_, ended_) && give(core_, work_, kEnd);
        }

    private:
        SearchTask& task(uint32_t i) const {
            return (
                reinterpret_cast<SearchTask*>(uintptr_t(arena_ + kSearchTasksAt))
                    [i % kSearchBatches]
            );
        }

        uint32_t batch(uint32_t i) const {
            return batch_at(arena_, i % kSearchBatches);
        }

        bool landed() {
            const bool fine = core_.flushed(km::kFlushReads, km::kStReader);
            invalidate_l1_cache();
            return fine;
        }

        bool order(uint32_t step, uint32_t which) {
            invalidate_l1_cache();
            return give(core_, work_, step << 8 | which);
        }

        // Until mover B has written `written` batches and read for `read`.
        bool until(uint32_t written, uint32_t read) {
            while (int32_t(written_ - written) < 0 || int32_t(read_ - read) < 0) {
                uint32_t word = 0;
                if (!nn::take(core_, freed_, word)) {
                    return false;
                }
                ++(word == kWriteOut ? written_ : read_);
            }
            return true;
        }

        // all * rank / size, by divisions of 32 bits: an overlay can have no others.
        uint32_t part_of(uint32_t all, uint32_t rank) const {
            const uint32_t each = all / size_;
            return each * rank + (all - each * size_) * rank / size_;
        }

        // ---- the lines' keys ----

        bool turn() {
            const uint32_t each = pages_for(call_.n), all = each * call_.lines;
            const uint32_t from = part_of(all, rank_), to = part_of(all, rank_ + 1);
            const auto ask = [&](uint32_t i) {
                const uint32_t page = from + i, line = page / each;
                const uint32_t at = (page - line * each) * kPageItems;
                const uint32_t n = least(call_.n - at, kPageItems);
                const uint32_t first = call_.source_first + line * call_.n + at;
                const uint32_t raw = ask_items(
                    call_.source, first, first + n, item_shift(call_.type), batch(i)
                );
                task(i) = {n, page, raw, 0, line, 0, {}};
            };
            const uint32_t count = to - from;
            for (uint32_t i = 0, asked = 0; i < count; ++i) {
                for (; asked < count && asked < i + 2; ++asked) {
                    if (!until(asked < kSearchBatches ? 0 : asked + 1 - kSearchBatches, 0)) {
                        return false;
                    }
                    ask(asked);
                }
                if (!landed() || !order(kTurnPage, i % kSearchBatches)) {
                    return false;
                }
                ++begun_;
            }
            return true;
        }

        // ---- searches over keys in L1 ----

        // This core's share of the elements, whole lines of 64.
        void share() {
            const uint32_t all = call_.lines * call_.m, some = (all + 63) / 64;
            next_ = least(part_of(some, rank_) * 64, all);
            end_ = least(part_of(some, rank_ + 1) * 64, all);
        }

        bool find() {
            share();
            uint32_t given = 0;
            if (next_ == end_) {
                return true;
            }
            if (!begin()) {
                return false;
            }
            while (given < begun_) {
                const uint32_t now = given++;
                if (
                    !landed() ||
                    !order(
                        call_.shift ? kFindBlocks : kFindPlaces, now % kSearchBatches
                    )
                ) {
                    return false;
                }
                given_ = given;
                if (next_ != end_ && !begin()) {
                    return false;
                }
                // one batch of compute's is always ahead of the one read for
                if (!finish(next_ == end_ && given == begun_ ? given : now)) {
                    return false;
                }
            }
            return true;
        }

        // The next batch: its elements asked for, its lines' keys with compute.
        bool begin() {
            const uint32_t i = begun_, line = next_ / call_.m, group = line / call_.group;
            if (group != group_ && !load(group)) {
                return false;
            }
            if (i >= kSearchBatches) {
                const uint32_t done = i + 1 - kSearchBatches;
                if (!finish(done) || !until(done, 0)) {
                    return false;
                }
            }
            const uint64_t last = uint64_t(group + 1) * call_.group * call_.m;
            uint32_t n = least(end_ - next_, call_.batch);
            if (next_ + uint64_t(n) > last) {
                n = last - next_;
            }
            const uint32_t from = call_.elements_first + next_;
            const uint32_t raw = ask_items(
                call_.elements, from, from + n, item_shift(call_.type), batch(i)
            );
            task(i) = {n, next_, raw, group % slots_, group * call_.group, 0, {}};
            next_ += n;
            ++begun_;
            return true;
        }

        // Blocks of every batch before `to` that was given: read, and with compute.
        bool finish(uint32_t to) {
            if (call_.shift == 0) {
                return true;
            }
            for (; ended_ < to; ++ended_) {
                uint32_t word = 0;
                if (!nn::take(core_, drained_, word)) {
                    return false;
                }
                invalidate_l1_cache();
                const SearchTask& it = task(ended_);
                if (
                    !ask_blocks(
                        core_, call_, it, batch(ended_), 0, it.n / 2, km::kStReader
                    ) ||
                    !until(0, ended_ + 1) || !order(kEndBlocks, ended_ % kSearchBatches)
                ) {
                    return false;
                }
            }
            return true;
        }

        // A group's keys, where those of `slots_` groups before lay.
        bool load(uint32_t group) {
            const uint32_t slot = group % slots_;
            for (uint32_t i = 0; i < slots_ && begun_ != 0; ++i) {
                last_[i] = i == group_ % slots_ ? begun_ : last_[i];
            }
            // what was given may still look there
            if (!finish(given_) || !until(call_.shift ? given_ : last_[slot], 0)) {
                return false;
            }
            group_ = group;
            const uint32_t first = group * call_.group;
            const uint32_t lines = least(call_.lines - first, call_.group);
            const uint32_t held = held_of(call_), n = held * lines;
            const uint32_t at = slot_at(call_, arena_, slot);
            auto& it = (
                reinterpret_cast<LoadTask*>(uintptr_t(arena_ + kSearchLoadsAt))[slot]
            );
            if (call_.turned) {
                const uint32_t from = first * pages_for(held) * kPageItems;
                const uint32_t pages = pages_for(n);
                // cores begin at different pages: else all ask one bank at once
                for (uint32_t i = 0, page = pages * rank_ / size_; i < pages; ++i) {
                    const uint32_t a = page * kPageItems;
                    ask_items(
                        call_.shift ? call_.samples : call_.keys,
                        from + a,
                        from + least(a + kPageItems, n),
                        2,
                        at + a * 4
                    );
                    page = page + 1 == pages ? 0 : page + 1;
                }
                it = {n, 0};
            } else {
                const uint32_t shift = item_shift(call_.type);
                const uint32_t from = call_.source_first + first * call_.n;
                // so far behind that no value is written over before it is read
                const uint32_t behind = (n * 4 - (n << shift) + kSlotSlack - 512) & ~63u;
                it = {n, ask_items(call_.source, from, from + n, shift, at + behind)};
            }
            return landed() && order(kLoadKeys, slot);
        }

        // ---- searches in DRAM ----

        bool walk() {
            share();
            for (; next_ != end_; ++begun_) {
                const uint32_t n = least(end_ - next_, call_.batch);
                const uint32_t from = call_.elements_first + next_;
                const uint32_t at = batch(begun_);
                if (begun_ >= kSearchBatches && !until(begun_ + 1 - kSearchBatches, 0)) {
                    return false;
                }
                const uint32_t raw = (
                    ask_items(call_.elements, from, from + n, item_shift(call_.type), at)
                );
                task(begun_) = {n, next_, raw, 0, 0, 0, {}};
                next_ += n;
                if (!landed() || !step(kWalkBegin)) {
                    return false;
                }
                for (uint32_t left = call_.n; left != 0;) {
                    const uint32_t half = left == 1 ? 1 : left / 2;
                    left -= half;
                    task(begun_).half = half;
                    if (!probe(half - 1) || !step(kWalkStep)) {
                        return false;
                    }
                }
                if ((call_.hits && !probe(0)) || !step(kWalkEnd)) {
                    return false;
                }
            }
            return true;
        }

        bool step(uint32_t what) {
            uint32_t word = 0;
            const bool fine = (
                order(what, begun_ % kSearchBatches) && nn::take(core_, drained_, word)
            );
            invalidate_l1_cache();
            return fine;
        }

        // The 64 bytes that hold what lies `beyond` each element's place.
        bool probe(uint32_t beyond) {
            const uint32_t shift = item_shift(call_.type), at = batch(begun_);
            const uint32_t all = call_.source_first + call_.lines * call_.n;
            const auto* const places = (
                reinterpret_cast<const uint32_t*>(uintptr_t(at + kBatchPlacesAt))
            );
            uint32_t asked = 0;
            for (uint32_t i = 0; i < task(begun_).n; ++i) {
                const uint32_t place = places[i] + beyond;
                if (place >= all) {
                    continue;  // behind the last line: compute looks at none
                }
                noc_async_read(
                    page_noc(
                        call_.source,
                        place >> kPageShift,
                        kPageItems << shift,
                        ((place & (kPageItems - 1)) << shift) & ~63u
                    ),
                    at + kBatchBlocksAt + i * 64,
                    64
                );
                if (++asked == kSearchAsked) {
                    asked = 0;
                    if (!landed()) {
                        return false;
                    }
                }
            }
            return landed();
        }

        Core& core_;
        const Search& call_;
        const uint32_t rank_, size_, arena_, work_, drained_, freed_, slots_;
        uint32_t next_ = 0, end_ = 0;  // elements
        // batches begun, given to compute, with their blocks there; and mover B's
        uint32_t begun_ = 0, given_ = 0, ended_ = 0, written_ = 0, read_ = 0;
        uint32_t group_ = 0xFFFFFFFF;
        uint32_t last_[kLineSlots] = {};  // batches begun when a slot's were all asked
    };

    template <typename Core>
    __attribute__((noinline)) bool read_search(
        Core& core,
        const km::Block& block,
        uint32_t rank,
        uint32_t size,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t freed
    ) {
        if (block.bytes != sizeof(Search)) {
            return false;
        }
        copy_block(block.words, sizeof(Search), arena);
        if (!give(core, work, arena)) {
            return false;
        }
        const Search& call = *reinterpret_cast<const Search*>(arena);
        return (
            Searcher<Core>(core, call, rank, size, arena, work, drained, freed).run()
        );
    }

    // `n` results of 1 << shift bytes from L1 to where they belong.
    inline void write_results(
        uint32_t from, uint32_t address, uint32_t first, uint32_t n, uint32_t shift
    ) {
        while (n != 0) {
            const uint32_t in = first & (kPageItems - 1);
            const uint32_t some = least(n, kPageItems - in);
            noc_async_write(
                from,
                page_noc(address, first >> kPageShift, kPageItems << shift, in << shift),
                some << shift
            );
            from += some << shift;
            first += some;
            n -= some;
        }
    }

    template <typename Core>
    __attribute__((noinline)) bool write_search(
        Core& core, uint32_t arena, uint32_t done, uint32_t freed
    ) {
        for (;;) {
            uint32_t word = 0;
            if (!take(core, done, word)) {
                return false;
            }
            if (word == kEnd) {
                return true;
            }
            invalidate_l1_cache();
            const Search& call = *reinterpret_cast<const Search*>(arena);
            const uint32_t which = word & 255, at = batch_at(arena, which);
            const SearchTask& it = (
                reinterpret_cast<const SearchTask*>(arena + kSearchTasksAt)[which]
            );
            if (word >> 8 == kReadBlocks) {
                if (!ask_blocks(core, call, it, at, it.n / 2, it.n, km::kStWriter)) {
                    return false;
                }
            } else {
                if (call.turn) {
                    const uint32_t page = it.first * kPageItems;
                    write_results(at + kBatchKeysAt, call.keys, page, kPageItems, 2);
                    if (call.shift) {
                        const uint32_t each = pages_for(call.n);
                        const uint32_t in = it.first - it.line * each;
                        write_results(
                            samples_at(call, at, in),
                            call.samples,
                            it.line * pages_for(held_of(call)) * kPageItems +
                                sample_of(call, in),
                            (it.n + (1u << call.shift) - 1) >> call.shift,
                            2
                        );
                    }
                } else {
                    write_results(
                        out_at(call, at, it.first),
                        call.out,
                        it.first,
                        it.n,
                        out_shift(call)
                    );
                }
                if (!core.flushed(km::kFlushSent, km::kStWriter)) {
                    return false;
                }
            }
            if (!give(core, freed, word >> 8)) {
                return false;
            }
        }
    }

}  // namespace nn
