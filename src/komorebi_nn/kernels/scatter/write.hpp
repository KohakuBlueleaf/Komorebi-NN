// Mover B's part of a scatter, the owner: takes its part of every block in the blocks'
// order, then reads each group that has entries, has pack apply them, and writes it.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "scatter.h"

#if !defined(COMPILE_FOR_TRISC)

namespace nn {

    template <typename Core>
    class ScatterOwner {
    public:
        ScatterOwner(
            Core& core,
            const Scatter& call,
            uint32_t sequence,
            uint32_t first_core,
            uint32_t arena,
            uint32_t mail,
            uint32_t ready,
            uint32_t orders,
            uint32_t done,
            uint32_t rank
        ) :
            core_(core),
            call_(call),
            sequence_(sequence),
            first_core_(first_core),
            arena_(arena),
            mail_(mail),
            ready_(ready),
            orders_(orders),
            done_(done),
            rank_(rank),
            item_(item_shift(call.type)),
            entries_(reinterpret_cast<Entry*>(arena + call.at_store)),
            links_(reinterpret_cast<uint16_t*>(entries_ + call.store)),
            buckets_(reinterpret_cast<Bucket*>(arena + call.at_buckets)),
            touched_list_(reinterpret_cast<uint16_t*>(buckets_ + call.buckets)),
            sum_key_(l1_words(arena + kSumsAt)),
            sum_place_(l1_words(arena + kSumsAt + kPartials * 4)) {
        }

        bool run() {
            // pack reads the descriptor from the arena
            for (uint32_t i = 0; i < sizeof(Scatter) / 4; ++i) {
                l1_words(arena_)[i] = reinterpret_cast<const uint32_t*>(&call_)[i];
            }
            invalidate_l1_cache();
            if (!give(core_, orders_, arena_)) {
                return false;
            }
            if (rank_ < call_.owners && !own()) {
                return false;
            }
            if (!wait_serving([&] {
                return ended_;
            })) {
                return false;
            }
            return give(core_, orders_, kEnd);
        }

    private:
        // ---- pack's queue ----

        // Mover A's blocks to be summed go to pack from here, the only one that asks
        // it.
        void serve() {
            if (!ended_ && unread(ready_) != 0) {
                uint32_t word = 0;
                take(core_, ready_, word);
                if (word == kEnd) {
                    ended_ = true;
                } else {
                    give(core_, orders_, word);
                }
            }
        }

        template <typename Ready>
        bool wait_serving(Ready is_ready) {
            return core_.wait([&] {
                serve();
                invalidate_l1_cache();
                return is_ready();
            });
        }

        // ---- the blocks ----

        const volatile tt_l1_ptr uint32_t* notice(uint32_t b) const {
            const uint32_t sender = b % call_.senders;
            const uint32_t held = b / call_.senders % kBlocksHeld;
            return l1_words(mail_ + (held * kMostCores + sender) * sizeof(Notice));
        }

        bool here(uint32_t b) const {
            const volatile tt_l1_ptr uint32_t* n = notice(b);
            return n[0] == sequence_ && n[1] == b + 1;
        }

        bool own() {
            struct Coming {
                uint32_t first, count;  // the block's entries here
                uint32_t sums;          // of rows among them, still at the sender
            };

            Coming coming[kBlocksAtOnce];
            for (uint32_t g = 0; g < call_.buckets; ++g) {
                buckets_[g] = {};
            }
            for (uint32_t next = 0; next < call_.blocks;) {
                if (!wait_serving([&] {
                    return here(next);
                })) {
                    return false;
                }
                uint32_t n = 0, sums_coming = 0;
                for (
                    ; n < kBlocksAtOnce && next + n < call_.blocks && here(next + n);
                    ++n
                ) {
                    const volatile tt_l1_ptr uint32_t* told = notice(next + n);
                    const uint32_t start = told[2], count = told[3];
                    const uint32_t b = next + n;
                    if (count & kSummed) {
                        if (!take_sums(b, start, count & ~kSummed, coming[n].first)) {
                            break;
                        }
                        coming[n].count = entries_used_ - coming[n].first;
                        coming[n].sums = 0;
                        continue;
                    }
                    const uint32_t at = (entries_used_ + 1) & ~1u;
                    const uint32_t mine = count & 0xFFFFF, sums = count >> 20;
                    if (at + mine > store_end() || sums_coming + sums > free_sums()) {
                        break;
                    }
                    if (mine != 0) {
                        noc_async_read(
                            sender_noc(b, start * sizeof(Entry)),
                            static_cast<uint32_t>(
                                reinterpret_cast<uintptr_t>(entries_ + at)
                            ),
                            mine * sizeof(Entry)
                        );
                    }
                    coming[n] = {at, mine, sums};
                    sums_coming += sums;
                    entries_used_ = at + mine;
                }
                if (n == 0) {
                    if (!apply()) {
                        return false;
                    }
                    continue;
                }
                if (!core_.flushed(km::kFlushReads, km::kStWriter)) {
                    return false;
                }
                invalidate_l1_cache();
                if (sums_coming != 0) {
                    for (uint32_t k = 0; k < n; ++k) {
                        if (coming[k].sums != 0) {
                            take_rows(next + k, coming[k].first, coming[k].count);
                        }
                    }
                    if (!core_.flushed(km::kFlushReads, km::kStWriter)) {
                        return false;
                    }
                    invalidate_l1_cache();
                }
                if (summed_ && !merge_sums(coming, n)) {
                    return false;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    for (uint32_t e = 0; e < coming[k].count; ++e) {
                        if (entries_[coming[k].first + e].key != kNoEntry) {
                            chain(coming[k].first + e);
                        }
                    }
                }
                if (!answer(next, n)) {
                    return false;
                }
                next += n;
                // pack adds the first while the next come
                const uint32_t least_of = (
                    call_.rows_bytes != 0 ? kRunsToBegin : kElementsToBegin
                );
                const uint32_t enough = least_of * ((call_.buckets + 3) / 4);
                if (call_.resident && entries_used_ - store_at_ >= enough && !apply()) {
                    return false;
                }
            }
            return apply() && (!call_.resident || finish());
        }

        uint32_t store_end() const {
            return store_at_ + (call_.resident ? call_.store / 2 : call_.store);
        }

        uint64_t sender_noc(uint32_t b, uint32_t offset) const {
            const uint32_t sender = b % call_.senders;
            const uint32_t held = b / call_.senders % kBlocksHeld;
            return (
                core_.core_noc(
                    first_core_ + sender,
                    arena_ + call_.at_outbox + held * call_.outbox_bytes + offset
                )
            );
        }

        // The sums of rows that entries of block `b` name, out of its sender's L1.
        void take_rows(uint32_t b, uint32_t first, uint32_t count) {
            for (uint32_t e = first; e < first + count; ++e) {
                if (!(entries_[e].key & kSummed)) {
                    continue;
                }
                const uint32_t at = take_sum();
                noc_async_read(
                    sender_noc(b, entries_[e].word), at, call_.partial_bytes
                );
                entries_[e].word = at;
                summed_ = true;
            }
        }

        // This core's pages of a summed block; false: they do not fit yet.
        bool take_sums(uint32_t b, uint32_t first, uint32_t groups, uint32_t& entry) {
            uint32_t mine = 0;
            for (uint32_t g = first; g < first + groups; ++g) {
                mine += g % call_.owners == rank_;
            }
            if (mine > free_sums() || entries_used_ + mine > store_end()) {
                return false;
            }
            entry = entries_used_;
            for (uint32_t g = first; g < first + groups; ++g) {
                if (g % call_.owners != rank_) {
                    continue;
                }
                const uint32_t at = take_sum();
                noc_async_read(
                    sender_noc(b, (g - first) * kPartialBytes), at, kPartialBytes
                );
                entries_[entries_used_++] = {
                    kSummed | (g / call_.owners) << kPageShift, at
                };
                summed_ = true;
            }
            return true;
        }

        // ---- sums that have come ----

        uint32_t free_sums() const {
            return call_.partials - __builtin_popcount(taken_sums_);
        }

        // A free place for one: its L1 address.
        uint32_t take_sum() {
            const uint32_t i = __builtin_ctz(~taken_sums_);
            taken_sums_ |= 1u << i;
            return arena_ + call_.at_partials + i * call_.partial_bytes;
        }

        // Elements of the sum an entry of a key names.
        uint32_t sum_length(uint32_t key) const {
            if (call_.place == kAtElement || call_.place == kAtColumn) {
                return kPageItems;
            }
            return (
                call_.place == kAtRow
                    ? cols_of((key & ~kSummed) >> kPageShift)
                    : longest_piece()
            );
        }

        // One sum a row (of pages: a group) stays; pack adds into it the others that
        // came for the same, whose places are free again, so that the owner applies
        // its entries no more often than its store asks.
        template <typename Coming>
        bool merge_sums(const Coming* coming, uint32_t n) {
            RowSumJob* job = reinterpret_cast<RowSumJob*>(arena_ + kMergeAt);
            uint32_t merged = 0;
            job->rows = 1;
            job->fresh = 0;
            job->wide = 1;
            job->sums = arena_ + call_.at_partials;
            job->stride = call_.partial_bytes;
            for (uint32_t k = 0; k < n; ++k) {
                for (uint32_t e = 0; e < coming[k].count; ++e) {
                    Entry& entry = entries_[coming[k].first + e];
                    if (!(entry.key & kSummed)) {
                        continue;
                    }
                    const uint32_t place = (
                        (entry.word - job->sums) / call_.partial_bytes
                    );
                    uint32_t i = 0;
                    while (i < sums_ && sum_key_[i] != entry.key) {
                        ++i;
                    }
                    if (i == sums_) {
                        sum_key_[sums_] = entry.key;
                        sum_place_[sums_++] = place;
                        continue;
                    }
                    job->row[merged] = {
                        entry.word, sum_place_[i], sum_length(entry.key)
                    };
                    entry.key = kNoEntry;
                    if (++merged == kRowsAtOnce) {
                        if (!add_sums(job, merged)) {
                            return false;
                        }
                        merged = 0;
                    }
                }
            }
            summed_ = false;
            return merged == 0 || add_sums(job, merged);
        }

        bool add_sums(RowSumJob* job, uint32_t count) {
            if (!settle()) {
                return false;
            }
            job->count = count;
            invalidate_l1_cache();
            const uint32_t word = (
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(job))
            );
            if (!give(core_, orders_, word | kSumJob | kForOwner) || !wait_done(1)) {
                return false;
            }
            for (uint32_t i = 0; i < count; ++i) {
                taken_sums_ &= (
                    ~(1u << (job->row[i].from - job->sums) / call_.partial_bytes)
                );
            }
            return true;
        }

        // Each sender of blocks `next` on: taken.
        bool answer(uint32_t next, uint32_t n) {
            Notice* out = reinterpret_cast<Notice*>(arena_ + kTakenWordsAt);
            for (uint32_t k = 0; k < n; ++k) {
                out[k] = {sequence_, next + k + 1, 0, 0};
            }
            invalidate_l1_cache();
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t b = next + k, sender = b % call_.senders;
                const uint32_t held = b / call_.senders % kBlocksHeld;
                noc_async_write(
                    arena_ + kTakenWordsAt + k * sizeof(Notice),
                    core_.core_noc(
                        first_core_ + sender,
                        mail_ + kTakenAt + (held * kMostCores + rank_) * sizeof(Notice)
                    ),
                    sizeof(Notice)
                );
            }
            return core_.flushed(km::kFlushSent, km::kStWriter);
        }

        void chain(uint32_t e) {
            const uint32_t g = (entries_[e].key & ~kSummed) >> kPageShift;
            Bucket& bucket = buckets_[g];
            if (bucket.count == 0) {
                bucket.head = e;
                touched_list_[touched_++] = g;
            } else {
                links_[bucket.tail] = e;
            }
            bucket.tail = e;
            ++bucket.count;
        }

        // ---- the groups ----

        struct Pages {
            uint32_t page, count;  // side by side in the target
        };

        Pages pages_of(uint32_t g) const {
            const uint32_t group = call_.first_group + g * call_.owners + rank_;
            if (call_.place != kAtRow) {
                return {group, 1};
            }
            const uint32_t sections = call_.parts;
            if (sections == 1) {
                return {group * call_.wide, call_.wide};
            }
            const uint32_t row = group / sections, section = group - row * sections;
            const uint32_t tiles = call_.piece / 32;
            const uint32_t left = call_.wide - section * tiles;
            return {row * call_.wide + section * tiles, left < tiles ? left : tiles};
        }

        uint32_t page_bytes() const {
            return kPageItems << item_;
        }

        // Elements of a row of a tile-row group.
        uint32_t cols_of(uint32_t g) const {
            if (call_.parts == 1) {
                return call_.run;
            }
            const uint32_t group = call_.first_group + g * call_.owners + rank_;
            const uint32_t section = group % call_.parts;
            const uint32_t left = call_.run - section * call_.piece;
            return left < call_.piece ? left : call_.piece;
        }

        uint32_t longest_piece() const {
            return call_.run < kPageItems ? call_.run : kPageItems;
        }

        // The rows buffer a group needs at most.
        uint32_t rows_needed(uint32_t g) const {
            if (call_.place == kAtElement || call_.place == kAtColumn) {
                return 0;
            }
            const uint32_t length = (
                call_.place == kAtRow ? cols_of(g) : longest_piece()
            );
            return buckets_[g].count * (((length << item_) + 127) & ~63u);
        }

        ApplyJob& job_of(uint32_t slot) const {
            return reinterpret_cast<ApplyJob*>(arena_ + kJobsAt)[slot];
        }

        uint32_t slot_at(uint32_t slot) const {
            return arena_ + call_.at_slots + slot * call_.slot_bytes;
        }

        // A group's job but for where its pages lie in L1.
        void job_for(uint32_t g, uint32_t slot) {
            ApplyJob& job = job_of(slot);
            job = {slot_at(slot), buckets_[g].head, buckets_[g].count};
            job.group = g;
            if (call_.place == kAtRow) {
                job.cols = cols_of(g);
                for (uint32_t e = job.entry, k = 0; k < job.count; e = links_[e], ++k) {
                    job.rows |= 1u << (entries_[e].key & 31);
                }
            }
        }

        // The reads of a group's target; `whole`: all of its pages, to stay.
        void read_target(uint32_t g, uint32_t slot, bool whole) {
            job_for(g, slot);
            ApplyJob& job = job_of(slot);
            job.flags = kJobFirst | kJobLast;
            job.widen = job.narrow = job.rows;
            const Pages pages = pages_of(g);
            const uint32_t bytes = page_bytes();
            if (call_.place == kAtRow) {
                job.few = !whole && __builtin_popcount(job.rows) <= kFewRows;
            } else {
                job.few = !whole && call_.place != kAtRun && job.count < kFewLines;
                for (
                    uint32_t e = job.entry, k = 0; job.few && k < job.count;
                    e = links_[e], ++k
                ) {
                    if (entries_[e].key & kSummed) {
                        job.few = 0;
                        break;
                    }
                    const uint32_t line = (
                        (entries_[e].key & (kPageItems - 1)) << item_ >> 6
                    );
                    job.lines[line >> 5] |= 1u << (line & 31);
                }
            }
            if (call_.place == kAtRow) {
                for (uint32_t t = 0; t < pages.count; ++t) {
                    const uint32_t to = job.slot + t * bytes;
                    if (job.few) {
                        row_lines(job, [&](uint32_t line) {
                            noc_async_read(
                                page_noc(call_.target, pages.page + t, bytes, line),
                                to + line,
                                64
                            );
                        });
                    } else {
                        noc_async_read(
                            page_noc(call_.target, pages.page + t, bytes, 0), to, bytes
                        );
                    }
                }
                return;
            }
            // a page as it came lies at the slot's end, pack widens it from there
            const uint32_t to = job.slot + 4096 - bytes;
            if (job.few) {
                page_lines(job, [&](uint32_t line) {
                    noc_async_read(
                        page_noc(call_.target, pages.page, bytes, line), to + line, 64
                    );
                });
            } else {
                noc_async_read(page_noc(call_.target, pages.page, bytes, 0), to, bytes);
            }
        }

        // line(offset) for the 64-byte lines of a tile that hold the job's rows.
        template <typename Line>
        void row_lines(const ApplyJob& job, Line line) const {
            for (uint32_t rows = job.rows; rows != 0; rows &= rows - 1) {
                const uint32_t r = __builtin_ctz(rows);
                const uint32_t first = ((r & 16) << 5 | (r & 15) << 4) << item_;
                line(first & ~63u);
                line((first + (256u << item_)) & ~63u);
            }
        }

        template <typename Line>
        static void page_lines(const ApplyJob& job, Line line) {
            for (uint32_t w = 0; w < 2; ++w) {
                for (uint32_t bits = job.lines[w]; bits != 0; bits &= bits - 1) {
                    line((w * 32 + __builtin_ctz(bits)) * 64);
                }
            }
        }

        // The reads of the runs of `count` entries from `e` on into the rows buffer at
        // `to`, and the entries told where their runs lie. Returns the entry after.
        uint32_t read_runs(
            uint32_t g, uint32_t e, uint32_t count, uint32_t to, uint32_t& used
        ) {
            const uint32_t fixed = call_.place == kAtRow ? cols_of(g) : 0;
            const uint32_t bytes = page_bytes();
            for (; count != 0; --count, e = links_[e]) {
                uint32_t from = entries_[e].word;
                const uint32_t off = entries_[e].key & (kPageItems - 1);
                if (entries_[e].key & kSummed) {  // its sum is in L1 already
                    const uint32_t length = fixed != 0 ? fixed : longest_piece();
                    entries_[e].key = kSummed | length << kPageShift | off;
                    continue;
                }
                uint32_t length = fixed;
                if (length == 0) {  // of a dense run: to its unit's end or the page's
                    const uint32_t done = (from - call_.source_first) % call_.run;
                    length = least(call_.run - done, kPageItems - done % kPageItems);
                    length = least(length, kPageItems - off);
                }
                const uint32_t skew = (from << item_) & 63;
                uint32_t at = to + used + skew;
                entries_[e] = {length << kPageShift | off, at};
                used += (skew + (length << item_) + 63) & ~63u;
                for (uint32_t left = length; left != 0;) {
                    const uint32_t item = from & (kPageItems - 1);
                    const uint32_t part = least(left, kPageItems - item);
                    noc_async_read(
                        page_noc(
                            call_.source, from >> kPageShift, bytes, item << item_
                        ),
                        at,
                        part << item_
                    );
                    at += part << item_;
                    from += part;
                    left -= part;
                }
            }
            return e;
        }

        bool push(uint32_t slot) {
            invalidate_l1_cache();
            return (
                give(
                    core_,
                    orders_,
                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&job_of(slot)))
                )
            );
        }

        bool wait_done(uint32_t count) {
            for (uint32_t word = 0; count != 0; --count) {
                if (!wait_serving([&] {
                    return unread(done_) != 0;
                })) {
                    return false;
                }
                take(core_, done_, word);
            }
            return true;
        }

        void write_group(uint32_t slot) {
            const ApplyJob& job = job_of(slot);
            const Pages pages = pages_of(job.group);
            const uint32_t bytes = page_bytes();
            for (uint32_t t = 0; t < pages.count; ++t) {
                const uint32_t from = job.slot + t * bytes;
                if (!job.few) {
                    noc_async_write(
                        from, page_noc(call_.target, pages.page + t, bytes, 0), bytes
                    );
                    continue;
                }
                const auto put = [&](uint32_t line) {
                    noc_async_write(
                        from + line,
                        page_noc(call_.target, pages.page + t, bytes, line),
                        64
                    );
                };
                if (call_.place == kAtRow) {
                    row_lines(job, put);
                } else {
                    page_lines(job, put);
                }
            }
        }

        // Every group with entries gets them, two halves of the slots in turn: while
        // pack works on one, the other's reads are under way.
        bool apply() {
            if (call_.resident) {
                return apply_resident();
            }
            const uint32_t half = call_.slots / 2;
            const uint32_t room = call_.rows_bytes / 2 & ~63u;
            uint32_t pending[2] = {0, 0};
            uint32_t side = 0, t = 0;
            while (t < touched_ || pending[0] != 0 || pending[1] != 0) {
                uint32_t n = 0, used = 0;
                const uint32_t rows = arena_ + call_.at_rows + side * room;
                for (; n < half && t < touched_; ++n, ++t) {
                    const uint32_t g = touched_list_[t];
                    if (rows_needed(g) > room - used) {
                        break;
                    }
                    const uint32_t slot = side * half + n;
                    read_target(g, slot, false);
                    if (call_.rows_bytes != 0) {
                        read_runs(g, buckets_[g].head, buckets_[g].count, rows, used);
                    }
                }
                if (n != 0 && !core_.flushed(km::kFlushReads, km::kStWriter)) {
                    return false;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    if (!push(side * half + k)) {
                        return false;
                    }
                }
                const uint32_t other = side ^ 1;
                if (pending[other] != 0) {
                    if (!wait_done(pending[other])) {
                        return false;
                    }
                    for (uint32_t k = 0; k < pending[other]; ++k) {
                        write_group(other * half + k);
                    }
                    if (!core_.flushed(km::kFlushSent, km::kStWriter)) {
                        return false;
                    }
                    pending[other] = 0;
                }
                pending[side] = n;
                side = other;
                // a group whose rows do not fit a half: alone, piece by piece
                if (n == 0 && pending[0] == 0 && pending[1] == 0 && t < touched_) {
                    if (!long_group(touched_list_[t++])) {
                        return false;
                    }
                }
            }
            // a later round may read what this one wrote
            if (!core_.flushed(km::kFlushWrites, km::kStWriter)) {
                return false;
            }
            forget();
            return true;
        }

        // The store is empty again; of groups that stay its other half, as pack may
        // still read the entries of the last piece.
        void forget() {
            for (uint32_t k = 0; k < touched_; ++k) {
                buckets_[touched_list_[k]] = {};
            }
            touched_ = sums_ = taken_sums_ = 0;
            store_at_ = call_.resident ? call_.store / 2 - store_at_ : 0;
            entries_used_ = store_at_;
        }

        // The groups stay: group g in slot g, read once, written by finish().
        bool apply_resident() {
            for (uint32_t t = 0; t < touched_; ++t) {
                const uint32_t g = touched_list_[t];
                const bool fresh = !(held_[g >> 5] >> (g & 31) & 1);
                if (fresh) {
                    held_[g >> 5] |= 1u << (g & 31);
                    read_target(g, g, true);
                } else {
                    job_for(g, g);
                }
                ApplyJob& job = job_of(g);
                job.flags = fresh ? kJobFirst : 0;
                job.widen = job.narrow = 0;
                if (call_.place == kAtRow) {
                    job.widen = job.rows & ~widened_[g];
                    widened_[g] |= job.rows;
                }
                if (!by_pieces(g, g, job.flags, 0)) {
                    return false;
                }
            }
            // the places of sums are given out again
            if (taken_sums_ != 0 && !settle()) {
                return false;
            }
            forget();
            return true;
        }

        bool finish() {
            if (!settle()) {
                return false;
            }
            for (uint32_t g = 0; g < call_.buckets; ++g) {
                if (!(held_[g >> 5] >> (g & 31) & 1)) {
                    continue;
                }
                ApplyJob& job = job_of(g);
                job.count = 0;
                job.flags = kJobLast;
                job.widen = 0;
                job.narrow = job.rows = call_.place == kAtRow ? widened_[g] : 0;
                if (!push(g) || !wait_done(1)) {
                    return false;
                }
                write_group(g);
            }
            return core_.flushed(km::kFlushWrites, km::kStWriter);
        }

        // Group g's entries applied in pieces: pack adds one while the next is read.
        // `first` and `last` go to the first and the last, which settle() awaits.
        bool by_pieces(uint32_t g, uint32_t slot, uint32_t first, uint32_t last) {
            const ApplyJob& whole = job_of(slot);
            const uint32_t length = (
                call_.place == kAtRow ? cols_of(g) : longest_piece()
            );
            const uint32_t row = ((length << item_) + 127) & ~63u;
            // at once where it can be: pack adds a row that one entry reaches in one
            // pass
            const bool at_once = (last != 0 && whole.count * row <= call_.rows_bytes);
            const uint32_t half = (
                at_once
                    ? call_.rows_bytes
                    : least(call_.rows_bytes / 2 & ~63u, kPieceBytes)
            );
            const uint32_t most = call_.rows_bytes == 0 ? whole.count : half / row;
            uint32_t e = whole.entry;
            for (uint32_t left = whole.count; left != 0; side_ ^= 1) {
                const uint32_t count = least(left, most);
                uint32_t used = 0, after = e;
                if (call_.rows_bytes != 0) {
                    const uint32_t rows = arena_ + call_.at_rows + side_ * half;
                    after = read_runs(g, e, count, rows, used);
                }
                if (!core_.flushed(km::kFlushReads, km::kStWriter) || !settle()) {
                    return false;
                }
                const bool begins = left == whole.count, ends = left == count;
                ApplyJob& job = job_of(kMostJobs + side_);
                job = whole;
                job.entry = e;
                job.count = count;
                job.flags = (begins ? first : 0) | (ends ? last : 0);
                job.widen = begins ? whole.widen : 0;
                job.narrow = ends ? whole.narrow : 0;
                if (!push(kMostJobs + side_)) {
                    return false;
                }
                under_way_ = true;
                e = after;
                left -= count;
            }
            return true;
        }

        // Pack is done with the last piece.
        __attribute__((noinline)) bool settle() {
            const bool wait = under_way_;
            under_way_ = false;
            return !wait || wait_done(1);
        }

        // A group whose rows do not fit a half: read, applied and written alone.
        bool long_group(uint32_t g) {
            read_target(g, 0, false);
            side_ = 0;
            if (!by_pieces(g, 0, kJobFirst, kJobLast) || !settle()) {
                return false;
            }
            write_group(0);
            return core_.flushed(km::kFlushSent, km::kStWriter);
        }

        Core& core_;
        const Scatter& call_;
        const uint32_t sequence_, first_core_, arena_, mail_, ready_, orders_, done_;
        const uint32_t rank_, item_;
        Entry* const entries_;
        uint16_t* const links_;
        Bucket* const buckets_;
        uint16_t* const touched_list_;
        uint32_t entries_used_ = 0, touched_ = 0;
        uint32_t store_at_ = 0;   // where the entries of this round begin
        uint32_t side_ = 0;       // of the rows buffer and the two jobs, the next
        bool under_way_ = false;  // pack has a piece
        // sums that have come: which places are taken, and the one of each row
        uint32_t taken_sums_ = 0, sums_ = 0;

        bool summed_ = false;  // some came since the last merge
        // of each sum that stays: its key and its place, in the arena
        volatile tt_l1_ptr uint32_t* const sum_key_;
        volatile tt_l1_ptr uint32_t* const sum_place_;
        // of groups that stay: which have a slot's pages, and their widened rows
        uint32_t held_[2] = {0, 0}, widened_[2] = {0, 0};
        bool ended_ = false;
    };

    template <typename Core>
    __attribute__((noinline)) bool own_scatter(
        Core& core,
        const km::Block& block,
        uint32_t sequence,
        uint32_t first_core,
        uint32_t arena,
        uint32_t mail,
        uint32_t ready,
        uint32_t orders,
        uint32_t done,
        uint32_t rank
    ) {
        if (block.bytes != sizeof(Scatter)) {
            return false;
        }
        invalidate_l1_cache();
        const Scatter& call = (
            *reinterpret_cast<const Scatter*>(reinterpret_cast<uintptr_t>(block.words))
        );
        ScatterOwner<Core> owner(
            core, call, sequence, first_core, arena, mail, ready, orders, done, rank
        );
        return owner.run();
    }

}  // namespace nn

#endif
