// The movers' parts of a window: A keeps a ring of the images' tile rows, B the
// patterns that the result's rows ask for, and writes the results.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "window.h"

namespace nn {

    inline uint32_t least_of(uint32_t a, uint32_t b) {
        return a < b ? a : b;
    }

    template <typename Core>
    class WindowReader {
        static constexpr uint32_t kTags = 8;
        static constexpr uint32_t kMostGiven = 32;  // of the 34 places of `work`

    public:
        WindowReader(
            Core& core,
            const Window& p,
            uint32_t block,
            uint32_t arena,
            uint32_t rank,
            uint32_t work,
            uint32_t drained
        ) :
            core_(core),
            p_(p),
            here_(p, rank),
            asks_(p, block, arena, here_),
            gives_(p, block, arena, here_),
            ends_(p, block, arena, here_),
            ring_(arena + p.at_ring),
            line_(here_.columns * kWindowPage),
            work_(work),
            drained_(drained) {
        }

        // The rows of the table that are not in the block.
        void bring_rows(uint32_t arena) {
            const uint32_t count = here_.kept_rows(p_), from = here_.first % p_.rows;
            const uint32_t before = least_of(count, p_.rows - from);
            const auto bring = [&](uint32_t first, uint32_t rows, uint32_t place) {
                uint32_t at = first * sizeof(WindowRow);
                uint32_t bytes = rows * sizeof(WindowRow);
                uint32_t to = arena + p_.at_rows + place * sizeof(WindowRow);
                while (bytes != 0) {
                    const uint32_t in = at % kWindowPage;
                    const uint32_t n = least_of(bytes, kWindowPage - in);
                    noc_async_read(
                        page_noc(p_.table, at / kWindowPage, kWindowPage, in), to, n
                    );
                    at += n;
                    to += n;
                    bytes -= n;
                }
            };
            bring(from, before, asks_.shift());
            bring(0, count - before, asks_.again());
        }

        bool run() {
            uint32_t ask = here_.first, word = 0;
            given_ = ended_ = here_.first;
            seek(ask);
            while (given_ < here_.end) {
                if (ask < here_.end && next_ == until_) {
                    if (++ask < here_.end) {
                        seek(ask);
                    }
                    continue;
                }
                if (ask < here_.end && away_ < kTags && room()) {
                    bring_line();
                    continue;
                }
                if (away_ != 0) {
                    if (!land()) {
                        return false;
                    }
                    continue;
                }
                // all that is asked for is here, and the ring is full of it
                if (!give_rows()) {
                    return false;
                }
                if (given_ < here_.end) {
                    if (!take(core_, drained_, word)) {
                        return false;
                    }
                    ++ended_;
                }
            }
            for (; ended_ < here_.end; ++ended_) {
                if (!take(core_, drained_, word)) {
                    return false;
                }
            }
            return true;
        }

    private:
        // The tile rows that result row `row` asks for are next.
        void seek(uint32_t row) {
            const WindowRow& ask = asks_.at(row);
            const uint32_t low = asks_.tall() + ask.low;
            next_ = next_ < low ? low : next_;
            const uint32_t until = asks_.tall() + ask.base + ask.ahead;
            until_ = until < next_ ? next_ : until;
        }

        // Whether no row still at work holds the place of tile row `next_`.
        bool room() {
            for (;;) {
                const WindowRow& oldest = ends_.at(ended_);
                if (next_ < ends_.tall() + oldest.low + p_.ring) {
                    return true;
                }
                if (ended_ == given_ || unread(drained_) == 0) {
                    return false;
                }
                uint32_t word = 0;
                take(core_, drained_, word);
                ++ended_;
            }
        }

        void bring_line() {
            const uint32_t tag = 1 + (oldest_ + away_) % kTags;
            const uint32_t image = next_ / p_.tall, row = next_ - image * p_.tall;
            uint32_t to = ring_ + next_ % p_.ring * line_;
            noc_async_read_set_trid(tag);
            for (uint32_t c = 0; c < here_.columns; ++c) {
                noc_async_read(
                    page_noc(
                        p_.from.address,
                        p_.from.page(image, row, here_.column + c),
                        kWindowPage,
                        0
                    ),
                    to,
                    kWindowPage
                );
                to += kWindowPage;
            }
            noc_async_read_set_trid(0);
            line_of_[(oldest_ + away_++) % kTags] = next_++;
        }

        // The oldest tile row under way is here.
        bool land() {
            const uint32_t tag = 1 + oldest_ % kTags;
            {
                NN_SPAN(kReads);
                if (!core_.wait([&] {
                    return ncrisc_noc_read_with_transaction_id_flushed(noc_index, tag);
                })) {
                    return false;
                }
            }
            here_until_ = line_of_[oldest_ % kTags] + 1;
            ++oldest_;
            --away_;
            return give_rows();
        }

        // Tells compute of the result rows whose tile rows are all here.
        bool give_rows() {
            for (; given_ < here_.end; ++given_) {
                const WindowRow& row = gives_.at(given_);
                const uint32_t until = gives_.tall() + row.base + row.ahead;
                if (until > here_until_) {
                    return true;
                }
                // never one that waits for room: pack may wait for `drained` to be read
                uint32_t word = 0;
                if (given_ - ended_ == kMostGiven) {
                    if (!take(core_, drained_, word)) {
                        return false;
                    }
                    ++ended_;
                }
                if (!give(core_, work_, 1)) {
                    return false;
                }
            }
            return true;
        }

        Core& core_;
        const Window& p_;
        const WindowSeat here_;
        WindowRows asks_, gives_, ends_;
        const uint32_t ring_, line_, work_, drained_;
        uint32_t next_ = 0, until_ = 0;   // tile rows of images, to ask for
        uint32_t here_until_ = 0;         // those before are here
        uint32_t given_ = 0, ended_ = 0;  // result rows told of, and drained
        uint32_t line_of_[kTags];
        uint32_t oldest_ = 0, away_ = 0;
    };

    template <typename Core>
    __attribute__((noinline)) bool read_window(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t ready,
        uint32_t drained,
        uint32_t rank
    ) {
        NN_PART();
        invalidate_l1_cache();
        const uint32_t at = reinterpret_cast<uint32_t>(block.words);
        const Window p = *reinterpret_cast<const Window*>(at);
        if (!give(core, work, at) || !give(core, work, arena)) {
            return false;
        }
        WindowReader<Core> reader(core, p, at, arena, rank, work, drained);
        if (!p.inlined) {
            reader.bring_rows(arena);
            if (
                !core.flushed(km::kFlushReads, km::kStReader) || !give(core, ready, 1)
            ) {
                return false;
            }
            invalidate_l1_cache();
        }
        return reader.run();
    }

    template <typename Core>
    class WindowWriter {
        static constexpr uint32_t kMostHeld = 64;

    public:
        WindowWriter(
            Core& core,
            const Window& p,
            uint32_t block,
            uint32_t arena,
            uint32_t rank,
            uint32_t orders,
            uint32_t done
        ) :
            core_(core),
            p_(p),
            here_(p, rank),
            asks_(p, block, arena, here_),
            writes_(p, block, arena, here_),
            arena_(arena),
            orders_(orders),
            done_(done) {
        }

        bool run() {
            for (uint32_t i = 0; i < p_.held; ++i) {
                holds_[i] = kNone;
                used_[i] = here_.first;
            }
            wrote_ = here_.first;
            core_.produce(orders_);
            core_.consume(done_);
            if (p_.fill_page != kNoFill) {
                noc_async_read(
                    page_noc(p_.table, p_.fill_page, kWindowPage, 0),
                    arena_ + p_.at_fill,
                    kWindowPage
                );
            }
            for (uint32_t row = here_.first; row < here_.end;) {
                // the patterns of all rows that find a place, then those rows' tokens,
                // each once its results have places
                uint32_t to = row;
                bool reads = row == here_.first;
                for (; to < here_.end && to - row < p_.made; ++to) {
                    const uint32_t id = asks_.at(to).pattern, place = id % p_.held;
                    if (holds_[place] != id) {
                        if (used_[place] > wrote_) {
                            break;
                        }
                        bring(id, place);
                        reads = true;
                    }
                    used_[place] = to + 1;
                }
                if (to == row) {
                    if (!write_group()) {
                        return false;
                    }
                    continue;
                }
                if (reads && !core_.flushed(km::kFlushReads, km::kStWriter)) {
                    return false;
                }
                for (; row < to; ++row) {
                    while (row - wrote_ >= p_.made) {
                        if (!write_group()) {
                            return false;
                        }
                    }
                    const uint32_t place = tokens_.at(row).pattern % p_.held;
                    if (!give(core_, orders_, pattern_at(place))) {
                        return false;
                    }
                }
            }
            while (wrote_ < here_.end) {
                if (!write_group()) {
                    return false;
                }
            }
            return true;
        }

    private:
        static constexpr uint32_t kNone = 0xFFFFFFFF;

        uint32_t pattern_at(uint32_t place) const {
            return arena_ + p_.at_patterns + place * p_.pattern_pages * kWindowPage;
        }

        void bring(uint32_t id, uint32_t place) {
            const uint32_t first = p_.patterns + id * p_.pattern_pages;
            for (uint32_t i = 0; i < p_.pattern_pages; ++i) {
                noc_async_read(
                    page_noc(p_.table, first + i, kWindowPage, 0),
                    pattern_at(place) + i * kWindowPage,
                    kWindowPage
                );
            }
            holds_[place] = id;
        }

        // The next group of results to its pages.
        bool write_group() {
            uint32_t from = 0;
            if (!await(core_, done_, 1)) {
                return false;
            }
            invalidate_l1_cache();
            from = *l1_words(get_read_ptr(done_));
            writes_.at(wrote_);
            const uint32_t row = writes_.local(wrote_), first = group_ * p_.wide;
            const uint32_t count = least_of(here_.columns - first, p_.wide);
            put(p_.values, row, first, count, from, kWindowPage);
            if (p_.located) {
                put(
                    p_.places,
                    row,
                    first,
                    count,
                    from + p_.wide * kWindowPage,
                    2 * kWindowPage
                );
            }
            {
                NN_SPAN(kWrites);
                if (!core_.flushed(km::kFlushSent, km::kStWriter)) {
                    return false;
                }
            }
            cb_pop_front(done_, 1);
            if (++group_ == here_.groups) {
                group_ = 0;
                ++wrote_;
            }
            return true;
        }

        void put(
            const ImagePages& to,
            uint32_t row,
            uint32_t first,
            uint32_t count,
            uint32_t from,
            uint32_t bytes
        ) {
            for (uint32_t c = 0; c < count; ++c) {
                const uint32_t column = here_.column + first + c;
                noc_async_write(
                    from + c * bytes,
                    page_noc(
                        to.address, to.page(writes_.image(), row, column), bytes, 0
                    ),
                    bytes
                );
            }
        }

        Core& core_;
        const Window& p_;
        const WindowSeat here_;
        WindowRows asks_, writes_, tokens_ = asks_;
        const uint32_t arena_, orders_, done_;
        uint32_t holds_[kMostHeld], used_[kMostHeld];  // and the row after its last
        uint32_t wrote_ = 0, group_ = 0;  // result rows written, and groups
    };

    template <typename Core>
    __attribute__((noinline)) bool write_window(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t ready,
        uint32_t orders,
        uint32_t done,
        uint32_t rank
    ) {
        NN_PART();
        uint32_t word = 0;
        invalidate_l1_cache();
        const uint32_t at = reinterpret_cast<uint32_t>(block.words);
        const Window p = *reinterpret_cast<const Window*>(at);
        if (!p.inlined && !take(core, ready, word)) {
            return false;
        }
        return WindowWriter<Core>(core, p, at, arena, rank, orders, done).run();
    }

}  // namespace nn
