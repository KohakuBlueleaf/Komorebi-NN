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

    // One mover's groups of the results, in order.
    class WindowResults {
    public:
        WindowResults(
            const Window& p, const WindowSeat& here, const WindowRows& rows, bool reader
        ) :
            p_(p), here_(here), rows_(rows), reader_(reader), turns_(p) {
            row_ = reader && p.share == 0 ? here.end : here.first;
            seek();
        }

        // The tile row of the next one; past the core's last: there is none.
        uint32_t row() const {
            return row_;
        }

        // Sends the next one, which lies at `from`.
        void put(uint32_t from) {
            rows_.at(row_);
            put(p_.values, from, kWindowPage);
            if (p_.located) {
                put(p_.places, from + p_.wide * kWindowPage, 2 * kWindowPage);
            }
            step();
            seek();
        }

    private:
        void seek() {
            while (row_ < here_.end && turns_.reader() != reader_) {
                step();
            }
        }

        void step() {
            if (++group_ == here_.groups) {
                group_ = 0;
                ++row_;
            }
        }

        void put(const ImagePages& to, uint32_t from, uint32_t bytes) {
            const uint32_t first = group_ * p_.wide;
            const WindowPlanes::Row at = p_.to_planes.at(rows_.local(row_));
            const uint32_t count = least_of(here_.columns - first, p_.wide);
            for (uint32_t c = 0; c < count; ++c) {
                const uint32_t column = (
                    p_.to_planes.column(at.plane, here_.column + first + c)
                );
                noc_async_write(
                    from + c * bytes,
                    page_noc(
                        to.address, to.page(rows_.image(), at.row, column), bytes, 0
                    ),
                    bytes
                );
            }
        }

        const Window& p_;
        const WindowSeat& here_;
        WindowRows rows_;
        const bool reader_;
        WindowTurns turns_;
        uint32_t row_ = 0, group_ = 0;
    };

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
            uint32_t drained,
            uint32_t done
        ) :
            core_(core),
            p_(p),
            here_(p, rank),
            asks_(p, block, arena, here_),
            gives_(p, block, arena, here_),
            ends_(p, block, arena, here_),
            results_(p, here_, asks_, true),
            told_at_(arena + p.at_sent),
            ring_(arena + p.at_ring),
            line_(here_.columns * kWindowPage),
            work_(work),
            drained_(drained),
            done_(done) {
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
            uint32_t ask = here_.first;
            core_.consume(done_);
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
                if (given_ < here_.end && !end_row()) {
                    return false;
                }
            }
            while (ended_ < here_.end) {
                if (!end_row()) {
                    return false;
                }
            }
            NN_SPAN(kWrites);
            if (!core_.wait([&] {
                write();
                return results_.row() == here_.end && told_ == sent_;
            })) {
                return false;
            }
            for (uint32_t i = WindowTurns::left_of(p_, here_); i != 0; --i) {
                uint32_t word = 0;
                if (!take(core_, done_, word)) {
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

        // Writes a group that is made, if one is, and tells of all once they are sent:
        // done while this mover waits for something else, it waits for nothing.
        void write() {
            if (results_.row() != here_.end && unread(done_) != 0) {
                uint32_t from = 0;
                take(core_, done_, from);
                results_.put(from);
                ++sent_;
            }
            if (told_ != sent_ && ncrisc_noc_nonposted_writes_sent(noc_index)) {
                *l1_words(told_at_) = told_ = sent_;
            }
        }

        // Pack is through with another row.
        bool end_row() {
            uint32_t word = 0;
            {
                NN_SPAN(kToken);
                if (!core_.wait([&] {
                    write();
                    return unread(drained_) != 0;
                })) {
                    return false;
                }
            }
            ++ended_;
            return take(core_, drained_, word);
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
            const WindowPlanes::Row at = p_.from_planes.at(row);
            for (uint32_t c = 0; c < here_.columns; ++c) {
                const uint32_t column = (
                    p_.from_planes.column(at.plane, here_.column + c)
                );
                noc_async_read(
                    page_noc(
                        p_.from.address,
                        p_.from.page(image, at.row, column),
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
                    write();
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
                if (row.ahead != 0 && until > here_until_) {  // 0: it takes nothing
                    return true;
                }
                // never one that waits for room: pack may wait for `drained` to be read
                if (given_ - ended_ == kMostGiven && !end_row()) {
                    return false;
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
        WindowResults results_;
        const uint32_t told_at_, ring_, line_, work_, drained_, done_;
        uint32_t sent_ = 0, told_ = 0;    // groups written, and told of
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
        uint32_t done,
        uint32_t rank
    ) {
        NN_PART();
        invalidate_l1_cache();
        const uint32_t at = reinterpret_cast<uint32_t>(block.words);
        const Window p = *reinterpret_cast<const Window*>(at);
        if (!give(core, work, at) || !give(core, work, arena)) {
            return false;
        }
        WindowReader<Core> reader(core, p, at, arena, rank, work, drained, done);
        if (!p.inlined || p.share != 0) {
            *l1_words(arena + p.at_sent) = 0;
            if (!p.inlined) {
                reader.bring_rows(arena);
            }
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
            results_(p, here_, asks_, false),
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
                    if (!write_groups(row)) {
                        return false;
                    }
                    continue;
                }
                if (reads && !core_.flushed(km::kFlushReads, km::kStWriter)) {
                    return false;
                }
                for (; row < to; ++row) {
                    while (row - wrote_ >= p_.made) {
                        if (!write_groups(row)) {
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
                if (!write_groups(here_.end)) {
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

        // Sends the groups that are made, one at least, then waits; if none of the rows
        // before `ordered` is this mover's, waits for mover A's.
        bool write_groups(uint32_t ordered) {
            if (results_.row() >= ordered) {
                NN_SPAN(kWrites);
                return core_.wait([&] {
                    return free_rows();
                });
            }
            uint32_t from = 0;
            do {
                if (!take(core_, done_, from)) {
                    return false;
                }
                results_.put(from);
            } while (unread(done_) != 0);
            NN_SPAN(kWrites);
            if (!core_.flushed(km::kFlushSent, km::kStWriter)) {
                return false;
            }
            free_rows();
            return true;
        }

        // Frees the places of the rows that both movers have written; whether of any.
        bool free_rows() {
            invalidate_l1_cache();
            const uint32_t sent = p_.share == 0 ? 0 : *l1_words(arena_ + p_.at_sent);
            const uint32_t before = wrote_;
            while (wrote_ < results_.row()) {
                const uint32_t groups = (wrote_ + 1 - here_.first) * here_.groups;
                if (WindowTurns::reads_of(p_, groups) > sent) {
                    break;
                }
                ++wrote_;
            }
            return wrote_ != before;
        }

        Core& core_;
        const Window& p_;
        const WindowSeat here_;
        WindowRows asks_, tokens_ = asks_;
        WindowResults results_;
        const uint32_t arena_, orders_, done_;
        uint32_t holds_[kMostHeld], used_[kMostHeld];  // and the row after its last
        uint32_t wrote_ = 0;  // the result rows before are written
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
        if ((!p.inlined || p.share != 0) && !take(core, ready, word)) {
            return false;
        }
        return WindowWriter<Core>(core, p, at, arena, rank, orders, done).run();
    }

}  // namespace nn
