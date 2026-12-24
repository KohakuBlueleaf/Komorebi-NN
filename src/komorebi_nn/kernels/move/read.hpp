// Mover A's part of a move: walks the view over this core's pages of the target, reads
// the source's lines that hold their elements, and leaves pack the blocks to copy.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "lists.hpp"

namespace nn {

    // The buffers of a move's tokens.
    struct MoveTokens {
        uint32_t work, done, freed, drained;
    };

    // Lines of the source in L1, each read once a generation. A line's place in the
    // table counts only while the line's own words name it: nothing is cleared.
    class Lines {
    public:
        Lines(const Side& side, uint32_t arena) :
            address_(side.address),
            pages_(side.pages),
            line_(side.line),
            item_(side.item),
            table_(reinterpret_cast<uint16_t*>(arena + kTableAt)),
            keys_(reinterpret_cast<Key*>(arena + kKeysAt)),
            most_(least(kMostLines, kLineBytes >> (side.line + side.item))) {
        }

        void begin(uint32_t space) {
            space_ = space;
            used_ = 0;
            last_ = 0xFFFFFFFFu;
        }

        // Where the element is in L1, its line's read started if it is new; 0: full.
        uint32_t at(const Spot& spot) {
            const uint32_t number = spot.page << kPageShift | spot.item;
            const uint32_t line = number >> line_;
            const uint32_t inside = (number & ((1u << line_) - 1)) << item_;
            return (line == last_ || find(line)) ? last_at_ + inside : 0;
        }

    private:
        struct Key {
            uint32_t line, place;
        };

        __attribute__((noinline)) bool find(uint32_t line) {
            uint32_t place = line * 0x9E3779B1u >> (32 - kTableShift);
            uint32_t index;
            for (;; place = (place + 1) & ((1u << kTableShift) - 1)) {
                index = table_[place];
                if (index >= used_ || keys_[index].place != place) {
                    break;
                }
                if (keys_[index].line == line) {
                    return found(line, index);
                }
            }
            if (used_ == most_) {
                return false;
            }
            index = used_++;
            table_[place] = index;
            keys_[index] = {line, place};
            found(line, index);
            const uint32_t page_bytes = kPageItems << item_;
            if (line_ <= kPageShift) {
                const uint32_t number = line << line_;
                noc_async_read(
                    page_noc(
                        address_,
                        number >> kPageShift,
                        page_bytes,
                        (number & (kPageItems - 1)) << item_
                    ),
                    last_at_,
                    1u << (line_ + item_)
                );
                return true;
            }
            const uint32_t count = 1u << (line_ - kPageShift), first = line * count;
            for (uint32_t i = 0; i < count && first + i < pages_; ++i) {
                noc_async_read(
                    page_noc(address_, first + i, page_bytes, 0),
                    last_at_ + i * page_bytes,
                    page_bytes
                );
            }
            return true;
        }

        bool found(uint32_t line, uint32_t index) {
            last_ = line;
            last_at_ = space_ + (index << (line_ + item_));
            return true;
        }

        const uint32_t address_, pages_, line_, item_;
        uint16_t* const table_;
        Key* const keys_;
        const uint32_t most_;
        uint32_t space_ = 0, used_ = 0, last_ = 0, last_at_ = 0;
    };

    // The index of a gather, held by lines read as they are met.
    template <typename Core>
    class Picks {
    public:
        Picks(Core& core, const Move& move, uint32_t arena) :
            core_(core),
            source_(move.pick),
            side_(move.pick),
            most_(move.gather),
            lines_(arena + kPicksAt) {
            for (uint32_t i = 0; i < kPickLines; ++i) {
                held_[i] = 0xFFFFFFFFu;
            }
        }

        // The index's element number `item`; false: outside the range, or gave up.
        bool value(int32_t item, int32_t& value) {
            constexpr uint32_t kItems = kPickLineBytes / 4;
            const Spot spot = source_.spot({0, 0, item});
            const uint32_t line = (
                spot.page * (kPageItems / kItems) + spot.item / kItems
            );
            const uint32_t slot = line * 0x9E3779B1u >> 27;
            const uint32_t at = lines_ + slot * kPickLineBytes;
            if (held_[slot] != line) {
                noc_async_read(
                    page_noc(
                        side_.address,
                        spot.page,
                        kPageItems * 4,
                        spot.item / kItems * kPickLineBytes
                    ),
                    at,
                    kPickLineBytes
                );
                if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                    return false;
                }
                held_[slot] = line;
            }
            value = l1_words(at)[spot.item % kItems];
            return (
                static_cast<uint32_t>(value) < most_ ||
                core_.gave_up_at(km::kGaveBadItem, km::kWhereData, __LINE__)
            );
        }

    private:
        static_assert(kPickLines == 32);
        Core& core_;
        Source source_;
        const Side& side_;
        uint32_t most_, lines_;
        uint32_t held_[kPickLines];
    };

    template <typename Core>
    class Mover {
    public:
        Mover(Core& core, const Move& move, uint32_t arena, const MoveTokens& tokens) :
            core_(core),
            move_(move),
            arena_(arena),
            tokens_(tokens),
            bytes_(kPageItems << move.to.item),
            source_(move.from),
            lines_(move.from, arena),
            picks_(core, move, arena),
            m_(move.loops, move.loops_m, move.to.at.m, move.from.at),
            r_(move.loops + move.loops_m, move.loops_r, move.to.at.r, {0, 0, 0}),
            c_(move.loops + move.loops_m + move.loops_r,
               move.loops_c,
               move.to.at.c,
               move.to.tiles ? Place{0, 0, 0} : move.from.at) {
            for (uint32_t i = 0; i < 4; ++i) {
                runs_[i].more = reinterpret_cast<Run*>(arena + kRunsAt) + i * 15;
            }
        }

        // The pages [first, end) of the target's, in the order m, tile row, column.
        bool run(uint32_t first, uint32_t end) {
            begin();
            const uint32_t plane = move_.count_tr * move_.count_tc;
            while (first < end) {
                uint32_t count = 1;
                bool fine;
                if (move_.to.tiles) {
                    const uint32_t m = first / plane, rest = first - m * plane;
                    const uint32_t tr = rest / move_.count_tc;
                    const uint32_t tc = rest - tr * move_.count_tc;
                    fine = (
                        tile(
                            move_.first_m + m, move_.first_tr + tr, move_.first_tc + tc
                        )
                    );
                } else {
                    const uint32_t page = move_.first_tc + first;
                    if (!move_.keep) {  // every page is reached: a region of many
                        count = least(end - first, kHalfPages - page % kHalfPages);
                    }
                    fine = dense(page, count);
                }
                if (!fine) {
                    return false;
                }
                first += count;
            }
            shut();
            return (
                flush() && give(core_, tokens_.work, kEnd) && settle(0) &&
                (filled_ == 0 || drain())
            );
        }

    private:
        // A block of the target and its source: t rows of n elements. `to` in bytes
        // from the start of the open pages, its steps in elements.
        struct Rect {
            Place at, along, across;
            int32_t n, t;
            uint32_t to;
            int32_t to_along, to_across;
            int32_t pick, pick_along, pick_across;
        };

        bool tile(int32_t m, int32_t tr, int32_t tc) {
            if (m != on_m_) {
                on_m_ = m;
                has_m_ = m_.seek(m, m + 1) && m_.next(plane_);
            }
            if (!has_m_) {
                return true;
            }
            Runs(&runs)[4] = runs_;
            if (tr != on_r_) {
                on_r_ = tr;
                collect(r_, tr * 32, runs[0]);
                collect(r_, tr * 32 + 16, runs[1]);
            }
            if (tc != on_c_) {
                on_c_ = tc;
                collect(c_, tc * 32, runs[2]);
                collect(c_, tc * 32 + 16, runs[3]);
            }
            if (
                runs[0].count + runs[1].count == 0 || runs[2].count + runs[3].count == 0
            ) {
                return true;
            }
            const Side& to = move_.to;
            if (!open(m * to.matrix + tr * to.wide + tc, 1)) {
                return false;
            }
            for (uint32_t face = 0; face < 4; ++face) {
                const Runs& rows = runs[face >> 1];
                const Runs& columns = runs[2 + (face & 1)];
                for (uint32_t i = 0; i < rows.count; ++i) {
                    const Run& r = rows.at(i);
                    const Place row = plus(plane_.from, r.from, 1);
                    for (uint32_t j = 0; j < columns.count; ++j) {
                        const Run& c = columns.at(j);
                        const uint32_t item = (
                            face << 8 | (r.to & 15) << 4 | (c.to & 15)
                        );
                        Rect rect{
                            plus(row, c.from, 1),
                            c.from_step,
                            r.from_step,
                            c.n,
                            r.n,
                            item << to.item,
                            c.to_step,
                            r.to_step * 16,
                            plane_.pick + r.pick + c.pick,
                            c.pick_step,
                            r.pick_step
                        };
                        if (!picked(rect)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        // `count` neighbouring pages of a row storage, one region of its elements.
        bool dense(int32_t page, uint32_t count) {
            const int32_t low = page << kPageShift;
            if (!c_.seek(low, low + (count << kPageShift))) {
                return true;
            }
            if (!open(page, count)) {
                return false;
            }
            for (;;) {
                Run across{};
                const int32_t turns = c_.turns(across);
                Run run;
                if (turns > 1) {
                    c_.peek(run);
                    c_.skip(turns);
                } else if (!c_.next(run)) {
                    return true;
                }
                Rect rect{
                    run.from,
                    run.from_step,
                    across.from_step,
                    run.n,
                    turns > 1 ? turns : 1,
                    static_cast<uint32_t>(run.to - low) << move_.to.item,
                    run.to_step,
                    across.to_step,
                    run.pick,
                    run.pick_step,
                    across.pick_step
                };
                if (!picked(rect)) {
                    return false;
                }
            }
        }

        // The runs of an axis in a face's 16 places: the first here, more in L1.
        struct Runs {
            uint32_t count;
            Run first;
            Run* more;

            const Run& at(uint32_t i) const {
                return i == 0 ? first : more[i - 1];
            }
        };

        static_assert(4 * 15 * sizeof(Run) <= kPicksAt - kRunsAt);

        __attribute__((noinline)) static void collect(
            Axis& axis, int32_t low, Runs& runs
        ) {
            runs.count = 0;
            if (axis.seek(low, low + 16) && axis.next(runs.first)) {
                ++runs.count;
                while (axis.next(runs.more[runs.count - 1])) {
                    ++runs.count;
                }
            }
        }

        // The block; a gather's at the places its index gives: whole where one element
        // of the index serves it, else cut.
        bool picked(Rect& rect) {
            if (move_.gather == 0) {
                turn(rect);
                return cover(rect.at, rect, rect.to, rect.n, rect.t);
            }
            rect.pick += move_.pick.at.c;
            const int32_t rows = rect.pick_across != 0 ? rect.t : 1;
            const int32_t columns = rect.pick_along != 0 ? rect.n : 1;
            const int32_t t = rows == 1 ? rect.t : 1, n = columns == 1 ? rect.n : 1;
            for (int32_t i = 0; i < rows; ++i) {
                for (int32_t j = 0; j < columns; ++j) {
                    int32_t value = 0;
                    const int32_t pick = (
                        rect.pick + i * rect.pick_across + j * rect.pick_along
                    );
                    if (!picks_.value(pick, value)) {
                        return false;
                    }
                    Place at = plus(rect.at, move_.pick_step, value);
                    at = plus(plus(at, rect.across, i), rect.along, j);
                    const uint32_t to = (
                        rect.to +
                        ((i * rect.to_across + j * rect.to_along) << move_.to.item)
                    );
                    if (!cover(at, rect, to, n, t)) {
                        return false;
                    }
                }
            }
            return true;
        }

        // Rows along the source's finer step, so that a line of it serves many.
        static void turn(Rect& rect) {
            const Place &a = rect.along, &b = rect.across;
            const int32_t along = a.c < 0 ? -a.c : a.c, across = b.c < 0 ? -b.c : b.c;
            if (
                rect.t == 1 || across == 0 || along <= across || (a.r | a.m | b.r | b.m)
            ) {
                return;
            }
            const Place step = rect.along;
            rect.along = rect.across;
            rect.across = step;
            const int32_t n = rect.n, to = rect.to_along;
            rect.n = rect.t;
            rect.t = n;
            rect.to_along = rect.to_across;
            rect.to_across = to;
        }

        // t rows of n elements from `at`, cut at the source's lines.
        bool cover(Place at, const Rect& rect, uint32_t to, int32_t n, int32_t t) {
            const Place &along = rect.along, &across = rect.across;
            const uint32_t item = move_.to.item;
            // rows and columns of a tiled source each on their own: a row's cuts are
            // those of the first
            const bool apart = (along.r | across.c) == 0 || (along.c | across.r) == 0;
            for (;;) {
                int32_t band = t == 1 ? 1 : least(t, source_.extent(at, across));
                if (band > 1 && !apart) {
                    Place place = at;
                    for (int32_t j = 0; j < n;) {  // the rows the first row's cuts
                                                   // serve
                        const int32_t run = least(n - j, source_.extent(place, along));
                        const Place end = plus(place, along, run - 1);
                        band = least(band, source_.extent(place, across));
                        band = least(band, source_.extent(end, across));
                        j += run;
                        place = plus(end, along, 1);
                    }
                }
                Place place = at;
                uint32_t start = to;
                for (int32_t left = n;;) {
                    const int32_t run = least(left, source_.extent(place, along));
                    if (!piece(place, rect, start, run, band)) {
                        return false;
                    }
                    left -= run;
                    if (left == 0) {
                        break;
                    }
                    start += (run * rect.to_along) << item;
                    place = plus(place, along, run);
                }
                t -= band;
                if (t == 0) {
                    return true;
                }
                at = plus(at, across, band);
                to += (band * rect.to_across) << item;
            }
        }

        bool piece(
            const Place& at, const Rect& rect, uint32_t to, int32_t n, int32_t t
        ) {
            const Spot spot = source_.spot(at);
            uint32_t from = room_ == 0 ? 0 : lines_.at(spot);
            if (from == 0) {  // the generation is full: the pages go on in the next
                close(false);
                if (!flush()) {
                    return false;
                }
                list();
                from = lines_.at(spot);
            }
            Piece& piece = *next_++;
            piece.from = from;
            piece.to = data_ + to;
            piece.n = n;
            piece.t = t;
            piece.from_along = source_.stride(rect.along);
            piece.to_along = rect.to_along;
            piece.from_across = source_.stride(rect.across);
            piece.to_across = rect.to_across;
            --room_;
            return true;
        }

        // Room for `count` pages of the target from `page` on, their old bytes read
        // where they stay: in the open slot when they follow its pages.
        bool open(uint32_t page, uint32_t count) {
            if (
                slot_ == nullptr || page != slot_->page + slot_->count ||
                used_ + count > kHalfPages
            ) {
                shut();
                if (used_ + count > kHalfPages && !turn_half()) {
                    return false;
                }
                slot_ = reinterpret_cast<Slot*>(arena_ + kSlotsAt) + opened_ % kSlots;
                ++opened_;
                ++out_;
                ++mine_;
                *slot_ = {
                    arena_ + kPagesAt + (half_ * kHalfPages + used_) * bytes_,
                    page,
                    0,
                    move_.to.address,
                    bytes_,
                    {}
                };
                if (room_ == 0 && !flush()) {
                    return false;
                }
                list();
            }
            data_ = slot_->data + slot_->count * bytes_;
            slot_->count += count;
            used_ += count;
            for (uint32_t i = 0; i < count && move_.keep; ++i) {
                noc_async_read(
                    page_noc(move_.to.address, page + i, bytes_, 0),
                    data_ + i * bytes_,
                    bytes_
                );
            }
            return true;
        }

        // The open slot's pages are whole.
        void shut() {
            if (slot_ != nullptr) {
                close(true);
                slot_ = nullptr;
            }
        }

        // The other half of the pages, once mover B has written them.
        bool turn_half() {
            if (!flush() || !settle(mine_)) {
                return false;
            }
            half_ ^= 1;
            used_ = 0;
            mine_ = 0;
            return true;
        }

        // A list of the open slot's blocks, its head filled by close().
        void list() {
            head_ = reinterpret_cast<List*>(next_);
            next_ = reinterpret_cast<Piece*>(head_ + 1);
            --room_;
        }

        void close(bool last) {
            const uint32_t count = next_ - reinterpret_cast<Piece*>(head_ + 1);
            *head_ = {
                count, reinterpret_cast<uint32_t>(slot_), last, 0, move_.to.item, 0
            };
            heads_[lists_++] = head_;
        }

        // The generation's reads awaited, its lists given to pack, the next one begun
        // once pack has read the one that used its space.
        bool flush() {
            if (lists_ == 0) {
                return true;
            }
            heads_[lists_ - 1]->drained = 1;
            if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            for (uint32_t i = 0; i < lists_; ++i) {
                if (!give(core_, tokens_.work, reinterpret_cast<uint32_t>(heads_[i]))) {
                    return false;
                }
            }
            ++filled_;
            if (filled_ >= kGenerations && !drain()) {
                return false;
            }
            begin();
            return true;
        }

        void begin() {
            const uint32_t at = (
                arena_ + kGenerationAt + filled_ % kGenerations * kGenerationBytes
            );
            next_ = reinterpret_cast<Piece*>(at);
            room_ = kListBytes / sizeof(Piece);
            lists_ = 0;
            lines_.begin(at + kListBytes);
        }

        bool drain() {
            uint32_t word = 0;
            return take(core_, tokens_.drained, word);
        }

        // Waits until at most `most` slots are on their way.
        bool settle(uint32_t most) {
            uint32_t word = 0;
            for (; out_ > most; --out_) {
                if (!take(core_, tokens_.freed, word)) {
                    return false;
                }
            }
            return true;
        }

        Core& core_;
        const Move& move_;
        const uint32_t arena_;
        const MoveTokens tokens_;
        const uint32_t bytes_;  // of a page of the target
        const Source source_;
        Lines lines_;
        Picks<Core> picks_;
        Axis m_, r_, c_;
        Runs runs_[4];  // of the page's halves: two of rows, two of columns
        int32_t on_m_ = -1, on_r_ = -1, on_c_ = -1;
        bool has_m_ = false;
        Run plane_{};
        Slot* slot_ = nullptr;
        uint32_t data_ = 0;  // where the pages being composed begin
        List* head_ = nullptr;
        List* heads_[kHalfPages + 1];
        Piece* next_ = nullptr;
        uint32_t room_ = 0, lists_ = 0, filled_ = 0;
        uint32_t half_ = 0, used_ = 0;              // the half in use, its pages taken
        uint32_t opened_ = 0, out_ = 0, mine_ = 0;  // slots: all, on their way, its own
    };

    // A move whose every target page is one whole page of the source: each is read
    // straight into its slot, [first, end) in the order m, tile row, column.
    template <typename Core>
    inline bool read_pages(
        Core& core,
        const Move& move,
        uint32_t arena,
        uint32_t ready,
        uint32_t freed,
        uint32_t first,
        uint32_t end
    ) {
        constexpr uint32_t kBatch = 16;
        const Side &from = move.from, &to = move.to;
        const Source source(from);
        const Loop *r_loops = move.loops + move.loops_m,
                   *c_loops = r_loops + move.loops_r;
        Axis m(move.loops, move.loops_m, to.at.m, from.at);
        Axis r(r_loops, move.loops_r, to.at.r, {0, 0, 0});
        Axis c(c_loops, move.loops_c, to.at.c, {0, 0, 0});
        const int32_t side = to.tiles ? 32 : kPageItems;
        const uint32_t bytes = kPageItems << to.item;
        const uint32_t plane = move.count_tr * move.count_tc;
        uint32_t left = 0, page = 0, out = 0, opened = 0, batch = 0, word = 0;
        Slot* slots = reinterpret_cast<Slot*>(arena + kSlotsAt);
        const auto send = [&] {
            if (batch != 0 && !core.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            for (; batch != 0; --batch) {
                const uint32_t index = (opened - batch) % kSlots;
                if (!give(core, ready, reinterpret_cast<uint32_t>(slots + index))) {
                    return false;
                }
            }
            return true;
        };
        for (uint32_t i = first; i < end; ++i) {
            const uint32_t matrix = i / plane, rest = i - matrix * plane;
            const uint32_t tr = rest / move.count_tc, tc = rest - tr * move.count_tc;
            if (left == 0 || tc == 0) {
                Run rm, rr, rc;
                const int32_t at_m = move.first_m + matrix;
                const int32_t at_r = (move.first_tr + tr) * side;
                const int32_t at_c = (move.first_tc + tc) * side;
                left = 0;
                if (
                    !m.seek(at_m, at_m + 1) || !r.seek(at_r, at_r + side) ||
                    !c.seek(at_c, (move.first_tc + move.count_tc) * side) ||
                    !m.peek(rm) || !r.peek(rr) || !c.peek(rc) || rc.to >= at_c + side
                ) {
                    continue;
                }
                const Place at = plus(plus(rm.from, rr.from, 1), rc.from, 1);
                page = source.spot(at).page;
                left = rc.to_step == 1 ? (rc.n + side - 1) / side : 1;
            }
            if (batch == kBatch && !send()) {
                return false;
            }
            while (out == kSlots || (out != 0 && unread(freed) != 0)) {
                if (!take(core, freed, word)) {
                    return false;
                }
                --out;
            }
            const uint32_t index = opened++ % kSlots;
            const uint32_t data = arena + kPagesAt + index * 4096;
            const uint32_t target = (
                to.tiles
                    ? (move.first_m + matrix) * to.matrix +
                        (move.first_tr + tr) * to.wide + move.first_tc + tc
                    : move.first_tc + tc
            );
            slots[index] = {data, target, 1, to.address, bytes, {}};
            noc_async_read(page_noc(from.address, page, bytes, 0), data, bytes);
            ++batch;
            ++out;
            ++page;
            --left;
        }
        if (!send() || !give(core, ready, kEnd)) {
            return false;
        }
        for (; out != 0; --out) {
            if (!take(core, freed, word)) {
                return false;
            }
        }
        return true;
    }

}  // namespace nn
