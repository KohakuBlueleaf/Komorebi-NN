// Pages of a target composed in L1 from a strided view (nn_abi.h, Move): the walk over
// the view, the source's lines it reads, and the blocks it leaves for pack.
#pragma once

#include <stdint.h>

#include "lists.hpp"
#include "nn_abi.h"
#include "tokens.hpp"
#include "walk.hpp"

namespace nn {

    constexpr uint32_t kRunBytes = 4096;

    // Lines of the source in L1, each read once a generation. A line's place in the
    // table counts only while the line's own words name it: nothing is cleared.
    class Lines {
    public:
        Lines(const Side& side, uint32_t arena, const Room& room) :
            address_(side.address),
            pages_(side.pages),
            line_(side.line),
            item_(side.item),
            shift_(room.table_shift),
            room_(room.most_lines),
            table_(reinterpret_cast<uint16_t*>(arena + room.table)),
            keys_(reinterpret_cast<Key*>(arena + room.keys)) {
        }

        // No line is held; new ones go to the `bytes` at `space`.
        void begin(uint32_t space, uint32_t bytes) {
            space_ = space;
            most_ = least(room_, bytes >> (line_ + item_));
            used_ = 0;
            last_ = 0xFFFFFFFFu;
        }

        // The bytes the lines held take.
        uint32_t bytes() const {
            return used_ << (line_ + item_);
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
            uint32_t place = line * 0x9E3779B1u >> (32 - shift_);
            uint32_t index;
            for (;; place = (place + 1) & ((1u << shift_) - 1)) {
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

        const uint32_t address_, pages_, line_, item_, shift_, room_;
        uint16_t* const table_;
        Key* const keys_;
        uint32_t most_ = 0, space_ = 0, used_ = 0, last_ = 0, last_at_ = 0;
    };

    // The walk. `Self` gives the pages their place (open) and may choose a block's
    // source (picked).
    template <typename Core, typename Self>
    class Composer {
    public:
        Composer(
            const Move& move, uint32_t arena, const Room& room, Lists<Core>& lists
        ) :
            move_(move),
            lists_(lists),
            source_(move.from),
            lines_(move.from, arena, room),
            m_(move.loops, move.loops_m, move.to.at.m, move.from.at),
            r_(move.loops + move.loops_m, move.loops_r, move.to.at.r, {0, 0, 0}),
            c_(move.loops + move.loops_m + move.loops_r,
               move.loops_c,
               move.to.at.c,
               move.to.tiles ? Place{0, 0, 0} : move.from.at) {
            for (uint32_t i = 0; i < 4; ++i) {
                runs_[i].more = reinterpret_cast<Run*>(arena + room.runs) + i * 15;
            }
            kepts_ = reinterpret_cast<Kept*>(arena + room.runs + 4 * 15 * sizeof(Run));
            lines_.begin(lists.space(), lists.space_left());
        }

    protected:
        // A block of the target and its source: t rows of n elements. `to` in bytes
        // from the start of the open pages, its steps in elements.
        struct Rect {
            Place at, along, across;
            int32_t n, t;
            uint32_t to;
            int32_t to_along, to_across;
            int32_t pick, pick_along, pick_across;
        };

        // The runs of an axis in a face's 16 places: the first here, more in L1.
        struct Runs {
            uint32_t count;
            Run first;
            Run* more;

            const Run& at(uint32_t i) const {
                return i == 0 ? first : more[i - 1];
            }
        };

        // A piece as it was planned: where from, and where to in the pages composed.
        struct Kept {
            Spot spot;
            Piece piece;
        };

        static constexpr uint32_t kMostKeptPieces = 40;
        static_assert(
            4 * 15 * sizeof(Run) + kMostKeptPieces * sizeof(Kept) <= kRunBytes
        );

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
            if (!self().open(m * to.matrix + tr * to.wide + tc, 1)) {
                return false;
            }
            // a page of whole source columns: its neighbour's pieces, pages further
            const bool whole = whole_columns(runs[2], runs[3]);
            const int32_t column = runs[2].first.from.c >> 5;
            if (whole && alike_ && m == alike_m_ && tr == alike_r_) {
                return again(column - alike_c_);
            }
            alike_ = whole;
            alike_m_ = m;
            alike_r_ = tr;
            alike_c_ = column;
            kept_ = 0;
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
                        if (!self().picked(rect)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        // Whether the page's columns are a tile's of a tiled source, in order.
        bool whole_columns(const Runs& left, const Runs& right) const {
            const Run &a = left.first, &b = right.first;
            return (
                move_.from.tiles && !move_.from.divided && move_.gather == 0 &&
                left.count == 1 && right.count == 1 && a.n == 16 && b.n == 16 &&
                a.to_step == 1 && a.from_step.c == 1 && (a.from.c & 31) == 0 &&
                b.from.c == a.from.c + 16 && b.from_step.c == 1 &&
                (a.from.r | a.from.m | a.from_step.r | a.from_step.m) == 0 &&
                (b.from.r | b.from.m | b.from_step.r | b.from_step.m) == 0
            );
        }

        // The kept pieces once more, from `pages` pages further in the source.
        __attribute__((noinline)) bool again(int32_t pages) {
            for (uint32_t i = 0; i < kept_; ++i) {
                const Kept kept = kepts_[i];
                if (!put({kept.spot.page + pages, kept.spot.item}, kept.piece)) {
                    return false;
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
            return self().open(page, count) && runs(low);
        }

        // The runs from the cursor on, into pages, or a part of one, from element
        // `low`.
        bool runs(int32_t low) {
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
                if (!self().picked(rect)) {
                    return false;
                }
            }
        }

        __attribute__((noinline)) static void collect(
            Axis& axis, int32_t low, Runs& runs
        ) {
            runs.count = 0;
            if (axis.seek(low, low + 16) && axis.next(runs.first)) {
                ++runs.count;
                while (axis.next(runs.more[runs.count - 1])) {
                    ++runs.count;
                }
                if (
                    runs.first.n > 1 && runs.first.n < static_cast<int32_t>(runs.count)
                ) {
                    cross(runs);
                }
            }
        }

        // Equal runs at equal distances, more than each has elements: taken across,
        // the first elements of all, then the second ones.
        static void cross(Runs& runs) {
            const Run first = runs.first, &second = runs.more[0];
            Run across = first;
            across.n = runs.count;
            across.to_step = second.to - first.to;
            across.from_step = plus(second.from, first.from, -1);
            across.pick_step = second.pick - first.pick;
            for (uint32_t i = 1; i < runs.count; ++i) {
                const Run& run = runs.more[i - 1];
                const Place from = plus(first.from, across.from_step, i);
                if (
                    run.n != first.n ||
                    run.to != first.to + int32_t(i) * across.to_step ||
                    run.from.m != from.m || run.from.r != from.r ||
                    run.from.c != from.c ||
                    run.pick != first.pick + int32_t(i) * across.pick_step
                ) {
                    return;
                }
            }
            runs.count = first.n;
            for (int32_t j = 0; j < first.n; ++j) {
                Run& run = j == 0 ? runs.first : runs.more[j - 1];
                run = across;
                run.to += j * first.to_step;
                run.from = plus(first.from, first.from_step, j);
                run.pick += j * first.pick_step;
            }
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
            const Kept kept{
                source_.spot(at),
                {
                    0,
                    to,
                    static_cast<uint16_t>(n),
                    static_cast<uint16_t>(t),
                    static_cast<int16_t>(source_.stride(rect.along)),
                    static_cast<int16_t>(rect.to_along),
                    static_cast<int16_t>(source_.stride(rect.across)),
                    static_cast<int16_t>(rect.to_across)
                }
            };
            if (alike_) {
                if (kept_ == kMostKeptPieces) {
                    alike_ = false;
                } else {
                    kepts_[kept_++] = kept;
                }
            }
            return put(kept.spot, kept.piece);
        }

        // The piece from `spot` on, its `to` counted from the pages being composed.
        bool put(const Spot& spot, const Piece& like) {
            uint32_t from = lists_.left() == 0 ? 0 : lines_.at(spot);
            if (from == 0) {  // the generation is full: the pages go on in the next
                close(false);
                if (!flush()) {
                    return false;
                }
                lists_.open();
                from = lines_.at(spot);
            }
            Piece& piece = lists_.add();
            piece = like;
            piece.from = from;
            piece.to = data_ + like.to;
            return true;
        }

        // The list at hand ends; last: so do the pages of its slot.
        void close(bool last) {
            const uint8_t item = (
                move_.to.item != move_.from.item ? kWiden : move_.to.item
            );
            lists_.close(slot_, last, item);
        }

        // The generation given to pack, the next one begun.
        bool flush() {
            if (!lists_.flush()) {
                return false;
            }
            lines_.begin(lists_.space(), lists_.space_left());
            return true;
        }

        const Move& move_;
        Lists<Core>& lists_;
        const Source source_;
        Lines lines_;
        uint32_t slot_ = 0;  // the Slot of the pages at hand, 0 where they have none
        uint32_t data_ = 0;  // where the pages being composed begin

        Axis m_, r_, c_;

    private:
        Self& self() {
            return static_cast<Self&>(*this);
        }

        Runs runs_[4];  // of the page's halves: two of rows, two of columns
        int32_t on_m_ = -1, on_r_ = -1, on_c_ = -1;
        bool has_m_ = false;
        // the pieces of the last page of whole columns, and which page that was
        Kept* kepts_;
        uint32_t kept_ = 0;
        int32_t alike_m_ = 0, alike_r_ = 0, alike_c_ = 0;
        bool alike_ = false;
        Run plane_{};
    };

}  // namespace nn
