// The copies that make a block's pages of others in L1: runs of neighbours, by tables
// made once a command, on the core and before it by the planner, to see that they fit.
#pragma once

#include <stdint.h>

#include <initializer_list>

#include "blocks.h"

#if defined(TRISC_PACK) || !defined(COMPILE_FOR_TRISC)

#if defined(TRISC_PACK)
#include "../common/copy.hpp"
#endif

namespace nn {

    // Where elements of a block lie in L1 on one side: in page slots, there in a tile's
    // faces or side by side. turned: the tiles hold their transposes.
    class Places {
    public:
        // A sum of turns: slots of their own, and places along the rows and columns.
        struct At {
            uint32_t slots, r, c;
        };

        Places(const Blocks& p, bool from, bool turned) :
            side_(from ? p.from : p.to), from_(from), turned_(turned) {
        }

        bool tiles() const {
            return side_.side.tiles;
        }

        const BlockStep& step(const BlockLoop& loop) const {
            return from_ ? loop.from : loop.to;
        }

        void add(At& at, const BlockLoop& loop, int32_t turns) const {
            const BlockStep& step = this->step(loop);
            if (step.slots != 0) {
                at.slots += turns * step.slots;
            } else {
                (step.axis == kAxisR ? at.r : at.c) += turns * step.step;
            }
        }

        // The view's first place inside the first page, of the axes in the mask.
        At start(uint32_t axes) const {
            const Side& side = side_.side;
            if (!side.tiles) {
                return {0, 0, axes >> kAxisC & 1 ? side.at.c & (side_.part - 1u) : 0};
            }
            return {
                0,
                axes >> kAxisR & 1 ? side.at.r & (side_.part - 1u) : 0,
                axes >> kAxisC & 1 ? side.at.c & 31u : 0
            };
        }

        __attribute__((noinline)) uint32_t offset(const At& at) const {
            const Side& side = side_.side;
            const uint32_t slots = at.slots * side_.bytes;
            if (!side.tiles) {
                return slots + (at.c << side.item);
            }
            const uint32_t page = (
                (at.r >> 5) * side_.slots_r + (at.c >> 5) * side_.slots_c
            );
            const uint32_t row = turned_ ? at.c : at.r, column = turned_ ? at.r : at.c;
            const uint32_t face = side_.part < 16 ? side_.part * 16 : 256;
            const uint32_t item = (
                (row & 16) << 5 | (row & 15) << 4 | (column >> 4 & 1) * face |
                (column & 15)
            );
            return slots + page * side_.bytes + (item << side.item);
        }

        // Of the axis whose neighbours lie side by side: its place, and how many from
        // there on do.
        uint32_t& along(At& at) const {
            return turned_ ? at.r : at.c;
        }

        uint32_t room(uint32_t place) const {
            return side_.side.tiles ? kFaceItems - place % kFaceItems : kFaceItems;
        }

        // How many turns of the loop, this one and those after it, lie at equal
        // distances: up to the end of a face.
        uint32_t straight(const At& at, const BlockLoop& loop) const {
            const BlockStep& step = this->step(loop);
            const int32_t by = step.step;
            if (!side_.side.tiles || step.slots != 0 || by % 32 == 0) {
                return UINT32_MAX;
            }
            const uint32_t place = step.axis == kAxisR ? at.r : at.c;
            return by > 0 && by < 16 ? (15 - place % 16) / by + 1 : 1;
        }

        // Whether each turn of the loop finds its runs cut where the first one does.
        bool even(const BlockLoop& loop) const {
            const BlockStep& step = this->step(loop);
            return (
                !side_.side.tiles || step.slots != 0 ||
                step.axis != (turned_ ? kAxisR : kAxisC) || step.step % kFaceItems == 0
            );
        }

    private:
        const BlockSide& side_;
        const bool from_, turned_;
    };

    // The combinations of a group's turns in a block, but those of the runs' loop:
    // where each lies on both sides.
    class TurnWalk {
    public:
        TurnWalk(
            const Blocks& p, const Places& from, const Places& to, uint32_t group
        ) :
            from(from.start(axes(p, from, group))),
            to(to.start(axes(p, to, group))),
            p_(p),
            from_(from),
            to_(to),
            group_(group) {
            uint32_t most = 0;
            for (uint32_t i = p.loops; i-- > 0;) {
                const uint32_t n = walks(i) ? straight(i) : 0;
                if (n > most) {
                    most = n;
                    inner_ = i;
                }
            }
        }

        // How many combinations from this one on lie at equal distances on both sides.
        uint32_t straight() const {
            return inner_ == kNone ? 1 : straight(inner_);
        }

        // The second one of them, where there are several.
        void second(Places::At& from, Places::At& to) const {
            from = this->from;
            to = this->to;
            from_.add(from, p_.loop[inner_], 1);
            to_.add(to, p_.loop[inner_], 1);
        }

        // The combination n further, n at most straight(); false: there is none.
        __attribute__((noinline)) bool next(int32_t n = 1) {
            for (uint32_t k = p_.loops + 1; k-- > 0;) {  // inner_, then the others
                const uint32_t i = k == p_.loops ? inner_ : k;
                if (i == kNone || !walks(i) || (i == inner_ && k != p_.loops)) {
                    continue;
                }
                const BlockLoop& loop = p_.loop[i];
                turns_[i] += n;
                const bool ends = turns_[i] == loop.each;
                const int32_t by = ends ? n - int32_t(loop.each) : n;
                n = 1;
                from_.add(from, loop, by);
                to_.add(to, loop, by);
                if (!ends) {
                    return true;
                }
                turns_[i] = 0;
            }
            return false;
        }

        // The axes the group's loops walk inside a side's tiles.
        __attribute__((noinline)) static uint32_t axes(
            const Blocks& p, const Places& side, uint32_t group
        ) {
            uint32_t found = 0;
            for (uint32_t i = 0; i < p.loops; ++i) {
                const BlockLoop& loop = p.loop[i];
                const BlockStep& step = side.step(loop);
                if (
                    side.tiles() && loop.group == group && loop.each != 1 &&
                    step.slots == 0
                ) {
                    found |= 1u << step.axis;
                }
            }
            return found;
        }

        Places::At from, to;

    private:
        static constexpr uint32_t kNone = 0xFF;

        __attribute__((noinline)) uint32_t straight(uint32_t i) const {
            const BlockLoop& loop = p_.loop[i];
            uint32_t n = loop.each - turns_[i];
            for (
                const uint32_t most :
                {from_.straight(from, loop), to_.straight(to, loop)}
            ) {
                n = most < n ? most : n;
            }
            return n;
        }

        bool walks(uint32_t i) const {
            const BlockLoop& loop = p_.loop[i];
            return loop.group == group_ && loop.each != 1 && i != p_.run_loop;
        }

        const Blocks& p_;
        const Places &from_, &to_;
        const uint32_t group_;
        uint32_t inner_ = kNone;  // the loop whose turns go furthest at equal distances
        uint32_t turns_[kMostLoops] = {};
    };

    // A block's copies: every run of group 0 at every sum of the other groups' offsets.
    // The group with the most rows at equal distances gives the rows copied together.
    class Runs {
    public:
        Runs(const Blocks& p, uintptr_t tables, bool turned_from, bool turned_to) :
            p_(p),
            from_(p, true, turned_from),
            to_(p, false, turned_to),
            runs_(reinterpret_cast<Rows*>(tables)),
            rows_(runs_ + kMostRuns),
            offsets_(reinterpret_cast<Offset*>(rows_ + kMostRows)) {
            if (p.way == kTurnTiles || p.nests != 0) {
                return;
            }
            uint32_t chosen = 0, most = find_runs(true);
            for (uint32_t group = 1; group < p.groups; ++group) {
                const uint32_t together = find_rows(group);
                if (together > most) {
                    most = together;
                    chosen = group;
                }
            }
            if (chosen != 0) {
                find_runs(false);
                if (chosen + 1u != p.groups) {
                    find_rows(chosen);
                }
            } else {
                rows_[0] = {0, 0, 0, 0, 0, 0};
                row_count_ = 1;
            }
            uint32_t from = 7, to = 7;  // the axes no group walks
            for (uint32_t group = 0; group < p.groups; ++group) {
                from &= ~TurnWalk::axes(p, from_, group);
                to &= ~TurnWalk::axes(p, to_, group);
            }
            offsets_[0] = place(from_.start(from), to_.start(to));
            for (uint32_t group = 1; group < p.groups; ++group) {
                if (group != chosen) {
                    multiply(group);
                }
            }
        }

        // Whether each table has kept to its room.
        bool fit() const {
            return (
                run_count_ <= kMostRuns && row_count_ <= kMostRows &&
                offset_count_ <= kMostOffsets
            );
        }

#if defined(TRISC_PACK) || defined(NN_HOST_ROWS)  // where there is a run_rows()
        // One block, from its pages at `from` to those at `to`: the place of
        // the last run stored.
        uint32_t copy(uint32_t from, uint32_t to) const {
            return p_.nests != 0 ? copy_nest(from, to) : copy_tables(from, to);
        }

    private:
        __attribute__((noinline)) uint32_t copy_nest(uint32_t from, uint32_t to) const {
            const Nest& rows = p_.nest[0];
            uint32_t turns[kMostNests] = {};
            from += p_.run_from;
            for (;;) {
                run_rows(from, to, p_.run_bytes, rows.n, rows.from, rows.to);
                const uint32_t end = to + (rows.n - 1) * rows.to;
                for (uint32_t i = 1;; ++i) {
                    if (i == p_.nests) {
                        return end;
                    }
                    const Nest& nest = p_.nest[i];
                    from += nest.from;
                    to += nest.to;
                    if (++turns[i] < nest.n) {
                        break;
                    }
                    from -= nest.n * nest.from;
                    to -= nest.n * nest.to;
                    turns[i] = 0;
                }
            }
        }

        __attribute__((noinline)) uint32_t
        copy_tables(uint32_t from, uint32_t to) const {
            const uint32_t item = p_.from.side.item;
            uint32_t end = to;
            for (uint32_t i = 0; i < offset_count_; ++i) {
                for (uint32_t j = 0; j < row_count_; ++j) {
                    const Rows& row = rows_[j];
                    const uint32_t a = from + offsets_[i].from + row.from;
                    const uint32_t b = to + offsets_[i].to + row.to;
                    for (uint32_t k = 0; k < run_count_; ++k) {
                        const Rows &run = runs_[k], &like = row.t != 0 ? row : run;
                        end = b + run.to + (like.t - 1) * like.to_across;
                        run_rows(
                            a + run.from,
                            b + run.to,
                            run.n << item,
                            like.t,
                            like.from_across,
                            like.to_across
                        );
                    }
                }
            }
            return end;
        }

#endif

    private:
        __attribute__((noinline)) Offset
        place(const Places::At& from, const Places::At& to) const {
            return {from_.offset(from), to_.offset(to)};
        }

        // Rows after the table's last ones, as more of those where they lie as far on.
        __attribute__((noinline)) static void push(
            Rows* table, uint32_t& count, bool join, Rows next
        ) {
            Rows& last = table[count - 1];
            if (join && count != 0 && last.n == next.n) {
                const int32_t from = next.from - last.from, to = next.to - last.to;
                if (last.t == 1) {
                    last.from_across = from;
                    last.to_across = to;
                }
                if (next.t == 1) {
                    next.from_across = last.from_across;
                    next.to_across = last.to_across;
                }
                if (
                    from == last.from_across * int32_t(last.t) &&
                    to == last.to_across * int32_t(last.t) &&
                    next.from_across == last.from_across &&
                    next.to_across == last.to_across
                ) {
                    last.t += next.t;
                    return;
                }
            }
            table[count++] = next;
        }

        // Rows of n elements, `first` elements into t turns of the walk at hand.
        __attribute__((noinline)) Rows
        rows_at(const TurnWalk& turns, uint32_t first, uint32_t n, uint32_t t) const {
            const auto at = [&](Places::At from, Places::At to) {
                from_.along(from) += first;
                to_.along(to) += first;
                return place(from, to);
            };
            const Offset one = at(turns.from, turns.to);
            Rows rows{one.from, one.to, uint16_t(n), uint16_t(t), 0, 0};
            if (t > 1) {
                Places::At from, to;
                turns.second(from, to);
                const Offset two = at(from, to);
                rows.from_across = two.from - one.from;
                rows.to_across = two.to - one.to;
            }
            return rows;
        }

        // The length of the run `first` elements after a turn's first one.
        uint32_t length_at(const TurnWalk& turns, uint32_t first) const {
            Places::At from = turns.from, to = turns.to;
            uint32_t n = p_.loop[p_.run_loop].each - first;
            for (
                const uint32_t room :
                {from_.room(from_.along(from) + first), to_.room(to_.along(to) + first)}
            ) {
                n = room < n ? room : n;
            }
            return n;
        }

        // Group 0's runs; how many rows one of the table has, about. Where every turn's
        // are cut alike, the first runs of all turns come first, then the second ones.
        uint32_t find_runs(bool join) {
            const uint32_t length = p_.loop[p_.run_loop].each;
            bool even = true;
            for (uint32_t i = 0; i < p_.loops; ++i) {
                const BlockLoop& loop = p_.loop[i];
                if (loop.group == 0 && loop.each != 1 && i != p_.run_loop) {
                    even = even && from_.even(loop) && to_.even(loop);
                }
            }
            uint32_t all = 0, first = 0;
            run_count_ = 0;
            TurnWalk turns(p_, from_, to_, 0);
            for (bool more = true; more;) {
                const uint32_t n = length_at(turns, first);
                const uint32_t t = even && join ? turns.straight() : 1;
                push(runs_, run_count_, join, rows_at(turns, first, n, t));
                all += t;
                if (even) {
                    if (!turns.next(t)) {  // it is at the first one again
                        first += n;
                        more = first < length;
                    }
                } else if ((first += n) == length) {
                    first = 0;
                    more = turns.next();
                }
            }
            return all / run_count_;
        }

        uint32_t find_rows(uint32_t group) {
            uint32_t all = 0;
            row_count_ = 0;
            TurnWalk turns(p_, from_, to_, group);
            for (bool more = true; more;) {
                const uint32_t t = turns.straight();
                push(rows_, row_count_, true, rows_at(turns, 0, 0, t));
                all += t;
                more = turns.next(t);
            }
            return all / row_count_;
        }

        // Every offset at hand at each of the group's.
        void multiply(uint32_t group) {
            const uint32_t had = offset_count_;
            offset_count_ = 0;
            TurnWalk turns(p_, from_, to_, group);
            uint32_t all = 1;
            while (turns.next()) {
                ++all;
            }
            for (uint32_t i = had; i-- > 0;) {
                const Offset base = offsets_[i];
                Offset* to = offsets_ + i * all;
                do {
                    const Offset by = place(turns.from, turns.to);
                    *to++ = {base.from + by.from, base.to + by.to};
                } while (turns.next());
            }
            offset_count_ = had * all;
        }

        const Blocks& p_;
        const Places from_, to_;
        Rows* const runs_;
        Rows* const rows_;  // t 0: the runs have rows of their own
        Offset* const offsets_;
        uint32_t run_count_ = 0, row_count_ = 0, offset_count_ = 1;
    };

}  // namespace nn

#endif
