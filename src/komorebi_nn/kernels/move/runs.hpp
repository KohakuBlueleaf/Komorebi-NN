// The copies that make a block's pages of others in L1: runs of neighbours, by tables
// made once a command and used for every block.
#pragma once

#include <stdint.h>

#include "blocks.h"

#if defined(TRISC_PACK) || defined(NN_HOST_CARD)

#if defined(TRISC_PACK)
#include <riscv_vector.h>
#endif

namespace nn {

#if defined(TRISC_PACK)
// t rows of n neighbours, at most a register group: four rows are under way together.
#define NN_RUN_ROWS(BITS, GROUP)                                                      \
    __attribute__((noinline)) void run_rows##BITS##GROUP(                             \
        uint32_t from,                                                                \
        uint32_t to,                                                                  \
        uint32_t n,                                                                   \
        uint32_t t,                                                                   \
        int32_t from_across,                                                          \
        int32_t to_across                                                             \
    ) {                                                                               \
        using Item = uint##BITS##_t;                                                  \
        const size_t vl = __riscv_vsetvl_e##BITS##GROUP(n);                           \
        const auto load = [&]() __attribute__((always_inline)) {                      \
            const auto v = (__riscv_vle##BITS##_v_u##BITS##GROUP(                     \
                reinterpret_cast<const Item*>(from), vl                               \
            ));                                                                       \
            from += from_across;                                                      \
            return v;                                                                 \
        };                                                                            \
        const auto store = [&](auto v) __attribute__((always_inline)) {               \
            __riscv_vse##BITS##_v_u##BITS##GROUP(reinterpret_cast<Item*>(to), v, vl); \
            to += to_across;                                                          \
        };                                                                            \
        for (; t >= 4; t -= 4) {                                                      \
            const auto a = load();                                                    \
            const auto b = load();                                                    \
            const auto c = load();                                                    \
            const auto d = load();                                                    \
            store(a);                                                                 \
            store(b);                                                                 \
            store(c);                                                                 \
            store(d);                                                                 \
        }                                                                             \
        for (; t != 0; --t) {                                                         \
            store(load());                                                            \
        }                                                                             \
    }
    NN_RUN_ROWS(8, m1)
    NN_RUN_ROWS(16, m2)
    NN_RUN_ROWS(32, m4)
#undef NN_RUN_ROWS

    inline void run_rows(
        uint32_t item,
        uint32_t from,
        uint32_t to,
        uint32_t n,
        uint32_t t,
        int32_t from_across,
        int32_t to_across
    ) {
        if (item == 1) {
            run_rows16m2(from, to, n, t, from_across, to_across);
        } else if (item == 2) {
            run_rows32m4(from, to, n, t, from_across, to_across);
        } else {
            run_rows8m1(from, to, n, t, from_across, to_across);
        }
    }
#endif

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
                return {0, 0, axes >> kAxisC & 1 ? side.at.c & (kPageItems - 1) : 0};
            }
            const bool half = side_.bytes != kPageItems << side.item;
            return {
                0,
                axes >> kAxisR & 1 ? side.at.r & (half ? 15u : 31u) : 0,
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
            const uint32_t item = (
                (row & 16) << 5 | (column & 16) << 4 | (row & 15) << 4 | (column & 15)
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
        }

        // The next combination; false: that was the last.
        __attribute__((noinline)) bool next() {
            for (uint32_t i = p_.loops; i-- > 0;) {
                const BlockLoop& loop = p_.loop[i];
                if (loop.group != group_ || loop.each == 1 || i == p_.run_loop) {
                    continue;
                }
                const bool ends = ++turns_[i] == loop.each;
                const int32_t by = ends ? 1 - int32_t(loop.each) : 1;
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
        const Blocks& p_;
        const Places &from_, &to_;
        const uint32_t group_;
        uint32_t turns_[kMostLoops] = {};
    };

    // A block's copies: every run of group 0 at every sum of the other groups' offsets.
    // The group with the most rows at equal distances gives the rows copied together.
    class Runs {
    public:
        Runs(const Blocks& p, uint32_t tables, bool turned_from, bool turned_to) :
            p_(p),
            from_(p, true, turned_from),
            to_(p, false, turned_to),
            runs_(reinterpret_cast<Rows*>(uintptr_t(tables))),
            rows_(runs_ + kMostRuns),
            offsets_(reinterpret_cast<Offset*>(rows_ + kMostRows)) {
            if (p.way == kTurnTiles) {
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
                find_rows(chosen);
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

        // One block, from its pages at `from` to those at `to`: the last run's place.
        __attribute__((noinline)) uint32_t copy(uint32_t from, uint32_t to) const {
            const uint32_t item = p_.from.side.item;
            uint32_t end = to;
            for (uint32_t i = 0; i < offset_count_; ++i) {
                for (uint32_t j = 0; j < row_count_; ++j) {
                    const Rows& row = rows_[j];
                    const uint32_t a = from + offsets_[i].from + row.from;
                    const uint32_t b = to + offsets_[i].to + row.to;
                    for (uint32_t k = 0; k < run_count_; ++k) {
                        const Rows &run = runs_[k], &like = row.t != 0 ? row : run;
                        end = b + run.to;
                        run_rows(
                            item,
                            a + run.from,
                            end,
                            run.n,
                            like.t,
                            like.from_across,
                            like.to_across
                        );
                    }
                }
            }
            return end;
        }

    private:
        __attribute__((noinline)) Offset
        place(const Places::At& from, const Places::At& to) const {
            return {from_.offset(from), to_.offset(to)};
        }

        // The run after the table's last: one more of its rows where it lies as far on.
        __attribute__((noinline)) static void push(
            Rows* table, uint32_t& count, bool join, const Offset& at, uint32_t n
        ) {
            Rows& last = table[count - 1];
            if (join && count != 0 && last.n == n) {
                const int32_t from = at.from - last.from, to = at.to - last.to;
                if (last.t == 1) {
                    last.from_across = from;
                    last.to_across = to;
                }
                if (
                    from == last.from_across * int32_t(last.t) &&
                    to == last.to_across * int32_t(last.t)
                ) {
                    ++last.t;
                    return;
                }
            }
            table[count++] = {at.from, at.to, uint16_t(n), 1, 0, 0};
        }

        // The run `first` elements after a turn's first one; its length.
        __attribute__((noinline)) uint32_t
        run_at(const TurnWalk& turns, uint32_t first, bool join) {
            Places::At from = turns.from, to = turns.to;
            uint32_t &a = from_.along(from), &b = to_.along(to);
            a += first;
            b += first;
            uint32_t n = p_.loop[p_.run_loop].each - first;
            for (const uint32_t room : {from_.room(a), to_.room(b)}) {
                n = room < n ? room : n;
            }
            push(runs_, run_count_, join, place(from, to), n);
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
                const uint32_t n = run_at(turns, first, join);
                ++all;
                if (even) {
                    if (!turns.next()) {  // it is at the first one again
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
            do {
                push(rows_, row_count_, true, place(turns.from, turns.to), 0);
                ++all;
            } while (turns.next());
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
