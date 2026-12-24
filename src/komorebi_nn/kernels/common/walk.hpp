// A mover's walk over a strided view (nn_abi.h, Move): for each target page, the 2-D
// blocks of elements that lie in one source line and one target face.
#pragma once

#include <stdint.h>

#include "nn_abi.h"

namespace nn {

    constexpr int32_t kNoEdge = 0x7FFFFFFF;

    inline Place plus(const Place& a, const Place& b, int32_t times) {
        return {a.m + b.m * times, a.r + b.r * times, a.c + b.c * times};
    }

    // Steps of `step` from `x` that stay in the aligned range of `size` that holds x
    // (a power of two), x's own included.
    inline int32_t steps_inside(int32_t x, int32_t step, int32_t size) {
        if (step == 0) {
            return kNoEdge;
        }
        const int32_t low = x & (size - 1);
        const int32_t room = step > 0 ? size - 1 - low : low;
        const int32_t pace = step > 0 ? step : -step;
        return pace == 1 ? room + 1 : pace > room ? 1 : room / pace + 1;
    }

    inline int32_t least(int32_t a, int32_t b) {
        return a < b ? a : b;
    }

    // An element's page and its number in the page.
    struct Spot {
        uint32_t page, item;
    };

    class Source {
    public:
        explicit Source(const Side& side) :
            side_(side), rows_(side.line >= 8 ? 16 : 1 << (side.line - 4)) {
        }

        // Steps from `at` that stay in one line of the source.
        int32_t extent(const Place& at, const Place& step) const {
            if (!side_.tiles) {
                return steps_inside(at.c, step.c, 1 << side_.line);
            }
            if (side_.divided) {
                return divided_extent(at.c, step.c);
            }
            if (step.m != 0) {
                return 1;
            }
            return (
                least(steps_inside(at.c, step.c, 16), steps_inside(at.r, step.r, rows_))
            );
        }

        Spot spot(const Place& at) const {
            if (!side_.tiles) {
                const uint32_t item = at.c;
                return {item >> kPageShift, item & (kPageItems - 1)};
            }
            if (side_.divided) {
                const uint32_t item = at.c, row = item / side_.width;
                const uint32_t matrix = row / side_.height;
                return (
                    in_tiles(
                        matrix, row - matrix * side_.height, item - row * side_.width
                    )
                );
            }
            return in_tiles(at.m, at.r, at.c);
        }

        // The elements of a line from one place to the place a step on.
        int32_t stride(const Place& step) const {
            return side_.tiles && !side_.divided ? step.c + step.r * 16 : step.c;
        }

    private:
        Spot in_tiles(uint32_t m, uint32_t r, uint32_t c) const {
            return {
                m * side_.matrix + (r >> 5) * side_.wide + (c >> 5),
                (r & 16) << 5 | (c & 16) << 4 | (r & 15) << 4 | (c & 15)
            };
        }

        // Element numbers: a run of neighbours in one row of one face, else one
        // element.
        int32_t divided_extent(int32_t at, int32_t step) const {
            if (step == 0) {
                return kNoEdge;
            }
            if (step != 1) {
                return 1;
            }
            const int32_t column = static_cast<uint32_t>(at) % side_.width;
            return least(16 - (column & 15), side_.width - column);
        }

        const Side side_;
        int32_t rows_;  // a face's rows in one line
    };

    // Elements along one axis of the target: n places `to` apart, `from` apart in the
    // source and `pick` apart in the index.
    struct Run {
        int32_t to, n, to_step;
        Place from, from_step;
        int32_t pick, pick_step;
    };

    // The runs of one target axis in ascending order, from the place `at` of the target
    // and `from` of the source: its loops, the outer first, each longer than its inner.
    class Axis {
    public:
        Axis(const Loop* loops, uint32_t count, int32_t at, const Place& from) :
            loops_(loops), count_(count), at_(at), from_(from) {
        }

        // To the first element at `low` or after it; false: none is below `high`.
        bool seek(int32_t low, int32_t high) {
            here_ = {at_, 1, 0, from_, {0, 0, 0}, 0, 0};
            high_ = high;
            done_ = false;
            int32_t left = low - at_;
            for (uint32_t i = 0; i < count_; ++i) {
                const Loop& loop = loops_[i];
                int32_t turn = 0;
                if (left > 0) {
                    turn = loop.to == 1 ? left : left / loop.to;
                    turn = least(turn, loop.size - 1);
                    left -= turn * loop.to;
                }
                set(i, turn);
            }
            while (!done_ && here_.to < low) {
                step(1);
            }
            return !done_ && here_.to < high_;
        }

        // The run at the cursor, cut at `high`; false: none is left.
        bool peek(Run& run) const {
            if (done_ || here_.to >= high_) {
                return false;
            }
            run = here_;
            if (count_ != 0) {
                const Loop& loop = loops_[count_ - 1];
                const int32_t room = high_ - 1 - here_.to;
                const int32_t fit = loop.to == 1 ? room + 1 : room / loop.to + 1;
                run.n = least(loop.size - turns_[count_ - 1], fit);
                run.to_step = loop.to;
                run.from_step = loop.from;
                run.pick_step = loop.pick;
            }
            return true;
        }

        // That run, and the cursor past it.
        bool next(Run& run) {
            if (!peek(run)) {
                return false;
            }
            step(run.n);
            return true;
        }

        // Whole turns of the innermost loop from the cursor on that end below `high`:
        // the loop outside it gives their step. 0: the cursor is inside a turn.
        int32_t turns(Run& across) const {
            if (done_ || count_ < 2 || turns_[count_ - 1] != 0) {
                return 0;
            }
            const Loop& inner = loops_[count_ - 1];
            const Loop& outer = loops_[count_ - 2];
            const int32_t room = high_ - 1 - here_.to - (inner.size - 1) * inner.to;
            if (room < 0) {
                return 0;
            }
            across.to_step = outer.to;
            across.from_step = outer.from;
            across.pick_step = outer.pick;
            return least(outer.size - turns_[count_ - 2], room / outer.to + 1);
        }

        // Past `rows` whole turns of the innermost loop.
        void skip(int32_t rows) {
            carry(count_ - 2, rows);
        }

    private:
        void set(uint32_t i, int32_t turn) {
            turns_[i] = turn;
            move(i, turn);
        }

        void move(uint32_t i, int32_t turns) {
            here_.to += loops_[i].to * turns;
            here_.from = plus(here_.from, loops_[i].from, turns);
            here_.pick += loops_[i].pick * turns;
        }

        void step(int32_t turns) {
            if (count_ == 0) {
                done_ = true;
            } else {
                carry(count_ - 1, turns);
            }
        }

        void carry(uint32_t i, int32_t turns) {
            turns_[i] += turns;
            move(i, turns);
            while (turns_[i] == static_cast<int32_t>(loops_[i].size)) {
                move(i, -turns_[i]);
                turns_[i] = 0;
                if (i == 0) {
                    done_ = true;
                    return;
                }
                --i;
                ++turns_[i];
                move(i, 1);
            }
        }

        const Loop* const loops_;
        const uint32_t count_;
        const int32_t at_;
        const Place from_;
        int32_t high_ = 0;
        int32_t turns_[kMostLoops];
        Run here_;
        bool done_ = true;
    };

}  // namespace nn
