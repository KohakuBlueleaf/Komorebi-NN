// Plans a strided copy (common/nn_abi.h, Move): loops folded, each step given as a
// place in tiles or rows, the lines to read and the cores.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

#include "../common/walk.hpp"
#include "blocks.hpp"
#include "plan.hpp"

namespace nn::plan {

    // A loop in elements of each storage, before it is placed.
    struct Turn {
        int64_t size, from, to, pick;
    };

    // The index of a gather: its elements, and the source's dimension it walks.
    struct Pick {
        View view;           // the index, over the sizes of the output (stride 0: held)
        int64_t limit = 0;   // the dimension's size; 0: no gather
        int64_t stride = 0;  // the dimension's step in the source, in elements
    };

    // Loops whose steps cross a row or a plane of a tiled storage cut there, where the
    // cut falls between turns.
    inline void cut_turns(std::vector<Turn>& turns, const View& view, bool target) {
        const Store& store = view.store;
        if (!store.tiles) {
            return;
        }
        for (const int64_t edge : {store.width(), store.width() * store.height()}) {
            for (size_t i = 0; i < turns.size(); ++i) {
                const Turn turn = turns[i];
                const int64_t step = target ? turn.to : turn.from;
                const int64_t pace = std::llabs(step);
                if (pace == 0 || pace >= edge || (turn.size - 1) * pace < edge) {
                    continue;
                }
                const int64_t inner = edge / pace;
                if (edge % pace != 0 || turn.size % inner != 0) {
                    continue;
                }
                turns[i] = {
                    turn.size / inner,
                    turn.from * inner,
                    turn.to * inner,
                    turn.pick * inner
                };
                turns.insert(
                    turns.begin() + i + 1, {inner, turn.from, turn.to, turn.pick}
                );
            }
        }
    }

    // A step of `size` turns as matrices, rows and columns: a remainder that would run
    // off the row is taken from the other side.
    inline Place place_step(const Store& store, int64_t step, int64_t size) {
        if (!store.tiles) {
            return {0, 0, static_cast<int32_t>(step)};
        }
        const int64_t sign = step < 0 ? -1 : 1, pace = std::llabs(step);
        const int64_t width = store.width(), height = store.height();
        int64_t c = pace % width, r = pace / width;
        if ((size - 1) * c >= width) {
            c -= width;
            ++r;
        }
        int64_t m = r / height;
        r %= height;
        if ((size - 1) * r >= height) {
            r -= height;
            ++m;
        }
        return {
            static_cast<int32_t>(sign * m),
            static_cast<int32_t>(sign * r),
            static_cast<int32_t>(sign * c)
        };
    }

    inline Place place_of(const Store& store, int64_t element) {
        if (!store.tiles) {
            return {0, 0, static_cast<int32_t>(element)};
        }
        const int64_t row = element / store.width();
        return {
            static_cast<int32_t>(row / store.height()),
            static_cast<int32_t>(row % store.height()),
            static_cast<int32_t>(element % store.width())
        };
    }

    // Dense places are 32-bit element numbers: refuses a view that goes past them, by
    // the farthest element of `sizes` and of a gather's `limit` steps of `stride`.
    inline void refuse_far(
        const View& view,
        const std::vector<int64_t>& sizes,
        const char* what,
        int64_t limit = 1,
        int64_t stride = 0
    ) {
        int64_t far = view.offset + std::max<int64_t>((limit - 1) * stride, 0);
        std::string text;
        for (size_t i = 0; i < sizes.size(); ++i) {
            far += std::max<int64_t>((sizes[i] - 1) * view.strides[i], 0);
            text += (i ? ", " : "") + std::to_string(sizes[i]);
        }
        if (far > INT32_MAX) {
            std::string whole;
            for (const int64_t size : view.store.shape) {
                whole += (whole.empty() ? "" : ", ") + std::to_string(size);
            }
            throw std::invalid_argument(
                "a move of [" + text + "] elements reaches element " +
                std::to_string(far) + " of its " + what + ", a tensor of [" + whole +
                "] in rows: the kernels count 2^31 of them. Split the tensor"
            );
        }
    }

    // Whether every place the steps reach from `at` is inside a row and a matrix.
    struct Reach {
        int64_t low = 0, high = 0;

        void add(int64_t step, int64_t size) {
            (step < 0 ? low : high) += step * (size - 1);
        }

        bool inside(int64_t at, int64_t size) const {
            return at + low >= 0 && at + high < size;
        }
    };

    // The elements side by side that loops with these steps reach, from their finest.
    inline int64_t run_of(std::vector<std::pair<int64_t, int64_t>> steps) {
        std::sort(steps.begin(), steps.end());
        int64_t run = 1;
        for (const auto& [step, size] : steps) {
            if (step == 0) {
                continue;
            }
            if (step > run) {
                break;
            }
            run += step * (size - 1);
        }
        return run;
    }

    // log2 of the source's line: what `share` neighbouring pages of the target need
    // side by side. Rows long enough are read several pages at once.
    inline uint32_t line_of(const Move& move, int64_t share) {
        std::vector<std::pair<int64_t, int64_t>> rows, columns;
        const auto take = [&](const Loop* loops, uint32_t count, int64_t places) {
            int64_t covered = 1;
            for (uint32_t i = count; i-- > 0 && covered < places;) {
                const Loop& loop = loops[i];
                const int64_t size = (
                    std::min<int64_t>(loop.size, (places + covered - 1) / covered)
                );
                rows.push_back({std::abs(loop.from.r), size});
                columns.push_back({std::abs(loop.from.c), size});
                covered *= loop.size;
            }
        };
        const int64_t across = std::min<int64_t>(share, move.count_tc);
        const int64_t down = (
            std::min<int64_t>((share + across - 1) / across, move.count_tr)
        );
        const Loop *r = move.loops + move.loops_m, *c = r + move.loops_r;
        take(c, move.loops_c, across * (move.to.tiles ? 32 : kPageItems));
        take(r, move.loops_r, down * 32);
        take(move.loops, move.loops_m, (share + across * down - 1) / (across * down));
        const uint32_t least = 6 - move.from.item;
        const int64_t run = run_of(columns);
        if (!move.from.tiles) {
            // a row of 32 elements some places apart: a line holds it whole
            int64_t apart = 0;
            for (const auto& [step, size] : columns) {
                if (step != 0 && size > 1 && (apart == 0 || step < apart)) {
                    apart = step;
                }
            }
            if (run == 1 && apart > 1 && apart <= kPageItems / 32) {
                return std::min<uint32_t>(log2_floor(apart * 32 - 1) + 1, kPageShift);
            }
            const uint32_t line = log2_floor(run);
            return (
                line < kPageShift + 2
                    ? std::max(std::min(line, kPageShift), least)
                    : std::min(line - 2, kPageShift + 3)
            );
        }
        const int64_t width = move.from.divided ? move.from.width : run;
        const int64_t height = move.from.divided ? run / width + 1 : run_of(rows);
        const uint32_t line = (
            height >= 24 && width >= 24
                ? kPageShift
                : height >= 12
                    ? 8
                    : 4 + log2_floor(height)
        );
        return std::max(line, least);
    }

    // Whether the loops of one target axis reach every place from the first to the
    // last, and those are whole pages' `side` places or run to the storage's end.
    inline bool covers(
        const Loop* loops, uint32_t count, int64_t at, int64_t side, int64_t size
    ) {
        int64_t places = 1, reach = 1;
        for (uint32_t i = 0; i < count; ++i) {
            places *= loops[i].size;
            reach += static_cast<int64_t>(loops[i].size - 1) * loops[i].to;
        }
        const int64_t end = at + reach;
        return places == reach && at % side == 0 && (end % side == 0 || end == size);
    }

    // The loops of a copy, in target order and folded; false: nothing to copy.
    inline bool turns_of(
        const std::vector<int64_t>& sizes,
        View& from,
        View& to,
        Pick& pick,
        std::vector<Turn>& turns
    ) {
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (sizes[i] == 0) {
                return false;
            }
            if (sizes[i] == 1) {
                continue;
            }
            Turn turn{
                sizes[i],
                from.strides[i],
                to.strides[i],
                pick.limit ? pick.view.strides[i] : 0
            };
            if (turn.to < 0) {
                from.offset += (turn.size - 1) * turn.from;
                to.offset += (turn.size - 1) * turn.to;
                pick.view.offset += (turn.size - 1) * turn.pick;
                turn = {turn.size, -turn.from, -turn.to, -turn.pick};
            }
            turns.push_back(turn);
        }
        std::stable_sort(turns.begin(), turns.end(), [](const Turn& a, const Turn& b) {
            return a.to > b.to;
        });
        for (size_t i = 1; i < turns.size();) {
            Turn &outer = turns[i - 1], &inner = turns[i];
            if (
                outer.to == inner.to * inner.size &&
                outer.from == inner.from * inner.size &&
                outer.pick == inner.pick * inner.size
            ) {
                outer = {outer.size * inner.size, inner.from, inner.to, inner.pick};
                turns.erase(turns.begin() + i);
            } else {
                ++i;
            }
        }
        return true;
    }

    // Whether a page of the target is a page of the source, for every page.
    inline bool whole_pages(const Move& move) {
        const Side &from = move.from, &to = move.to;
        if (
            move.gather || move.keep || from.tiles != to.tiles || from.divided ||
            from.item != to.item
        ) {
            return false;
        }
        const int32_t side = to.tiles ? 32 : kPageItems;
        if (from.at.r % 32 || from.at.c % side || to.at.r % 32 || to.at.c % side) {
            return false;
        }
        const uint32_t loops = move.loops_m + move.loops_r + move.loops_c;
        for (uint32_t i = 0; i < loops; ++i) {
            const Loop& loop = move.loops[i];
            const Place& step = loop.from;
            const bool on_m = i < move.loops_m;
            const bool on_r = !on_m && i < move.loops_m + move.loops_r;
            const bool same = (
                !on_m && step.m == 0 && step.r == (on_r ? loop.to : 0) &&
                step.c == (on_r ? 0 : loop.to)
            );
            const bool jumps = (
                (on_m || loop.to % side == 0) && step.r % 32 == 0 && step.c % side == 0
            );
            if (!same && !jumps) {
                return false;
            }
        }
        return true;
    }

    // A scratch storage's bank address.
    inline uint32_t scratch_of(const Store& store, const Card& card) {
        return card.scratch(pages_of(store), kPageItems << item_shift(store.type));
    }

    // One fp32 value a row, view [.., rows, 1], as kernels take it: a tile row's 32 in
    // a line of a dense storage, a matrix' rows from a line's beginning. The view
    // itself where the lines are its whole storage, else one of scratch.
    inline View in_lines(const View& view, const Card& card) {
        const size_t rank = view.sizes.size();
        int64_t step = (view.sizes[rank - 2] + 31) / 32 * 32;
        View made{{0, kFp32, false, {}}, view.sizes, std::vector<int64_t>(rank, 0)};
        made.strides[rank - 2] = 1;
        for (size_t i = rank - 2; i-- > 0;) {
            made.strides[i] = step;
            step *= view.sizes[i];
        }
        bool same = (
            !view.store.tiles && view.store.type == kFp32 && view.offset == 0 &&
            view.store.count() == step
        );
        for (size_t i = 0; i < rank; ++i) {
            same = same && (view.sizes[i] == 1 || view.strides[i] == made.strides[i]);
        }
        if (same) {
            return view;
        }
        made.store.shape = {step};
        made.store.address = scratch_of(made.store, card);
        return made;
    }

    // What became of a copy: nothing to do, steps that cross one another in the target,
    // or a descriptor.
    enum class Shape : uint8_t { empty, crossing, direct };

    // The descriptor of `sizes` elements of `from` (through `pick`, for a gather)
    // written to `to`, all but the line to read.
    inline Shape shape_move(
        const std::vector<int64_t>& sizes, View from, View to, Pick pick, Move& move
    ) {
        std::vector<Turn> turns;
        if (!turns_of(sizes, from, to, pick, turns)) {
            return Shape::empty;
        }
        if (!from.store.tiles) {
            refuse_far(from, sizes, "source", pick.limit, pick.stride);
        }
        if (!to.store.tiles) {
            refuse_far(to, sizes, "target");
        }
        if (pick.limit) {
            refuse_far(pick.view, sizes, "index");
        }
        cut_turns(turns, to, true);
        cut_turns(turns, from, false);
        move = {};
        move.from = side_of(from.store);
        move.to = side_of(to.store);
        move.from.at = place_of(from.store, from.offset);
        move.to.at = place_of(to.store, to.offset);
        move.gather = pick.limit;
        if (pick.limit) {
            move.pick = side_of(pick.view.store);
            move.pick.at = {0, 0, static_cast<int32_t>(pick.view.offset)};
            move.pick.divided = move.pick.tiles;
        }
        // the target: each loop along one axis, every place inside the storage
        Reach from_r, from_c;
        bool direct = turns.size() <= kMostLoops;
        std::vector<Loop> axes[3];
        for (const Turn& turn : turns) {
            const Place step = place_step(to.store, turn.to, turn.size);
            const int32_t steps[3] = {step.m, step.r, step.c};
            int axis = -1;
            for (int a = 0; a < 3; ++a) {
                if (steps[a] != 0) {
                    direct = direct && axis < 0 && steps[a] > 0;
                    axis = a;
                }
            }
            if (axis < 0) {  // the last of the elements for one place stays
                direct = false;
                continue;
            }
            const Place away = place_step(from.store, turn.from, turn.size);
            from_r.add(away.r, turn.size);
            from_c.add(away.c, turn.size);
            axes[axis].push_back({
                static_cast<uint32_t>(turn.size),
                away,
                steps[axis],
                static_cast<int32_t>(turn.pick)
            });
        }
        if (pick.limit) {
            move.pick_step = place_step(from.store, pick.stride, pick.limit);
            from_r.add(move.pick_step.r, pick.limit);
            from_c.add(move.pick_step.c, pick.limit);
        }
        const int64_t limits[3] = {
            INT32_MAX,
            to.store.tiles ? to.store.height() : 1,
            to.store.tiles ? to.store.width() : INT32_MAX
        };
        const int32_t starts[3] = {move.to.at.m, move.to.at.r, move.to.at.c};
        for (int a = 0; a < 3; ++a) {
            int64_t reach = 0;
            for (size_t i = axes[a].size(); i-- > 0;) {
                direct = direct && axes[a][i].to > reach;
                reach += static_cast<int64_t>(axes[a][i].size - 1) * axes[a][i].to;
            }
            direct = direct && starts[a] + reach < limits[a];
        }
        if (!direct) {
            return Shape::crossing;
        }
        if (
            from.store.tiles &&
            !(
                from_r.inside(move.from.at.r, from.store.height()) &&
                from_c.inside(move.from.at.c, from.store.width())
            )
        ) {
            refuse_far(from, sizes, "source", pick.limit, pick.stride);
            move.from.divided = 1;
            move.from.at = {0, 0, static_cast<int32_t>(from.offset)};
            move.pick_step = {0, 0, static_cast<int32_t>(pick.stride)};
        }
        uint32_t at = 0;
        for (const auto& axis : axes) {
            for (Loop loop : axis) {
                move.loops[at++] = loop;
            }
        }
        move.loops_m = axes[0].size();
        move.loops_r = axes[1].size();
        move.loops_c = axes[2].size();
        if (move.from.divided) {  // steps in elements, by the turns' target order
            at = 0;
            for (int a = 0; a < 3; ++a) {
                for (const Turn& turn : turns) {
                    const Place step = place_step(to.store, turn.to, turn.size);
                    if ((a == 0 ? step.m : a == 1 ? step.r : step.c) != 0) {
                        move.loops[at++].from = {0, 0, static_cast<int32_t>(turn.from)};
                    }
                }
            }
        }
        const int32_t side = to.store.tiles ? 32 : kPageItems;
        int64_t reach[3];
        for (int a = 0; a < 3; ++a) {
            reach[a] = starts[a];
            for (const Loop& loop : axes[a]) {
                reach[a] += static_cast<int64_t>(loop.size - 1) * loop.to;
            }
        }
        move.first_m = move.to.at.m;
        move.count_m = reach[0] - move.first_m + 1;
        move.first_tr = move.to.at.r / 32;
        move.count_tr = reach[1] / 32 - move.first_tr + 1;
        move.first_tc = move.to.at.c / side;
        move.count_tc = reach[2] / side - move.first_tc + 1;
        const Loop* columns = move.loops + move.loops_m + move.loops_r;
        move.keep = (
            !(covers(
                columns,
                move.loops_c,
                move.to.at.c,
                side,
                to.store.tiles ? to.store.width() : to.store.count()
            ) &&
              (
                  !to.store.tiles ||
                  covers(
                      move.loops + move.loops_m,
                      move.loops_r,
                      move.to.at.r,
                      32,
                      to.store.height()
                  )
              ))
        );
        return Shape::direct;
    }

    inline void plan_move(
        std::vector<int64_t> sizes,
        View from,
        View to,
        const Card& card,
        std::vector<Command>& commands,
        Pick pick = {}
    );

    // A copy whose steps in the target cross one another: its shortest loop's turns one
    // after the other, each a copy of its own.
    inline void turn_by_turn(
        std::vector<int64_t> sizes,
        View from,
        View to,
        const Card& card,
        std::vector<Command>& commands,
        Pick pick
    ) {
        size_t d = 0;
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (sizes[i] > 1 && (sizes[d] == 1 || sizes[i] < sizes[d])) {
                d = i;
            }
        }
        const int64_t turns = sizes[d];
        // past 2^31 elements it may be the count that fails: no end, or a command each
        const bool far = std::max(from.store.count(), to.store.count()) > INT32_MAX;
        if (turns == 1 || (far && turns > 4096)) {
            throw std::invalid_argument(
                "a move in a tensor of 2^31 elements or more that the kernels cannot "
                "count. Split the tensor"
            );
        }
        sizes[d] = 1;
        for (int64_t i = 0; i < turns; ++i) {
            plan_move(sizes, from, to, card, commands, pick);
            from.offset += from.strides[d];
            to.offset += to.strides[d];
            pick.view.offset += pick.limit ? pick.view.strides[d] : 0;
        }
    }

    // A command's block of `blocks`, and back. Packed where the move may be short; all
    // cores' windows into tiles take a fourth longer so, the cause is not known.
    inline std::vector<uint8_t> packed(const Blocks& blocks, const Card& card) {
        if (blocks.loops > 2 && blocks.count > card.cores) {
            return bytes_of(blocks);
        }
        std::vector<uint8_t> bytes;
        const auto* const all = reinterpret_cast<const uint8_t*>(&blocks);
        each_part(blocks, [&](uint32_t at, uint32_t count) {
            bytes.insert(bytes.end(), all + at, all + at + count);
        });
        return bytes;
    }

    inline Blocks unpacked(const std::vector<uint8_t>& bytes) {
        Blocks blocks{};
        if (bytes.size() == sizeof(Blocks)) {
            std::memcpy(&blocks, bytes.data(), sizeof(Blocks));
            return blocks;
        }
        const uint8_t* next = bytes.data();
        each_part(blocks, [&](uint32_t at, uint32_t count) {
            std::memcpy(reinterpret_cast<uint8_t*>(&blocks) + at, next, count);
            next += count;
        });
        return blocks;
    }

    inline Command command_of(const Blocks& blocks, const Card& card) {
        Command command;
        const bool tables = blocks.way != kTurnTiles && blocks.nests == 0;
        command.kernel = tables ? Kernel::move_uneven : Kernel::move_blocks;
        command.cores = std::min(card.cores, blocks.count);
        command.anywhere = true;
        command.reads = {blocks.from.side.address};
        command.writes = {blocks.to.side.address};
        command.block = packed(blocks, card);
        return command;
    }

    // through_tiles() with the source's longest run along the tiles between and the
    // target's neighbours down; turned: that run down, the target's rows along.
    inline bool through_these(
        const std::vector<Turn>& turns,
        const View& from,
        const View& to,
        bool turned,
        const Card& card,
        double least,
        std::vector<Command>& commands
    ) {
        std::vector<Turn> order = turns, run;
        const int64_t next = turned ? to.store.width() : 1;
        const auto found = std::find_if(
            order.begin(), order.end(), [&](const Turn& turn) {
                return turn.to == next;
            }
        );
        if (found == order.end()) {
            return false;
        }
        const Turn across = *found;
        order.erase(found);
        int64_t along = 1;
        for (size_t i = 0; i < order.size();) {
            if (std::llabs(order[i].from) != along) {
                ++i;
                continue;
            }
            along *= order[i].size;
            run.insert(run.begin(), order[i]);
            order.erase(order.begin() + i);
            i = 0;
        }
        if (run.empty()) {
            return false;
        }
        Store between{0, from.store.type, true, {}};
        for (const Turn& turn : order) {
            between.shape.push_back(turn.size);
        }
        between.shape.push_back(turned ? along : across.size);
        between.shape.push_back(turned ? across.size : along);
        const int64_t pages = pages_of(between);
        if (pages * kPageItems * 2 > between.count() * 3 &&
            pages > int64_t{4} * card.cores) {
            return false;  // much, and mostly padding
        }
        if (!turned) {
            order.push_back(across);
        }
        order.insert(order.end(), run.begin(), run.end());
        if (turned) {
            order.push_back(across);
        }
        std::vector<int64_t> sizes, first, second;
        int64_t start = from.offset;
        for (const Turn& turn : order) {
            sizes.push_back(turn.size);
            first.push_back(std::llabs(turn.from));
            second.push_back(turn.to);
            start += std::min<int64_t>(turn.from, 0) * (turn.size - 1);
        }
        const View filled{between, sizes, View::whole({0, 0, true, sizes}).strides, 0};
        View read = filled;
        for (size_t i = 0; i < order.size(); ++i) {
            if (order[i].from < 0) {
                read.offset += (sizes[i] - 1) * read.strides[i];
                read.strides[i] *= -1;
            }
        }
        const auto plan = [&](const View& a, const View& b) -> std::optional<Blocks> {
            Move move;
            if (shape_move(sizes, a, b, {}, move) != Shape::direct) {
                return std::nullopt;
            }
            return BlockPlanner(move, card).plan();
        };
        std::optional<Blocks> into = plan({from.store, sizes, first, start}, filled);
        std::optional<Blocks> out = plan(read, {to.store, sizes, second, to.offset});
        if (
            !into || !out ||
            BlockPlanner::time(*into, card) + BlockPlanner::time(*out, card) >= least
        ) {
            return false;
        }
        into->to.side.address = scratch_of(between, card);
        out->from.side.address = out->part[0].address = into->to.side.address;
        commands.push_back(command_of(*into, card));
        commands.push_back(command_of(*out, card));
        return true;
    }

    // The copy as two moves by blocks with tiles between them. False: there is none, or
    // none in less time than `least`.
    inline bool through_tiles(
        const std::vector<int64_t>& sizes,
        View from,
        View to,
        const Card& card,
        double least,
        std::vector<Command>& commands
    ) {
        std::vector<Turn> turns;
        Pick none;
        if (!turns_of(sizes, from, to, none, turns)) {
            return false;
        }
        cut_turns(turns, to, true);
        return (
            through_these(turns, from, to, false, card, least, commands) ||
            (
                to.store.tiles &&
                through_these(turns, from, to, true, card, least, commands)
            )
        );
    }

    // What an element of a gather's index picks (PickWay): the target's columns lie
    // side by side in the source, and the index has none of its own for them.
    inline PickWay pick_way(const Move& move) {
        const Side &from = move.from, &to = move.to;
        const uint32_t before = move.loops_m + move.loops_r;
        const Loop& columns = move.loops[before];
        if (
            !move.gather || !to.tiles || from.divided || from.item != to.item ||
            move.keep || move.loops_c != 1 || columns.to != 1 || columns.pick != 0 ||
            columns.from.m != 0 || columns.from.r != 0 || columns.from.c != 1
        ) {
            return kPickPieces;
        }
        if (!from.tiles) {
            return kPickRows;
        }
        int32_t inside = move.from.at.c % 32 | move.pick_step.c;
        for (uint32_t i = 0; i < before; ++i) {
            inside |= move.loops[i].from.c;
        }
        if (inside != 0) {
            return kPickPieces;
        }
        const Loop& rows = move.loops[move.loops_m];
        const bool whole = (
            from.at.r % 32 == 0 && move.pick_step.r == 0 && move.loops_r == 1 &&
            rows.pick == 0 && rows.to == 1 && rows.from.m == 0 && rows.from.r == 1
        );
        return whole ? kPickPages : kPickRows;
    }

    // Pages that a walk's core composes together, of so many it has.
    inline uint32_t walk_line(const Move& move, uint64_t pages, uint32_t cores) {
        constexpr uint64_t kAtOnce = 32;
        return line_of(move, std::min((pages + cores - 1) / cores, kAtOnce));
    }

    // Cycles of a move by the walk, about, into tiles: it deals them one by one, where
    // blocks are fewer than cores. What it waits for is mover A, piece after piece.
    inline double walk_time(Move move, const Card& card) {
        constexpr double kStart = 20000, kPiece = 560;
        constexpr uint32_t kLooked = 4;  // tile columns and rows
        const uint64_t pages = uint64_t(move.count_m) * move.count_tr * move.count_tc;
        if (!move.to.tiles || pages > 32 * card.cores) {
            return INFINITY;
        }
        const uint32_t cores = std::min<uint64_t>(card.cores, pages);
        move.from.line = walk_line(move, pages, cores);
        const Source source(move.from);
        // of a tile's side, on average, the runs in a face and in a line of the source
        const auto pieces = [&](
            const Loop* loops, uint32_t count, int32_t at, uint32_t first, uint32_t all
        ) {
            uint32_t found = 0;
            const uint32_t looked = std::min(all, kLooked);
            for (uint32_t k = 0; k < looked; ++k) {
                const int32_t low = (first + k * all / looked) * 32;
                Axis axis(loops, count, at, move.from.at);
                Run run;
                for (bool any = axis.seek(low, low + 32) && axis.next(run); any;) {
                    for (int32_t i = 0; i < run.n; ++found) {
                        const int32_t in_face = (
                            steps_inside(run.to + i * run.to_step, run.to_step, 16)
                        );
                        const Place from = plus(run.from, run.from_step, i);
                        i += std::min(in_face, source.extent(from, run.from_step));
                    }
                    any = axis.next(run);
                }
            }
            return double(found) / looked;
        };
        const Loop *rows = move.loops + move.loops_m, *columns = rows + move.loops_r;
        const double each = (
            pieces(rows, move.loops_r, move.to.at.r, move.first_tr, move.count_tr) *
            pieces(columns, move.loops_c, move.to.at.c, move.first_tc, move.count_tc)
        );
        return kStart + (pages + cores - 1) / cores * each * kPiece;
    }

    // `sizes` elements of `from` (through `pick`, for a gather) written to `to`.
    inline void plan_move(
        std::vector<int64_t> sizes,
        View from,
        View to,
        const Card& card,
        std::vector<Command>& commands,
        Pick pick
    ) {
        Move move;
        const Shape shape = shape_move(sizes, from, to, pick, move);
        if (shape == Shape::empty) {
            return;
        }
        if (shape == Shape::crossing) {  // through dense rows, where any step is along
                                         // one axis
            if (!to.store.tiles) {
                turn_by_turn(sizes, from, to, card, commands, pick);
                return;
            }
            Store rows = to.store;
            rows.tiles = false;
            rows.address = (
                card.scratch(pages_of(rows), kPageItems << item_shift(rows.type))
            );
            const View all = View::whole(rows), back = View::whole(to.store);
            plan_move(rows.shape, back, all, card, commands);
            View through = to;
            through.store = rows;
            plan_move(sizes, from, through, card, commands, pick);
            plan_move(rows.shape, all, back, card, commands);
            return;
        }
        if (whole_pages(move)) {
            if (const std::optional<PagePart> part = part_of(move)) {
                const uint32_t bytes = kPageItems << move.to.item;
                commands.push_back(pages_command({*part}, bytes, card));
                return;
            }
        }
        if (!pick.limit) {
            const std::optional<Blocks> blocks = BlockPlanner(move, card).plan();
            const double least = blocks ? BlockPlanner::time(*blocks, card) : INFINITY;
            const bool few = !blocks || blocks->count < card.cores;
            const double walk = few && blocks ? walk_time(move, card) : INFINITY;
            const double other = std::min(least, walk);
            if (few && through_tiles(sizes, from, to, card, other, commands)) {
                return;
            }
            if (blocks && !(few && walk < least)) {
                commands.push_back(command_of(*blocks, card));
                return;
            }
        }
        uint64_t pages = (uint64_t(move.count_m) * move.count_tr * move.count_tc);
        // few dense pages of picks: cores make parts of them, down to 64 elements
        uint64_t made = 1;
        for (const int64_t size : sizes) {
            made *= size;
        }
        while (
            pick.limit && !to.store.tiles && !move.keep && move.cut < 4 && made > 64 &&
            pages < card.cores
        ) {
            ++move.cut;
            pages *= 2;
        }
        const uint32_t cores = std::min<uint64_t>(card.cores, pages);
        if (pages * cores > UINT32_MAX) {
            throw std::invalid_argument("a move of more than 2^32 / cores pages");
        }
        move.from.line = walk_line(move, pages, cores);
        move.pick_way = pick_way(move);
        Command command;
        command.kernel = Kernel::move_copy;
        command.cores = cores;
        command.anywhere = true;
        command.reads = {from.store.address};
        if (pick.limit) {
            command.reads.push_back(pick.view.store.address);
            command.indexed = true;
        }
        command.writes = {to.store.address};
        command.block = bytes_of(move);
        command.block.resize(used_bytes(move));
        commands.push_back(std::move(command));
    }

    // `next` done by the command before it as well; false: they are not alike.
    inline bool join(Command& command, const Command& next, const Card& card) {
        if (join_pages(command, next, card)) {
            return true;
        }
        const bool blocks = (
            command.kernel == Kernel::move_blocks ||
            command.kernel == Kernel::move_uneven
        );
        if (!blocks || next.kernel != command.kernel) {
            return false;
        }
        Blocks all = unpacked(command.block);
        const Blocks more = unpacked(next.block);
        if (all.keep || more.keep || !add_part(all, more, card)) {
            return false;
        }
        command.cores = std::min(card.cores, all.count);
        command.block = packed(all, card);
        command.reads.push_back(next.reads[0]);
        return true;
    }

    // All of `to`: `from` at place `before`, `word` in every four bytes around it; one
    // command, or false where one of these is not whole pages.
    inline bool plan_pad(
        const View& from,
        const std::vector<int64_t>& before,
        const View& to,
        uint32_t word,
        const Card& card,
        std::vector<Command>& commands
    ) {
        std::vector<PagePart> parts;
        const auto add = [&](const View* source, const View& target) {
            Move move;
            const Shape shape = shape_move(
                target.sizes, source ? *source : target, target, {}, move
            );
            if (shape == Shape::empty) {
                return true;
            }
            if (shape == Shape::crossing || !whole_pages(move)) {
                return false;
            }
            std::optional<PagePart> part = part_of(move);
            if (part && source == nullptr) {
                part->from = word;
                part->first_from = kValuePage;
                part->source = {1, {{INT32_MAX, 0}, {INT32_MAX, 0}, {INT32_MAX, 0}}};
            }
            if (part) {
                parts.push_back(*part);
            }
            return part.has_value();
        };
        // around the place that is left: what lies before and behind it, a dim at a
        // time
        View rest = to;
        for (size_t d = 0; d < before.size(); ++d) {
            const int64_t behind = before[d] + from.sizes[d];
            View one = rest;
            one.sizes[d] = before[d];
            View other = rest;
            other.sizes[d] = to.sizes[d] - behind;
            other.offset += behind * to.strides[d];
            if (!add(nullptr, one) || !add(nullptr, other)) {
                return false;
            }
            rest.sizes[d] = from.sizes[d];
            rest.offset += before[d] * to.strides[d];
        }
        if (!add(&from, rest) || parts.size() > kMostMoveParts) {
            return false;
        }
        const uint32_t bytes = kPageItems << item_shift(to.store.type);
        commands.push_back(pages_command(parts, bytes, card));
        return true;
    }

    // The inputs side by side along `dim` of `to`; those alike in one command.
    inline void plan_concat(
        const std::vector<View>& inputs,
        size_t dim,
        const View& to,
        const Card& card,
        std::vector<Command>& commands
    ) {
        View part = to;
        const size_t first = commands.size();
        for (const View& input : inputs) {
            const size_t had = commands.size();
            plan_move(input.sizes, input, part, card, commands);
            if (
                had != first && commands.size() == had + 1 &&
                join(commands[had - 1], commands[had], card)
            ) {
                commands.pop_back();
            }
            part.offset += input.sizes[dim] * to.strides[dim];
        }
    }

    // Seconds of a move that lays a storage anew, by what such moves took.
    inline double laying(const Store& store, const Card& card) {
        const double elements = double(side_of(store).pages) * kPageItems;
        return 1e-5 + elements * (1 << item_shift(store.type)) * 6e-11 / card.banks;
    }

    // to[.., i, ..] = from[.., index[.., i, ..], ..] along `dim`; the index has the
    // output's rank, its other sizes the output's or 1.
    inline void plan_gather(
        const View& from,
        size_t dim,
        const View& index,
        const View& to,
        const Card& card,
        std::vector<Command>& commands
    ) {
        Pick pick{index, from.sizes[dim], from.strides[dim]};
        for (size_t i = 0; i < to.sizes.size(); ++i) {
            if (index.sizes[i] == 1) {
                pick.view.strides[i] = 0;
            }
        }
        View base = from;
        base.strides[dim] = 0;
        plan_move(to.sizes, base, to, card, commands, pick);
    }

    // A dense fp32 value a row as the kernel finds it: element first + matrix step +
    // row; false: it lies otherwise.
    inline bool rows_of(const View& view, uint32_t& first, uint32_t& step) {
        const size_t rank = view.sizes.size();
        if (view.store.tiles || view.store.type != kFp32) {
            return false;
        }
        const int64_t rows = view.sizes[rank - 2];
        if (rows != 1 && view.strides[rank - 2] != 1) {
            return false;
        }
        int64_t next = 0, matrices = 1;
        for (size_t i = rank - 2; i-- > 0;) {
            if (view.sizes[i] == 1) {
                continue;
            }
            if (matrices == 1) {
                next = view.strides[i];
            } else if (view.strides[i] != next * matrices) {
                return false;
            }
            matrices *= view.sizes[i];
        }
        first = view.offset;
        step = next;
        return next >= 0;
    }

    // The address of such values, moved to lines first where they lie otherwise.
    inline uint32_t rows_at(
        const View& view,
        uint32_t& first,
        uint32_t& step,
        const Card& card,
        std::vector<Command>& commands
    ) {
        View made = view;
        if (!rows_of(view, first, step)) {
            made = in_lines(view, card);
            plan_move(view.sizes, view, made, card, commands);
            rows_of(made, first, step);
        }
        return made.store.address;
    }

}  // namespace nn::plan
