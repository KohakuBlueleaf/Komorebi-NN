// Plans a reduction: which pages a program's values are made in, how they gather into
// the result's pages, and how many cores share one of these (reduce/fold_abi.h).
#pragma once

#include <cmath>

#include "../reduce/fold_abi.h"
#include "map.hpp"

namespace nn::plan {

    // Numbered as the bridge's knn::ReduceOp.
    enum class ReduceOp : uint8_t { sum, mean, prod, max, min, argmax, argmin, var };

    struct Reduction {
        ReduceOp op;
        uint32_t dims;          // bit d: dimension d
        double correction = 0;  // of var: divided by the count less this
        double count = 0;       // what a mean or var divides by; 0: the elements' count
    };

    // The pages a program's values are made in, and the result's.
    struct Space {
        View place;   // of the values; its storage has an address nowhere
        View result;  // of the kept dimensions, one page a group
        FoldShape shape;
        int64_t groups = 0, pages = 0;  // of a group
        int64_t shares = 1;             // cores that share one
        std::vector<FoldLoop> kept, reduced;
        std::vector<FoldZone> zones;
        uint32_t line_place = 0, lane_place = 0, row_place = 0, column_place = 0;
        FoldPeriod period{};  // of kPeriod
        double cost = 0;      // about, in pages read as they lie
    };

    // Sizes with the steps of a view whose dimensions are not yet told apart.
    struct Axes {
        std::vector<int64_t> sizes;
        std::vector<bool> reduced;
        int64_t out = 1, in = 1;  // elements kept, elements reduced to one

        Axes(const std::vector<int64_t>& sizes, uint32_t dims) : sizes(sizes) {
            for (size_t i = 0; i < sizes.size(); ++i) {
                reduced.push_back(dims >> i & 1);
                (reduced[i] ? in : out) *= sizes[i];
            }
        }

        // The kept sizes alone.
        std::vector<int64_t> kept() const {
            std::vector<int64_t> some;
            for (size_t i = 0; i < sizes.size(); ++i) {
                if (!reduced[i]) {
                    some.push_back(sizes[i]);
                }
            }
            return some;
        }

        // Strides over a matrix: the kept dimensions row-major with elements `far`
        // apart, the reduced ones with elements `near` apart.
        std::vector<int64_t> strides(int64_t far, int64_t near) const {
            std::vector<int64_t> steps(sizes.size());
            for (size_t i = sizes.size(); i-- > 0;) {
                int64_t& step = reduced[i] ? near : far;
                steps[i] = step;
                step *= sizes[i];
            }
            return steps;
        }
    };

    inline int64_t parts_of(int64_t count, int64_t part) {
        return (count + part - 1) / part;
    }

    // The zones of tiles of which `lines` rows and `lanes` columns count (0: every one,
    // the axis is kept).
    inline void tile_zones(Space& space, int64_t rows, int64_t columns, int64_t wide) {
        struct Part {
            int64_t first, tiles, count;
        };

        const auto cut = [](int64_t size) {
            std::vector<Part> parts;
            if (size == 0) {
                return std::vector<Part>{{0, 1, 32}};
            }
            if (size >= 32) {
                parts.push_back({0, size / 32, 32});
            }
            if (size % 32 != 0) {
                parts.push_back({size / 32, 1, size % 32});
            }
            return parts;
        };
        int64_t rest = 1;
        for (const FoldLoop& loop : space.reduced) {
            rest *= loop.size;
        }
        for (const Part& row : cut(rows)) {
            for (const Part& column : cut(columns)) {
                FoldZone zone{};
                zone.pages = rest * row.tiles * column.tiles;
                zone.first = row.first * wide + column.first;
                zone.place = (
                    row.first * space.row_place + column.first * space.column_place
                );
                zone.rows = row.tiles;
                zone.columns = column.tiles;
                const bool turned = space.shape == kAcross;
                zone.lines = turned ? column.count : row.count;
                zone.lanes = turned ? row.count : column.count;
                space.zones.push_back(zone);
            }
        }
    }

    // The values in tiles as the storage of an operand has them.
    inline Space as_tiles(const Axes& axes) {
        const std::vector<int64_t>& sizes = axes.sizes;
        const size_t rank = sizes.size();
        Space space;
        space.place.store.tiles = true;
        space.place.store.shape = sizes;
        space.place = View::whole(space.place.store);
        Store to = space.place.store;
        std::vector<int64_t> places = axes.strides(0, 1);
        for (size_t i = 0; i < rank; ++i) {
            to.shape[i] = axes.reduced[i] ? 1 : sizes[i];
        }
        space.result.store = to;
        const View result = View::whole(to);
        for (size_t i = 0; i < rank; ++i) {
            if (!axes.reduced[i]) {
                space.result.sizes.push_back(sizes[i]);
                space.result.strides.push_back(result.strides[i]);
            }
        }
        const Side side = side_of(space.place.store);
        uint32_t stride = side.matrix;
        space.pages = 1;
        std::vector<FoldLoop> kept, reduced;
        for (size_t i = rank < 2 ? 0 : rank - 2; i-- > 0;) {
            const uint32_t place = axes.reduced[i] ? places[i] : 0;
            const FoldLoop loop{static_cast<uint32_t>(sizes[i]), stride, place};
            if (sizes[i] != 1) {
                (axes.reduced[i] ? reduced : kept)
                    .insert((axes.reduced[i] ? reduced : kept).begin(), loop);
            }
            stride *= sizes[i];
        }
        const bool rows = rank >= 2 && axes.reduced[rank - 2];
        const bool columns = rank >= 1 && axes.reduced[rank - 1];
        const int64_t height = space.place.store.height();
        const int64_t width = space.place.store.width();
        const uint32_t row = rows ? places[rank - 2] : 0;
        space.shape = rows ? (columns ? kAll : kDown) : (columns ? kAcross : kEach);
        space.line_place = rows ? row : 1;
        space.lane_place = rows && columns ? 1 : 0;
        space.row_place = row * 32;
        space.column_place = columns ? 32 : 0;
        if (!rows) {
            kept.push_back({side.matrix / side.wide, side.wide, 0});
        }
        if (!columns) {
            kept.push_back({side.wide, 1, 0});
        }
        space.kept = kept;
        space.reduced = reduced;
        tile_zones(space, rows ? height : 0, columns ? width : 0, side.wide);
        space.groups = side_of(to).pages;
        if (space.shape == kAll) {  // a value a matrix
            space.result = {};
            space.result.store.shape = {axes.out};
        }
        return space;
    }

    // Each reduced element in pages of its own: 1024 kept ones side by side.
    inline Space as_lanes(const Axes& axes) {
        Space space;
        const int64_t wide = parts_of(axes.out, kPageItems);
        space.place.store.shape = {axes.in, wide * kPageItems};
        space.place.sizes = axes.sizes;
        space.place.strides = axes.strides(1, wide * kPageItems);
        space.result.store.shape = {axes.out};
        space.shape = kEach;
        space.groups = wide;
        space.kept = {{static_cast<uint32_t>(wide), 1, 0}};
        FoldZone zone{};
        zone.pages = axes.in;
        zone.rows = zone.columns = 1;
        space.zones = {zone};
        space.reduced = {{static_cast<uint32_t>(axes.in), uint32_t(wide), 1}};
        return space;
    }

    // The kept elements the rows of tiles, the reduced ones their columns.
    inline Space as_rows(const Axes& axes) {
        Space space;
        const int64_t wide = parts_of(axes.in, 32);
        space.place.store.tiles = true;
        space.place.store.shape = {axes.out, axes.in};
        space.place.sizes = axes.sizes;
        space.place.strides = axes.strides(axes.in, 1);
        space.result.store.tiles = true;
        space.result.store.shape = {axes.out, 1};
        space.shape = kAcross;
        space.groups = parts_of(axes.out, 32);
        space.kept = {{static_cast<uint32_t>(space.groups), uint32_t(wide), 0}};
        space.line_place = 1;
        space.column_place = 32;
        tile_zones(space, 0, axes.in, wide);
        return space;
    }

    // Each kept element with dense pages of its own.
    inline Space as_runs(const Axes& axes) {
        Space space;
        const int64_t wide = parts_of(axes.in, kPageItems);
        space.place.store.shape = {axes.out, wide * kPageItems};
        space.place.sizes = axes.sizes;
        space.place.strides = axes.strides(wide * kPageItems, 1);
        space.result.store.shape = {axes.out};
        space.shape = kRuns;
        space.groups = axes.out;
        space.kept = {{static_cast<uint32_t>(axes.out), uint32_t(wide), 0}};
        space.line_place = 16;
        space.lane_place = 1;
        space.column_place = kPageItems;
        const int64_t whole = axes.in / kPageItems, rest = axes.in % kPageItems;
        const auto zone = [&](int64_t first, int64_t pages, int top, int lines, int n) {
            FoldZone some{};
            some.pages = some.columns = pages;
            some.first = first;
            some.place = first * kPageItems;
            some.rows = 1;
            some.top = top;
            some.lines = lines;
            some.lanes = n;
            if (pages != 0 && lines != 0 && n != 0) {
                space.zones.push_back(some);
            }
        };
        zone(0, whole, 0, 64, 16);
        zone(whole, 1, 0, rest / 16, 16);
        zone(whole, 1, rest / 16, 1, rest % 16);
        return space;
    }

    // Dense pages in the order of the elements: kept, reduced, kept and reduced dims,
    // the inner two inside a page. No groups: other sizes.
    inline Space as_period(const Axes& axes, const Store* tiles = nullptr) {
        Space space;
        int64_t parts[4] = {1, 1, 1, 1};  // kept, reduced, kept, reduced
        size_t at = 0;
        for (size_t i = 0; i < axes.sizes.size(); ++i) {
            if (axes.sizes[i] == 1) {
                continue;
            }
            while (at < 4 && (at % 2 == 1) != axes.reduced[i]) {
                ++at;
            }
            if (at == 4) {
                return space;
            }
            parts[at] *= axes.sizes[i];
        }
        const auto [outer, turns, values, inner] = parts;
        const int64_t turn = turns * values * inner;
        int64_t rounds = 1;
        while (rounds * values * inner < 16) {  // the vectors that join them are of 16
            rounds *= 2;
        }
        const int64_t step = rounds * values * inner;
        const bool beside = outer == 1 || kPageItems % values == 0;
        if (
            step > kMostStep || (step != values && values > kMostFolded) || !beside ||
            turn < 2 * int64_t(kPageItems) || outer * turn > INT32_MAX
        ) {
            return space;
        }
        space.place.store.shape = axes.sizes;
        space.place = View::whole(space.place.store);
        if (tiles != nullptr) {  // a step a row of the matrices, a turn whole ones
            const int64_t height = tiles->height(), width = tiles->width();
            if (values * inner != width || turns % height != 0) {
                return space;
            }
            space.place.store = *tiles;
            space.place.store.address = 0;
            const Side side = side_of(space.place.store);
            space.result.store.shape = {axes.out};
            space.shape = kColumns;
            space.groups = outer;
            space.pages = turns / height * side.matrix;
            FoldZone zone{};
            zone.pages = space.pages;
            zone.lines = (height - 1) % 32 + 1;
            zone.lanes = (width - 1) % 32 + 1;
            space.zones = {zone};
            space.period = {
                static_cast<uint32_t>(turn),
                side.wide * 32,
                static_cast<uint32_t>(inner),
                static_cast<uint32_t>(values),
                1,
                side.wide
            };
            return space;
        }
        space.result.store.shape = {axes.out};
        space.shape = kPeriod;
        space.groups = outer;
        space.pages = parts_of(turn, kPageItems) + (turn % kPageItems != 0);
        space.period = {
            static_cast<uint32_t>(turn),
            static_cast<uint32_t>(step),
            static_cast<uint32_t>(inner),
            static_cast<uint32_t>(values),
            static_cast<uint32_t>(rounds),
            static_cast<uint32_t>(step / std::gcd(step, int64_t(kPageItems)))
        };
        return space;
    }

    // What a page of an input costs, in pages read as they lie: all `most` pages of a
    // core, or those of them that differ.
    struct PageCost {
        double each = 1;    // a page read or composed
        double period = 0;  // the pages come again after so many; 0: they do not
        double turn = 1;    // the pages the same ones serve
        double reads = 0;   // pages of the source one is composed of
        bool near = false;  // the next page is composed of the same ones
    };

    // The source pages that `count` steps of `step` elements reach.
    inline double reached(const Store& store, int64_t step, double count) {
        int64_t side = kPageItems;
        if (store.tiles) {
            const int64_t width = store.width(), matrix = width * store.height();
            side = step < width ? 32 : step < matrix ? 32 * width : 1;
        }
        return std::min(std::max(count * step / side, 1.0), count);
    }

    inline PageCost cost_of(const View& input, const View& place) {
        PageCost cost;
        if (pages_from(input, place, false) >= 0) {
            return cost;
        }
        View from = input, to = place;
        Pick none;
        std::vector<Turn> turns;
        if (!turns_of(place.sizes, from, to, none, turns) || turns.empty()) {
            return cost;
        }
        const bool tiles = place.store.tiles;
        const Turn& near = turns.back();
        const bool beside = near.to == 1 && (near.from == 0 || near.from == 1);
        const int64_t most = tiles || input.store.tiles ? 16 : kPageItems;
        const double run = beside ? std::min(near.size, most) : 1;
        cost.each = 1 + kPageItems / run / 45;
        const int64_t width = tiles ? place.store.width() : 1;
        const int64_t matrix = tiles ? width * place.store.height() : 1;
        cost.reads = 1;
        double lanes = tiles ? 32 : kPageItems, lines = tiles ? 32 : 1;  // of a page
        for (size_t i = turns.size(); i-- > 0;) {
            const Turn& turn = turns[i];
            double& left = !tiles || turn.to < width ? lanes : lines;
            if (left <= 1 || (tiles && turn.to >= matrix)) {
                continue;
            }
            const double count = std::min(left, double(turn.size));
            const int64_t step = std::llabs(turn.from);
            cost.reads *= reached(input.store, step, count);
            // what follows the page in this loop, or in the next one
            const bool more = turn.size > count || i == 0;
            const int64_t after = more ? step * count : std::llabs(turns[i - 1].from);
            cost.near = cost.near || reached(input.store, after, 8) < 8;
            left = std::ceil(left / count);
        }
        for (const Turn& turn : turns) {
            if (turn.from != 0) {
                continue;
            }
            double period, again;  // pages from one to the next like it; how many
            if (!tiles) {
                period = std::max(double(turn.to) / kPageItems, 1.0);
                again = double(turn.to) * turn.size / kPageItems / period;
            } else if (turn.to < width) {
                period = 1;
                again = double(turn.to) * turn.size / 32;
            } else if (turn.to < matrix) {
                period = double(parts_of(width, 32));
                again = double(turn.to / width) * turn.size / 32;
            } else {
                period = double(turn.to / matrix) * side_of(place.store).matrix;
                again = turn.size;
            }
            if (again > 1.5 && again * period > cost.turn) {
                cost.period = period;
                cost.turn = again * period;
            }
        }
        return cost;
    }

    // About what the pages of the busiest core cost.
    inline double cost_of(const std::vector<PageCost>& inputs, double most) {
        double sum = 0;
        for (const PageCost& input : inputs) {
            const double made = (
                input.period == 0
                    ? most
                    : std::min(most, std::ceil(most / input.turn) * input.period)
            );
            const double fetched = input.near ? std::max(made / 8, 1.0) : made;
            sum += made * input.each + fetched * input.reads * 0.35;
        }
        return sum;
    }

    // Values a group's parts have a page or more for; else 32 of them share a page.
    inline bool wide_parts(const Space& space) {
        return (
            space.shape == kEach ||
            (periodic(space.shape) && space.period.values > kPartBytes / 4)
        );
    }

    // The parts one core joins before the last one does, of `shares`.
    inline int64_t joined_of(const Space& space, int64_t shares) {
        constexpr int64_t kFew = 16;
        return wide_parts(space) && shares >= kFew ? std::sqrt(double(shares)) : 1;
    }

    // Cores that share a group, where there are more of them than groups, and the cost.
    inline void share(
        Space& space, const std::vector<PageCost>& inputs, int64_t cores
    ) {
        constexpr double kCommand = 4;
        const double values = (
            space.shape == kEach
                ? kPageItems
                : periodic(space.shape)
                    ? space.period.values
                    : 32
        );
        const double part = 0.3 + (wide_parts(space) ? values / 240 : 0);
        space.cost = (
            cost_of(inputs, double(parts_of(space.groups, cores) * space.pages))
        );
        const int64_t most = std::min(cores / space.groups, space.pages);
        for (int64_t shares = 2; shares <= most; ++shares) {
            const int64_t joined = joined_of(space, shares), left = shares / joined;
            if (shares != joined * left) {
                continue;
            }
            const double cost = (
                cost_of(inputs, double(parts_of(space.pages, shares))) + kCommand +
                left * part + (joined > 1 ? kCommand + joined * part : 0)
            );
            if (cost < space.cost) {
                space.cost = cost;
                space.shares = shares;
            }
        }
    }

    // The space whose pages are the quickest to read.
    inline Space space_of(
        const Axes& axes, const std::vector<View>& inputs, int64_t cores, bool places
    ) {
        std::vector<Space> spaces = {as_lanes(axes), as_rows(axes), as_runs(axes)};
        for (const View& input : inputs) {
            if (input.store.tiles) {
                spaces.push_back(as_tiles(axes));
                break;
            }
        }
        if (!places) {
            const Store* tiles = nullptr;
            for (const View& input : inputs) {
                if (input.store.tiles && in_order(input)) {
                    tiles = &input.store;
                }
            }
            for (const Store* store : {static_cast<const Store*>(nullptr), tiles}) {
                const Space period = as_period(axes, store);
                if (period.groups != 0) {
                    spaces.push_back(period);
                }
            }
        }
        Space* best = nullptr;
        for (Space& space : spaces) {
            if (!periodic(space.shape)) {
                space.pages = 0;
                for (const FoldZone& zone : space.zones) {
                    space.pages += zone.pages;
                }
            }
            if (space.result.sizes.empty()) {
                space.result.sizes = axes.kept();
                space.result.strides = View::whole({0, 0, false, axes.kept()}).strides;
            }
            std::vector<PageCost> costs;
            for (const View& input : inputs) {
                costs.push_back(cost_of(input, space.place));
            }
            share(space, costs, cores);
            if (best == nullptr || space.cost < best->cost) {
                best = &space;
            }
        }
        return *best;
    }

    // Reduces program(inputs), of `sizes`, to outputs[0]; outputs[1], if given, takes
    // max's and min's places (i32), or a var's mean. Reduced sizes are 1 or left out.
    inline void plan_reduce(
        const Reduction& how,
        const Program& program,
        const std::vector<View>& inputs,
        const std::vector<int64_t>& sizes,
        std::vector<View> outputs,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const Axes axes(sizes, how.dims);
        if (axes.out == 0 || axes.in == 0) {
            if (axes.out != 0) {
                throw std::invalid_argument(
                    "a reduction over no elements: fill the output with the "
                    "operation's neutral value"
                );
            }
            return;
        }
        const bool integer = program.integer.at(0);
        const bool place = how.op == ReduceOp::argmax || how.op == ReduceOp::argmin;
        const bool places = place || (outputs.size() > 1 && how.op != ReduceOp::var);
        Space space = space_of(axes, inputs, card.cores, places);
        std::vector<uint8_t> in_types;
        for (const View& input : inputs) {
            in_types.push_back(input.store.type);
        }
        const uint8_t wide_type = integer ? kI32 : kFp32;
        Lowering lowered(program, space.place.store, {}, in_types, {wide_type});
        if (lowered.placed) {
            throw std::invalid_argument(
                "a reduced program has no index leaves: give the places as an input"
            );
        }
        if (lowered.registers > kMapRegisters - 2) {
            throw std::invalid_argument(
                "a reduced program has six registers, two gather its values: split it"
            );
        }
        FoldHead head{};
        head.value = lowered.from[0];
        double scale = 1;
        const double count = how.count != 0 ? how.count : double(axes.in);
        switch (how.op) {
            case ReduceOp::sum:
                head.op = integer ? kFoldAddI : kFoldAdd;
                break;
            case ReduceOp::mean:
                head.op = kFoldAdd;
                scale = 1 / count;
                break;
            case ReduceOp::prod:
                head.op = integer ? kFoldMulI : kFoldMul;
                break;
            case ReduceOp::var:
                head.op = kFoldSpread;
                scale = (
                    count > how.correction
                        ? 1 / (count - how.correction)
                        : double(INFINITY)
                );
                break;
            default: {
                const bool least = (
                    how.op == ReduceOp::min || how.op == ReduceOp::argmin
                );
                head.op = place || outputs.size() > 1 ? kFoldPlace : kFoldMost;
                head.key = (integer ? kPlain : kFloatMost) + least;
                if (head.key == kPlainLeast) {
                    lowered.steps.push_back({kNotI, head.value, head.value, 0, 0});
                }
            }
        }
        const float scaled = static_cast<float>(scale);
        std::memcpy(&head.scale, &scaled, 4);
        head.shape = space.shape;
        head.zones = space.zones.size();
        head.kept = space.kept.size();
        head.reduced = space.reduced.size();
        head.groups = space.groups;
        head.pages = space.pages;
        head.line_place = space.line_place;
        head.lane_place = space.lane_place;
        head.row_place = space.row_place;
        head.column_place = space.column_place;
        head.shares = space.shares;
        const uint32_t cores = (
            head.shares > 1
                ? head.shares * space.groups
                : std::min<int64_t>(card.cores, space.groups)
        );
        if (
            uint64_t(space.pages) * std::max(head.shares, 1u) > UINT32_MAX ||
            uint64_t(space.groups) * cores > UINT32_MAX || axes.in > INT32_MAX
        ) {
            throw std::invalid_argument(
                "a reduction of more than 2^31 elements to one"
            );
        }

        // the results' storages, and what is moved where it belongs after
        std::vector<MapOutput> results;
        std::vector<std::pair<View, View>> after;
        for (size_t k = 0; k < outputs.size(); ++k) {
            View& output = outputs[k];
            if (output.sizes.size() == sizes.size()) {  // the reduced sizes of 1 go
                std::vector<int64_t> strides;
                for (size_t i = 0; i < sizes.size(); ++i) {
                    if (!axes.reduced[i]) {
                        strides.push_back(output.strides[i]);
                    }
                }
                output.sizes = axes.kept();
                output.strides = strides;
            }
            View result = space.result;
            result.store.type = output.store.type;
            const uint8_t kind = place || k == 1 ? kSecond : kValue;
            // one element lies at the start of its page in either layout
            const bool one = axes.out == 1 && output.store.count() == 1;
            const int64_t page = one ? 0 : pages_from(output, result, true);
            if (page < 0) {
                result.store.address = scratch_of(result.store, card);
                after.push_back({result, output});
            }
            results.push_back({
                page < 0 ? result.store.address : output.store.address,
                static_cast<uint32_t>(std::max<int64_t>(page, 0)),
                output.store.type,
                kind,
                0
            });
        }
        // with several cores to a group: the fields of each one's part
        std::vector<MapOutput> parts;
        const int64_t values = periodic(space.shape) ? space.period.values : 0;
        const bool lanes = wide_parts(space);
        const int64_t wide = lanes ? parts_of(std::max<int64_t>(values, 1), 1024) : 1;
        const int64_t part_pages = (
            lanes ? head.shares * wide : parts_of(head.shares, 32)
        );
        if (head.shares > 1) {
            const int fields = (
                head.op == kFoldSpread      ? 3 : head.op == kFoldPlace ? 2 : 1
            );
            for (int i = 0; i < fields; ++i) {
                Store part{0, kI32, false, {space.groups * part_pages * kPageItems}};
                parts.push_back({scratch_of(part, card), 0, kI32, kField, 0});
            }
        }
        const auto add = [&](
            const Store& to,
            Feed& feed,
            const std::vector<MapOutput>& writes,
            const Lowering& steps,
            uint32_t run_on
        ) {
            Command command;
            uint32_t bytes = 0;
            for (const MapOutput& write : writes) {
                bytes += kPageItems << item_shift(write.type);
            }
            append_program(command, to, feed, writes, steps, kFoldBatchBytes, bytes);
            command.block.resize((command.block.size() + 3) / 4 * 4);
            append(command.block, &head, 1);
            append(command.block, space.zones.data(), space.zones.size());
            append(command.block, space.kept.data(), space.kept.size());
            append(command.block, space.reduced.data(), space.reduced.size());
            if (periodic(space.shape)) {
                append(command.block, &space.period, 1);
            }
            command.kernel = Kernel::reduce;
            command.cores = run_on;
            commands.push_back(std::move(command));
        };
        const std::vector<MapOutput>& writes = parts.empty() ? results : parts;
        const size_t fixed = (
            sizeof(MapHead) + writes.size() * sizeof(MapOutput) +
            lowered.scalars.size() * 4 + lowered.steps.size() * sizeof(MapStep) + 3 +
            sizeof(FoldHead) + space.zones.size() * sizeof(FoldZone) +
            (space.kept.size() + space.reduced.size()) * sizeof(FoldLoop) +
            sizeof(FoldPeriod)
        );
        Feed feed(sizes, inputs, space.place, fixed, card, commands);
        head.mode = parts.empty() ? kFoldWhole : kFoldPart;
        add(space.place.store, feed, writes, lowered, cores);
        // `count` neighbouring parts of each group into one, `left` of them a group
        const int64_t groups = space.groups;
        const auto join = [&](
            const std::vector<MapOutput>& from,
            int64_t count,
            int64_t left,
            const std::vector<MapOutput>& writes
        ) {
            const int64_t pages = lanes ? count : part_pages;
            const Store to{
                0, kI32, false, {groups * left * pages * wide, int64_t(kPageItems)}
            };
            std::vector<View> fields;
            for (const MapOutput& part : from) {
                Store store = to;
                store.address = part.address;
                fields.push_back(View::whole(store));
            }
            head.mode = &writes == &results ? kFoldMerge : kFoldJoin;
            head.shares = count;
            head.pages = pages;
            space.groups = head.groups = groups * left * wide;
            space.kept = {
                {uint32_t(groups * left), uint32_t(pages * wide), 0},
                {uint32_t(wide), 1, 0}
            };
            space.reduced = {{uint32_t(pages), uint32_t(wide), lanes ? 1u : 32u}};
            head.kept = space.kept.size();
            head.reduced = space.reduced.size();
            FoldZone zone{};
            zone.pages = pages;
            zone.rows = zone.columns = 1;
            space.zones = {zone};
            head.zones = 1;
            Feed read(to.shape, fields, View::whole(to), fixed, card, commands);
            const Lowering none(Program{}, to, {}, {}, {});
            add(to, read, writes, none, std::min<int64_t>(card.cores, space.groups));
        };
        if (!parts.empty()) {
            if (periodic(space.shape)) {
                space.shape = kPeriod;
                head.shape = kPeriod;
                space.period.values = std::min<int64_t>(values, kPageItems);
                space.period.inner = space.period.rounds = 1;
                space.period.step = space.period.values;
            }
            const int64_t joined = joined_of(space, space.shares);
            const int64_t left = space.shares / joined;
            if (joined > 1) {
                std::vector<MapOutput> some = parts;
                for (MapOutput& part : some) {
                    const int64_t pages = groups * left * wide;
                    const Store store{0, kI32, false, {pages * kPageItems}};
                    part.address = scratch_of(store, card);
                }
                join(parts, joined, left, some);
                parts = some;
            }
            join(parts, left, 1, results);
        }
        for (const auto& [result, output] : after) {
            plan_move(output.sizes, result, output, card, commands);
        }
    }

}  // namespace nn::plan
