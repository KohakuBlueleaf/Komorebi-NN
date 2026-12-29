// Plans a reduction: which pages a program's values are made in, how they gather into
// the result's lines, and how many cores take part (reduce/fold_abi.h).
#pragma once

#include "../reduce/fold_abi.h"
#include "map.hpp"

namespace nn::plan {

    // A program written step by step with its registers.
    struct Steps {
        Program program;
        std::vector<View> inputs;

        void read(uint8_t dst, const View& input) {
            const uint8_t number = inputs.size();
            inputs.push_back(input);
            program.steps.push_back({Op::input, false, dst, number});
        }

        void step(Op op, uint8_t dst, uint8_t a, uint8_t b = 0) {
            program.steps.push_back({op, false, dst, a, b});
        }

        uint8_t scalar(double value) {
            program.scalars.push_back(value);
            return kScalarBit | (program.scalars.size() - 1);
        }

        // dst = dst op input, by way of the register `by`.
        void with(Op op, uint8_t dst, const View* input, uint8_t by) {
            if (input != nullptr) {
                read(by, *input);
                step(op, dst, dst, by);
            }
        }

        const Program& give(uint8_t output) {
            program.outputs = {output};
            program.integer = {false};
            return program;
        }
    };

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
        View place;         // of the values; its storage has an address nowhere
        View result;        // kEach in tiles: the kept dimensions, one page a group
        int64_t width = 0;  // of a row of results, whose last line may be short
        FoldShape shape;
        int64_t groups = 0, pages = 0;   // of a group
        int64_t bundle = 1, values = 0;  // fold_abi.h: groups, and values of them
        int64_t cores = 1;
        bool whole = true;  // each core has whole bundles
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
        space.width = rows ? (columns ? 0 : width) : (columns ? height : 0);
        if (space.shape != kEach) {
            space.result = {};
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

    // How many cores take an even share of the pages, and the cost of the busiest: a
    // group that several have pages of is joined by parts they send one another.
    // `bytes`: read for a page.
    inline void share(
        Space& space, const std::vector<PageCost>& inputs, double bytes, int64_t cores
    ) {
        constexpr double kParts = 2, kPart = 0.6;  // sending them; a line of one
        // measured, in the time a core gathers a page of kEach: a page of a line or
        // less; the bytes all cores read; a part's line joined, its core waited for
        constexpr double kFew = 0.55, kMemory = 228 * 1024, kJoined = 1.25;
        const int64_t each = (
            space.shape == kEach
                ? kPageItems
                : space.shape == kDown || space.shape == kAcross
                    ? 32
                    : periodic(space.shape)
                        ? space.period.values
                        : 1
        );
        space.bundle = each < 32 && space.groups > 1 ? 32 / each : 1;
        space.values = each * space.bundle;
        const int64_t pages = space.groups * space.pages;
        space.cost = INFINITY;
        double least = INFINITY;
        const double page = space.shape == kEach ? 1 : kFew;
        const int64_t unit = space.bundle * space.pages;
        for (const bool whole : {true, false}) {
            const int64_t units = whole ? parts_of(pages, unit) : pages;
            const int64_t some = std::min(cores, units);
            const int64_t share = parts_of(units, some) * (whole ? unit : 1);
            const int64_t senders = std::min(some, parts_of(unit, share) + 1);
            const double lines = std::max(senders, parts_of(space.values, 32));
            const double read = cost_of(inputs, double(share));
            space.cost = (
                std::min(space.cost, read + (whole ? 0 : kParts + kPart * lines))
            );
            const double time = (
                std::max(read * page, pages * bytes / kMemory) + read / 4 +
                (whole ? 0 : kParts + kJoined * lines)
            );
            if (time < least) {
                least = time;
                space.cores = some;
                space.whole = whole;
            }
        }
    }

    // Where the lines of a space's results go in an output of the kept dimensions; its
    // first page, or -1: they are made elsewhere, in rows of whole lines, and moved.
    inline int64_t home_of(
        const View& output, const Space& space, const View& lines, FoldHome& home
    ) {
        const Store& store = output.store;
        home = {kLines, 1, 1};
        if (store.count() == 1) {  // at the start of its page in either layout
            return 0;
        }
        const int64_t page = pages_from(output, lines, true);
        if (page >= 0 || lines.store.tiles || !store.tiles || !in_order(output)) {
            return page;
        }
        // rows of the results, or all of them, fill whole lines of the tiles
        const bool one = space.width == 0;
        const auto fits = [&](int64_t size) {
            return one ? size % 32 == 0 || size == store.count() : size == space.width;
        };
        if (store.width() == 1 && fits(store.height())) {
            home.to = kTileColumns;
            return 0;
        }
        if (store.width() > 1 && fits(store.width())) {
            home = {
                kTileRows,
                static_cast<uint32_t>(parts_of(store.width(), 32)),
                static_cast<uint32_t>(store.height())
            };
            return 0;
        }
        return -1;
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
            std::vector<PageCost> costs;
            double bytes = 0;
            for (const View& input : inputs) {
                costs.push_back(cost_of(spread(input, axes.sizes), space.place));
                const bool shared = costs.back().each < 1;  // one page serves many
                bytes += shared ? 0 : kPageItems << item_shift(input.store.type);
            }
            share(space, costs, bytes, cores);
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
        Lowering lowered(program, space.place.store, {}, {}, in_types, {wide_type});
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
        head.bundle = space.bundle;
        head.values = space.values;
        head.whole = space.whole;
        head.lines = (
            space.width == 0 && !space.result.store.tiles
                ? parts_of(axes.out, 32)
                : parts_of(space.groups, space.bundle) * parts_of(space.values, 32)
        );
        const uint32_t cores = space.cores;
        if (
            uint64_t(space.groups * space.pages) * cores > UINT32_MAX ||
            axes.in > INT32_MAX
        ) {
            throw std::invalid_argument(
                "a reduction of more than 2^31 elements to one"
            );
        }

        // the results' lines as elements of a storage: rows of whole lines
        View lines = space.result;
        if (!lines.store.tiles) {
            const int64_t width = space.width == 0 ? axes.out : space.width;
            const int64_t rows = axes.out / width;
            const int64_t wide = rows == 1 ? width : parts_of(width, 32) * 32;
            lines = View::whole({0, 0, false, axes.kept()});
            lines.store.shape = {rows * wide};
            int64_t step = wide;
            for (size_t i = lines.sizes.size(); rows != 1 && i-- > 1;) {
                lines.strides[i - 1] = step;
                step *= lines.sizes[i - 1];
            }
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
            View result = lines;
            result.store.type = output.store.type;
            const uint8_t kind = place || k == 1 ? kSecond : kValue;
            const int64_t page = home_of(output, space, lines, head.homes[k]);
            if (page < 0) {
                head.homes[k] = {kLines, 1, 1};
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
        const size_t fixed = (
            sizeof(MapHead) + results.size() * sizeof(MapOutput) +
            lowered.scalars.size() * 4 + lowered.steps.size() * sizeof(MapStep) + 3 +
            sizeof(FoldHead) + space.zones.size() * sizeof(FoldZone) +
            (space.kept.size() + space.reduced.size()) * sizeof(FoldLoop) +
            sizeof(FoldPeriod)
        );
        Feed feed(sizes, inputs, space.place, fixed, card, commands);
        Command command;
        uint32_t bytes = 0;
        for (const MapOutput& write : results) {
            bytes += kPageItems << item_shift(write.type);
        }
        // of a page less than a line of results comes, but where a line takes a page
        const bool few = (
            space.shape != kEach && !periodic(space.shape) &&
            head.homes[0].to != kTileColumns && head.homes[1].to != kTileColumns
        );
        append_program(
            command,
            space.place.store,
            feed,
            results,
            lowered,
            kFoldBatchBytes,
            few ? results.size() * kFoldLine : bytes,
            0,
            few ? kFoldLine : 0
        );
        command.block.resize((command.block.size() + 3) / 4 * 4);
        append(command.block, &head, 1);
        append(command.block, space.zones.data(), space.zones.size());
        append(command.block, space.kept.data(), space.kept.size());
        append(command.block, space.reduced.data(), space.reduced.size());
        if (periodic(space.shape)) {
            append(command.block, &space.period, 1);
        }
        command.kernel = Kernel::reduce;
        command.cores = cores;
        // a core writes into the memory of those it shares a bundle with
        const FoldShares shares(head, cores);
        for (uint32_t rank = 1; rank < cores; ++rank) {
            command.exclusive |= shares.first(rank) % shares.each != 0;
        }
        commands.push_back(std::move(command));
        for (const auto& [result, output] : after) {
            plan_move(output.sizes, result, output, card, commands);
        }
    }

    // Whether a view has every element of its storage once, in some order.
    inline bool covers(const View& view) {
        std::vector<std::pair<int64_t, int64_t>> steps;
        for (size_t i = 0; i < view.sizes.size(); ++i) {
            if (view.sizes[i] != 1) {
                steps.push_back({view.strides[i], view.sizes[i]});
            }
        }
        std::sort(steps.begin(), steps.end());
        int64_t step = 1;
        for (const auto& [stride, size] : steps) {
            if (stride != step) {
                return false;
            }
            step *= size;
        }
        return view.offset == 0 && step == view.store.count();
    }

    // What is gathered of each element of a tensor: its square, its size, or the
    // largest size.
    enum class NormTerm : uint8_t { square, size, largest };

    constexpr size_t kMostTensors = 72;  // a command's block has room for

    // Element k of `out`, dense: the term of all elements of inputs[k], none empty and
    // all of one type.
    inline void plan_tensors(
        NormTerm term,
        const std::vector<View>& inputs,
        const View& out,
        const Card& card,
        std::vector<Command>& commands
    ) {
        Command command;
        std::vector<FoldTensor> tensors;
        uint32_t pages = 0;
        for (const View& input : inputs) {
            Store store = input.store;
            const int64_t height = store.height(), width = store.width();
            // a matrix whose edges the table cannot say is laid out anew, dense
            const bool far = (
                store.tiles && (width % 32 || height % 32) &&
                (width > 2047 * 32 || height > 2047 * 32)
            );
            if (!covers(input) || far) {
                store = {0, input.store.type, false, input.sizes};
                store.address = scratch_of(store, card);
                plan_move(input.sizes, input, View::whole(store), card, commands);
            }
            FoldTensor tensor{};
            tensor.address = store.address;
            tensor.start = pages;
            if (!store.tiles) {
                tensor.high = (store.count() - 1) % kPageItems;
            } else {
                const bool whole = width % 32 == 0 && height % 32 == 0;
                tensor.wide = whole ? 1 : parts_of(width, 32);
                tensor.high = whole ? 1 : parts_of(height, 32);
                tensor.lines = (height - 1) % 32;
                tensor.lanes = (width - 1) % 32;
            }
            tensors.push_back(tensor);
            command.reads.push_back(store.address);
            pages += pages_of(store);
        }
        tensors.push_back({0, pages, 0, 0, 0, 0});

        const uint8_t type = inputs.at(0).store.type;
        const Store place{
            tensors[0].address, type, false, {int64_t(pages), int64_t(kPageItems)}
        };
        Steps steps;
        steps.read(0, View::whole(place));
        steps.step(term == NormTerm::square ? Op::mul : Op::abs, 0, 0, 0);
        const Program program = steps.give(0);
        const Lowering lowered(program, place, {}, {}, {type}, {kFp32});
        FoldHead head{};
        head.op = term == NormTerm::largest ? kFoldMost : kFoldAdd;
        head.key = term == NormTerm::largest ? kFloatMost : kPlain;
        head.shape = kTensors;
        head.value = lowered.from[0];
        head.groups = inputs.size();
        head.pages = 1;
        head.bundle = head.groups > 1 ? 32 : 1;
        head.values = head.bundle;
        head.lines = parts_of(inputs.size(), 32);
        head.homes[0] = {kLines, 1, 1};
        const float one = 1;
        std::memcpy(&head.scale, &one, 4);

        const std::vector<MapOutput> results{{out.store.address, 0, kFp32, kValue, 0}};
        Feed feed(
            place.shape, {View::whole(place)}, View::whole(place), 0, card, commands
        );
        append_program(
            command,
            place,
            feed,
            results,
            lowered,
            kFoldBatchBytes,
            kFoldLine,
            0,
            kFoldLine
        );
        command.block.resize((command.block.size() + 3) / 4 * 4);
        append(command.block, &head, 1);
        append(command.block, tensors.data(), tensors.size());
        command.kernel = Kernel::reduce;
        command.cores = std::min(card.cores, pages);
        const FoldShares shares(head, command.cores, tensors.data());
        for (uint32_t rank = 1; rank < command.cores; ++rank) {
            const uint32_t first = shares.first(rank);
            command.exclusive |= shares.start_of(shares.bundle_of(first)) != first;
        }
        commands.push_back(std::move(command));
    }

}  // namespace nn::plan
