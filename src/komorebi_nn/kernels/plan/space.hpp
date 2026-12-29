// The pages in which a reduction can take its values, how they gather into the result's
// lines, and where an output takes those (reduce/fold_abi.h).
#pragma once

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
        Space& space,
        const std::vector<PageCost>& inputs,
        double bytes,
        bool variance,
        int64_t cores
    ) {
        // measured, in the time a core gathers a page of kEach: a page of a line or
        // less; the bytes all cores read; that there are parts, a line of theirs
        // joined, a core that sends one waited for
        constexpr double kFew = 0.55, kMemory = 300 * 1024;
        constexpr double kJoins = 3.5, kJoined = 1.25, kSender = 0.2;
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
        const double spared = space.shape == kEach ? 0 : 1 - kFew;
        const int64_t unit = space.bundle * space.pages;
        // Pages of one phase are gathered, then a CPU folds them by their steps.
        const auto phases_of = [&](int64_t share) {
            if (!periodic(space.shape)) {
                return 0.0;
            }
            const double step = space.period.step;
            const double folds = (
                std::max(std::min<double>(space.period.phases, share), share / 16.0)
            );
            const double fold = variance ? 10 : 0.7;
            return (
                folds * (fold + 0.25 * std::max(kPageItems / step, 1.0)) +
                step / kPageItems * (variance ? 27 : 3)
            );
        };
        const auto weigh = [&](bool whole, int64_t some) {
            const int64_t units = whole ? parts_of(pages, unit) : pages;
            some = std::min(some, units);
            const int64_t share = parts_of(units, some) * (whole ? unit : 1);
            const int64_t senders = std::min(some, parts_of(unit, share) + 1);
            const int64_t lines = parts_of(space.values, 32);
            const double read = cost_of(inputs, double(share)) + phases_of(share);
            const double joined = (
                whole ? 0 : kJoins + kJoined * lines + kSender * senders
            );
            const double time = (
                std::max(read - share * spared, pages * bytes / kMemory) + read / 4 +
                joined
            );
            if (time < least) {
                least = time;
                space.cores = some;
                space.whole = whole;
            }
            space.cost = std::min(space.cost, read + joined);
        };
        weigh(true, cores);
        weigh(false, cores);
        // fewer cores send fewer parts
        for (int64_t some = 64; some > 1; some /= 2) {
            if (some < std::min(cores, pages)) {
                weigh(false, some);
            }
        }
    }

    // The results' lines as elements of a storage: rows of whole lines.
    inline View lines_of(const Axes& axes, const Space& space) {
        if (space.result.store.tiles) {
            return space.result;
        }
        const int64_t width = space.width == 0 ? axes.out : space.width;
        const int64_t rows = axes.out / width;
        const int64_t wide = rows == 1 ? width : parts_of(width, 32) * 32;
        View lines = View::whole({0, 0, false, axes.kept()});
        lines.store.shape = {rows * wide};
        int64_t step = wide;
        for (size_t i = lines.sizes.size(); rows != 1 && i-- > 1;) {
            lines.strides[i - 1] = step;
            step *= lines.sizes[i - 1];
        }
        return lines;
    }

    // An output without its reduced sizes of 1, if it has them.
    inline View without(View output, const Axes& axes) {
        if (output.sizes.size() != axes.sizes.size()) {
            return output;
        }
        std::vector<int64_t> strides;
        for (size_t i = 0; i < axes.sizes.size(); ++i) {
            if (!axes.reduced[i]) {
                strides.push_back(output.strides[i]);
            }
        }
        output.sizes = axes.kept();
        output.strides = strides;
        return output;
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

}  // namespace nn::plan
