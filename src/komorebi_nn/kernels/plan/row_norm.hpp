// Plans a normalisation over the last dimension as one command (norm/row_norm.h), where
// its tile rows are whole pages, fit L1, and are enough to busy the cores.
#pragma once

#include "../common/place.h"
#include "../norm/row_norm.h"
#include "move.hpp"

namespace nn::plan {

    // The first page of a dense value a column, the same for all rows; -1: not so.
    inline int64_t affine_page(const View& view) {
        const size_t last = view.sizes.size() - 1;
        for (size_t i = 0; i < last; ++i) {
            if (view.sizes[i] != 1 && view.strides[i] != 0) {
                return -1;
            }
        }
        const uint8_t type = view.store.type;
        const bool fits = (
            !view.store.tiles && view.strides[last] == 1 &&
            view.offset % kPageItems == 0 && (type == kBf16 || type == kFp32)
        );
        return fits ? view.offset / kPageItems : -1;
    }

    // Dense values a column for each `each` tile rows of x, or for all (0), as the
    // kernel finds them: from element `first` on, `step` to the next; false: they lie
    // otherwise.
    inline bool lines_of(
        const View& view, const View& x, uint32_t& first, uint32_t& step, uint32_t& each
    ) {
        const size_t last = view.sizes.size() - 1;
        const uint8_t type = view.store.type;
        if (
            view.store.tiles || view.sizes[last] != x.sizes[last] ||
            view.strides[last] != 1 || view.offset % 32 != 0 ||
            (type != kBf16 && type != kFp32) ||
            (last > 0 && view.sizes[last - 1] != 1 && view.strides[last - 1] != 0)
        ) {
            return false;
        }
        const int64_t high = last > 0 ? (x.sizes[last - 1] + 31) / 32 : 1;
        int64_t rows = high, lines = 1, next = 0;
        for (size_t i = last - (last > 0); i-- > 0;) {
            if (x.sizes[i] == 1) {
                continue;
            }
            const bool same = view.sizes[i] == 1 || view.strides[i] == 0;
            if (same && lines == 1) {
                rows *= x.sizes[i];
            } else if (lines == 1 || view.strides[i] == next * lines) {
                next = lines == 1 ? view.strides[i] : next;
                lines *= x.sizes[i];
            } else {
                return false;
            }
        }
        first = view.offset;
        step = next;
        each = lines == 1 ? 0 : rows;
        return next % 32 == 0;
    }

    // Whether x and y are one dense row, as a tensor [.., 1, W] lies, whose places it
    // gives `p`. y ends a storage or a tile: what follows its elements is written too.
    inline bool one_dense_row(const View& x, const View& y, RowNorm& p) {
        const size_t last = x.sizes.size() - 1;
        const int64_t width = x.sizes[last];
        const auto lies = [&](const View& view) {
            return (
                !view.store.tiles && view.strides[last] == 1 && view.offset % 32 == 0
            );
        };
        if (std::any_of(
            x.sizes.begin(),
            x.sizes.end() - 1,
            [](int64_t n) {
                return n != 1;
            }
        ) ||
            !lies(x) || !lies(y) ||
            (width % 32 != 0 && y.offset + width != y.store.count())) {
            return false;
        }
        p.dense = 1;
        p.bands = 1;
        p.x_page = x.offset;
        p.y_page = y.offset;
        p.wide = (width + 31) / 32;
        p.rows = 1;
        return true;
    }

    // Where the tile rows of a view [.., rows, heads, W] lie that is a part of longer
    // lines, heads side by side: those of one tile row of the storage, then the next.
    struct Heads {
        int64_t first, next;   // the first one's page, and from one to the next
        int64_t beside, skip;  // of a line, and the pages more to the next line's
        int64_t rows;          // tile rows of all
        int64_t high;          // rows of a matrix
        size_t down;           // the dimension that goes through these
    };

    inline std::optional<Heads> heads_in(const View& view) {
        const Store& store = view.store;
        const size_t rank = view.sizes.size();
        const int64_t width = store.width(), height = store.height();
        const int64_t wide = view.sizes[rank - 1];
        if (
            rank < 3 || !store.tiles || wide % 32 != 0 || view.strides[rank - 1] != 1 ||
            store.count() == 0
        ) {
            return std::nullopt;
        }
        const Side side = side_of(store);
        const int64_t column = view.offset % width;
        const int64_t row = view.offset / width % height;
        const bool tall = height % 32 == 0;  // tile rows go on in the next matrix
        size_t d = rank - 1;
        const auto next = [&] {  // the next dimension outwards of more than one
            while (d > 0 && view.sizes[d - 1] == 1) {
                --d;
            }
            return d > 0;
        };
        int64_t beside = 1, step = wide;
        for (; next() && view.strides[d - 1] < width; --d) {
            const int64_t size = view.sizes[d - 1], own = view.strides[d - 1];
            if (own <= 0 || (beside != 1 && own != step * beside)) {
                return std::nullopt;
            }
            step = beside == 1 ? own : step;
            beside *= size;
        }
        if (!next() || view.strides[d - 1] != width) {
            return std::nullopt;
        }
        const size_t down = d - 1;
        const int64_t high = view.sizes[down];
        if (
            column % 32 != 0 || row % 32 != 0 || step % 32 != 0 ||
            column + step * (beside - 1) + wide > width ||
            (!tall && row + high > height)
        ) {
            return std::nullopt;
        }
        int64_t lines = (high + 31) / 32;
        for (--d; next(); --d) {
            const int64_t rows = view.strides[d - 1] / width;
            const int64_t unit = tall ? 32 : height;
            if (
                view.strides[d - 1] % width != 0 || rows % unit != 0 ||
                rows / unit * (tall ? 1 : side.matrix / side.wide) != lines
            ) {
                return std::nullopt;
            }
            lines *= view.sizes[d - 1];
        }
        return Heads{
            view.offset / (width * height) * side.matrix + row / 32 * side.wide +
                column / 32,
            step / 32,
            beside,
            side.wide - beside * step / 32,
            lines * beside,
            high,
            down
        };
    }

    // The same of x, where y is a storage of its heads alone, side by side too.
    inline std::optional<Heads> heads_as(const View& x, const View& y) {
        const std::optional<Heads> from = heads_in(x), to = heads_in(y);
        const bool alike = (
            from && to && x.sizes == y.sizes && from->beside == to->beside &&
            from->rows == to->rows && from->down == to->down && to->skip == 0 &&
            to->next * 32 == y.sizes.back() && in_order(y)
        );
        return alike ? from : std::nullopt;
    }

    // A value a row of such heads as the kernel makes them, 32 of a tile row side by
    // side, and `view` [.., rows, heads, 1] of the same: the whole tile rows', and
    // those of the last one that ends early.
    inline std::vector<std::pair<View, View>> lines_of_heads(
        const Heads& heads, const View& view, const Card& card
    ) {
        const size_t rank = view.sizes.size(), down = heads.down;
        View made{{0, kFp32, false, {heads.rows * 32}}, {}, {}, 0};
        made.store.address = scratch_of(made.store, card);
        const int64_t whole = heads.high / 32, rest = heads.high % 32;
        std::vector<std::pair<View, View>> parts;
        for (const bool last : {false, true}) {
            if ((last ? rest : whole) == 0) {
                continue;
            }
            View from = made, to{view.store, {}, {}, view.offset};
            int64_t step = 32;  // of `from`, the innermost dimension first
            const auto add = [&](int64_t size, int64_t in, int64_t out) {
                from.sizes.insert(from.sizes.begin(), size);
                from.strides.insert(from.strides.begin(), in);
                to.sizes.insert(to.sizes.begin(), size);
                to.strides.insert(to.strides.begin(), out);
            };
            for (size_t d = rank - 1; d-- > 0;) {
                if (d != down) {
                    add(view.sizes[d], step, view.strides[d]);
                    step *= view.sizes[d];
                    continue;
                }
                const int64_t row = view.strides[d];
                add(last ? rest : 32, 1, row);
                add(last ? 1 : whole, step, 32 * row);
                from.offset += last ? whole * step : 0;
                to.offset += last ? whole * 32 * row : 0;
                step *= whole + (rest != 0);
            }
            parts.push_back({from, to});
        }
        return parts;
    }

    // Whether x and y, of one type or y in bf16, are rows of tiles, heads side by side
    // among them, or one dense row, whose places it gives `p`.
    inline bool rows_of_tiles(const View& x, const View& y, RowNorm& p) {
        const uint8_t type = x.store.type;
        const size_t rank = x.sizes.size();
        if (
            rank < 2 || (y.store.type != type && y.store.type != kBf16) ||
            (type != kBf16 && type != kFp32)
        ) {
            return false;
        }
        p.x = x.store.address;
        p.y = y.store.address;
        p.type = type;
        p.y_type = y.store.type;
        p.width = x.sizes[rank - 1];
        p.parts = 1;
        p.x_beside = UINT32_MAX;
        bool found = one_dense_row(x, y, p);
        if (!found && x.store.tiles && y.store.tiles) {
            const View place = View::whole({0, type, true, x.sizes});
            const int64_t x_page = pages_from(x, place, false);
            const int64_t y_page = pages_from(y, place, true);
            const Side side = side_of(place.store);
            p.x_page = x_page;
            p.y_page = y_page;
            p.wide = side.wide;
            p.rows = side.pages / side.wide;
            const int64_t high = x.sizes[rank - 2];
            p.bands = high <= 32 ? (high + 3) / 4 : 8;
            found = x_page >= 0 && y_page >= 0;
        }
        p.x_next = p.wide;
        const std::optional<Heads> heads = found ? std::nullopt : heads_as(x, y);
        if (heads) {
            p.x_page = heads->first;
            p.y_page = 0;
            p.x_next = heads->next;
            p.x_beside = heads->beside;
            p.x_skip = heads->skip;
            p.wide = p.width / 32;
            p.rows = heads->rows;
            p.bands = heads->high <= 32 ? (heads->high + 3) / 4 : 8;
            found = true;
        }
        p.end = p.wide;
        return found;
    }

    // The places in the arena, `page` bytes of them at at_page; whether a row fits.
    inline bool lay_rows(RowNorm& p, uint64_t page, uint32_t arena) {
        uint32_t at = kNormHeadBytes;
        const auto room = [&](uint32_t& place, uint64_t bytes) {
            place = at;
            at += std::min<uint64_t>((bytes + 63) / 64 * 64, arena);
        };
        room(p.at_slots, uint64_t(kMostHeld) * p.writes() * 64);
        room(p.at_lines, kMostHeld * 256);
        room(p.at_page, page);
        room(p.at_sums, p.parts > 1 ? 2 * 4096 : 0);
        room(p.at_pivot, p.shares_pivot() ? p.page_bytes() : 0);
        room(
            p.at_affine,
            p.scaled() ? uint64_t(p.each != 0 ? kMostHeld : 1) * p.affine_bytes() : 0
        );
        p.at_rows = at;
        p.ahead = 2;  // batches: with 8 the last core has its tiles 3 us later
        const uint64_t row = p.row_bytes();
        if (at + row > arena) {
            return false;
        }
        p.held = std::min<uint64_t>((arena - at) / row, kMostHeld);
        return true;
    }

    // Deals each row over the cores that make it soonest. In us: `tile` of the longest
    // share; what a row's cores tell one another; what many cores at DRAM at once take
    // longer, more so where all read the same `values`, a weight and a bias; never less
    // than DRAM takes for x and y. Fitted to calls in a row and alone: a layer norm or
    // a softmax of 1 to 1,024 rows of 256 to 4,096 columns is at most 0.3 us from its
    // best cut. A core that has no row takes the others' turn at the bank that the
    // block lies in: `cores` are those that have.
    inline void share_rows(RowNorm& p, double tile, uint32_t values, const Card& card) {
        constexpr double kTells = 1.2, kEach = 0.1;   // a row's cores, and each
        constexpr double kCrowd = 0.055, kFree = 32;  // each core above so many
        constexpr double kValues = 0.16, kMost = 96;  // the same for a weight or bias
        const double moved = double(p.rows) * p.wide * (p.page_bytes() + p.y_bytes());
        const auto share = [&](uint32_t parts) {
            RowNorm now = p;
            now.parts = parts;
            return std::max(now.tiles_of(0).count, now.tiles_of(parts - 1).count);
        };
        const auto time = [&](uint32_t parts) {
            const double cores = std::min(p.rows * parts, card.cores);
            const double tells = parts == 1 ? 0 : kTells + kEach * parts;
            const double crowd = (
                kCrowd * std::max(0.0, cores - kFree) +
                kValues * values * std::max(0.0, cores - kMost)
            );
            return std::max(tile * share(parts) + tells + crowd, moved / 585e3);
        };
        const uint32_t most = std::min({p.fours(), card.cores / p.rows, kMostTogether});
        double least = time(1) - 0.5;  // cores that wait for one another must gain that
        for (uint32_t parts = 2; parts <= most; ++parts) {
            if (time(parts) < least) {
                least = time(parts);
                p.parts = parts;
            }
        }
        p.end = share(p.parts);  // of any core, until it knows which it is
    }

    // Tiles of the core that has most of them, and an even share of them.
    inline std::pair<double, double> shares_of(const RowNorm& p, const Card& card) {
        return {
            double((p.rows * p.parts + card.cores - 1) / card.cores) * p.end,
            double(p.rows) * p.wide / card.cores
        };
    }

    // What a tile of a softmax takes a core, in us: bf16; its logarithm, or fp32.
    constexpr double kShortTile = 0.9, kExactTile = 1.3;

    // Whether it planned a softmax of x over its last dimension, or its logarithm.
    inline bool plan_softmax_rows(
        const View& x,
        bool log,
        const View& y,
        const Card& card,
        std::vector<Command>& commands
    ) {
        RowNorm p{};
        if (!rows_of_tiles(x, y, p) || p.y_type != p.type) {
            return false;
        }
        p.flags = log ? kLogarithm : 0;
        const double each = log || p.type != kBf16 ? kExactTile : kShortTile;
        share_rows(p, each, 0, card);
        // few long rows are quicker as reductions and maps on all cores, 60 us and 7 a
        // page of an even share, 5 of a logarithm
        const auto [most, even] = shares_of(p, card);
        if (
            each * most > 60 + (log ? 5 : 7) * even ||
            !lay_rows(p, log ? 0 : uint64_t(p.end) * 4096, card.arena)
        ) {
            return false;
        }
        Command command;
        command.kernel = Kernel::softmax;
        command.cores = std::min(card.cores, p.rows * p.parts);
        command.exclusive = p.parts > 1;  // its cores write to one another
        command.reads = {p.x};
        command.writes = {p.y};
        append(command.block, &p, 1);
        commands.push_back(std::move(command));
        return true;
    }

    // Whether it planned the gradient of a softmax over the last dimension, or of its
    // logarithm, from the gradient g of its result y.
    inline bool plan_softmax_grad_rows(
        const View& g,
        const View& y,
        bool log,
        const View& dx,
        const Card& card,
        std::vector<Command>& commands
    ) {
        RowNorm p{}, other{};
        if (
            !rows_of_tiles(g, dx, p) || !rows_of_tiles(y, dx, other) || p.dense ||
            p.y_type != p.type || other.y_type != other.type || p.x_skip != 0 ||
            other.x_skip != 0 || p.x_next != p.wide || other.x_next != p.wide
        ) {
            return false;
        }
        p.with = other.x;
        p.with_page = other.x_page;
        p.flags = kPaired | (log ? kLogarithm : 0);
        // else 45 us and 6 a page of an even share, 4 of a logarithm
        const auto [most, even] = shares_of(p, card);
        if (
            kShortTile * most > 45 + (log ? 4 : 6) * even || !lay_rows(p, 0, card.arena)
        ) {
            return false;
        }
        Command command;
        command.kernel = Kernel::softmax_backward;
        command.cores = card.cores;
        command.reads = {p.x, p.with};
        command.writes = {p.y};
        append(command.block, &p, 1);
        commands.push_back(std::move(command));
        return true;
    }

    // Whether it planned y = (x - mean) rstd weight + bias over the last dimension;
    // with `ones` the weight is 1 and what is given.
    inline bool plan_rows(
        const View& x,
        const View* weight,
        const View* bias,
        bool ones,
        bool centred,
        double eps,
        const View& y,
        const View* mean,
        const View* rstd,
        const Card& card,
        std::vector<Command>& commands
    ) {
        RowNorm p{};
        if (!rows_of_tiles(x, y, p) || p.width < 32) {
            return false;
        }
        uint32_t of_weight = 0, of_bias = 0;  // `each`
        if (weight != nullptr) {
            if (!lines_of(*weight, x, p.weight_first, p.weight_step, of_weight)) {
                return false;
            }
            p.weight = weight->store.address;
            p.weight_type = weight->store.type;
            p.flags |= kWeighted | (ones ? kOnes : 0);
        }
        if (bias != nullptr) {
            if (!lines_of(*bias, x, p.bias_first, p.bias_step, of_bias)) {
                return false;
            }
            p.bias = bias->store.address;
            p.bias_type = bias->store.type;
            p.flags |= kBiased;
        }
        p.each = std::max(of_weight, of_bias);
        if (std::min(of_weight, of_bias) != 0 && of_weight != of_bias) {
            return false;
        }
        const std::optional<Heads> heads = (
            p.x_beside != UINT32_MAX ? heads_in(x) : std::nullopt
        );
        if (heads && p.each != 0) {
            return false;  // its rows are no matrix' rows
        }
        const float over = 1.0 / double(p.width), least = eps;
        std::memcpy(&p.over, &over, 4);
        std::memcpy(&p.eps, &least, 4);
        // 10 us and 0.46 a page of a core's: few long rows are quicker as reductions
        // and maps on all cores, 83 us and 2.8 a page of an even share
        const uint32_t values = (weight != nullptr) + (bias != nullptr);
        share_rows(p, 0.45, values, card);
        const auto [most, even] = shares_of(p, card);
        if (0.46 * most > 73 + 2.8 * even) {
            return false;
        }
        p.flags |= (
            (centred ? kCentred : 0) | (mean != nullptr ? kKeepMean : 0) |
            (rstd != nullptr ? kKeepRstd : 0)
        );
        if (!lay_rows(p, 4096, card.arena)) {
            return false;
        }

        // statistics a tile row at a time: where they lie so already, there
        std::vector<std::pair<View, View>> after;
        const auto kept = [&](const View* view, uint32_t& address) {
            if (view == nullptr) {
                return;
            }
            if (heads) {
                const auto parts = lines_of_heads(*heads, *view, card);
                address = parts[0].first.store.address;
                after.insert(after.end(), parts.begin(), parts.end());
                return;
            }
            const View made = in_lines(*view, card);
            address = made.store.address;
            if (address != view->store.address) {
                after.push_back({made, *view});
            }
        };
        kept(mean, p.mean);
        kept(rstd, p.rstd);
        Command command;
        command.kernel = Kernel::normalize;
        // which has which rows: RowNorm::rows_of; a core that has none only takes the
        // others' turn at the DRAM bank that the block lies in
        command.cores = std::min(card.cores, p.rows * p.parts);
        command.exclusive = p.parts > 1;  // its cores write to one another
        command.reads = {p.x};
        if (weight != nullptr) {
            command.reads.push_back(p.weight);
        }
        if (bias != nullptr) {
            command.reads.push_back(p.bias);
        }
        command.writes = {p.y};
        if (rstd != nullptr) {
            command.writes.push_back(p.rstd);
        }
        if (mean != nullptr) {
            command.writes.push_back(p.mean);
        }
        append(command.block, &p, 1);
        commands.push_back(std::move(command));
        for (const auto& [made, view] : after) {
            plan_move(view.sizes, made, view, card, commands);
        }
        return true;
    }

}  // namespace nn::plan
