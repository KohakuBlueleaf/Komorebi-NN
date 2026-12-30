// Plans a topk of bf16 tiles as they lie: a core for each line of tiles or for several
// (sort/best_tiles.h).
#pragma once

#include <algorithm>
#include <utility>

#include "../sort/best_tiles.h"
#include "plan.hpp"
#include "scan_tiles.hpp"
#include "scatter.hpp"

namespace nn::plan {

    // Whether `topk_tiles` is the way for the best `values.sizes.back()` of each row,
    // and then its commands. A line is one core's, where `plan_sort` deals it over all.
    inline bool plan_topk_tiles(
        const View& in,
        bool largest,
        const View& values,
        const View& places,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const int64_t n = in.sizes.back(), k = values.sizes.back();
        if (
            in.store.type != kBf16 || values.store.type != kBf16 ||
            places.store.type != kI32 || k > kBestMost || k == n || n > kBestWide ||
            !whole_tiles(in)
        ) {
            return false;
        }
        const Side side = side_of(in.store);
        // the rows of the results are numbered over all matrices
        if (side.pages != side.matrix && in.store.height() % 32 != 0) {
            return false;
        }
        TileBests p{};
        p.x = in.store.address;
        p.length = side.wide;
        p.lines = side.pages / side.wide;
        p.rows = in.store.count() / n;
        p.n = n;
        p.k = k;
        p.largest = largest;
        p.held = (
            std::min<uint32_t>(
                kBestHeld, (kArenaLeast - kBestDataAt) / best_line_bytes(p.length)
            )
        );
        // as few cores as the largest share allows: those with a line more would end
        // alone
        const uint32_t each = (p.lines - 1) / card.cores + 1;
        // both ways in us, as measured
        const bool two = p.made_wide() == 2;
        const double tiles = 8 + each * (2 + (two ? 1.24 : 0.8) * p.length);
        if (tiles > 57 + (two ? 15 : 0) + 8e-4 * p.rows * n) {
            return false;
        }
        std::vector<std::pair<View, View>> after;
        p.tiled = whole_tiles(values);
        p.values = p.tiled ? values.store.address : made_in_rows(values, card, after);
        p.places = made_in_rows(places, card, after);
        Command command;
        command.kernel = Kernel::topk_tiles;
        command.cores = (p.lines - 1) / each + 1;
        command.reads = {p.x};
        command.writes = {p.values, p.places};
        command.block = bytes_of(p);
        commands.push_back(std::move(command));
        for (const auto& [from, to] : after) {
            plan_move(to.sizes, from, to, card, commands);
        }
        return true;
    }

}  // namespace nn::plan
