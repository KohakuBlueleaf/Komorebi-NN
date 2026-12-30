// Plans a running sum or product over tiles as they lie: a core for each line of tiles
// or for several (scan/tiles.h).
#pragma once

#include <algorithm>

#include "../scan/scan.h"
#include "../scan/tiles.h"
#include "plan.hpp"

namespace nn::plan {

    // Whether the elements of a view are its storage's tiles, all of them in order.
    inline bool whole_tiles(const View& view) {
        const size_t rank = view.sizes.size();
        return (
            view.store.tiles && rank >= 2 && in_order(view) &&
            view.sizes[rank - 1] == view.store.width() &&
            view.sizes[rank - 2] == view.store.height()
        );
    }

    // Whether `scan_tiles` is the way for it, and then its command. A long line keeps
    // one core busy, where `plan_scan` deals it over all.
    inline bool plan_scan_tiles(
        ScanOp op,
        const View& in,
        size_t dim,
        const View& out,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const auto real = [](uint8_t type) {
            return type == kBf16 || type == kFp32;
        };
        const size_t rank = in.sizes.size();
        if (
            (op != kRunSum && op != kRunProduct) || !whole_tiles(in) ||
            !whole_tiles(out) || dim + 2 < rank || !real(in.store.type) ||
            !real(out.store.type)
        ) {
            return false;
        }
        const Side side = side_of(in.store);
        const uint32_t tall = side.matrix / side.wide;
        TileScan p{};
        p.x = in.store.address;
        p.y = out.store.address;
        p.from = in.store.type;
        p.to = out.store.type;
        p.product = op == kRunProduct;
        p.across = dim + 1 == rank;
        p.length = p.across ? side.wide : tall;
        p.lines = side.pages / p.length;
        p.step = p.across ? 1 : side.wide;
        p.inner = p.across ? tall : side.wide;
        p.inner_step = p.across ? side.wide : 1;
        p.matrix = side.matrix;

        // as few cores as the largest share allows: those with a line more would end
        // alone
        const uint32_t each = (p.lines - 1) / card.cores + 1;
        const uint32_t cores = (p.lines - 1) / each + 1;
        // both ways in us, as measured
        const bool wide = p.from == kFp32 || p.to == kFp32;
        const double tile = p.across ? (wide ? 0.46 : 0.32) : 0.29;
        if (4 + tile * each * p.length > 50 + 0.2 * side.pages) {
            return false;
        }
        Command command;
        command.kernel = Kernel::scan_tiles;
        command.cores = cores;
        command.reads = {p.x};
        command.writes = {p.y};
        command.block = bytes_of(p);
        commands.push_back(std::move(command));
        return true;
    }

}  // namespace nn::plan
