// Plans a scan: the lines in dense rows, a core for a range of the result's pages;
// where a line is longer than that, first what each core's range comes to.
#pragma once

#include <algorithm>

#include "../scan/scan.h"
#include "scan_tiles.hpp"
#include "scatter.hpp"

namespace nn::plan {

    inline void plan_scan(
        ScanOp op,
        const View& in,
        size_t dim,
        const View& out,
        const View* places,
        const Card& card,
        std::vector<Command>& commands
    );

    // A scan along a dim before the last, whose lines lie apart: everything behind the
    // dim as one row of a matrix in tiles, which a scan goes down as it lies or a move
    // by blocks turns. false: it is so already, or few or short lines.
    inline bool scan_by_columns(
        ScanOp op,
        const View& in,
        size_t dim,
        const View& out,
        const View* places,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const size_t rank = in.sizes.size();
        if (
            dim + 1 == rank || in.sizes[dim] < 8 ||
            (dim + 2 == rank && whole_tiles(in))
        ) {
            return false;
        }
        std::vector<int64_t> sizes{1, in.sizes[dim], 1};
        for (size_t i = 0; i < rank; ++i) {
            sizes[0] *= i < dim ? in.sizes[i] : 1;
            sizes[2] *= i > dim ? in.sizes[i] : 1;
        }
        if (sizes[2] < 16) {
            return false;
        }
        // the three dims over dense rows: the view's own, or a storage for them
        const auto rows_of = [&](const View& view, bool& own) {
            const int64_t first = dense_from(view);
            own = !view.store.tiles && first >= 0;
            Store store{0, view.store.type, false, sizes};
            if (!own) {
                store.address = scratch_of(store, card);
                return View::whole(store);
            }
            View rows = View::whole(store);
            rows.store = view.store;
            rows.offset = first;
            return rows;
        };
        const auto in_tiles = [&](const View& view) {
            Store store{0, view.store.type, true, sizes};
            store.address = scratch_of(store, card);
            return View::whole(store);
        };
        const auto shaped = [&](View rows) {  // the same with the call's dims
            rows.store.shape = in.sizes;
            return View::whole(rows.store);
        };
        bool own = false;
        const View source = rows_of(in, own);
        if (!own) {
            plan_move(in.sizes, in, shaped(source), card, commands);
        }
        const View x = in_tiles(in), y = in_tiles(out);
        plan_move(sizes, source, x, card, commands);
        const View at = places ? in_tiles(*places) : y;
        plan_scan(op, x, 1, y, places ? &at : nullptr, card, commands);
        const auto back = [&](const View& made, const View& to) {
            const View rows = rows_of(to, own);
            plan_move(sizes, made, rows, card, commands);
            if (!own) {
                plan_move(to.sizes, shaped(rows), to, card, commands);
            }
        };
        back(y, out);
        if (places) {
            back(at, *places);
        }
        return true;
    }

    // The running `op` of `in` along `dim` into `out`; `places`: where a most or least
    // was met last, or null.
    inline void plan_scan(
        ScanOp op,
        const View& in,
        size_t dim,
        const View& out,
        const View* places,
        const Card& card,
        std::vector<Command>& commands
    ) {
        if (scan_by_columns(op, in, dim, out, places, card, commands)) {
            return;
        }
        const View from = last_of(in, dim);
        Scan call{};
        call.count = out.store.count();
        if (call.count == 0 || plan_scan_tiles(op, in, dim, out, card, commands)) {
            return;
        }
        call.op = op;
        call.type = in.store.type;
        call.made = out.store.type;
        call.n = from.sizes.back();
        call.pages = (call.count + kPageItems - 1) / kPageItems;
        std::tie(call.source, call.first) = in_rows(from, card, commands);
        std::vector<std::pair<View, View>> after;
        call.values = made_in_rows(last_of(out, dim), card, after);
        call.places = places ? made_in_rows(last_of(*places, dim), card, after) : 0;
        Command command;
        command.kernel = Kernel::scan;
        command.cores = std::min({card.cores, call.pages, kMostStates});
        const auto send = [&](std::vector<uint32_t> writes) {
            command.writes = std::move(writes);
            command.block = bytes_of(call);
            commands.push_back(command);
        };
        command.reads = {call.source};
        if (command.cores > 1 && call.n > call.pages / command.cores * kPageItems) {
            call.states = card.scratch(command.cores, sizeof(Running));
            call.totals = 1;
            send({call.states});
            call.totals = 0;
            command.reads.push_back(call.states);
        }
        send(
            places ? std::vector<uint32_t>{call.values, call.places}
                   : std::vector<uint32_t>{call.values}
        );
        for (const auto& [rows, to] : after) {
            plan_move(to.sizes, rows, to, card, commands);
        }
    }

}  // namespace nn::plan
