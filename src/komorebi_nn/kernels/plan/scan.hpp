// Plans a scan: the lines in dense rows, a core for a range of the result's pages;
// where a line is longer than that, first what each core's range comes to.
#pragma once

#include <algorithm>

#include "../scan/scan.h"
#include "scan_tiles.hpp"
#include "scatter.hpp"

namespace nn::plan {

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
