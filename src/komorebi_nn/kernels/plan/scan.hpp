// Plans a scan: the lines in dense rows, a core for a range of the result's pages;
// where a line is longer than that, first what each core's range comes to.
#pragma once

#include <algorithm>

#include "../scan/scan.h"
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
        if (call.count == 0) {
            return;
        }
        call.op = op;
        call.type = in.store.type;
        call.made = out.store.type;
        call.n = from.sizes.back();
        call.pages = (call.count + kPageItems - 1) / kPageItems;
        std::tie(call.source, call.first) = in_rows(from, card, commands);
        // written where they belong when that is rows in this order
        std::vector<std::pair<View, View>> after;
        const auto made = [&](const View& target) {
            const View to = last_of(target, dim);
            if (dense_from(to) == 0) {
                return to.store.address;
            }
            Store rows{0, to.store.type, false, to.sizes};
            rows.address = scratch_of(rows, card);
            after.push_back({View::whole(rows), to});
            return rows.address;
        };
        call.values = made(out);
        call.places = places ? made(*places) : 0;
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
