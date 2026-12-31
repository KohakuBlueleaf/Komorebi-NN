// Plans the change of a storage to block floats, or back.
#pragma once

#include <algorithm>

#include "../recode/recode.h"
#include "move.hpp"

namespace nn::plan {

    // `in` and `out` are of one shape, one of them in block floats, whose pages are
    // tiles; the other's are by a copy where it lies in rows.
    inline void plan_recode(
        const Store& in,
        const Store& out,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const int64_t pages = pages_of(in.tiles ? in : out);
        if (pages == 0) {
            return;
        }
        const auto in_tiles = [&](Store store) {
            if (!store.tiles) {
                store.tiles = true;
                store.address = scratch_of(store, card);
            }
            return store;
        };
        const Store from = in_tiles(in), to = in_tiles(out);
        if (!in.tiles) {
            plan_move(in.shape, View::whole(in), View::whole(from), card, commands);
        }
        Recode call{};
        call.source = from.address;
        call.result = to.address;
        call.pages = pages;
        call.width = from.width();
        call.height = from.height();
        call.from = from.type;
        call.to = to.type;
        Command command;
        command.kernel = Kernel::recode;
        command.cores = std::min<int64_t>(pages, card.cores);
        command.reads = {call.source};
        command.writes = {call.result};
        command.block = bytes_of(call);
        commands.push_back(std::move(command));
        if (!out.tiles) {
            plan_move(out.shape, View::whole(to), View::whole(out), card, commands);
        }
    }

}  // namespace nn::plan
