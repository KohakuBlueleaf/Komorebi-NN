// Plans a nonzero: the counts of the source's pages; when the host knows their sum and
// has made the result, the places.
#pragma once

#include <algorithm>

#include "../nonzero/nonzero.h"
#include "scatter.hpp"

namespace nn::plan {

    // The counts of a source of `elements`, as many as whole tasks of them hold.
    inline int64_t counts_of(int64_t elements) {
        const int64_t some = int64_t(kCountedPages) * kPageItems;
        return (elements + some - 1) / some * kCountedPages;
    }

    // `places` null: the counts alone, one a page; else the places of the elements of
    // `in` that are not 0, in dense rows, with the counts made before.
    inline void plan_nonzero(
        const View& in,
        const Store& counts,
        const Store* places,
        const Card& card,
        std::vector<Command>& commands
    ) {
        Nonzero call{};
        call.type = in.store.type;
        call.rank = in.sizes.size();
        call.count = 1;
        for (size_t i = 0; i < in.sizes.size(); ++i) {
            call.shape[i] = in.sizes[i];
            call.count *= in.sizes[i];
        }
        call.pages = (call.count + kPageItems - 1) / kPageItems;
        View from = in;
        if (dense_from(in) % kPageItems != 0) {  // -1 too: not in rows
            from = View::whole({0, in.store.type, false, in.sizes});
            from.store.address = scratch_of(from.store, card);
            plan_move(in.sizes, in, from, card, commands);
        }
        refuse_far(from, from.sizes, "source");
        call.source = from.store.address;
        call.first = from.offset / kPageItems;
        call.counts = counts.address;
        Command command;
        command.kernel = Kernel::nonzero;
        command.reads = {call.source};
        if (places == nullptr) {
            call.counts_only = 1;
            command.cores = (call.pages + kCountedPages - 1) / kCountedPages;
            command.writes = {call.counts};
        } else {
            refuse_far(View::whole(*places), places->shape, "result");
            call.places = places->address;
            call.found = places->shape[0];
            command.cores = pages_of(*places);
            command.reads.push_back(call.counts);
            command.writes = {call.places};
        }
        command.cores = std::min(command.cores, card.cores);
        command.block = bytes_of(call);
        commands.push_back(std::move(command));
    }

}  // namespace nn::plan
