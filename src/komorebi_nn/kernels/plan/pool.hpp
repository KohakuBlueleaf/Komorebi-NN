// Plans a max pooling: the image and the result in dense rows, channels last, a core
// for a range of the result's pages.
#pragma once

#include <algorithm>

#include "../pool/pool.h"
#include "contract.hpp"
#include "scatter.hpp"

namespace nn::plan {

    // The largest element of each window of `in` [N, C, ..] into `out`, its place in
    // the image into `places`, if any. `kernel` and `window`: of the 1 to 3 last
    // dimensions.
    inline void plan_pool(
        const View& in,
        const std::vector<int64_t>& kernel,
        const Window& window,
        const View& out,
        const View* places,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const View from = last_of(in, 1), to = last_of(out, 1);
        Pool call{};
        call.type = in.store.type;
        call.channels = from.sizes.back();
        const size_t missing = 3 - kernel.size();
        for (size_t d = 0; d < 3; ++d) {
            const bool there = d >= missing;
            const size_t i = there ? d - missing : 0;
            call.in[d] = there ? from.sizes[1 + i] : 1;
            call.out[d] = there ? to.sizes[1 + i] : 1;
            call.kernel[d] = there ? kernel[i] : 1;
            call.stride[d] = there ? window.stride[i] : 1;
            call.before[d] = there ? window.before[i] : 0;
            call.dilation[d] = there ? window.dilation[i] : 1;
        }
        // a task holds at least a pixel, on the pages it lies on
        const int64_t most = (kPoolReadBytes / 4096 - 2) * int64_t(kPageItems);
        if (call.channels > most) {
            throw std::invalid_argument(
                "a max pooling of " + std::to_string(call.channels) +
                " channels: a core holds " + std::to_string(most) +
                " of them. Split the tensor along the channels"
            );
        }
        call.count = View::whole({0, call.type, false, to.sizes}).store.count();
        call.pages = (call.count + kPageItems - 1) / kPageItems;
        refuse_far(to, to.sizes, "result");
        std::tie(call.source, call.first) = in_rows(from, card, commands);
        std::vector<std::pair<View, View>> after;
        call.values = made_in_rows(to, card, after);
        call.places = (
            places
                ? made_in_rows(last_of(*places, 1), card, after)
                : card.scratch(call.pages, 4096)
        );
        Command command;
        command.kernel = Kernel::pool;
        command.cores = std::min(card.cores, call.pages);
        command.reads = {call.source};
        command.writes = {call.values, call.places};
        command.block = bytes_of(call);
        commands.push_back(std::move(command));
        for (const auto& [rows, target] : after) {
            plan_move(target.sizes, rows, target, card, commands);
        }
    }

}  // namespace nn::plan
