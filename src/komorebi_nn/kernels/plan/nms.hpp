// Plans an nms: the overlaps of all boxes, a core for every so many, then the flags.
#pragma once

#include <cmath>

#include "../nms/nms.h"
#include "scatter.hpp"

namespace nn::plan {

    // `boxes` [4, n] in fp32, the best first; `flags` [n], dense rows of i32.
    inline void plan_nms(
        const View& boxes,
        double threshold,
        const Store& flags,
        const Card& card,
        std::vector<Command>& commands
    ) {
        Nms call{};
        call.count = boxes.sizes[1];
        if (boxes.sizes[1] > kMostBoxes) {
            throw std::invalid_argument("nms: too many boxes at once");
        }
        View from = boxes;
        if (dense_from(boxes) != 0) {
            from = View::whole({0, kFp32, false, boxes.sizes});
            from.store.address = scratch_of(from.store, card);
            plan_move(boxes.sizes, boxes, from, card, commands);
        }
        call.boxes = from.store.address;
        call.words = 16;
        while (call.words * 32 < call.count) {
            call.words *= 2;
        }
        call.above = static_cast<float>(threshold);
        if (call.above <= threshold) {
            call.above = std::nextafter(call.above, INFINITY);
        }
        call.half = (call.above - std::nextafter(call.above, -INFINITY)) / 2;
        Store bits{0, kI32, false, {bit_pages(call), kPageItems}};
        bits.address = scratch_of(bits, card);
        call.bits = bits.address;
        call.flags = flags.address;
        Command command;
        command.kernel = Kernel::nonzero;
        command.cores = std::min(bit_pages(call), card.cores);
        command.reads = {from.store.address};
        command.writes = {bits.address};
        command.block = bytes_of(call);
        commands.push_back(command);
        call.decides = 1;
        command.cores = 1;
        command.reads = {bits.address};
        command.writes = {flags.address};
        command.block = bytes_of(call);
        commands.push_back(std::move(command));
    }

}  // namespace nn::plan
