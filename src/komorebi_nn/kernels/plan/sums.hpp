// Where the sum across cores (norm/sums.h) keeps its values in L1.
#pragma once

#include <algorithm>

#include "../norm/sums.h"

namespace nn::plan {

    // The sums of `p` over `cores` cores of a card in lines of `columns`, the places in
    // L1 after `at`, which moves on. `free`: the cores that DRAM serves first are done
    // before the others' values are whole, so four lines of them add up (of 64 tile
    // rows on 120 cores the last four have none); else all cores do.
    inline void lay_sums(
        Sums& p, uint32_t cores, uint32_t columns, bool free, uint32_t& at
    ) {
        const uint32_t lines = (
            columns != 0 && cores % columns == 0 ? cores / columns : 0
        );
        p.cores = cores;
        p.columns = free && lines >= 2 && lines <= 32 ? columns : 0;
        p.across = (
            p.columns != 0
                ? std::min(lines, 4u)
                : std::min(cores, columns != 0 ? columns : 12)
        );
        p.stride = p.stride != 0 ? p.stride : p.each;
        const auto room = [&](uint32_t& place, uint32_t units) {
            place = at;
            at += units * kUnitBytes;
        };
        room(p.at_own, p.stride * p.results);
        room(p.at_came, p.members() * p.part_room());
        room(p.at_piece, p.groups() * p.piece_room());
    }

}  // namespace nn::plan
