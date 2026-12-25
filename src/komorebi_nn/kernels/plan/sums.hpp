// Where the sum across cores (norm/sums.h) keeps its values in L1.
#pragma once

#include <algorithm>

#include "../norm/sums.h"

namespace nn::plan {

    // The sums of `p` over `cores` cores of a card, the places in L1 after `at`, which
    // moves on.
    inline void lay_sums(Sums& p, uint32_t cores, uint32_t columns, uint32_t& at) {
        p.cores = cores;
        p.across = std::min(cores, columns != 0 ? columns : 12);
        const auto room = [&](uint32_t& place, uint32_t units) {
            place = at;
            at += units * kUnitBytes;
        };
        room(p.at_own, p.units());
        room(p.at_came, 2 * p.across * p.part_room());
        room(p.at_piece, p.groups() * p.piece_room());
    }

}  // namespace nn::plan
