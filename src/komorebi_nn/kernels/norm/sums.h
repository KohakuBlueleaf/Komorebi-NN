// Sums that every core has a part of, made by messages from core to core: each core
// ends with a piece of the whole, which it alone adds up and writes.
#pragma once

#include <stdint.h>

#include "../contract/product.h"

namespace nn {

    constexpr uint32_t kUnitBytes = 128;  // a unit: 32 fp32 values side by side

    // Where a result of the sums lies: dense, from page `page` on.
    struct SumsResult {
        uint32_t address, page;
        uint8_t type;
        uint8_t pad[3];
    };

    // The cores stand in groups of `across`, those left over in the last group. A core
    // sends each of its group's first `across` cores a part of its values, and then
    // each group's core of its own number a piece of the part it has added up.
    struct Sums {
        uint32_t cores, across;  // cores 0: nothing is summed
        uint32_t each;           // units of a result
        uint32_t results;
        SumsResult result[2];
        uint32_t at_own;             // L1: this core's values, all units
        uint32_t at_came, at_piece;  // what the group sends, what the other groups do

        uint32_t units() const {
            return each * results;
        }

        uint32_t groups() const {
            return cores < 2 * across ? 1 : cores / across;
        }

        // The most units of a part, and of a piece.
        uint32_t part_room() const {
            return (units() + across - 1) / across;
        }

        uint32_t piece_room() const {
            return (part_room() + groups() - 1) / groups();
        }
    };

    struct SumsSeat {
        uint32_t groups, group, members, member;
        Band part, piece;  // in units: of the whole, of the part; count 0: none

        SumsSeat(const Sums& s, uint32_t core) : groups(s.groups()) {
            group = core / s.across < groups ? core / s.across : groups - 1;
            member = core - group * s.across;
            members = group + 1 == groups ? s.cores - group * s.across : s.across;
            part = member < s.across ? band(s.units(), s.across, member) : Band{0, 0};
            piece = band(part.count, groups, group);
        }
    };

}  // namespace nn
