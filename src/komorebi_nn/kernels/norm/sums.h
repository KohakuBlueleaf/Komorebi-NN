// Sums that every core has a part of, made by messages from core to core: each core
// ends with a piece of the whole, which it alone adds up and writes.
#pragma once

#include <stdint.h>

#include "../common/team.h"
#include "../contract/product.h"

namespace nn {

    constexpr uint32_t kUnitBytes = 128;  // a unit: 32 fp32 values side by side

    // Where a result of the sums lies: dense, from page `page` on.
    struct SumsResult {
        uint32_t address, page;
        uint8_t type;
        uint8_t pad[3];
    };

    // The cores stand in groups. A core sends each of its group's first `across` cores
    // a part of its values, and these send each group's core of their own number a
    // piece of the part they have added up. A group is a column of the grid, its first
    // cores those that DRAM serves first (common/place.h): they have no rows, where
    // there are fewer than cores, or are done with theirs before the others' sums are
    // whole. On cores that are no whole grid (`columns` 0) a group is `across` cores
    // side by side, those left over in the last.
    struct Sums {
        uint32_t cores, across;  // cores 0: nothing is summed
        uint32_t columns;
        uint32_t each;  // units of a result
        uint32_t results;
        uint32_t stride;  // units from a result's values at at_own to the next's
        SumsResult result[2];
        uint32_t at_own;             // L1: this core's values, all units
        uint32_t at_came, at_piece;  // what the group sends, what the other groups do

        uint32_t units() const {
            return each * results;
        }

        uint32_t groups() const {
            return columns != 0 ? columns : Team{0, cores, across}.lines();
        }

        // The most cores of a group.
        uint32_t members() const {
            return columns != 0 ? cores / columns : 2 * across;
        }

        uint32_t core_of(uint32_t group, uint32_t member) const {
            return (
                columns != 0
                    ? (members() - 1 - member) * columns + group
                    : group * across + member
            );
        }

        // Where unit `unit` is among this core's values.
        uint32_t place(uint32_t unit) const {
            const uint32_t which = unit / each;
            return which * stride + unit - which * each;
        }

        // The most units of a part, and of a piece.
        uint32_t part_room() const {
            return (units() + across - 1) / across;
        }

        uint32_t piece_room() const {
            return (part_room() + groups() - 1) / groups();
        }
    };

    // `run(at, place, count)` for the units of a band that lie side by side among a
    // core's values, `at` units from the band's first.
    template <typename Run>
    inline void each_run(const Sums& s, const Band& units, Run run) {
        for (uint32_t at = 0; at < units.count;) {
            const uint32_t unit = units.first + at, left = units.count - at;
            const uint32_t ends = s.each - unit % s.each;
            const uint32_t count = ends < left ? ends : left;
            run(at, s.place(unit), count);
            at += count;
        }
    }

    struct SumsSeat {
        uint32_t groups, group, members, member;
        Band part, piece;  // in units: of the whole, of the part; count 0: none

        SumsSeat(const Sums& s, uint32_t core) {
            groups = s.groups();
            if (s.columns != 0) {
                const uint32_t line = core / s.columns;
                members = s.members();
                group = core - line * s.columns;
                member = members - 1 - line;
            } else {
                const TeamSeat seat(Team{0, s.cores, s.across}, core);
                group = seat.line;
                members = seat.length;
                member = seat.place;
            }
            part = member < s.across ? band(s.units(), s.across, member) : Band{0, 0};
            piece = band(part.count, groups, group);
        }
    };

}  // namespace nn
