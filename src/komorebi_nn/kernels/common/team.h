// Cores that hold parts of the same values and tell one another of them. They stand in
// lines of `across`, those left over in the last: what a core needs of all of them
// comes from its line, then from one core of each other line, so from few senders.
#pragma once

#include <stdint.h>

namespace nn {

    struct Team {
        uint32_t first, count;  // cores
        uint32_t across;

        // One line where they are few, else about as many lines as a line has cores.
        static uint32_t square(uint32_t count) {
            uint32_t across = 1;
            while (across * across < count) {
                ++across;
            }
            return count <= 8 ? count : across;
        }

        uint32_t lines() const {
            return count < 2 * across ? 1 : count / across;
        }

        uint32_t line_of(uint32_t core) const {
            const uint32_t line = (core - first) / across, all = lines();
            return line < all ? line : all - 1;
        }

        // The first core of a line, and how many it has.
        uint32_t begin_of(uint32_t line) const {
            return first + line * across;
        }

        uint32_t length_of(uint32_t line) const {
            return line + 1 == lines() ? count - line * across : across;
        }
    };

    // Where a core stands in its team.
    struct TeamSeat {
        uint32_t lines, line, length, place;

        TeamSeat(const Team& team, uint32_t core) :
            lines(team.lines()),
            line(team.line_of(core)),
            length(team.length_of(line)),
            place(core - team.begin_of(line)) {
        }
    };

}  // namespace nn
