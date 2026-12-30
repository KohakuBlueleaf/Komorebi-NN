// A mover's side of a team's messages: a part goes to the place its receiver keeps for
// the sender, and once it has left (wake.hpp) the sender's bit into a cell there.
#pragma once

#include <stdint.h>

#include "team.h"
#include "tokens.hpp"
#include "wake.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Bit `sender` into `cell` of core `to`.
    template <typename Core>
    inline void tell_part(Core& core, uint32_t to, uint32_t cell, uint32_t sender) {
        wake(core.core_noc(to, cell), 1u << sender);
    }

    // Waits until the bit of `sender` is in the cell; false: gave up.
    template <typename Core>
    inline bool hear_part(Core& core, uint32_t cell, uint32_t sender) {
        NN_SPAN(kReads);
        return core.wait([&] {
            invalidate_l1_cache();
            return (*l1_words(cell) >> sender & 1) != 0;
        });
    }

    // Whether the bits of all of `senders` but `self` are in the cell.
    inline bool heard_all(uint32_t cell, uint32_t senders, uint32_t self) {
        invalidate_l1_cache();
        return *l1_words(cell) == (((1u << senders) - 1) & ~(1u << self));
    }

}  // namespace nn

#endif
