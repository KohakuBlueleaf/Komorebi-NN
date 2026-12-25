// A mover's side of a team's messages: a part goes to the place its receiver keeps for
// the sender, and then the sender's bit into a cell there.
#pragma once

#include <stdint.h>

#include "team.h"
#include "tokens.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // `bytes` at `from` to `place` in core `to`, then bit `sender` of its `cell`.
    template <typename Core>
    inline void send_part(
        Core& core,
        uint32_t to,
        uint32_t from,
        uint32_t place,
        uint32_t bytes,
        uint32_t cell,
        uint32_t sender
    ) {
        noc_async_write(from, core.core_noc(to, place), bytes);
        noc_semaphore_inc(core.core_noc(to, cell), 1u << sender);
    }

    // Waits until the bit of `sender` is in the cell; false: gave up.
    template <typename Core>
    inline bool hear_part(Core& core, uint32_t cell, uint32_t sender) {
        return core.wait([&] {
            invalidate_l1_cache();
            return (*l1_words(cell) >> sender & 1) != 0;
        });
    }

    // Waits for all of `senders` but `self`, and clears the cell.
    template <typename Core>
    inline bool hear_all(Core& core, uint32_t cell, uint32_t senders, uint32_t self) {
        const uint32_t bits = ((1u << senders) - 1) & ~(1u << self);
        if (!core.wait([&] {
            invalidate_l1_cache();
            return *l1_words(cell) == bits;
        })) {
            return false;
        }
        *l1_words(cell) = 0;
        return true;
    }

}  // namespace nn

#endif
