// How every command ends. The runtime does not join a core's CPUs: one whose part
// returns begins the next command, in the arena and the words this one may still use.
#pragma once

#include "tokens.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // The last line of both movers' parts: neither returns before the other is here.
    // Mover B comes when compute's last pages are written, so compute is done too.
    template <typename Core>
    inline bool leave(Core& core, uint32_t left_a, uint32_t left_b) {
#if defined(COMPILE_FOR_BRISC)
        const uint32_t mine = left_a, other = left_b;
#else
        const uint32_t mine = left_b, other = left_a;
#endif
        uint32_t word = 0;
        return give(core, mine, 1) && take(core, other, word);
    }

}  // namespace nn

#endif
