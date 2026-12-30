// How every command begins and ends. The runtime does not join a core's CPUs: one whose
// part returns begins the next, in the arena and the words this one may still use.
#pragma once

#include "tokens.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // The first line of both movers' parts but for the read of the command's block,
    // which lies in words that this mover alone writes: neither reads an operand, casts
    // or writes before every core has left the commands before this one that it needs
    // (KNQ_A_BEFORE).
    template <typename Core>
    inline bool enter(Core& core, const km_command_t& command) {
        NN_SPAN_OF(kTaken, command.sequence);
        for (uint32_t left = command.a5; left != 0; left &= left - 1) {
            const uint32_t back = __builtin_ctz(left);
            NN_SPAN_OF(kBefore, command.sequence - back);
            if (!km::wait_left(core, command.sequence - back)) {
                return false;
            }
        }
        return true;
    }

    // The last line of both movers' parts: what this one sent has landed, and neither
    // returns before the other is here. Mover B comes when compute has ended.
    template <typename Core>
    inline bool leave(Core& core, uint32_t left_a, uint32_t left_b) {
#if defined(COMPILE_FOR_BRISC)
        const uint32_t mine = left_a, other = left_b, word_of = km::kStReader;
#else
        const uint32_t mine = left_b, other = left_a, word_of = km::kStWriter;
#endif
        uint32_t word = 0;
        NN_SPAN(kLeaving);
        return (
            core.flushed(km::kFlushWrites, word_of) &&
            core.flushed(km::kFlushAtomics, word_of) && give(core, mine, 1) &&
            take(core, other, word)
        );
    }

}  // namespace nn

#endif
