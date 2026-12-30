// How a mover tells other cores that something is there, or free: it adds to a word of
// theirs. This has a command buffer of its own, and can leave before a write that was
// given ahead of it: a core told of data by hand may find what lay there before. So
// wakes of data go through one of the two functions below; wake() alone is for words
// that tell of nothing this mover wrote. All writes first, one wait, then all wakes.
#pragma once

#include <stdint.h>

#include "tokens.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    inline void wake(uint64_t word, uint32_t by) {
        noc_semaphore_inc(word, by);
    }

    // `wakes()` once all this mover wrote has left L1: behind it on the same way, they
    // arrive after it. False: not yet, nothing was done.
    template <typename Wakes>
    inline bool wake_once_sent(Wakes wakes) {
        if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
            return false;
        }
        wakes();
        return true;
    }

    // The same for a mover that waits here (`word`: km's of this mover); false: gave
    // up.
    template <typename Core, typename Wakes>
    inline bool wake_when_sent(Core& core, uint32_t word, Wakes wakes) {
        if (!core.flushed(km::kFlushSent, word)) {
            return false;
        }
        wakes();
        return true;
    }

}  // namespace nn

#endif
