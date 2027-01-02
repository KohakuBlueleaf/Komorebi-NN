// Compute's three CPUs at one job, each at a part of its own.
#pragma once

#include <stdint.h>

#include "tokens.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    inline uint32_t* words_at(uint32_t address) {
        return reinterpret_cast<uint32_t*>(uintptr_t(address));
    }

    // settle_stores() of copy.hpp, which pack alone has, for all three CPUs.
    inline void stored(uint32_t at) {
        asm volatile("" : : : "memory");
        const uint32_t word = *l1_words(at & ~3u);
        asm volatile("" : : "r"(word));
        invalidate_l1_cache();
    }

    // Until all three CPUs are here; what each stored before is in L1.
    inline void join_ways(km::Compute& compute) {
        using ckernel::ThreadId;
#if defined(TRISC_PACK)
        compute.handed(ThreadId::UnpackThreadId);
        compute.handed(ThreadId::MathThreadId);
        compute.hand(ThreadId::UnpackThreadId, 1);
        compute.hand(ThreadId::MathThreadId, 1);
#else
        compute.hand(ThreadId::PackThreadId, 1);
        compute.handed(ThreadId::PackThreadId);
#endif
        invalidate_l1_cache();
    }

}  // namespace nn

#endif
