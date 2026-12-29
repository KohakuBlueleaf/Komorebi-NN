// Mover A's part of `poison`: the arena filled with one word.
#pragma once

#include "nn_abi.h"
#include "tokens.hpp"

#if defined(COMPILE_FOR_BRISC)

namespace nn {

    // Whether a buffer's next token goes to its first place.
    inline bool at_first(uint32_t buffer) {
        const uint32_t places = get_local_cb_interface(buffer).fifo_num_pages;
        return *get_cb_tiles_received_ptr(buffer) % places == 0;
    }

    inline void fill_arena(uint32_t arena, uint32_t bytes, uint32_t word) {
        volatile tt_l1_ptr uint32_t* at = l1_words(arena);
        volatile tt_l1_ptr uint32_t* const end = l1_words(arena + bytes);
        for (; at != end; at += 8) {
            at[0] = word;
            at[1] = word;
            at[2] = word;
            at[3] = word;
            at[4] = word;
            at[5] = word;
            at[6] = word;
            at[7] = word;
        }
        invalidate_l1_cache();
        (void)end[-1];  // back once the stores before it have landed
    }

}  // namespace nn

#endif
