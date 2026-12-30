// The tokens the five CPUs of a core hand each other, and the L1 the handlers share:
// one arena each handler lays out for itself, and small buffers of 64-byte tokens.
#pragma once

#include <stdint.h>

#include "nn_abi.h"
#include "watch.hpp"

namespace nn {

    constexpr uint32_t kEnd = 0;  // a token's word where no more follow

    inline volatile tt_l1_ptr uint32_t* l1_words(uint32_t address) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    }

}  // namespace nn

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // The NoC address of byte `offset` of a storage's page: page p is in bank p % the
    // chip's banks.
    inline uint64_t page_noc(
        uint32_t address, uint32_t page, uint32_t bytes, uint32_t offset
    ) {
        return (
            get_noc_addr_from_bank_id<true>(
                page % NUM_DRAM_BANKS,
                address + (page / NUM_DRAM_BANKS) * bytes + offset
            )
        );
    }

    // Where `command` tells an index outside its dim.
    inline uint64_t outside_noc(const km_command_t& command) {
        return (
            get_noc_addr_from_bank_id<true>(
                (command.a8 >> KM_BLOCK_BANK_SHIFT) - 1, command.a7 + kOutsideAt
            )
        );
    }

    // Tells the queue's thread of an index outside a dim of `size`, before this command
    // ends; the command goes on. arena: this core's.
    __attribute__((noinline)) inline void tell_outside(
        uint64_t to, uint32_t arena, int32_t index, uint32_t size
    ) {
        volatile tt_l1_ptr uint32_t* made = l1_words(arena + kOutsideMade);
        made[0] = size;
        made[1] = static_cast<uint32_t>(index);
        noc_async_write(arena + kOutsideMade, to, 16);
        noc_async_write_barrier();
    }

    // Tokens this CPU pushed into a buffer that its reader has not popped yet.
    inline uint32_t unread(uint32_t buffer) {
        return (
            static_cast<uint16_t>(
                *get_cb_tiles_received_ptr(buffer) - *get_cb_tiles_acked_ptr(buffer)
            )
        );
    }

    // A command's block of `bytes` to the arena: four words at a time, for each load
    // takes a while and the next need not wait for it.
    __attribute__((noinline)) inline void copy_block(
        const volatile tt_l1_ptr uint32_t* words, uint32_t bytes, uint32_t arena
    ) {
        volatile tt_l1_ptr uint32_t* to = l1_words(arena);
        for (const auto* const end = words + bytes / 4; words < end; words += 4) {
            const uint32_t a = words[0], b = words[1], c = words[2], d = words[3];
            to[0] = a;
            to[1] = b;
            to[2] = c;
            to[3] = d;
            to += 4;
        }
        invalidate_l1_cache();
    }

    // `give` and `take` are one function for all kernels of a mover, and share one
    // wait: each holds its give-up, and what the compiler copies into its callers grows
    // with every one.

    // Waits until a buffer holds `least` to `most` tokens; false: gave up.
    template <typename Core>
    __attribute__((noinline)) bool holds(
        Core& core, uint32_t buffer, uint32_t least, uint32_t most
    ) {
        const auto ready = [&] {
            const uint32_t there = unread(buffer);
            return there >= least && there <= most;
        };
        invalidate_l1_cache();
        return ready() || core.wait(ready);  // mostly it is: a wait's set-up is long
    }

    // This CPU pushes a token, of a word or more; false: gave up.
    template <typename Core, typename... Words>
    __attribute__((noinline)) bool give(Core& core, uint32_t buffer, Words... words) {
        core.produce(buffer);
        const uint32_t pages = get_local_cb_interface(buffer).fifo_num_pages;
        NN_SPAN(kRoom);
        if (!holds(core, buffer, 0, pages - 1)) {
            return false;
        }
        volatile tt_l1_ptr uint32_t* to = l1_words(get_write_ptr(buffer));
        ((*to++ = words), ...);
        invalidate_l1_cache();
        cb_push_back(buffer, 1);
        return true;
    }

    // Waits for `count` tokens in a buffer this CPU drains; false: gave up.
    template <typename Core>
    inline bool await(Core& core, uint32_t buffer, uint32_t count) {
        core.consume(buffer);
        NN_SPAN(kToken);
        return holds(core, buffer, count, ~0u);
    }

    // The next token's word, taken out of the buffer; false: gave up.
    template <typename Core>
    __attribute__((noinline)) bool take(Core& core, uint32_t buffer, uint32_t& word) {
        if (!await(core, buffer, 1)) {
            return false;
        }
        invalidate_l1_cache();
        word = *l1_words(get_read_ptr(buffer));
        cb_pop_front(buffer, 1);
        return true;
    }

}  // namespace nn

#endif

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    // Compute's two waits, one function each for all kernels: a wait and its give-up
    // are 900 bytes, which the compiler would copy into every caller.

    // Until `buffer` has room for `count` tokens; false: gave up.
    __attribute__((noinline)) inline bool has_room(
        km::Compute& compute, uint32_t buffer, uint32_t count = 1
    ) {
        return compute.reserve_back(buffer, count);
    }

    // Until `count` tokens are there, known to all three CPUs; `apart`: they may lie on
    // both sides of the ring's end. False: gave up.
    template <bool apart = false>
    __attribute__((noinline)) bool has_tokens(
        km::Compute& compute, uint32_t buffer, uint32_t count = 1
    ) {
        return compute.wait_front<!apart>(buffer, count);
    }

    // Unpack's next token, told to math and pack: its word on all three; false: gave
    // up.
    __attribute__((noinline)) inline bool take(
        km::Compute& compute, uint32_t buffer, uint32_t& word
    ) {
        NN_SPAN(kToken);
        if (!has_tokens<true>(compute, buffer)) {
            return false;
        }
        UNPACK(({
            invalidate_l1_cache();
            word = (
                *l1_words(get_local_cb_interface(buffer).fifo_rd_ptr << cb_addr_shift)
            );
            compute.hand(ckernel::ThreadId::MathThreadId, word);
            compute.hand(ckernel::ThreadId::PackThreadId, word);
        }));
        MATH((word = compute.handed(ckernel::ThreadId::UnpackThreadId)));
        PACK((word = compute.handed(ckernel::ThreadId::UnpackThreadId)));
        cb_pop_front(buffer, 1);
        return true;
    }

#if defined(TRISC_PACK)
    // Pack pushes a token, one word; false: gave up.
    inline bool give(km::Compute& compute, uint32_t buffer, uint32_t word) {
        NN_SPAN(kRoom);
        if (!has_room(compute, buffer)) {
            return false;
        }
        *l1_words(get_local_cb_interface(buffer).fifo_wr_ptr << cb_addr_shift) = word;
        invalidate_l1_cache();
        cb_push_back(buffer, 1);
        return true;
    }
#endif

}  // namespace nn

#endif
