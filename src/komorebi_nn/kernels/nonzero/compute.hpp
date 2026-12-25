// Pack's part of a nonzero: counts, and lists of the elements found, in vectors; their
// places one after the other.
#pragma once

#include <stdint.h>

#include "../common/lanes.hpp"
#include "../common/lists.hpp"
#include "../common/tokens.hpp"
#include "nonzero.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    // Which of vl elements are not 0; -0 is.
    inline vbool8_t found_of(uint32_t from, uint8_t type, size_t vl) {
        Lanes x = lanes_of(from, type, vl);
        if (type == kBf16 || type == kFp32) {
            x = __riscv_vsll_vx_u32m4(x, 1, vl);
        }
        return __riscv_vmsne_vx_u32m4_b8(x, 0, vl);
    }

    inline uint32_t count_found(uint32_t from, uint32_t n, uint8_t type) {
        uint32_t count = 0;
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            count += __riscv_vcpop_m_b8(found_of(from, type, vl), vl);
            from += vl << item_shift(type);
            n -= vl;
        }
        return count;
    }

    // The numbers of the elements found, the first of all being `first`.
    inline uint32_t list_found(
        uint32_t from, uint32_t n, uint8_t type, uint32_t first, uint32_t* list
    ) {
        uint32_t* to = list;
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            const vbool8_t found = found_of(from, type, vl);
            const Lanes number = (
                __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), first, vl)
            );
            const size_t held = __riscv_vcpop_m_b8(found, vl);
            if (held != 0) {
                __riscv_vse32_v_u32m4(
                    to, __riscv_vcompress_vm_u32m4(number, found, vl), held
                );
            }
            to += held;
            from += vl << item_shift(type);
            first += vl;
            n -= vl;
        }
        return to - list;
    }

    // What of a core's words is made, and what a task left over.
    struct Making {
        uint32_t page, left;  // the next page written, and words not made yet
        uint32_t drop;        // words of the first place that are another core's
        uint32_t kept, from;  // words at the end of what was made, not a page yet
    };

    __attribute__((noinline)) uint32_t* put_places(
        const Nonzero& call, const uint32_t* list, uint32_t n, uint32_t* to
    ) {
        const uint32_t rank = call.rank;
        if (rank == 1) {
            copy_words(list, to, n);
            return to + n;
        }
        const uint32_t width = call.shape[rank - 1];
        uint32_t row = 0, base = 0, outer[kPlaceDims] = {};
        bool known = false;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t element = list[i];
            if (!known || element - base >= width) {
                known = true;
                row = element / width;
                base = row * width;
                for (uint32_t d = rank - 1; d-- > 0;) {
                    const uint32_t next = row / call.shape[d];
                    outer[d] = row - next * call.shape[d];
                    row = next;
                }
            }
            for (uint32_t d = 0; d + 1 < rank; ++d) {
                to[d] = outer[d];
            }
            to[rank - 1] = element - base;
            to += rank;
        }
        return to;
    }

    inline bool do_nonzero(
        km::Compute& compute,
        const Nonzero& call,
        const NonzeroTask& task,
        uint32_t arena,
        uint32_t done,
        Making& making
    ) {
        const uint32_t read = arena + kNonzeroReadAt + task.half * kNonzeroReadBytes;
        const uint32_t made = arena + kNonzeroMadeAt + task.half * kNonzeroMadeBytes;
        Slot* slot = reinterpret_cast<Slot*>(arena + kNonzeroSlotsAt) + task.half;
        const auto items = [&](uint32_t i) {
            return least(call.count - (task.numbers[i] << kPageShift), kPageItems);
        };
        uint32_t* const out = reinterpret_cast<uint32_t*>(made);
        if (call.counts_only) {
            for (uint32_t i = 0; i < kCountedPages; ++i) {
                out[i] = (
                    i < task.pages
                        ? count_found(read + i * 4096, items(i), call.type)
                        : 0
                );
            }
            const uint32_t first = task.numbers[0];
            *slot = {
                made,
                first >> kPageShift,
                1,
                call.counts,
                4096,
                (first & (kPageItems - 1)) * 4,
                64,
                {}
            };
            settle_stores(made + 60);
            return give(compute, done, reinterpret_cast<uint32_t>(slot));
        }
        // after what the task before left of a page
        copy_words(reinterpret_cast<const uint32_t*>(making.from), out, making.kept);
        uint32_t held = making.kept;
        uint32_t* const list = reinterpret_cast<uint32_t*>(arena + kNonzeroListAt);
        for (uint32_t i = 0; i < task.pages && making.left != 0; ++i) {
            const uint32_t skip = i == 0 ? task.skip : 0;
            const uint32_t n = (
                list_found(
                    read + i * 4096,
                    items(i),
                    call.type,
                    task.numbers[i] << kPageShift,
                    list
                )
            );
            const uint32_t words = (
                put_places(call, list + skip, n - skip, out + held) - out - held
            );
            uint32_t fresh = words;
            if (making.drop != 0) {  // the first place began on the page before
                copy_words(out + held + making.drop, out + held, words - making.drop);
                fresh -= making.drop;
                making.drop = 0;
            }
            fresh = least(fresh, making.left);
            making.left -= fresh;
            held += fresh;
        }
        const bool ends = making.left == 0;
        const uint32_t pages = (held + (ends ? kPageItems - 1 : 0)) >> kPageShift;
        *slot = {made, making.page, pages, call.places, 4096, 0, 0, {}};
        making.page += pages;
        making.from = made + pages * 4096;
        making.kept = ends ? 0 : held & (kPageItems - 1);
        settle_stores(made + (held == 0 ? 0 : held * 4 - 4));
        return give(compute, done, reinterpret_cast<uint32_t>(slot));
    }
#endif

    __attribute__((noinline)) void find_nonzero(
        km::Compute& compute, uint32_t work, uint32_t done
    ) {
        uint32_t arena = 0, first = 0, end = 0, at = 0;
        if (
            !take(compute, work, arena) || !take(compute, work, first) ||
            !take(compute, work, end)
        ) {
            return;
        }
        invalidate_l1_cache();
#if defined(TRISC_PACK)
        const Nonzero& call = *reinterpret_cast<const Nonzero*>(arena);
        const uint32_t begin = (first - 1) << kPageShift;
        const uint32_t last = least((end - 1) << kPageShift, call.found * call.rank);
        Making making{first - 1, last - begin, begin % call.rank, 0, arena};
#endif
        while (take(compute, work, at) && at != kEnd) {
#if defined(TRISC_PACK)
            invalidate_l1_cache();
            const Nonzero& call = *reinterpret_cast<const Nonzero*>(arena);
            const NonzeroTask task = *reinterpret_cast<const NonzeroTask*>(at);
            if (!do_nonzero(compute, call, task, arena, done, making)) {
                return;
            }
#endif
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
