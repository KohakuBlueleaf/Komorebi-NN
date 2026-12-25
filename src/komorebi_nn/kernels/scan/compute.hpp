// Pack's part of a scan: one element after the other in 32 bits, rounded where the
// values are written.
#pragma once

#include <stdint.h>

#include "../common/lanes.hpp"
#include "../common/lists.hpp"
#include "../common/tokens.hpp"
#include "scan.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    inline float float_of(uint32_t bits) {
        float x;
        __builtin_memcpy(&x, &bits, 4);
        return x;
    }

    inline uint32_t bits_of(float x) {
        uint32_t bits;
        __builtin_memcpy(&bits, &x, 4);
        return bits;
    }

    // Each of n values becomes what came before it joined with it.
    template <typename Join>
    [[gnu::always_inline]] inline uint32_t run_along(
        uint32_t* x, uint32_t n, uint32_t last, Join join
    ) {
        for (; n >= 4; n -= 4, x += 4) {  // loads under way together
            const uint32_t a = x[0], b = x[1], c = x[2], d = x[3];
            x[0] = last = join(last, a);
            x[1] = last = join(last, b);
            x[2] = last = join(last, c);
            x[3] = last = join(last, d);
        }
        for (; n != 0; --n, ++x) {
            *x = last = join(last, *x);
        }
        return last;
    }

    inline uint32_t run_numbers(
        uint8_t op, bool real, uint32_t* x, uint32_t n, uint32_t last
    ) {
        if (op == kRunSum) {
            return real ? run_along(
                x,
                n,
                last,
                [](uint32_t a, uint32_t b) {
                    return bits_of(float_of(a) + float_of(b));
                }
            )
                        : run_along(x, n, last, [](uint32_t a, uint32_t b) {
                            return a + b;
                        });
        }
        return real ? run_along(
            x,
            n,
            last,
            [](uint32_t a, uint32_t b) {
                return bits_of(float_of(a) * float_of(b));
            }
        )
                    : run_along(x, n, last, [](uint32_t a, uint32_t b) {
                        return a * b;
                    });
    }

    // A number whose order as an integer is that of what is wanted: the most, or the
    // least with its sign turned; both zeros are one, NaN is above all.
    inline int32_t rank_of(uint32_t bits, bool real, bool least_wanted) {
        const int32_t x = static_cast<int32_t>(bits);
        if (!real) {
            return least_wanted ? ~x : x;
        }
        const int32_t size = bits & 0x7FFFFFFF;
        if (size > 0x7F800000) {
            return 0x7FFFFFFF;
        }
        return (x < 0) != least_wanted ? -size : size;
    }

    // Of equal ones the last counts.
    inline void run_extremes(
        const Scan& call,
        uint32_t* x,
        uint32_t* places,
        uint32_t n,
        uint32_t place,
        Running& state
    ) {
        const bool real = call.type == kBf16 || call.type == kFp32;
        const bool least_wanted = call.op == kRunLeast;
        uint32_t value = state.value, at = state.place;
        int32_t best = rank_of(value, real, least_wanted);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t now = x[i];
            const int32_t rank = rank_of(now, real, least_wanted);
            if (rank >= best) {
                best = rank;
                value = now;
                at = place + i;
            }
            x[i] = value;
            places[i] = at;
        }
        state.value = value;
        state.place = at;
    }

    // `next` comes after `state` in a line.
    inline void go_on(const Scan& call, Running& state, const Running& next) {
        if (!next.any) {
            return;
        }
        if (!state.any) {
            state = next;
            return;
        }
        if (call.op == kRunSum || call.op == kRunProduct) {
            uint32_t value = next.value;
            const bool real = call.type == kBf16 || call.type == kFp32;
            state.value = run_numbers(call.op, real, &value, 1, state.value);
            return;
        }
        uint32_t value = next.value, place = 0;
        run_extremes(call, &value, &place, 1, next.place, state);
    }

    // Elements `element` on, made 32 bits at `x`, their places at `places`.
    __attribute__((noinline)) void run_elements(
        const Scan& call,
        const ScanTask& task,
        uint32_t* x,
        uint32_t* places,
        Running& state
    ) {
        const uint32_t shift = item_shift(call.type);
        uint32_t from = task.from;
        uint32_t* to = x;
        for (uint32_t n = task.items; n != 0;) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            __riscv_vse32_v_u32m4(to, lanes_of(from, call.type, vl), vl);
            from += vl << shift;
            to += vl;
            n -= vl;
        }
        const bool real = call.type == kBf16 || call.type == kFp32;
        uint32_t place = task.element % call.n;
        for (uint32_t left = task.items; left != 0;) {
            uint32_t n = least(left, call.n - place);
            left -= n;
            if (place == 0 || !state.any) {  // a line's first is itself
                state.any = 1;
                state.value = *x++;
                state.place = *places++ = place;
                ++place;
                --n;
            }
            if (call.op == kRunSum || call.op == kRunProduct) {
                state.value = run_numbers(call.op, real, x, n, state.value);
            } else {
                run_extremes(call, x, places, n, place, state);
            }
            x += n;
            places += n;
            place = 0;
        }
    }

    inline bool do_scan(
        km::Compute& compute,
        const Scan& call,
        const ScanTask& task,
        uint32_t arena,
        uint32_t done,
        uint32_t drained,
        Running& state
    ) {
        if (task.kind == kCarry) {
            const Running* next = reinterpret_cast<const Running*>(task.from);
            for (uint32_t i = 0; i < task.items; ++i) {
                go_on(call, state, next[i]);
            }
            return give(compute, drained, 1);
        }
        const uint32_t made = arena + kScanMadeAt + task.half * kScanMadeBytes;
        const uint32_t places = made + kScanMadeBytes / 2;
        run_elements(
            call,
            task,
            reinterpret_cast<uint32_t*>(made),
            reinterpret_cast<uint32_t*>(places),
            state
        );
        if (task.kind == kPass) {
            return give(compute, drained, 1);
        }
        Slot* slots = reinterpret_cast<Slot*>(arena + kScanSlotsAt) + 2 * task.half;
        const uint32_t at = reinterpret_cast<uint32_t>(slots);
        if (task.kind == kTotal) {
            const uint32_t total = arena + kScanTotalAt;
            *reinterpret_cast<Running*>(total) = state;
            slots[0] = {total, task.page, 1, call.states, 64, 0, 0, {}};
            settle_stores(total + 60);
            return give(compute, done, at);
        }
        const uint32_t pages = (task.items + kPageItems - 1) >> kPageShift;
        const uint32_t bytes = kPageItems << item_shift(call.made);
        for (uint32_t i = 0; i < pages && bytes != 4096; ++i) {
            narrowed(made + i * 4096, call.made);
            copy_words(
                reinterpret_cast<const uint32_t*>(made + i * 4096),
                reinterpret_cast<uint32_t*>(made + i * bytes),
                bytes >> 2
            );
        }
        slots[0] = {made, task.page, pages, call.values, bytes, 0, 0, {}};
        settle_stores(made + pages * bytes - 4);
        if (!give(compute, done, at)) {
            return false;
        }
        if (call.places == 0) {
            return true;
        }
        slots[1] = {places, task.page, pages, call.places, 4096, 0, 0, {}};
        settle_stores(places + pages * 4096 - 4);
        return give(compute, done, at + sizeof(Slot));
    }
#endif

    inline void scan_lines(
        km::Compute& compute, uint32_t work, uint32_t done, uint32_t drained
    ) {
        uint32_t arena = 0, at = 0;
        if (!take(compute, work, arena)) {
            return;
        }
#if defined(TRISC_PACK)
        Running state{};
#endif
        while (take(compute, work, at) && at != kEnd) {
#if defined(TRISC_PACK)
            invalidate_l1_cache();
            const Scan& call = *reinterpret_cast<const Scan*>(arena);
            const ScanTask task = *reinterpret_cast<const ScanTask*>(at);
            if (!do_scan(compute, call, task, arena, done, drained, state)) {
                return;
            }
#endif
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
