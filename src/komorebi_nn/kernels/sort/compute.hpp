// Pack's part of a sort: values to keys and back in vectors, a run sorted digit by
// digit from the lowest, two runs merged.
#pragma once

#include <stdint.h>

#include "../common/lanes.hpp"
#include "../common/lists.hpp"
#include "../common/tokens.hpp"
#include "sort.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    constexpr uint32_t kFewItems = 24;  // sorted by insertion

    inline bool real(uint8_t type) {
        return type == kBf16 || type == kFp32;
    }

    // `n` values as keys; -0 becomes 0, NaN the largest.
    inline void to_keys(
        uint32_t from, uint32_t* to, uint32_t n, uint8_t type, bool descending
    ) {
        const uint32_t item = item_shift(type);
        const uint32_t down = descending ? 0xFFFFFFFF : 0;
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            Lanes x = lanes_of(from, type, vl);
            if (type == kU8) {
                x = __riscv_vxor_vx_u32m4(x, down & 0xFF, vl);
            } else if (type == kI32) {
                x = __riscv_vxor_vx_u32m4(x, 0x80000000u ^ down, vl);
            } else {
                x = (
                    __riscv_vmerge_vxm_u32m4(
                        x, 0, __riscv_vmseq_vx_u32m4_b8(x, 0x80000000u, vl), vl
                    )
                );
                const Lanes size = __riscv_vand_vx_u32m4(x, 0x7FFFFFFF, vl);
                // below 0 all bits turn, else the sign
                const Lanes turn = (
                    __riscv_vor_vx_u32m4(
                        __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vsra_vx_i32m4(
                            __riscv_vreinterpret_v_u32m4_i32m4(x), 31, vl
                        )),
                        0x80000000u,
                        vl
                    )
                );
                x = __riscv_vxor_vv_u32m4(x, turn, vl);
                x = (
                    __riscv_vmerge_vxm_u32m4(
                        x, 0xFFFFFFFF, __riscv_vmsgtu_vx_u32m4_b8(size, 0x7F800000, vl), vl
                    )
                );
                x = __riscv_vxor_vx_u32m4(x, down, vl);
                if (type == kBf16) {
                    x = __riscv_vsrl_vx_u32m4(x, 16, vl);
                }
            }
            __riscv_vse32_v_u32m4(to, x, vl);
            from += vl << item;
            to += vl;
            n -= vl;
        }
    }

    // A page of keys back to values, in place, a bf16 as an fp32.
    inline void to_values(uint32_t* at, uint8_t type, bool descending) {
        const uint32_t down = descending ? 0xFFFFFFFF : 0;
        for (uint32_t n = kPageItems; n != 0;) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            Lanes x = __riscv_vle32_v_u32m4(at, vl);
            if (type == kU8) {
                x = __riscv_vxor_vx_u32m4(x, down & 0xFF, vl);
            } else if (type == kI32) {
                x = __riscv_vxor_vx_u32m4(x, 0x80000000u ^ down, vl);
            } else {
                x = type == kBf16 ? __riscv_vsll_vx_u32m4(x, 16, vl) : x;
                x = __riscv_vxor_vx_u32m4(x, type == kBf16 ? down << 16 : down, vl);
                const Lanes turn = (
                    __riscv_vor_vx_u32m4(
                        __riscv_vnot_v_u32m4(
                            __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vsra_vx_i32m4(
                                __riscv_vreinterpret_v_u32m4_i32m4(x), 31, vl
                            )),
                            vl
                        ),
                        0x80000000u,
                        vl
                    )
                );
                x = __riscv_vxor_vv_u32m4(x, turn, vl);
                if (type == kBf16) {
                    x = __riscv_vand_vx_u32m4(x, 0xFFFF0000u, vl);
                }
            }
            __riscv_vse32_v_u32m4(at, x, vl);
            at += vl;
            n -= vl;
        }
    }

    inline void copy_words(const uint32_t* from, uint32_t* to, uint32_t n) {
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            __riscv_vse32_v_u32m4(to, __riscv_vle32_v_u32m4(from, vl), vl);
            from += vl;
            to += vl;
            n -= vl;
        }
    }

    inline void count_up(uint32_t* to, uint32_t first, uint32_t n) {
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            const Lanes x = __riscv_vid_v_u32m4(vl);
            __riscv_vse32_v_u32m4(to, __riscv_vadd_vx_u32m4(x, first, vl), vl);
            first += vl;
            to += vl;
            n -= vl;
        }
    }

    // Keys and their places.
    struct Pairs {
        uint32_t *keys, *places;
    };

    inline void sort_few(const Pairs& x, uint32_t n) {
        for (uint32_t i = 1; i < n; ++i) {
            const uint32_t key = x.keys[i], place = x.places[i];
            uint32_t j = i;
            for (; j != 0 && x.keys[j - 1] > key; --j) {
                x.keys[j] = x.keys[j - 1];
                x.places[j] = x.places[j - 1];
            }
            x.keys[j] = key;
            x.places[j] = place;
        }
    }

    // One digit: x to y in its order. False: all have the same, nothing moved.
    __attribute__((noinline)) bool sort_digit(
        const Pairs& x, const Pairs& y, uint32_t n, uint32_t shift
    ) {
        alignas(4) static uint16_t next[256];  // in the CPU's own memory
        for (uint32_t d = 0; d < 256; d += 2) {
            *reinterpret_cast<uint32_t*>(next + d) = 0;
        }
        const uint32_t* key = x.keys;
        uint32_t i = 0;
        for (; i + 4 <= n; i += 4, key += 4) {  // loads under way together
            const uint32_t a = key[0], b = key[1], c = key[2], d = key[3];
            ++next[a >> shift & 255];
            ++next[b >> shift & 255];
            ++next[c >> shift & 255];
            ++next[d >> shift & 255];
        }
        for (; i < n; ++i, ++key) {
            ++next[*key >> shift & 255];
        }
        if (next[x.keys[0] >> shift & 255] == n) {
            return false;
        }
        uint32_t sum = 0;
        for (uint32_t d = 0; d < 256; ++d) {
            const uint32_t count = next[d];
            next[d] = sum;
            sum += count;
        }
        key = x.keys;
        const uint32_t* place = x.places;
        const auto put = [&](uint32_t k, uint32_t p) __attribute__((always_inline)) {
            uint16_t& to = next[k >> shift & 255];
            const uint32_t at = to;
            to = at + 1;
            y.keys[at] = k;
            y.places[at] = p;
        };
        for (i = 0; i + 4 <= n; i += 4, key += 4, place += 4) {
            const uint32_t a = key[0], b = key[1], c = key[2], d = key[3];
            const uint32_t e = place[0], f = place[1], g = place[2], h = place[3];
            put(a, e);
            put(b, f);
            put(c, g);
            put(d, h);
        }
        for (; i < n; ++i) {
            put(*key++, *place++);
        }
        return true;
    }

    // The lines of a run or a group, sorted, their first `keep` side by side in `out`.
    inline void sort_lines(
        const Sort& call, const SortTask& task, uint32_t arena, const Pairs& out
    ) {
        uint32_t* const work = reinterpret_cast<uint32_t*>(arena + kSortWorkAt);
        const uint32_t digits = call.type == kU8 ? 1 : call.type == kBf16 ? 2 : 4;
        const uint32_t n = task.count > 1 ? call.n : task.na;
        const uint32_t keep = least(n, call.keep), item = item_shift(call.type);
        for (uint32_t line = 0; line < task.count; ++line) {
            Pairs x{work, work + kRunItems};
            Pairs y{work + 2 * kRunItems, work + 3 * kRunItems};
            const uint32_t from = task.a + (line * n << item);
            to_keys(from, x.keys, n, call.type, call.descending);
            count_up(x.places, task.b, n);
            if (n <= kFewItems) {
                sort_few(x, n);
            } else {
                for (uint32_t d = 0; d < digits; ++d) {
                    if (sort_digit(x, y, n, 8 * d)) {
                        const Pairs was = x;
                        x = y;
                        y = was;
                    }
                }
            }
            copy_words(x.keys, out.keys + line * call.stride, keep);
            copy_words(x.places, out.places + line * call.stride, keep);
        }
    }

    __attribute__((noinline)) void merge_page(
        const SortTask& task, uint32_t arena, const Pairs& out
    ) {
        constexpr uint32_t kMask = kRingItems - 1;
        const uint32_t* a = reinterpret_cast<const uint32_t*>(arena + kRingsAt);
        const uint32_t* b = a + 2 * kRingItems;
        uint32_t i = task.a, j = task.b, *key = out.keys, *place = out.places;
        const uint32_t end_a = i + task.na, end_b = j + task.nb;
        if (i != end_a && j != end_b) {
            uint32_t x = a[i & kMask], y = b[j & kMask];
            for (;;) {
                if (x <= y) {
                    *key++ = x;
                    *place++ = a[(i & kMask) + kRingItems];
                    if (++i == end_a) {
                        break;
                    }
                    x = a[i & kMask];
                } else {
                    *key++ = y;
                    *place++ = b[(j & kMask) + kRingItems];
                    if (++j == end_b) {
                        break;
                    }
                    y = b[j & kMask];
                }
            }
        }
        const auto rest = [&](const uint32_t* from, uint32_t at, uint32_t end) {
            while (at != end) {
                const uint32_t n = least(end - at, kRingItems - (at & kMask));
                copy_words(from + (at & kMask), key, n);
                copy_words(from + (at & kMask) + kRingItems, place, n);
                key += n;
                place += n;
                at += n;
            }
        };
        rest(a, i, end_a);
        rest(b, j, end_b);
    }

    inline bool do_task(
        km::Compute& compute,
        const Sort& call,
        const SortTask& task,
        uint32_t arena,
        uint32_t done
    ) {
        Pairs out;
        uint32_t pages = 1;
        if (call.merge) {
            const uint32_t at = arena + kMergeOutAt + task.half * 8192;
            out = {
                reinterpret_cast<uint32_t*>(at), reinterpret_cast<uint32_t*>(at + 4096)
            };
            merge_page(task, arena, out);
        } else {
            const uint32_t at = arena + kSortOutAt;
            out = {
                reinterpret_cast<uint32_t*>(at),
                reinterpret_cast<uint32_t*>(at + kSortRunBytes)
            };
            sort_lines(call, task, arena, out);
            const uint32_t n = task.count > 1 ? call.n : task.na;
            const uint32_t items = (task.count - 1) * call.stride + least(n, call.keep);
            pages = (items + kPageItems - 1) >> kPageShift;
        }
        const uint32_t type = call.last ? call.type : kI32;
        const uint32_t bytes = kPageItems << item_shift(type);
        const uint32_t keys = reinterpret_cast<uint32_t>(out.keys);
        for (uint32_t i = 0; i < pages && call.last; ++i) {
            uint32_t* const from = out.keys + i * kPageItems;
            to_values(from, call.type, call.descending);
            narrowed(reinterpret_cast<uint32_t>(from), call.type);
            if (i != 0 && bytes != 4096) {
                copy_words(from, out.keys + i * (bytes >> 2), bytes >> 2);
            }
        }
        Slot* slots = reinterpret_cast<Slot*>(arena + kSortSlotsAt) + 2 * task.half;
        const uint32_t places = reinterpret_cast<uint32_t>(out.places);
        slots[0] = {keys, task.page, pages, call.values, bytes, 0, 0, {}};
        slots[1] = {places, task.page, pages, call.places, 4096, 0, 0, {}};
        settle_stores(keys + pages * bytes - 4);
        settle_stores(places + pages * 4096 - 4);
        return (
            give(compute, done, reinterpret_cast<uint32_t>(slots)) &&
            give(compute, done, reinterpret_cast<uint32_t>(slots + 1))
        );
    }
#endif

    inline void sort_runs(km::Compute& compute, uint32_t work, uint32_t done) {
        uint32_t arena = 0, at = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        while (take(compute, work, at) && at != kEnd) {
#if defined(TRISC_PACK)
            invalidate_l1_cache();
            const Sort& call = *reinterpret_cast<const Sort*>(arena);
            const SortTask task = *reinterpret_cast<const SortTask*>(at);
            if (!do_task(compute, call, task, arena, done)) {
                return;
            }
#endif
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
