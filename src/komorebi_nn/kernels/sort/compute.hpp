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
    constexpr uint32_t kLeastItems = 12;  // fewer are sorted by insertion
    constexpr uint32_t kFewItems = 24;    // a digit: so few are sorted by their ranks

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

    // `n` keys back to values, in place, a bf16 as an fp32.
    inline void to_values(uint32_t* at, uint32_t n, uint8_t type, bool descending) {
        const uint32_t down = descending ? 0xFFFFFFFF : 0;
        while (n != 0) {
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

    // x in order, in place.
    inline void insert_all(const Pairs& x, uint32_t n) {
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

    // x to y in order: each key goes behind all that are less and the equal ones before
    // it, which vectors count.
    __attribute__((noinline)) void sort_few(
        const Pairs& x, const Pairs& y, uint32_t n
    ) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t key = x.keys[i];
            uint32_t rank = 0;
            for (uint32_t j = 0; j < i;) {
                const size_t vl = __riscv_vsetvl_e32m4(i - j);
                const Lanes some = __riscv_vle32_v_u32m4(x.keys + j, vl);
                rank += (
                    __riscv_vcpop_m_b8(__riscv_vmsleu_vx_u32m4_b8(some, key, vl), vl)
                );
                j += vl;
            }
            for (uint32_t j = i + 1; j < n;) {
                const size_t vl = __riscv_vsetvl_e32m4(n - j);
                const Lanes some = __riscv_vle32_v_u32m4(x.keys + j, vl);
                rank += (
                    __riscv_vcpop_m_b8(__riscv_vmsltu_vx_u32m4_b8(some, key, vl), vl)
                );
                j += vl;
            }
            y.keys[rank] = key;
            y.places[rank] = x.places[i];
        }
    }

    // One digit: x to y in its order. False: all have the same, nothing moved.
    __attribute__((noinline)) bool sort_digit(
        const Pairs& x, const Pairs& y, uint32_t n, uint32_t shift
    ) {
        alignas(4) uint16_t next[256];  // on the stack, in the CPU's own memory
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

    // The least key that `k` of `n` reach; a key has `bits` bits.
    inline uint32_t reached_by(
        const uint32_t* keys, uint32_t n, uint32_t k, uint32_t bits
    ) {
        uint32_t least_key = 0;
        for (uint32_t bit = bits; bit-- != 0;) {
            const uint32_t below = least_key | ((1u << bit) - 1);
            uint32_t found = 0;
            for (uint32_t i = 0; i < n;) {
                const size_t vl = __riscv_vsetvl_e32m4(n - i);
                const Lanes x = __riscv_vle32_v_u32m4(keys + i, vl);
                found += (
                    __riscv_vcpop_m_b8(__riscv_vmsleu_vx_u32m4_b8(x, below, vl), vl)
                );
                i += vl;
            }
            if (found < k) {
                least_key |= 1u << bit;
            }
        }
        return least_key;
    }

    constexpr uint32_t kAbreast = 64;  // keys that the bound's groups take in turn

    // Sets of kAbreast groups that a bound for the first `keep` of n is made of; 0:
    // too few elements a group for it to leave many out.
    inline uint32_t bound_sets(uint32_t n, uint32_t keep) {
        const uint32_t sets = (keep + keep / 4 + kAbreast - 1) / kAbreast;
        return n >= 4 * sets * kAbreast ? sets : 0;
    }

    // A key that at least `keep` of the n reach: the keep-th of the groups' least ones,
    // which it leaves in `least_keys`.
    __attribute__((noinline)) uint32_t bound_of(
        const uint32_t* keys,
        uint32_t n,
        uint32_t keep,
        uint32_t sets,
        uint32_t bits,
        uint32_t* least_keys
    ) {
        constexpr size_t vl = 16;
        for (uint32_t set = 0; set < sets; ++set) {
            const uint32_t* from = keys + set * kAbreast;
            uint32_t* const to = least_keys + set * kAbreast;
            Lanes a = __riscv_vle32_v_u32m4(from, vl);
            Lanes b = __riscv_vle32_v_u32m4(from + 16, vl);
            Lanes c = __riscv_vle32_v_u32m4(from + 32, vl);
            Lanes d = __riscv_vle32_v_u32m4(from + 48, vl);
            for (from += sets * kAbreast; from + kAbreast <= keys + n;) {
                a = __riscv_vminu_vv_u32m4(a, __riscv_vle32_v_u32m4(from, vl), vl);
                b = __riscv_vminu_vv_u32m4(b, __riscv_vle32_v_u32m4(from + 16, vl), vl);
                c = __riscv_vminu_vv_u32m4(c, __riscv_vle32_v_u32m4(from + 32, vl), vl);
                d = __riscv_vminu_vv_u32m4(d, __riscv_vle32_v_u32m4(from + 48, vl), vl);
                from += sets * kAbreast;
            }
            __riscv_vse32_v_u32m4(to, a, vl);
            __riscv_vse32_v_u32m4(to + 16, b, vl);
            __riscv_vse32_v_u32m4(to + 32, c, vl);
            __riscv_vse32_v_u32m4(to + 48, d, vl);
        }
        return reached_by(least_keys, sets * kAbreast, keep, bits);
    }

    // The keys before a bound with their places, and the places of the first ones equal
    // to it, in order.
    struct Bests {
        const Pairs to;         // where they go; they may come from there
        uint32_t* const equal;  // places
        const uint32_t bound, keep;
        uint32_t before = 0, equals = 0;

        // The places of the keys are `first` and those after it.
        __attribute__((noinline)) void take(
            const uint32_t* keys, uint32_t first, uint32_t n
        ) {
            for (uint32_t i = 0; i < n;) {
                const size_t vl = __riscv_vsetvl_e32m4(n - i);
                const Lanes x = __riscv_vle32_v_u32m4(keys + i, vl);
                const auto reach = __riscv_vmsleu_vx_u32m4_b8(x, bound, vl);
                const uint32_t some = __riscv_vcpop_m_b8(reach, vl);
                if (some != 0) {
                    const Lanes at = (
                        __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), first + i, vl)
                    );
                    const auto less = __riscv_vmsltu_vx_u32m4_b8(x, bound, vl);
                    const uint32_t some_less = __riscv_vcpop_m_b8(less, vl);
                    put(to.keys + before, x, less, some_less, vl);
                    put(to.places + before, at, less, some_less, vl);
                    before += some_less;
                    if (some != some_less && equals < keep) {
                        const auto same = __riscv_vmandn_mm_b8(reach, less, vl);
                        put(equal + equals, at, same, some - some_less, vl);
                        equals += some - some_less;
                    }
                }
                i += vl;
            }
        }

        // The equal ones behind the `before` others, sorted in `x`, up to `keep`.
        void end(const Pairs& x) const {
            for (uint32_t i = before, j = 0; i < keep; ++i, ++j) {
                x.keys[i] = bound;
                x.places[i] = equal[j];
            }
        }

    private:
        static void put(
            uint32_t* to, const Lanes& x, const vbool8_t& which, uint32_t n, size_t vl
        ) {
            __riscv_vse32_v_u32m4(to, __riscv_vcompress_vm_u32m4(x, which, vl), n);
        }
    };

    // x sorted, by way of y: where it is then.
    inline Pairs sort_pairs(Pairs x, Pairs y, uint32_t n, uint32_t digits) {
        if (n < kLeastItems) {
            insert_all(x, n);
            return x;
        }
        if (n <= kFewItems * digits) {
            sort_few(x, y, n);
            return y;
        }
        for (uint32_t d = 0; d < digits; ++d) {
            if (sort_digit(x, y, n, 8 * d)) {
                const Pairs was = x;
                x = y;
                y = was;
            }
        }
        return x;
    }

    inline uint32_t digits_of(uint8_t type) {
        return type == kU8 ? 1 : type == kBf16 ? 2 : 4;
    }

    // Pack's work: two sets of a run's keys and places.
    inline Pairs work_of(uint32_t arena, uint32_t which) {
        uint32_t* const at = reinterpret_cast<uint32_t*>(arena + kSortWorkAt);
        return {at + 2 * which * kRunItems, at + (2 * which + 1) * kRunItems};
    }

    // Room for the places of `keep` equal ones and a vector more: the end of what is
    // written, which is far shorter wherever a bound is made.
    inline uint32_t* equals_of(const Pairs& out, uint32_t keep) {
        return out.places + kRunItems - keep - 16;
    }

    // The lines of a run or a group, sorted, their first `keep` side by side in `out`.
    inline void sort_lines(
        const Sort& call, const SortTask& task, uint32_t arena, const Pairs& out
    ) {
        const Pairs x = work_of(arena, 0), y = work_of(arena, 1);
        const uint32_t digits = digits_of(call.type);
        const uint32_t n = task.count > 1 ? call.n : task.na;
        const uint32_t keep = least(n, call.keep), item = item_shift(call.type);
        const uint32_t sets = bound_sets(n, keep);
        for (uint32_t line = 0; line < task.count; ++line) {
            const uint32_t from = task.a + (line * n << item);
            to_keys(from, x.keys, n, call.type, call.descending);
            Pairs sorted = x;
            if (sets != 0) {
                const uint32_t bound = (
                    bound_of(x.keys, n, keep, sets, 8 * digits, y.keys)
                );
                Bests bests{x, equals_of(out, keep), bound, keep};
                bests.take(x.keys, task.b, n);
                sorted = sort_pairs(x, y, bests.before, digits);
                bests.end(sorted);
            } else {
                count_up(x.places, task.b, n);
                sorted = sort_pairs(x, y, n, digits);
            }
            copy_words(sorted.keys, out.keys + line * call.stride, keep);
            copy_words(sorted.places, out.places + line * call.stride, keep);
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
            to_values(from, kPageItems, call.type, call.descending);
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
