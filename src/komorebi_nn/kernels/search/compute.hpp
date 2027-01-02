// Compute's part of a search. All three CPUs halve, each over its part of a batch:
// pack by vectors, the other two four elements at a time, so that loads from L1 are
// under way together.
#pragma once

#include <stdint.h>

#include "../common/ways.hpp"
#include "../sort/compute.hpp"
#include "search.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    // An element that all of a line lies before: a NaN, or the largest counted with
    // those that equal it. `some` false: no element is one.
    struct Topmost {
        bool some;
        uint32_t key;

        explicit Topmost(const Search& call) :
            some(call.type == kFp32 || call.type == (call.right ? kI32 : kBf16)),
            key(call.right ? 0 : call.type == kBf16 ? 0xFFFF : 0xFFFFFFFF) {
        }

        bool is(uint32_t sought) const {
            return some && sought == key;
        }
    };

    // The part of a batch that is this CPU's: pack's vectors do about half.
    struct OwnPart {
        uint32_t from, to;

        explicit OwnPart(uint32_t n) {
            const uint32_t some = n * 9 / 32 & ~3u;
#if defined(TRISC_UNPACK)
            from = 0;
            to = some;
#elif defined(TRISC_MATH)
            from = some;
            to = 2 * some;
#else
            from = 2 * some;
            to = n;
#endif
        }
    };

    // Which line of its slot each element of a batch is of.
    class LineOf {
    public:
        LineOf(const Search& call, const SearchTask& task, uint32_t i) :
            m_(call.m), line_((task.first + i) / call.m) {
            left_ = m_ - (task.first + i - line_ * m_);
            line_ -= task.line;
        }

        uint32_t next() {
            if (left_ == 0) {
                left_ = m_;
                ++line_;
            }
            --left_;
            return line_;
        }

    private:
        const uint32_t m_;
        uint32_t line_, left_;
    };

    // Every step-th key of the slot a CPU looks in, on its stack; those behind the last
    // are the largest.
    struct TopKeys {
        uint32_t keys[kTopKeys];
        uint32_t line = 0xFFFFFFFF;

        __attribute__((noinline)) void load(
            const uint32_t* from, uint32_t held, uint32_t step, uint32_t of
        ) {
            if (line == of) {
                return;
            }
            line = of;
            for (uint32_t i = 0; i < kTopKeys; ++i) {
                keys[i] = i * step < held ? from[i * step] : 0xFFFFFFFF;
            }
        }
    };

    // `at`, moved by `by` bytes where the key `by` - 4 behind it is less than `x`.
    __attribute__((always_inline)) inline uint32_t moved(
        uint32_t at, uint32_t key, uint32_t x, uint32_t by
    ) {
        return at + (-uint32_t(key < x) & by);
    }

    // What a place among the keys becomes: a result, or the block to read.
    struct Placed {
        const Search& call;
        const Topmost top;
        const uint32_t held;
        uint32_t* const places;
        uint32_t* const counts;
        uint8_t* const flags;

        // `count` keys of the line are less than `x`; the next is at `behind`.
        __attribute__((always_inline)) void operator()(
            uint32_t i, uint32_t count, uint32_t x, uint32_t behind
        ) const {
            if (call.shift != 0) {
                uint32_t word = count == 0 ? kBeforeAll : count - 1;
                if (call.hits && count < held && *words_at(behind) == x) {
                    word |= kIsNext;
                }
                places[i] = word;
            } else if (call.hits) {
                flags[i] = count < held && !top.is(x) && *words_at(behind) == x;
            } else {
                counts[i] = top.is(x) ? call.n : count;
            }
        }
    };

    inline Placed placed_of(const Search& call, const SearchTask& task, uint32_t at) {
        const uint32_t out = out_at(call, at, task.first);
        return {
            call,
            Topmost(call),
            held_of(call),
            words_at(at + kBatchPlacesAt),
            words_at(out),
            reinterpret_cast<uint8_t*>(uintptr_t(out))
        };
    }

    // Halves over the slot's keys for elements `from` to `to`, four side by side.
    __attribute__((noinline)) inline void find_by_fours(
        const Search& call,
        const SearchTask& task,
        uint32_t slot,
        uint32_t at,
        uint32_t from,
        uint32_t to,
        TopKeys& top
    ) {
        const uint32_t held = held_of(call);
        const uint32_t step = call.group == 1 ? top_step(held) : 0;
        if (step != 0) {
            top.load(words_at(slot), held, step, task.line);
        }
        const Placed put = placed_of(call, task, at);
        const uint32_t* const keys = words_at(at + kBatchKeysAt);
        const uint32_t right = call.right;
        LineOf line(call, task, from);
        for (uint32_t i = from; i < to; i += 4) {
            const uint32_t some = to - i < 4 ? to - i : 4;
            uint32_t a = keys[i], b = some > 1 ? keys[i + 1] : 0;
            uint32_t c = some > 2 ? keys[i + 2] : 0, d = some > 3 ? keys[i + 3] : 0;
            a += right;
            b += right;
            c += right;
            d += right;
            uint32_t begin[4] = {slot, slot, slot, slot};
            uint32_t p = slot, q = slot, r = slot, s = slot, left = held;
            if (step != 0) {
                const uint32_t base = reinterpret_cast<uintptr_t>(top.keys);
                p = q = r = s = base;
                for (uint32_t by = kTopKeys * 2; by >= 4; by /= 2) {
                    p = moved(p, *words_at(p + by - 4), a, by);
                    q = moved(q, *words_at(q + by - 4), b, by);
                    r = moved(r, *words_at(r + by - 4), c, by);
                    s = moved(s, *words_at(s + by - 4), d, by);
                }
                // the part that begins with the last that is less, or the first
                const auto part = [&](uint32_t x, uint32_t key) {
                    const uint32_t less = (x - base) / 4 + (*words_at(x) < key);
                    return slot + (less == 0 ? 0 : less - 1) * step * 4;
                };
                p = part(p, a);
                q = part(q, b);
                r = part(r, c);
                s = part(s, d);
                left = step;
            } else if (call.group != 1) {
                for (uint32_t k = 0; k < some; ++k) {
                    begin[k] += line.next() * held * 4;
                }
                p = begin[0];
                q = begin[1];
                r = begin[2];
                s = begin[3];
            }
            while (left != 0) {
                const uint32_t half = left == 1 ? 1 : left / 2, by = half * 4;
                left -= half;
                const uint32_t e = *words_at(p + by - 4), f = *words_at(q + by - 4);
                const uint32_t g = *words_at(r + by - 4), h = *words_at(s + by - 4);
                p = moved(p, e, a, by);
                q = moved(q, f, b, by);
                r = moved(r, g, c, by);
                s = moved(s, h, d, by);
            }
            put(i, (p - begin[0]) / 4, a, p);
            if (some > 1) {
                put(i + 1, (q - begin[1]) / 4, b, q);
            }
            if (some > 2) {
                put(i + 2, (r - begin[2]) / 4, c, r);
            }
            if (some > 3) {
                put(i + 3, (s - begin[3]) / 4, d, s);
            }
        }
    }

    // And the block that came for each: `less` keys of it are less than `x`.
    struct Ended {
        const Search& call;
        const Topmost top;
        uint32_t* const counts;
        uint8_t* const flags;

        __attribute__((always_inline)) void operator()(
            uint32_t i, uint32_t word, uint32_t x, uint32_t block, uint32_t behind
        ) const {
            // behind the last key that is less, or that key of block 0 that none is
            const uint32_t less = (
                (behind - block) / 4 + ((word & kBeforeAll) ? 0 : 1)
            );
            if (call.hits) {
                flags[i] = (
                    (word & kIsNext) != 0 ||
                    (less >> call.shift == 0 && *words_at(block + less * 4) == x)
                ) && !top.is(x);
            } else {
                const uint32_t count = (
                    ((word & kBlockMask) << call.shift) + less
                );
                counts[i] = top.is(x) ? call.n : count;
            }
        }
    };

    inline Ended ended_of(const Search& call, const SearchTask& task, uint32_t at) {
        const uint32_t out = out_at(call, at, task.first);
        return {
            call,
            Topmost(call),
            words_at(out),
            reinterpret_cast<uint8_t*>(uintptr_t(out))
        };
    }

    __attribute__((noinline)) inline void end_by_fours(
        const Search& call,
        const SearchTask& task,
        uint32_t at,
        uint32_t from,
        uint32_t to
    ) {
        const Ended put = ended_of(call, task, at);
        const uint32_t* const keys = words_at(at + kBatchKeysAt);
        const uint32_t* const places = words_at(at + kBatchPlacesAt);
        const uint32_t right = call.right, bytes = 4u << call.shift;
        uint32_t block = at + kBatchBlocksAt + from * bytes;
        for (uint32_t i = from; i < to; i += 4, block += 4 * bytes) {
            const uint32_t some = to - i < 4 ? to - i : 4;
            const uint32_t last = some - 1;
            // fewer than four: the last one again
            const uint32_t j = last < 1 ? last : 1, k = last < 2 ? last : 2;
            const uint32_t l = last;
            const uint32_t a = keys[i] + right, b = keys[i + j] + right;
            const uint32_t c = keys[i + k] + right, d = keys[i + l] + right;
            const uint32_t t = block, u = block + j * bytes;
            const uint32_t v = block + k * bytes, w = block + l * bytes;
            uint32_t p = t, q = u, r = v, s = w;
            for (uint32_t by = bytes / 2; by >= 4; by /= 2) {
                const uint32_t e = *words_at(p + by), f = *words_at(q + by);
                const uint32_t g = *words_at(r + by), h = *words_at(s + by);
                p = moved(p, e, a, by);
                q = moved(q, f, b, by);
                r = moved(r, g, c, by);
                s = moved(s, h, d, by);
            }
            put(i, places[i], a, t, p);
            put(i + j, places[i + j], b, u, q);
            put(i + k, places[i + k], c, v, r);
            put(i + l, places[i + l], d, w, s);
        }
    }

#if defined(TRISC_PACK)
    using Bytes = vuint32m4_t;

    // Results of elements `i` on: counts, or 1 where one is there.
    inline __attribute__((always_inline)) void write_ended(
        const Topmost top,
        const Search& call,
        const Lanes x,
        Lanes count,
        vbool8_t there,
        uint32_t* counts,
        uint8_t* flags,
        uint32_t i,
        size_t vl
    ) {
        const auto all = __riscv_vmseq_vx_u32m4_b8(x, top.key, vl);
        if (call.hits) {
            if (top.some) {
                there = __riscv_vmandn_mm_b8(there, all, vl);
            }
            const auto flag = (
                __riscv_vmerge_vxm_u8m1(__riscv_vmv_v_x_u8m1(0, vl), 1, there, vl)
            );
            __riscv_vse8_v_u8m1(flags + i, flag, vl);
            return;
        }
        if (top.some) {
            count = __riscv_vmerge_vxm_u32m4(count, call.n, all, vl);
        }
        __riscv_vse32_v_u32m4(counts + i, count, vl);
    }

    inline void fill_largest(uint32_t* to, uint32_t n) {
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            __riscv_vse32_v_u32m4(to, __riscv_vmv_v_x_u32m4(0xFFFFFFFF, vl), vl);
            to += vl;
            n -= vl;
        }
    }

    // find_by_fours() by vectors, which load from as many places at once.
    __attribute__((noinline)) inline void find_by_vectors(
        const Search& call,
        const SearchTask& task,
        uint32_t slot,
        uint32_t at,
        uint32_t from,
        uint32_t to
    ) {
        const uint32_t held = held_of(call);
        const Placed put = placed_of(call, task, at);
        uint32_t* const keys = words_at(at + kBatchKeysAt);
        uint32_t* const places = put.places;
        const bool grouped = call.group != 1;
        if (grouped) {
            LineOf line(call, task, from);
            for (uint32_t i = from; i < to; ++i) {
                places[i] = line.next() * held * 4;
            }
            settle_stores(reinterpret_cast<uintptr_t>(places + to - 1));
        }
        for (uint32_t i = from; i < to;) {
            const size_t vl = __riscv_vsetvl_e32m4(to - i);
            const Lanes x = (
                __riscv_vadd_vx_u32m4(__riscv_vle32_v_u32m4(keys + i, vl), call.right, vl)
            );
            Bytes p = grouped ? __riscv_vle32_v_u32m4(places + i, vl)
                              : __riscv_vmv_v_x_u32m4(0, vl);
            const Bytes begin = p;
            for (uint32_t left = held; left != 0;) {
                const uint32_t half = left == 1 ? 1 : left / 2;
                left -= half;
                const Lanes k = (
                    __riscv_vluxei32_v_u32m4(words_at(slot) + half - 1, p, vl)
                );
                p = __riscv_vadd_vx_u32m4_mu(
                    __riscv_vmsltu_vv_u32m4_b8(k, x, vl), p, p, half * 4, vl
                );
            }
            const Lanes count = (
                __riscv_vsrl_vx_u32m4(__riscv_vsub_vv_u32m4(p, begin, vl), 2, vl)
            );
            const Lanes next = call.hits
                ? __riscv_vluxei32_v_u32m4(words_at(slot), p, vl)
                : count;
            const auto there = (
                __riscv_vmand_mm_b8(
                    __riscv_vmseq_vv_u32m4_b8(next, x, vl),
                    __riscv_vmsltu_vx_u32m4_b8(count, held, vl),
                    vl
                )
            );
            if (call.shift != 0) {
                Lanes word = __riscv_vsub_vx_u32m4(count, 1, vl);
                word = __riscv_vmerge_vxm_u32m4(
                    word, kBeforeAll, __riscv_vmseq_vx_u32m4_b8(count, 0, vl), vl
                );
                if (call.hits) {
                    word = __riscv_vor_vx_u32m4_mu(there, word, word, kIsNext, vl);
                }
                __riscv_vse32_v_u32m4(places + i, word, vl);
            } else {
                write_ended(put.top, call, x, count, there, put.counts, put.flags, i, vl);
            }
            i += vl;
        }
    }

    __attribute__((noinline)) inline void end_by_vectors(
        const Search& call,
        const SearchTask& task,
        uint32_t at,
        uint32_t from,
        uint32_t to
    ) {
        const Ended put = ended_of(call, task, at);
        const uint32_t* const keys = words_at(at + kBatchKeysAt);
        const uint32_t* const places = words_at(at + kBatchPlacesAt);
        const uint32_t* const blocks = words_at(at + kBatchBlocksAt);
        const uint32_t each = 1u << call.shift;
        for (uint32_t i = from; i < to;) {
            const size_t vl = __riscv_vsetvl_e32m4(to - i);
            const Lanes x = (
                __riscv_vadd_vx_u32m4(__riscv_vle32_v_u32m4(keys + i, vl), call.right, vl)
            );
            const Bytes block = __riscv_vsll_vx_u32m4(
                __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), i, vl), call.shift + 2, vl
            );
            Bytes p = block;
            for (uint32_t half = each / 2; half != 0; half /= 2) {
                const Lanes k = __riscv_vluxei32_v_u32m4(blocks + half, p, vl);
                p = __riscv_vadd_vx_u32m4_mu(
                    __riscv_vmsltu_vv_u32m4_b8(k, x, vl), p, p, half * 4, vl
                );
            }
            const Lanes word = __riscv_vle32_v_u32m4(places + i, vl);
            const Lanes first = __riscv_vand_vx_u32m4(word, kBeforeAll, vl);
            const Lanes less = __riscv_vadd_vv_u32m4(
                __riscv_vsrl_vx_u32m4(__riscv_vsub_vv_u32m4(p, block, vl), 2, vl),
                __riscv_vmerge_vxm_u32m4(
                    __riscv_vmv_v_x_u32m4(1, vl),
                    0,
                    __riscv_vmsne_vx_u32m4_b8(first, 0, vl),
                    vl
                ),
                vl
            );
            auto there = __riscv_vmsne_vx_u32m4_b8(less, each, vl);
            Lanes count = less;
            if (call.hits) {
                // the key behind a block is another's: its first, or none
                const Lanes next = __riscv_vluxei32_v_u32m4(
                    blocks,
                    __riscv_vadd_vv_u32m4(block, __riscv_vsll_vx_u32m4(less, 2, vl), vl),
                    vl
                );
                there = __riscv_vmor_mm_b8(
                    __riscv_vmand_mm_b8(there, __riscv_vmseq_vv_u32m4_b8(next, x, vl), vl),
                    __riscv_vmsgtu_vx_u32m4_b8(word, kIsNext - 1, vl),
                    vl
                );
            } else {
                count = __riscv_vadd_vv_u32m4(
                    __riscv_vsll_vx_u32m4(
                        __riscv_vand_vx_u32m4(word, kBlockMask, vl), call.shift, vl
                    ),
                    less,
                    vl
                );
            }
            write_ended(put.top, call, x, count, there, put.counts, put.flags, i, vl);
            i += vl;
        }
    }

    // ---- searches in DRAM: pack alone ----

    // The value `place` of the line store, out of the 64 bytes at `at` that hold it.
    inline uint32_t key_in(uint32_t at, uint32_t place, uint8_t type) {
        const uint32_t shift = item_shift(type);
        at += (place << shift) & 63;
        if (type == kU8) {
            return *reinterpret_cast<const uint8_t*>(uintptr_t(at));
        }
        uint32_t x = (
            type == kBf16 ? *reinterpret_cast<const uint16_t*>(uintptr_t(at)) << 16
                          : *words_at(at)
        );
        if (type == kI32) {
            return x ^ 0x80000000u;
        }
        x = x == 0x80000000u ? 0 : x;
        const bool nan = (x & 0x7FFFFFFF) > 0x7F800000;
        x = nan ? 0xFFFFFFFF : x ^ (uint32_t(int32_t(x) >> 31) | 0x80000000u);
        return type == kBf16 ? x >> 16 : x;
    }

    inline void walk_step(
        const Search& call, const SearchTask& task, uint32_t at, uint32_t step
    ) {
        uint32_t* const places = words_at(at + kBatchPlacesAt);
        const uint32_t* const keys = words_at(at + kBatchKeysAt);
        const uint32_t blocks = at + kBatchBlocksAt;
        const Topmost top(call);
        const Ended put = ended_of(call, task, at);
        LineOf line(call, task, 0);
        for (uint32_t i = 0; i < task.n; ++i) {
            const uint32_t begin = (
                call.source_first + (task.line + line.next()) * call.n
            );
            if (step == kWalkBegin) {
                places[i] = begin;
                continue;
            }
            const uint32_t x = keys[i] + call.right, place = places[i];
            if (step == kWalkStep) {
                const uint32_t key = (
                    key_in(blocks + i * 64, place + task.half - 1, call.type)
                );
                places[i] = place + (key < x ? task.half : 0);
                continue;
            }
            const uint32_t count = place - begin;
            if (call.hits) {
                put.flags[i] = (
                    count < call.n && !top.is(x) &&
                    key_in(blocks + i * 64, place, call.type) == x
                );
            } else {
                put.counts[i] = top.is(x) ? call.n : count;
            }
        }
        stored(
            step == kWalkEnd ? out_at(call, at, task.first) +
                    ((task.n - 1) << out_shift(call))
                             : at + kBatchPlacesAt + (task.n - 1) * 4
        );
    }

    // A page of a line's keys, the largest behind its last, and the samples of it.
    inline void turn_page(const Search& call, const SearchTask& task, uint32_t at) {
        uint32_t* const keys = words_at(at + kBatchKeysAt);
        to_keys(task.raw, keys, task.n, call.type, false);
        fill_largest(keys + task.n, kPageItems - task.n);
        settle_stores(reinterpret_cast<uintptr_t>(keys + kPageItems - 1));
        if (call.shift != 0) {
            const uint32_t in = task.first - task.line * pages_for(call.n);
            uint32_t* to = words_at(samples_at(call, at, in));
            for (uint32_t i = 0; i < task.n; i += 1u << call.shift) {
                *to++ = keys[i];
            }
            stored(reinterpret_cast<uintptr_t>(to - 1));
        }
    }

    inline void load_keys(const Search& call, uint32_t arena, uint32_t slot) {
        const LoadTask task = (
            reinterpret_cast<const LoadTask*>(uintptr_t(arena + kSearchLoadsAt))[slot]
        );
        uint32_t* const keys = words_at(slot_at(call, arena, slot));
        if (task.raw != 0) {
            to_keys(task.raw, keys, task.n, call.type, false);
        }
        const uint32_t step = top_step(task.n);
        const uint32_t behind = step == 0 ? 0 : -task.n & (step - 1);
        fill_largest(keys + task.n, behind);
        settle_stores(reinterpret_cast<uintptr_t>(keys + task.n + behind) - 4);
    }
#endif

    inline bool search_step(
        km::Compute& compute,
        const Search& call,
        uint32_t arena,
        uint32_t word,
        TopKeys& top,
        [[maybe_unused]] uint32_t drained,
        [[maybe_unused]] uint32_t done
    ) {
        const uint32_t step = word >> 8, which = word & 255;
        const uint32_t at = batch_at(arena, which);
        // a CPU's last store, which must be in L1 before it says that it is done
        const auto result = [&](const SearchTask& task, uint32_t i) {
            return out_at(call, at, task.first) + (i << out_shift(call));
        };
        const SearchTask task = (
            reinterpret_cast<const SearchTask*>(uintptr_t(arena + kSearchTasksAt))
                [which < kSearchBatches ? which : 0]
        );
        if (step == kLoadKeys) {
            PACK((load_keys(call, arena, which)));
            join_ways(compute);
            return true;
        }
        if (step == kTurnPage || step == kWalkStep || step == kWalkEnd) {
            PACK((step == kTurnPage ? turn_page(call, task, at)
                                    : walk_step(call, task, at, step)));
        } else if (step == kEndBlocks) {
            const OwnPart part(task.n);
#if defined(TRISC_PACK)
            end_by_vectors(call, task, at, part.from, part.to);
            settle_stores(result(task, part.to - 1));
#else
            end_by_fours(call, task, at, part.from, part.to);
            stored(result(task, part.to == 0 ? 0 : part.to - 1));
#endif
        } else {
#if defined(TRISC_PACK)
            uint32_t* const keys = words_at(at + kBatchKeysAt);
            to_keys(task.raw, keys, task.n, call.type, false);
            settle_stores(reinterpret_cast<uintptr_t>(keys + task.n - 1));
            if (step == kWalkBegin) {
                walk_step(call, task, at, step);
            }
#endif
            join_ways(compute);
            if (step != kWalkBegin) {
                const OwnPart part(task.n);
                const uint32_t slot = slot_at(call, arena, task.slot);
                const uint32_t last = part.to == 0 ? 0 : part.to - 1;
                const uint32_t wrote = (
                    call.shift ? at + kBatchPlacesAt + last * 4 : result(task, last)
                );
#if defined(TRISC_PACK)
                find_by_vectors(call, task, slot, at, part.from, part.to);
                settle_stores(wrote);
#else
                find_by_fours(call, task, slot, at, part.from, part.to, top);
                stored(wrote);
#endif
            }
        }
        join_ways(compute);
#if defined(TRISC_PACK)
        if (step == kFindBlocks) {
            return give(compute, drained, 1) &&
                give(compute, done, kReadBlocks << 8 | which);
        }
        if (step == kWalkBegin || step == kWalkStep || step == kWalkEnd) {
            if (!give(compute, drained, 1) || step != kWalkEnd) {
                return true;
            }
        }
        return give(compute, done, kWriteOut << 8 | which);
#else
        return true;
#endif
    }

    inline void search(
        km::Compute& compute, uint32_t work, uint32_t drained, uint32_t done
    ) {
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        TopKeys top;
        while (take(compute, work, word) && word != kEnd) {
            invalidate_l1_cache();
            const Search& call = *reinterpret_cast<const Search*>(arena);
            if (!search_step(compute, call, arena, word, top, drained, done)) {
                return;
            }
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
