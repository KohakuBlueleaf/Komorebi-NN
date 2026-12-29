// Pack's copies: each list's blocks into their pages with vector loads and stores. A
// move is these alone: pack then tells mover B of the pages, mover A of the lists read.
#pragma once

#include <stdint.h>

#include "lists.hpp"
#include "nn_abi.h"
#include "tokens.hpp"

#if defined(TRISC_PACK)
#include <riscv_vector.h>

namespace nn {

    // The word at `at`, stored last, is read back: every store before it is in L1
    // before this CPU tells another anything, and the compiler moves none past this.
    inline void settle_stores(uint32_t at) {
        asm volatile("" : : : "memory");
        const uint32_t word = *l1_words(at & ~3u);
        asm volatile("" : : "r"(word));
        invalidate_l1_cache();
    }

    // t rows of `bytes` neighbours, 64 at most, four under way together. The registers
    // of a group take their time however few bytes there are: the group is no larger.
    __attribute__((noinline)) void run_rows(
        uint32_t from,
        uint32_t to,
        uint32_t bytes,
        uint32_t t,
        int32_t from_across,
        int32_t to_across
    ) {
        const uint32_t type = 0xC0 | (bytes > 32 ? 2 : bytes > 16);  // e8, m1 to m4
        asm volatile("vsetvl zero, %0, %1" : : "r"(bytes), "r"(type) : "vl", "vtype");
        for (; t >= 4; t -= 4) {
            asm volatile(
                "vle8.v v8, (%0)\n add %0, %0, %2\n"
                "vle8.v v12, (%0)\n add %0, %0, %2\n"
                "vle8.v v16, (%0)\n add %0, %0, %2\n"
                "vle8.v v20, (%0)\n add %0, %0, %2\n"
                "vse8.v v8, (%1)\n add %1, %1, %3\n"
                "vse8.v v12, (%1)\n add %1, %1, %3\n"
                "vse8.v v16, (%1)\n add %1, %1, %3\n"
                "vse8.v v20, (%1)\n add %1, %1, %3\n"
                : "+r"(from), "+r"(to)
                : "r"(from_across), "r"(to_across)
                : "memory",
                "v8",
                "v9",
                "v10",
                "v11",
                "v12",
                "v13",
                "v14",
                "v15",
                "v16",
                "v17",
                "v18",
                "v19",
                "v20",
                "v21",
                "v22",
                "v23"
            );
        }
        for (; t != 0; --t) {
            asm volatile("vle8.v v8, (%0)\n vse8.v v8, (%1)\n"
                :
                : "r"(from), "r"(to)
                : "memory", "v8", "v9", "v10", "v11");
            from += from_across;
            to += to_across;
        }
    }

// Columns of at most a vector register group (32 elements), top to bottom: the length
// is set once a column and two rows are under way together.
#define NN_COPY_ROWS(BITS, GROUP, SIZE)                                              \
    __attribute__((noinline)) void copy_rows##BITS(                                  \
        uint32_t from,                                                               \
        uint32_t to,                                                                 \
        uint32_t n,                                                                  \
        const uint32_t t,                                                            \
        const int32_t fs,                                                            \
        const int32_t ts,                                                            \
        const int32_t fa,                                                            \
        const int32_t ta                                                             \
    ) {                                                                              \
        using Item = uint##BITS##_t;                                                 \
        size_t vl;                                                                   \
        const auto load = [&](uint32_t at) __attribute__((always_inline)) {          \
            const auto* x = reinterpret_cast<const Item*>(at);                       \
            return fs == SIZE ? __riscv_vle##BITS##_v_u##BITS##GROUP(x, vl)          \
                              : __riscv_vlse##BITS##_v_u##BITS##GROUP(x, fs, vl);    \
        };                                                                           \
        const auto store = [&](uint32_t at, auto v) __attribute__((always_inline)) { \
            auto* y = reinterpret_cast<Item*>(at);                                   \
            if (ts == SIZE) {                                                        \
                __riscv_vse##BITS##_v_u##BITS##GROUP(y, v, vl);                      \
            } else {                                                                 \
                __riscv_vsse##BITS##_v_u##BITS##GROUP(y, ts, v, vl);                 \
            }                                                                        \
        };                                                                           \
        do {                                                                         \
            vl = __riscv_vsetvl_e##BITS##GROUP(n);                                   \
            uint32_t a = from, b = to, rows = t;                                     \
            for (; rows >= 2; rows -= 2, a += 2 * fa, b += 2 * ta) {                 \
                const auto one = load(a);                                            \
                const auto two = load(a + fa);                                       \
                store(b, one);                                                       \
                store(b + ta, two);                                                  \
            }                                                                        \
            if (rows != 0) {                                                         \
                store(b, load(a));                                                   \
            }                                                                        \
            from += fs * static_cast<int32_t>(vl);                                   \
            to += ts * static_cast<int32_t>(vl);                                     \
            n -= vl;                                                                 \
        } while (n != 0);                                                            \
    }
    NN_COPY_ROWS(8, m2, 1)
    NN_COPY_ROWS(16, m4, 2)
    NN_COPY_ROWS(32, m8, 4)
#undef NN_COPY_ROWS

    // t rows of n bytes, each widened to 32 bits.
    __attribute__((noinline)) void widen_rows(const Piece& piece) {
        uint32_t from = piece.from, to = piece.to;
        // elements side by side at both ends go a register at a time, far quicker
        const bool packed = piece.from_along == 1 && piece.to_along == 1;
        for (uint32_t t = piece.t; t != 0; --t) {
            uint32_t a = from, b = to;
            for (uint32_t n = piece.n; n != 0;) {
                const size_t vl = __riscv_vsetvl_e32m8(n);
                const auto* at = reinterpret_cast<const uint8_t*>(a);
                auto* out = reinterpret_cast<uint32_t*>(b);
                if (packed) {
                    const auto bytes = __riscv_vle8_v_u8m2(at, vl);
                    __riscv_vse32_v_u32m8(out, __riscv_vzext_vf4_u32m8(bytes, vl), vl);
                } else {
                    const auto bytes = (__riscv_vlse8_v_u8m2(at, piece.from_along, vl));
                    __riscv_vsse32_v_u32m8(
                        out, piece.to_along * 4, __riscv_vzext_vf4_u32m8(bytes, vl), vl
                    );
                }
                a += piece.from_along * static_cast<int32_t>(vl);
                b += piece.to_along * 4 * static_cast<int32_t>(vl);
                n -= vl;
            }
            from += piece.from_across;
            to += piece.to_across * 4;
        }
    }

    // The low bytes of n neighbouring words, side by side at the same place.
    __attribute__((noinline)) void narrow(uint32_t at, uint32_t n) {
        const uint32_t* from = reinterpret_cast<const uint32_t*>(at);
        uint8_t* to = reinterpret_cast<uint8_t*>(at);
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m8(n);
            const auto words = __riscv_vle32_v_u32m8(from, vl);
            const auto halves = __riscv_vnsrl_wx_u16m4(words, 0, vl);
            __riscv_vse8_v_u8m2(to, __riscv_vnsrl_wx_u8m2(halves, 0, vl), vl);
            from += vl;
            to += vl;
            n -= vl;
        }
        settle_stores(reinterpret_cast<uint32_t>(to) - 1);
    }

    inline void copy_piece(const Piece& piece, uint32_t item) {
        if (item == kWiden) {
            widen_rows(piece);
            return;
        }
        uint32_t n = piece.n, t = piece.t;
        int32_t fs = piece.from_along << item, ts = piece.to_along << item;
        int32_t fa = piece.from_across << item, ta = piece.to_across << item;
        if (t != 1) {
            const int32_t size = 1 << item, length = static_cast<int32_t>(n);
            if (fa == fs * length && ta == ts * length) {
                n *= t;
                t = 1;
            } else if ((ts != size && ta == size) || (n == 1)) {  // stores side by side
                const uint32_t rows = t;
                t = n;
                n = rows;
                int32_t swap = fs;
                fs = fa;
                fa = swap;
                swap = ts;
                ts = ta;
                ta = swap;
            }
        }
        const int32_t one = 1 << item;
        if (fs == one && ts == one && n << item <= 64) {
            run_rows(piece.from, piece.to, n << item, t, fa, ta);
        } else if (item == 1) {
            copy_rows16(piece.from, piece.to, n, t, fs, ts, fa, ta);
        } else if (item == 2) {
            copy_rows32(piece.from, piece.to, n, t, fs, ts, fa, ta);
        } else {
            copy_rows8(piece.from, piece.to, n, t, fs, ts, fa, ta);
        }
    }

}  // namespace nn
#endif

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    // Copies the list at `at`; false: gave up.
    __attribute__((noinline)) bool copy_list(
        km::Compute& compute, uint32_t at, uint32_t done, uint32_t drained
    ) {
        invalidate_l1_cache();
        const List list = *reinterpret_cast<const List*>(at);
        const Piece* piece = reinterpret_cast<const Piece*>(at + sizeof(List));
        for (uint32_t i = 0; i < list.count; ++i) {
            copy_piece(piece[i], list.item);
        }
        if (list.count != 0) {
            const Piece& last = piece[list.count - 1];
            const int32_t end = (
                (last.t - 1) * last.to_across + (last.n - 1) * last.to_along
            );
            settle_stores(last.to + (end << (list.item == kWiden ? 2 : list.item)));
        }
        return (
            (!list.last || give(compute, done, list.slot)) &&
            (!list.drained || give(compute, drained, 1))
        );
    }
#endif

    inline void copy_lists(
        km::Compute& compute, uint32_t work, uint32_t done, uint32_t drained
    ) {
        NN_PART();
        for (;;) {
            uint32_t at = 0;
            if (!take(compute, work, at)) {
                return;
            }
#if defined(TRISC_PACK)
            if (at == kEnd) {
                give(compute, done, kEnd);
                return;
            }
            if (!copy_list(compute, at, done, drained)) {
                return;
            }
#else
            if (at == kEnd) {
                return;
            }
#endif
        }
    }

}  // namespace nn

#endif
