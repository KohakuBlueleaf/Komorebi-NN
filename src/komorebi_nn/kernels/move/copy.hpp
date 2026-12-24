// Compute's part of a move: pack copies each list's blocks into their page with vector
// loads and stores, then tells mover B of the page and mover A of the lists read.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
#include "../common/tokens.hpp"
#include "lists.hpp"

#if defined(TRISC_PACK)
#include <riscv_vector.h>

namespace nn {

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

    inline void copy_piece(const Piece& piece, uint32_t item) {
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
        if (item == 1) {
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

    inline void copy_lists(
        km::Compute& compute, uint32_t work, uint32_t done, uint32_t drained
    ) {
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
            invalidate_l1_cache();
            const List list = *reinterpret_cast<const List*>(at);
            const Piece* piece = reinterpret_cast<const Piece*>(at + sizeof(List));
            for (uint32_t i = 0; i < list.count; ++i) {
                copy_piece(piece[i], list.item);
            }
            invalidate_l1_cache();
            if (list.last && !give(compute, done, list.slot)) {
                return;
            }
            if (list.drained && !give(compute, drained, 1)) {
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
