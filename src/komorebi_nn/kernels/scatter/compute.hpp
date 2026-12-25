// Pack's part of a scatter: applies the entries of a group to its pages in L1, the
// sums in 32 bits, and sums a sender's crowded block into pages.
#pragma once

#include <stdint.h>

#include "../common/lanes.hpp"
#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "scatter.h"

#if (defined(COMPILE_FOR_TRISC) && defined(TRISC_PACK)) || defined(NN_HOST_CARD)

namespace nn {

#if defined(NN_HOST_CARD)
    // join(from, to, n, type, op): what the n elements of 32 bits at `to` become when
    // the n of `type` at `from` come. The larger and smaller of a NaN and a number are
    // the NaN. store_as(from, to, n, type): 32-bit elements as `type`, to nearest
    // even.
    void join(uint32_t from, uint32_t to, uint32_t n, uint8_t type, uint8_t op);
    void store_as(uint32_t from, uint32_t to, uint32_t n, uint8_t type);
    // `word` of 32 bits joins the real element at `to`.
    void join_real(uint32_t to, uint32_t word, uint8_t op);

    inline void widen_16(uint32_t from, uint32_t to) {
        join(from, to, 16, kBf16, kPut);
    }

    inline void narrow_16(uint32_t from, uint32_t to) {
        store_as(from, to, 16, kBf16);
    }

    // 16 reals of a page take the sum of 16 of the source.
    void add_native_16(uint32_t to, uint32_t from, uint8_t type);
#else
    inline vfloat32m4_t as_f(Lanes x) {
        return __riscv_vreinterpret_v_u32m4_f32m4(x);
    }

    inline vint32m4_t as_i(Lanes x) {
        return __riscv_vreinterpret_v_u32m4_i32m4(x);
    }

    // What x held becomes when y comes. The larger and the smaller of a NaN and a
    // number are the NaN.
    __attribute__((always_inline)) inline Lanes joined(
        Lanes x, Lanes y, uint8_t op, bool real, size_t vl
    ) {
        if (op == kPut) {
            return y;
        }
        if (!real) {
            return (
                op == kSum
                    ? __riscv_vadd_vv_u32m4(x, y, vl)
                    : op == kProduct
                        ? __riscv_vmul_vv_u32m4(x, y, vl)
                        : __riscv_vreinterpret_v_i32m4_u32m4(
                            op == kLargest ? __riscv_vmax_vv_i32m4(as_i(x), as_i(y), vl)
                                           : __riscv_vmin_vv_i32m4(as_i(x), as_i(y), vl)
                        )
            );
        }
        const vfloat32m4_t a = as_f(x), b = as_f(y);
        if (op == kSum || op == kProduct) {
            return (
                __riscv_vreinterpret_v_f32m4_u32m4(
                    op == kSum
                        ? __riscv_vfadd_vv_f32m4(a, b, vl)
                        : __riscv_vfmul_vv_f32m4(a, b, vl)
                )
            );
        }
        const Lanes most = (
            __riscv_vreinterpret_v_f32m4_u32m4(
                op == kLargest
                    ? __riscv_vfmax_vv_f32m4(a, b, vl)
                    : __riscv_vfmin_vv_f32m4(a, b, vl)
            )
        );
        const Lanes one = (
            __riscv_vmerge_vvm_u32m4(most, x, __riscv_vmfne_vv_f32m4_b8(a, a, vl), vl)
        );
        return (
            __riscv_vmerge_vvm_u32m4(one, y, __riscv_vmfne_vv_f32m4_b8(b, b, vl), vl)
        );
    }

    // Sums of reals, the commonest join, with groups of eight registers.
    __attribute__((noinline)) void add_fp32(uint32_t from, uint32_t to, uint32_t n) {
        const float* y = reinterpret_cast<const float*>(from);
        float* x = reinterpret_cast<float*>(to);
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m8(n);
            const vfloat32m8_t a = __riscv_vle32_v_f32m8(x, vl);
            const vfloat32m8_t b = __riscv_vle32_v_f32m8(y, vl);
            __riscv_vse32_v_f32m8(x, __riscv_vfadd_vv_f32m8(a, b, vl), vl);
            x += vl;
            y += vl;
            n -= vl;
        }
    }

    __attribute__((noinline)) void add_bf16(uint32_t from, uint32_t to, uint32_t n) {
        const uint16_t* y = reinterpret_cast<const uint16_t*>(from);
        float* x = reinterpret_cast<float*>(to);
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m8(n);
            const vuint32m8_t half = (
                __riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4(y, vl), vl)
            );
            const vfloat32m8_t b = (
                __riscv_vreinterpret_v_u32m8_f32m8(__riscv_vsll_vx_u32m8(half, 16, vl))
            );
            const vfloat32m8_t a = __riscv_vle32_v_f32m8(x, vl);
            __riscv_vse32_v_f32m8(x, __riscv_vfadd_vv_f32m8(a, b, vl), vl);
            x += vl;
            y += vl;
            n -= vl;
        }
    }

    // Pages of bf16 to and from 32 bits, with groups of eight registers. In place:
    // ascending, with the source ahead of the target.
    __attribute__((noinline)) void widen_bf16(uint32_t from, uint32_t to, uint32_t n) {
        const uint16_t* y = reinterpret_cast<const uint16_t*>(from);
        uint32_t* x = reinterpret_cast<uint32_t*>(to);
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m8(n);
            const vuint32m8_t half = (
                __riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4(y, vl), vl)
            );
            __riscv_vse32_v_u32m8(x, __riscv_vsll_vx_u32m8(half, 16, vl), vl);
            x += vl;
            y += vl;
            n -= vl;
        }
    }

    __attribute__((noinline)) void narrow_bf16(uint32_t from, uint32_t to, uint32_t n) {
        const uint32_t* x = reinterpret_cast<const uint32_t*>(from);
        uint16_t* y = reinterpret_cast<uint16_t*>(to);
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m8(n);
            __riscv_vse16_v_u16m4(
                y,
                __riscv_vnclipu_wx_u16m4(
                    __riscv_vle32_v_u32m8(x, vl), 16, __RISCV_VXRM_RNE, vl
                ),
                vl
            );
            x += vl;
            y += vl;
            n -= vl;
        }
    }

    // 16 reals of a page take the sum of 16 of the source, in one pass: the same bits
    // as widened, added once and narrowed.
    __attribute__((noinline)) void add_native_16(
        uint32_t to, uint32_t from, uint8_t type
    ) {
        const size_t vl = __riscv_vsetvl_e32m4(16);
        if (type == kBf16) {
            const auto wide = [&](uint32_t at) {
                const vuint16m2_t half = (
                    __riscv_vle16_v_u16m2(reinterpret_cast<const uint16_t*>(at), vl)
                );
                return (
                    __riscv_vreinterpret_v_u32m4_f32m4(
                        __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(half, vl), 16, vl)
                    )
                );
            };
            const vfloat32m4_t sum = __riscv_vfadd_vv_f32m4(wide(to), wide(from), vl);
            __riscv_vse16_v_u16m2(
                reinterpret_cast<uint16_t*>(to),
                __riscv_vnclipu_wx_u16m2(
                    __riscv_vreinterpret_v_f32m4_u32m4(sum), 16, __RISCV_VXRM_RNE, vl
                ),
                vl
            );
            return;
        }
        float* x = reinterpret_cast<float*>(to);
        __riscv_vse32_v_f32m4(
            x,
            __riscv_vfadd_vv_f32m4(
                __riscv_vle32_v_f32m4(x, vl),
                __riscv_vle32_v_f32m4(reinterpret_cast<const float*>(from), vl),
                vl
            ),
            vl
        );
    }

    __attribute__((noinline)) void join(
        uint32_t from, uint32_t to, uint32_t n, uint8_t type, uint8_t op
    ) {
        if (op == kPut && type == kBf16) {
            widen_bf16(from, to, n);
            return;
        }
        if (op == kSum && type == kFp32) {
            add_fp32(from, to, n);
            return;
        }
        if (op == kSum && type == kBf16) {
            add_bf16(from, to, n);
            return;
        }
        const bool real = type == kBf16 || type == kFp32;
        const uint32_t item = item_shift(type);
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            uint32_t* at = reinterpret_cast<uint32_t*>(to);
            const Lanes y = lanes_of(from, type, vl);
            const Lanes x = op == kPut ? y : __riscv_vle32_v_u32m4(at, vl);
            __riscv_vse32_v_u32m4(at, joined(x, y, op, real, vl), vl);
            from += vl << item;
            to += vl * 4;
            n -= vl;
        }
    }

    __attribute__((noinline)) void store_as(
        uint32_t from, uint32_t to, uint32_t n, uint8_t type
    ) {
        if (type == kBf16) {
            narrow_bf16(from, to, n);
            return;
        }
        const uint32_t* source = reinterpret_cast<const uint32_t*>(from);
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            const Lanes x = __riscv_vle32_v_u32m4(source, vl);
            if (type == kU8) {
                const auto half = __riscv_vnsrl_wx_u16m2(x, 0, vl);
                const auto byte = __riscv_vnsrl_wx_u8m1(half, 0, vl);
                __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t*>(to), byte, vl);
                to += vl;
            } else {
                __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t*>(to), x, vl);
                to += vl * 4;
            }
            source += vl;
            n -= vl;
        }
    }

    // One element: the vector unit alone adds reals here, one register and vl 1.
    __attribute__((always_inline)) inline void join_real(
        uint32_t to, uint32_t word, uint8_t op
    ) {
        const size_t vl = __riscv_vsetvl_e32m1(1);
        float* at = reinterpret_cast<float*>(to);
        const vfloat32m1_t y = (
            __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(word, vl))
        );
        const vfloat32m1_t x = __riscv_vle32_v_f32m1(at, vl);
        vfloat32m1_t z;
        if (op == kSum) {
            z = __riscv_vfadd_vv_f32m1(x, y, vl);
        } else if (op == kProduct) {
            z = __riscv_vfmul_vv_f32m1(x, y, vl);
        } else {
            // the larger and the smaller of a NaN and a number are the NaN
            z = (
                op == kLargest
                    ? __riscv_vfmax_vv_f32m1(x, y, vl)
                    : __riscv_vfmin_vv_f32m1(x, y, vl)
            );
            z = (
                __riscv_vmerge_vvm_f32m1(z, x, __riscv_vmfne_vv_f32m1_b32(x, x, vl), vl)
            );
            z = (
                __riscv_vmerge_vvm_f32m1(z, y, __riscv_vmfne_vv_f32m1_b32(y, y, vl), vl)
            );
        }
        __riscv_vse32_v_f32m1(at, z, vl);
    }

    // 16 elements of a row, bf16 in the page and 32 bits in the sums.
    __attribute__((noinline)) void widen_16(uint32_t from, uint32_t to) {
        const size_t vl = __riscv_vsetvl_e32m4(16);
        const vuint16m2_t half = (
            __riscv_vle16_v_u16m2(reinterpret_cast<const uint16_t*>(from), vl)
        );
        __riscv_vse32_v_u32m4(
            reinterpret_cast<uint32_t*>(to),
            __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(half, vl), 16, vl),
            vl
        );
    }

    __attribute__((noinline)) void narrow_16(uint32_t from, uint32_t to) {
        const size_t vl = __riscv_vsetvl_e32m4(16);
        const vuint32m4_t x = (
            __riscv_vle32_v_u32m4(reinterpret_cast<const uint32_t*>(from), vl)
        );
        __riscv_vse16_v_u16m2(
            reinterpret_cast<uint16_t*>(to),
            __riscv_vnclipu_wx_u16m2(x, 16, __RISCV_VXRM_RNE, vl),
            vl
        );
    }
#endif

    // The type of an element of `type` in 32 bits.
    inline uint8_t wide_of(uint8_t type) {
        return type == kBf16 || type == kFp32 ? kFp32 : kI32;
    }

    inline uint32_t* words(uint32_t address) {
        return reinterpret_cast<uint32_t*>(uintptr_t(address));
    }

    // What an element of 32 bits holds that nothing has come to: the op's neutral one.
    inline uint32_t neutral_of(uint8_t type, uint8_t op) {
        const bool real = type == kBf16 || type == kFp32;
        if (op == kSum) {
            return real ? 0x80000000u : 0;  // -0.0 + x is x, bit for bit
        }
        if (op == kLargest) {
            return real ? 0xFF800000u : 0x80000000u;
        }
        return real ? 0x7F800000u : 0x7FFFFFFFu;
    }

    // The element at `to` of 32 bits becomes what it is with `word`.
    template <uint8_t op, bool real>
    __attribute__((always_inline)) inline void join_one(uint32_t to, uint32_t word) {
        uint32_t& at = *words(to);
        if (op == kPut) {
            at = word;
        } else if (real) {
            join_real(to, word, op);
        } else if (op == kSum) {
            at += word;
        } else if (op == kProduct) {
            at *= word;
        } else {
            const int32_t x = at, y = word;
            at = op == kLargest ? (x > y ? x : y) : (x < y ? x : y);
        }
    }

    // The updates of `count` elements from entry `e` on, into the page at `page`; a
    // page of sums joins it whole.
    template <uint8_t op, bool real>
    __attribute__((noinline)) void elements(
        uint32_t page,
        const Entry* entries,
        const uint16_t* links,
        uint32_t e,
        uint32_t count
    ) {
        for (; count != 0; --count, e = links[e]) {
            const uint32_t key = entries[e].key, word = entries[e].word;
            if (key & kSummed) {
                join(word, page, kPageItems, real ? kFp32 : kI32, op);
            } else {
                join_one<op, real>(page + (key & (kPageItems - 1)) * 4, word);
            }
        }
    }

    // The sender's block summed into the pages of `job`.
    template <uint8_t op, bool real>
    __attribute__((noinline)) void sum_block(const CombineJob& job, uint32_t neutral) {
        uint32_t* out = words(job.out);
        for (uint32_t i = 0; i < job.groups * kPageItems; ++i) {
            out[i] = neutral;
        }
        const uint32_t* keys = words(job.keys);
        const uint32_t* values = words(job.values);
        for (uint32_t i = 0; i < job.count; ++i) {
            const uint32_t key = keys[i];
            join_one<op, real>(
                job.out + (key - (job.first << kPageShift)) * 4, values[i]
            );
        }
    }

// The call of `f<op, real>` for the call's op and type.
#define NN_FOR_OP(op, real, f, ...)           \
    switch ((op) * 2 + (real)) {              \
        case kPut * 2:                        \
            f<kPut, false>(__VA_ARGS__);      \
            break;                            \
        case kPut * 2 + 1:                    \
            f<kPut, true>(__VA_ARGS__);       \
            break;                            \
        case kSum * 2:                        \
            f<kSum, false>(__VA_ARGS__);      \
            break;                            \
        case kSum * 2 + 1:                    \
            f<kSum, true>(__VA_ARGS__);       \
            break;                            \
        case kProduct * 2:                    \
            f<kProduct, false>(__VA_ARGS__);  \
            break;                            \
        case kProduct * 2 + 1:                \
            f<kProduct, true>(__VA_ARGS__);   \
            break;                            \
        case kLargest * 2:                    \
            f<kLargest, false>(__VA_ARGS__);  \
            break;                            \
        case kLargest * 2 + 1:                \
            f<kLargest, true>(__VA_ARGS__);   \
            break;                            \
        case kSmallest * 2:                   \
            f<kSmallest, false>(__VA_ARGS__); \
            break;                            \
        default:                              \
            f<kSmallest, true>(__VA_ARGS__);  \
            break;                            \
    }

#if defined(NN_HOST_CARD)
    // The `cols` elements of `type` at `from` added to row `row` of a row of tiles
    // whose first page lies at `tiles`, in 32 bits.
    void add_tile_row(
        uint32_t from, uint32_t tiles, uint32_t row, uint32_t cols, uint8_t type
    );
#else
    __attribute__((noinline)) void add_tile_row(
        uint32_t from, uint32_t tiles, uint32_t row, uint32_t cols, uint8_t type
    ) {
        const uint32_t first = ((row & 16) << 5 | (row & 15) << 4) * 4;
        const bool halves = type == kBf16;
        for (uint32_t c = 0; c < cols; c += 16) {
            const size_t vl = __riscv_vsetvl_e32m4(least(cols - c, 16));
            float* to = reinterpret_cast<float*>(
                tiles + (c >> 5) * 4096 + first + (c & 16) * 64
            );
            const vfloat32m4_t x = __riscv_vle32_v_f32m4(to, vl);
            vfloat32m4_t y;
            if (halves) {
                const vuint32m4_t half = __riscv_vzext_vf2_u32m4(
                    __riscv_vle16_v_u16m2(
                        reinterpret_cast<const uint16_t*>(from) + c, vl
                    ),
                    vl
                );
                y = __riscv_vreinterpret_v_u32m4_f32m4(
                    __riscv_vsll_vx_u32m4(half, 16, vl)
                );
            } else {
                y = __riscv_vle32_v_f32m4(
                    reinterpret_cast<const float*>(from) + c, vl
                );
            }
            __riscv_vse32_v_f32m4(to, __riscv_vfadd_vv_f32m4(x, y, vl), vl);
        }
    }
#endif

    // A group of tile rows. A row of bf16 or u8 takes its updates in 32 bits beside the
    // page, `acc`, row r at r; a row of 32 bits takes them where it lies.
    __attribute__((noinline)) void apply_rows(
        const ApplyJob& job,
        const Scatter& call,
        const Entry* entries,
        const uint16_t* links
    ) {
        const uint32_t item = item_shift(call.type), bytes = kPageItems << item;
        const uint32_t acc = job.slot + call.acc_at;
        const bool direct = item == 2, halves = call.type == kBf16;
        const bool real = halves || call.type == kFp32;
        // a bf16 row that one entry of a whole chain reaches takes it in one pass
        uint32_t once = 0;
        if (
            halves && call.op == kSum && job.widen == job.rows &&
            job.narrow == job.rows && job.cols % 16 == 0
        ) {
            uint32_t seen = 0, twice = 0, e = job.entry;
            for (uint32_t i = 0; i < job.count; ++i, e = links[e]) {
                const uint32_t bit = 1u << (entries[e].key & 31);
                twice |= seen & bit;
                twice |= entries[e].key & kSummed ? bit : 0;
                seen |= bit;
            }
            once = seen & ~twice;
        }
        // the stretches of 16 elements of row r: in the page, and from element c on
        const auto stretches = [&](uint32_t r, auto&& take_part) {
            const uint32_t first = (r & 16) << 5 | (r & 15) << 4;
            for (uint32_t c = 0; c < job.cols; c += 16) {
                const uint32_t at = first + ((c & 16) << 4);
                take_part(
                    job.slot + (c >> 5) * bytes + (at << item),
                    c,
                    least(job.cols - c, 16)
                );
            }
        };
        const auto sums_of = [&](uint32_t r, uint32_t c) {
            return acc + (r * job.cols + c) * 4;
        };
        for (uint32_t rows = direct ? 0 : job.widen & ~once; rows; rows &= rows - 1) {
            const uint32_t r = __builtin_ctz(rows);
            stretches(r, [&](uint32_t native, uint32_t c, uint32_t n) {
                if (halves && n == 16) {
                    widen_16(native, sums_of(r, c));
                } else {
                    join(native, sums_of(r, c), n, call.type, kPut);
                }
            });
        }
        uint32_t e = job.entry;
        for (uint32_t i = 0; i < job.count; ++i, e = links[e]) {
            const uint32_t key = entries[e].key, r = key & 31;
            const uint32_t from = entries[e].word;
            const uint32_t length = (key & ~kSummed) >> kPageShift;
            // a sender's sum is in 32 bits
            const uint8_t type = key & kSummed ? wide_of(call.type) : call.type;
            if (direct && real && call.op == kSum) {
                add_tile_row(from, job.slot, r, job.cols, type);
            } else if (direct) {
                stretches(r, [&](uint32_t native, uint32_t c, uint32_t n) {
                    join(from + (c << 2), native, n, type, call.op);
                });
            } else if (once >> r & 1) {
                stretches(r, [&](uint32_t native, uint32_t c, uint32_t) {
                    add_native_16(native, from + (c << item), call.type);
                });
            } else {
                join(from, sums_of(r, 0), length, type, call.op);
            }
        }
        for (uint32_t rows = direct ? 0 : job.narrow & ~once; rows; rows &= rows - 1) {
            const uint32_t r = __builtin_ctz(rows);
            stretches(r, [&](uint32_t native, uint32_t c, uint32_t n) {
                if (halves && n == 16) {
                    narrow_16(sums_of(r, c), native);
                } else {
                    store_as(sums_of(r, c), native, n, call.type);
                }
            });
        }
    }

    // A group that is a page: of 32 bits as it lies, else widened from the slot's end
    // in place and narrowed to its start.
    __attribute__((noinline)) void apply_page(
        const ApplyJob& job,
        const Scatter& call,
        const Entry* entries,
        const uint16_t* links
    ) {
        const uint32_t page = job.slot, bytes = kPageItems << item_shift(call.type);
        const uint8_t type = call.type;
        const bool real = type == kBf16 || type == kFp32;
        if ((job.flags & kJobFirst) && bytes != 4096) {
            join(page + 4096 - bytes, page, kPageItems, type, kPut);
        }
        if (call.place == kAtRun) {
            uint32_t e = job.entry;
            for (uint32_t i = 0; i < job.count; ++i, e = links[e]) {
                const uint32_t key = entries[e].key;
                join(
                    entries[e].word,
                    page + (key & (kPageItems - 1)) * 4,
                    (key & ~kSummed) >> kPageShift,
                    key & kSummed ? wide_of(type) : type,
                    call.op
                );
            }
        } else {
            NN_FOR_OP(
                call.op, real, elements, page, entries, links, job.entry, job.count
            );
        }
        if ((job.flags & kJobLast) && bytes != 4096) {
            store_as(page, page, kPageItems, type);
        }
    }

    inline void apply_job(uint32_t at, uint32_t arena) {
        const Scatter& call = *reinterpret_cast<const Scatter*>(uintptr_t(arena));
        const ApplyJob job = *reinterpret_cast<const ApplyJob*>(uintptr_t(at));
        const Entry* entries = (
            reinterpret_cast<const Entry*>(uintptr_t(arena + call.at_store))
        );
        const uint16_t* links = reinterpret_cast<const uint16_t*>(entries + call.store);
        if (call.place == kAtRow) {
            apply_rows(job, call, entries, links);
        } else {
            apply_page(job, call, entries, links);
        }
    }

    // A sender's staged rows added into its sums, the first of them begun.
    __attribute__((noinline)) void sum_rows(
        const RowSumJob& job, uint8_t type, uint8_t op
    ) {
        const uint32_t neutral = neutral_of(type, op), length = job.stride / 4;
        for (uint32_t i = 0; i < job.fresh * length; ++i) {
            words(job.sums)[i] = neutral;
        }
        for (uint32_t i = 0; i < job.count; ++i) {
            join(
                job.row[i].from,
                job.sums + job.row[i].slot * job.stride,
                job.row[i].length,
                job.wide ? wide_of(type) : type,
                op
            );
        }
    }

    inline void combine_job(uint32_t at, uint32_t arena) {
        const Scatter& call = *reinterpret_cast<const Scatter*>(uintptr_t(arena));
        if (*words(at) != 0) {
            const RowSumJob& rows = *reinterpret_cast<const RowSumJob*>(uintptr_t(at));
            sum_rows(rows, call.type, call.op);
            return;
        }
        const CombineJob job = *reinterpret_cast<const CombineJob*>(uintptr_t(at));
        const bool real = call.type == kBf16 || call.type == kFp32;
        const uint32_t neutral = neutral_of(call.type, call.op);
        NN_FOR_OP(call.op, real, sum_block, job, neutral);
    }

}  // namespace nn

#endif

#if defined(COMPILE_FOR_TRISC) || defined(NN_HOST_CARD)

namespace nn {

    // Jobs from mover B until kEnd: sums, whose token goes to `summed` (mover A) or
    // `done` (mover B), and a group's entries (`done`).
    inline void apply_scatter(
        km::Compute& compute, uint32_t orders, uint32_t done, uint32_t summed
    ) {
        uint32_t arena = 0, word = 0;
        if (!take(compute, orders, arena)) {
            return;
        }
        while (take(compute, orders, word) && word != kEnd) {
#if defined(TRISC_PACK) || defined(NN_HOST_CARD)
            invalidate_l1_cache();
            if (word & kSumJob) {
                combine_job(word & ~(kSumJob | kForOwner), arena);
            } else {
                apply_job(word, arena);
            }
            invalidate_l1_cache();  // its stores are in L1 before the token shows them
            const bool for_sender = (word & (kSumJob | kForOwner)) == kSumJob;
            if (!give(compute, for_sender ? summed : done, 1)) {
                return;
            }
#endif
        }
    }

}  // namespace nn

#endif
