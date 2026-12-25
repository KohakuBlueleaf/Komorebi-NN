// Pack's part of a max pooling: a vector of channels at a time through a window's
// elements, as numbers in order, with the place of the first largest.
#pragma once

#include <stdint.h>

#include "../common/lanes.hpp"
#include "../common/lists.hpp"
#include "../common/tokens.hpp"
#include "pool.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    using Ranks = vint32m4_t;

    constexpr int32_t kRankInfinity = 0x7F800000, kRankNan = 0x7FFFFFFF;
    constexpr int32_t kNanHeld = kRankNan - 1;  // as the largest: a later NaN is more

    // Integers in the order of the floats: both zeros are 0, NaN is above all.
    inline Ranks ranks_of(Lanes x, bool real, size_t vl) {
        const Ranks bits = __riscv_vreinterpret_v_u32m4_i32m4(x);
        if (!real) {
            return bits;
        }
        const Ranks size = __riscv_vand_vx_i32m4(bits, 0x7FFFFFFF, vl);
        const vbool8_t nan = __riscv_vmsgt_vx_i32m4_b8(size, kRankInfinity, vl);
        const vbool8_t minus = __riscv_vmslt_vx_i32m4_b8(bits, 0, vl);
        const Ranks rank = __riscv_vrsub_vx_i32m4_mu(minus, size, size, 0, vl);
        return __riscv_vmerge_vxm_i32m4(rank, kRankNan, nan, vl);
    }

    // The ranks at `at` as floats again.
    inline void floats_from_ranks(uint32_t* at, uint32_t n) {
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            const Lanes x = __riscv_vle32_v_u32m4(at, vl);
            const Ranks rank = __riscv_vreinterpret_v_u32m4_i32m4(x);
            const vbool8_t minus = __riscv_vmslt_vx_i32m4_b8(rank, 0, vl);
            const vbool8_t nan = __riscv_vmseq_vx_i32m4_b8(rank, kNanHeld, vl);
            // -r with the sign's bit: the bit less r
            Lanes bits = __riscv_vrsub_vx_u32m4_mu(minus, x, x, 0x80000000u, vl);
            bits = __riscv_vmerge_vxm_u32m4(bits, 0x7FC00000, nan, vl);
            __riscv_vse32_v_u32m4(at, bits, vl);
            at += vl;
            n -= vl;
        }
    }

    // A window's place along the width: its first pixel, before 0 where it is padded.
    struct PoolSpan {
        int32_t low;
        uint32_t first, end;  // of its columns, those among the task's pixels
    };

    // `n` channels from `channel` on of one pixel of the result.
    inline void fold_pixel(
        const Pool& call,
        const PoolTask& task,
        const PoolSpan& span,
        uint32_t place,
        uint32_t channel,
        uint32_t n,
        uint32_t* values,
        uint32_t* places
    ) {
        const bool real = call.type == kBf16 || call.type == kFp32;
        const uint32_t shift = item_shift(call.type), dilation = call.dilation[2];
        const uint32_t step = dilation * call.channels << shift;
        const uint32_t pixel = span.low + span.first * dilation;
        const int32_t most = real ? kNanHeld : kRankNan;
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            Ranks best = (
                __riscv_vmv_v_x_i32m4(
                    real ? -kRankInfinity : static_cast<int32_t>(0x80000000), vl
                )
            );
            Lanes at = __riscv_vmv_v_x_u32m4(place, vl);
            if (!task.begins) {
                best = __riscv_vle32_v_i32m4(reinterpret_cast<int32_t*>(values), vl);
                at = __riscv_vle32_v_u32m4(places, vl);
            }
            const uint32_t skew = (
                (pixel - task.pixel) * call.channels + channel << shift
            );
            for (uint32_t r = 0; r < task.rows; ++r) {
                uint32_t from = task.row[r].at + skew, now = task.row[r].place + pixel;
                for (uint32_t k = span.first; k < span.end; ++k) {
                    const Ranks x = ranks_of(lanes_of(from, call.type, vl), real, vl);
                    const vbool8_t more = __riscv_vmsgt_vv_i32m4_b8(x, best, vl);
                    best = __riscv_vmax_vv_i32m4(best, x, vl);
                    best = __riscv_vmin_vx_i32m4(best, most, vl);
                    at = __riscv_vmerge_vxm_u32m4(at, now, more, vl);
                    from += step;
                    now += dilation;
                }
            }
            __riscv_vse32_v_i32m4(reinterpret_cast<int32_t*>(values), best, vl);
            __riscv_vse32_v_u32m4(places, at, vl);
            values += vl;
            places += vl;
            channel += vl;
            n -= vl;
        }
    }

    __attribute__((noinline)) void fold_rows(
        const Pool& call, const PoolTask& task, uint32_t* values, uint32_t* places
    ) {
        const int32_t dilation = call.dilation[2], kernel = call.kernel[2];
        const int32_t pixel = task.pixel, end = task.end, width = call.in[2];
        uint32_t x = task.from / call.channels;
        uint32_t channel = task.from - x * call.channels;
        for (uint32_t left = task.items; left != 0; ++x, channel = 0) {
            const uint32_t n = least(call.channels - channel, left);
            const int32_t low = x * call.stride[2] - call.before[2];
            // the first column in the image, and those among the pixels here
            int32_t in = 0, first = 0, last = kernel;
            while (in < kernel && low + in * dilation < 0) {
                ++in;
            }
            while (first < kernel && low + first * dilation < pixel) {
                ++first;
            }
            while (last > first && low + (last - 1) * dilation >= end) {
                --last;
            }
            const int32_t at = low + in * dilation;
            const bool none = task.place == kNoPlace || in == kernel || at >= width;
            const PoolSpan span{low, uint32_t(first), uint32_t(last)};
            fold_pixel(
                call,
                task,
                span,
                none ? kNoPlace : task.place + at,
                channel,
                n,
                values,
                places
            );
            values += n;
            places += n;
            left -= n;
        }
    }

    inline bool do_pool(
        km::Compute& compute,
        const Pool& call,
        const PoolTask& task,
        uint32_t arena,
        uint32_t done,
        uint32_t drained
    ) {
        const uint32_t made = arena + kPoolMadeAt + task.made * kPoolMadeBytes;
        const uint32_t places = made + kPoolMadeBytes / 2;
        fold_rows(
            call,
            task,
            reinterpret_cast<uint32_t*>(made) + task.to,
            reinterpret_cast<uint32_t*>(places) + task.to
        );
        if (!task.ends) {
            return give(compute, drained, 1);
        }
        if (call.type == kBf16 || call.type == kFp32) {
            floats_from_ranks(reinterpret_cast<uint32_t*>(made), task.to + task.items);
        }
        const uint32_t bytes = narrow_pages(made, task.pages, call.type);
        Slot* slots = reinterpret_cast<Slot*>(arena + kPoolSlotsAt) + 2 * task.made;
        slots[0] = {made, task.page, task.pages, call.values, bytes, 0, 0, {}};
        slots[1] = {places, task.page, task.pages, call.places, 4096, 0, 0, {}};
        settle_stores(made + task.pages * bytes - 4);
        settle_stores(places + task.pages * 4096 - 4);
        const uint32_t at = reinterpret_cast<uint32_t>(slots);
        return give(compute, done, at) && give(compute, done, at + sizeof(Slot));
    }
#endif

    __attribute__((noinline)) void pool_windows(
        km::Compute& compute, uint32_t work, uint32_t done, uint32_t drained
    ) {
        uint32_t arena = 0, at = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        while (take(compute, work, at) && at != kEnd) {
#if defined(TRISC_PACK)
            invalidate_l1_cache();
            const Pool& call = *reinterpret_cast<const Pool*>(arena);
            const PoolTask& task = *reinterpret_cast<const PoolTask*>(at);
            if (!do_pool(compute, call, task, arena, done, drained)) {
                return;
            }
#endif
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
