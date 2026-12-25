// Pack's part of a scatter: the updates one after the other, in vectors of 32-bit
// elements; then each touched page in the target's own type, handed to mover B.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/lists.hpp"
#include "../common/tokens.hpp"
#include "scatter.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    using Lanes = vuint32m4_t;

    // vl elements of `type` as 32 bits: a bf16 as an fp32.
    inline Lanes lanes_of(uint32_t from, uint8_t type, size_t vl) {
        if (type == kBf16) {
            const auto x = (
                __riscv_vle16_v_u16m2(reinterpret_cast<const uint16_t*>(from), vl)
            );
            return __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(x, vl), 16, vl);
        }
        if (type == kU8) {
            const auto x = (
                __riscv_vle8_v_u8m1(reinterpret_cast<const uint8_t*>(from), vl)
            );
            return __riscv_vzext_vf4_u32m4(x, vl);
        }
        return __riscv_vle32_v_u32m4(reinterpret_cast<const uint32_t*>(from), vl);
    }

    inline vfloat32m4_t as_f(Lanes x) {
        return __riscv_vreinterpret_v_u32m4_f32m4(x);
    }

    inline vint32m4_t as_i(Lanes x) {
        return __riscv_vreinterpret_v_u32m4_i32m4(x);
    }

    // What x held becomes when y comes. The larger and the smaller of a NaN and a
    // number are the NaN.
    inline Lanes joined(Lanes x, Lanes y, uint8_t op, bool real, size_t vl) {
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

    inline void join(uint32_t from, uint32_t to, uint32_t n, uint8_t type, uint8_t op) {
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

    __attribute__((noinline)) void run_task(
        const Task& task, uint8_t type, uint8_t op
    ) {
        if (task.kind == kOneRun) {
            join(task.from, task.to, task.n, type, op);
            return;
        }
        if (task.kind == kWidenPage) {  // in place: the page came in the slot's end
            const uint32_t from = task.to + 4096 - (kPageItems << item_shift(type));
            join(from, task.to, kPageItems, type, kPut);
            return;
        }
        uint32_t from = task.from;
        for (uint32_t c = 0; c < task.n; c += 16) {
            const uint32_t to = task.to + (c >> 5) * 4096 + (c & 16) * 64;
            join(from, to, least(task.n - c, 16), type, op);
            from += 16u << item_shift(type);
        }
    }

    // The page's 1024 elements of 32 bits as `type`, at its start; to nearest even.
    __attribute__((noinline)) void narrowed(uint32_t page, uint8_t type) {
        if (type == kFp32 || type == kI32) {
            return;
        }
        const uint32_t* from = reinterpret_cast<const uint32_t*>(page);
        uint32_t to = page;
        for (uint32_t n = kPageItems; n != 0;) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            const Lanes x = __riscv_vle32_v_u32m4(from, vl);
            if (type == kBf16) {
                const auto half = __riscv_vnclipu_wx_u16m2(x, 16, __RISCV_VXRM_RNE, vl);
                __riscv_vse16_v_u16m2(reinterpret_cast<uint16_t*>(to), half, vl);
                to += vl * 2;
            } else {
                const auto half = __riscv_vnsrl_wx_u16m2(x, 0, vl);
                const auto byte = __riscv_vnsrl_wx_u8m1(half, 0, vl);
                __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t*>(to), byte, vl);
                to += vl;
            }
            from += vl;
            n -= vl;
        }
    }

    inline bool finish_window(
        km::Compute& compute, const Scatter& call, uint32_t at, uint32_t done
    ) {
        const ScatterWindow window = *reinterpret_cast<const ScatterWindow*>(at);
        const uint32_t bytes = kPageItems << item_shift(call.type);
        Slot* slots = reinterpret_cast<Slot*>(window.slots);
        for (uint32_t slot = 0; slot < kWindowPages; ++slot) {
            if (!(window.touched[slot >> 5] >> (slot & 31) & 1)) {
                continue;
            }
            const uint32_t data = window.data + slot * 4096;
            narrowed(data, call.type);
            slots[slot] = {
                data,
                window.page + slot / call.columns * call.wide + slot % call.columns,
                1,
                call.target,
                bytes,
                0,
                0,
                {}
            };
            settle_stores(data + bytes - 4);
            if (!give(compute, done, reinterpret_cast<uint32_t>(slots + slot))) {
                return false;
            }
        }
        return true;
    }
#endif

    inline void apply_updates(
        km::Compute& compute, uint32_t work, uint32_t done, uint32_t drained
    ) {
        uint32_t arena = 0, at = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        while (take(compute, work, at) && at != kEnd) {
#if defined(TRISC_PACK)
            invalidate_l1_cache();
            const Scatter& call = *reinterpret_cast<const Scatter*>(arena);
            const Tasks tasks = *reinterpret_cast<const Tasks*>(at);
            const Task* task = reinterpret_cast<const Task*>(at + sizeof(Tasks));
            const uint8_t type = call.type, op = call.op;
            for (uint32_t i = 0; i < tasks.count; ++i) {
                run_task(task[i], type, op);
            }
            if (
                !give(compute, drained, 1) ||
                (tasks.window != 0 && !finish_window(compute, call, tasks.window, done))
            ) {
                return;
            }
#endif
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
