// Pack's vectors of 32-bit elements: from an element type, and a page back to it.
#pragma once

#include <stdint.h>

#include "copy.hpp"
#include "nn_abi.h"

#if defined(COMPILE_FOR_TRISC) && defined(TRISC_PACK)

namespace nn {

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

    inline void copy_words(const uint32_t* from, uint32_t* to, uint32_t n) {
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            __riscv_vse32_v_u32m4(to, __riscv_vle32_v_u32m4(from, vl), vl);
            from += vl;
            to += vl;
            n -= vl;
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

    // Pages of 32-bit elements side by side as pages of `type`; a page's bytes then.
    inline uint32_t narrow_pages(uint32_t at, uint32_t pages, uint8_t type) {
        const uint32_t bytes = kPageItems << item_shift(type);
        for (uint32_t i = 0; i < pages && bytes != 4096; ++i) {
            narrowed(at + i * 4096, type);
            copy_words(
                reinterpret_cast<const uint32_t*>(at + i * 4096),
                reinterpret_cast<uint32_t*>(at + i * bytes),
                bytes >> 2
            );
        }
        return bytes;
    }

}  // namespace nn

#endif
