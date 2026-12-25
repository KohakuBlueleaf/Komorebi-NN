// The values of a weight or a bias in L1, as pack lays them where they are used.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

#if defined(TRISC_PACK)

#include <riscv_vector.h>

namespace nn {

    // 16 values from element `first` on, as fp32; `fill` where there are none.
    inline vuint32m4_t affine(uint32_t from, uint8_t type, uint32_t first, float fill) {
        if (from == 0) {
            return __riscv_vmv_v_x_u32m4(__builtin_bit_cast(uint32_t, fill), 16);
        }
        if (type == kFp32) {
            return (
                __riscv_vle32_v_u32m4(
                    reinterpret_cast<const uint32_t*>(from) + first, 16
                )
            );
        }
        const auto halves = (
            __riscv_vle16_v_u16m2(reinterpret_cast<const uint16_t*>(from) + first, 16)
        );
        return __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(halves, 16), 16, 16);
    }

}  // namespace nn

#endif
