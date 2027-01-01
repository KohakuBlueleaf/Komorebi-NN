// How many phases the matrix unit takes for a tile product.
#pragma once

#include <stdint.h>

#include "api/compute/matmul.h"
#include "product.h"

namespace nn {

    // Of a unit that llk_math_matmul_init set for HiFi2: its loop goes round once a
    // phase, and the last step of what it repeats moves on to the next one.
    inline void set_phases(const Phases& phases) {
#if defined(TRISC_MATH)
        reinterpret_cast<volatile uint32_t*>(TENSIX_MOP_CFG_BASE)[1] = phases.count;
        if (phases.step == 2) {
            ckernel::addr_mod_t{
                .srca = {.incr = 0, .clr = 1, .cr = 1},
                .srcb = {.incr = 0, .clr = 1, .cr = 1},
                .dest = {.incr = 0, .clr = 1, .cr = 1},
                .fidelity = {.incr = 2, .clr = 0},
            }
                .set(ADDR_MOD_5);
        }
#endif
    }

}  // namespace nn
