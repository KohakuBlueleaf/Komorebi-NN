// A line of 32 elements on every line of a tile's register: math's part of an input
// that is one row for all rows of the outputs (map_abi.h, kRowBeside and kRowFaces).
#pragma once

#include <stdint.h>

#include "ops.hpp"

#if defined(TRISC_MATH)

namespace nn {

    // A vector's 8 elements at `from`, of the first of its four rows, in all rows of
    // vector register 0; of the second row, in 1. A bf16 is raised to an fp32.
    inline __attribute__((always_inline)) void load_rows(uint32_t from, bool half) {
        TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, from);
        TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, from);
        TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, from);
        TT_SFPLOAD(3, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, from);
        TTI_SFPTRANSP(0, 0, 0, 0);  // row j of register k: row k of register j
        if (half) {
            TTI_SFPSHFT(16, 0, 0, 1);
            TTI_SFPSHFT(16, 0, 1, 1);
        }
    }

    // The vector on the 32 lines of its columns: 16 in this face, 16 in the one below.
    template <uint32_t kVector>
    inline __attribute__((always_inline)) void store_lines(uint32_t to) {
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t line = (i >> 2) * 32 + (i & 3) * 4;
            TT_SFPSTORE(kVector, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, to + line);
        }
    }

    // Register `reg` holds the line in its first 32 places as unpack brings them, or
    // (`faces`) 16 elements in the first row of each of the upper two faces.
    __attribute__((noinline)) void spread_row(uint32_t reg, bool half, bool faces) {
        const uint32_t left = reg * kVectors * kRows, right = left + 16;
        for (uint32_t odd = 0; odd < 4; odd += 2) {  // the even columns, the odd ones
            load_rows(left + odd, half);
            store_lines<0>(left + odd);
            if (faces) {
                load_rows(right + odd, half);
                store_lines<0>(right + odd);
            } else {
                store_lines<1>(right + odd);
            }
        }
    }

}  // namespace nn

#endif
