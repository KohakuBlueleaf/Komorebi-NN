// The matrix unit's products into Dst, in as many phases as a call asks for.
#pragma once

#include <stdint.h>

#include "api/compute/experimental/matmul_custom.h"

namespace nn::matrix {

    // Sets the unit up for products of `down` rows, `across` columns and `inner` tiles
    // between, for any number of phases: what it records of a product goes on to the
    // next phase at its end, and `product` clears the count after the last.
    inline void begin(
        uint32_t left,
        uint32_t right,
        bool turned,
        uint32_t across,
        uint32_t down,
        uint32_t inner
    ) {
        mm_no_mop_init_short_fidelity<MathFidelity::HiFi2>(
            left, right, turned, across, down, inner
        );
    }

    // Dst's tiles from `to` on += tile a of `left`, or `down` of them `inner` apart,
    // times tile b of `right`, or `across` of them. One of `down` and `across` is 1.
    inline void product(
        uint32_t left,
        uint32_t right,
        uint32_t a,
        uint32_t b,
        uint32_t to,
        [[maybe_unused]] bool turned,
        uint32_t across,
        uint32_t down,
        uint32_t inner,
        [[maybe_unused]] uint32_t phases
    ) {
        UNPACK((llk_unpack_AB_matmul(left, right, a, b, across, down, inner)));
#if defined(TRISC_MATH)
        constexpr uint32_t kProducts = 16;  // of 8 rows each, in a phase
        const bool wide = across >= down;   // one tile of `left` stays, else of `right`
        const uint32_t count = wide ? across : down;
        for (uint32_t i = 0; i < count; ++i) {
            ckernel::math::set_dst_write_addr<
                DstTileShape::Tile32x32,
                UnpackDestination::SrcRegs>(to + i);
#pragma GCC unroll 1
            for (uint32_t phase = 0; phase < phases; ++phase) {
                lltt::replay(ckernel::math::replay_buf_offset, kProducts);
            }
            if (wide) {
                TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
            } else {
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
            }
        }
        if (wide) {
            TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
        } else {
            TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
        }
#endif
    }

}  // namespace nn::matrix
