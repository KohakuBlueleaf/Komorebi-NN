// Compute's part of a running sum over tiles: the vector unit goes down the columns,
// and for a sum along the rows the tiles are turned before and after it.
#pragma once

#include <stdint.h>

#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "../map/short.hpp"
#include "tiles.h"

#if defined(COMPILE_FOR_TRISC)

#if defined(TRISC_MATH)
#include "llk_math_transpose_dest.h"
#endif

namespace nn {

#if defined(TRISC_MATH)
    namespace running {

        // Vectors behind rows 0 to 3: a step's own, the rounding's constants, the last
        // row. A turn turns these too: they are so only between a band's two turns.
        constexpr uint32_t kOwn = 4, kLastBit = 5, kBelowHalf = 6, kSoFar = 7;

        template <bool kProduct, uint32_t before, uint32_t row>
        [[gnu::always_inline]] inline void join() {
            if constexpr (kProduct) {
                TTI_SFPMAD(before, row, p_sfpu::LCONST_0, row, 0);
            } else {
                TTI_SFPMAD(before, p_sfpu::LCONST_1, row, row, 0);
            }
        }

        // To a bf16's bits and more, to nearest even: 0x7FFF and the last bit kept are
        // added, and the rest is cut off where the packer takes it.
        template <uint32_t row>
        [[gnu::always_inline]] inline void round() {
            TTI_SFPSHFT(-16 & 0xFFF, row, kOwn, 5);
            TTI_SFPAND(0, kLastBit, kOwn, 0);
            TTI_SFPIADD(0, kBelowHalf, kOwn, sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(0, kOwn, row, sfpi::SFPIADD_MOD1_CC_NONE);
        }

        // The tile that the vector unit's address is at.
        template <bool kProduct, bool kHalves>
        __attribute__((noinline)) void down(bool begins) {
            constexpr uint32_t kAs = (
                kHalves ? sfpi::SFPSTORE_MOD0_FMT_HI16 : sfpi::SFPSTORE_MOD0_FMT_FP32
            );
            if (begins) {
                TTI_SFPTRANSP(0, 0, 0, 0);
                TTI_SFPMOV(
                    0, kProduct ? p_sfpu::LCONST_1 : p_sfpu::LCONST_0, kSoFar, 0
                );
                TTI_SFPTRANSP(0, 0, 0, 0);
            }
#pragma GCC unroll 1
            for (uint32_t band = 0; band < 8; ++band) {
                TTI_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, 0);
                TTI_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, 2);
                TTI_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, 16);
                TTI_SFPLOAD(3, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, 18);
                TTI_SFPTRANSP(0, 0, 0, 0);
                join<kProduct, kSoFar, 0>();
                join<kProduct, 0, 1>();
                join<kProduct, 1, 2>();
                join<kProduct, 2, 3>();
                TTI_SFPNOP;
                TTI_SFPMOV(0, 3, kSoFar, 0);
                if constexpr (kHalves) {
                    round<0>();
                    round<1>();
                    round<2>();
                    round<3>();
                }
                TTI_SFPTRANSP(0, 0, 0, 0);
                TTI_SFPSTORE(0, kAs, ADDR_MOD_7, 0);
                TTI_SFPSTORE(1, kAs, ADDR_MOD_7, 2);
                TTI_SFPSTORE(2, kAs, ADDR_MOD_7, 16);
                TTI_SFPSTORE(3, kAs, ADDR_MOD_7, 18);
                TTI_INCRWC(0, 4, 0, 0);
                if (band == 3) {  // to the lower faces
                    TTI_INCRWC(0, 8, 0, 0);
                    TTI_INCRWC(0, 8, 0, 0);
                }
            }
        }

        using Down = void (*)(bool begins);

        inline Down down_of(const TileScan& scan) {
            const bool halves = scan.to == kBf16;
            return (
                scan.product
                    ? (halves ? down<true, true> : down<true, false>)
                    : (halves ? down<false, true> : down<false, false>)
            );
        }

    }  // namespace running
#endif

    class TileScanCompute : public Registers<DstSync::SyncHalf> {
        static constexpr DstSync kSync = DstSync::SyncHalf;
        static constexpr uint32_t kHalf = static_cast<uint32_t>(DataFormat::Float16_b);

    public:
        explicit TileScanCompute(const TileScan& scan) :
            across_(scan.across),
            wide_in_(scan.from != kBf16),
            wide_out_(scan.to != kBf16)
#if defined(TRISC_MATH)
            ,
            down_(running::down_of(scan))
#endif
        {
#if defined(TRISC_UNPACK)
            if (!wide_in_) {
                _llk_unpack_reconfig_data_format_srca_impl_<
                    true,
                    p_dim_stride_target::FACE_ROW_MAJOR>(
                        kHalf, kHalf, page_words(false)
                    );
                _llk_unpack_A_init_<
                    BroadcastType::NONE,
                    false,
                    EltwiseBinaryReuseDestType::NONE,
                    false>(
                        across_, across_, ckernel::DEFAULT_TENSOR_SHAPE, kHalf, kHalf
                    );
            }
#elif defined(TRISC_MATH)
            math::_configure_preserve_zero_flag_state_();  // NaN and -0 pass as they
                                                           // are
            if (!wide_in_) {
                _llk_math_reconfig_data_format_srca_<true>(kHalf);
            }
            if (across_) {
                halves_ ? _llk_math_transpose_dest_init_<true, false>()
                        : _llk_math_transpose_dest_init_<true, true>();
            }
            TTI_SFPENCC(3, 0, 0, 10);  // every lane
            load_value(running::kLastBit, 1);
            load_value(running::kBelowHalf, 0x7FFF);
            TTI_SFPTRANSP(0, 0, 0, 0);
#endif
        }

        bool run(km::Compute& compute, const TileScanBatch& batch, uint32_t done) {
#if defined(TRISC_UNPACK)
            for (uint32_t i = 0; i < batch.count; ++i) {
                const uint32_t at = batch.from + i * (wide_in_ ? 4096 : 2048);
                if (wide_in_) {
                    bring(at, true);
                } else {  // turned on the way, if at all
                    _llk_unpack_A_<
                        BroadcastType::NONE,
                        false,
                        EltwiseBinaryReuseDestType::NONE,
                        false>((at >> 4) - 1, kHalf, kHalf);
                }
            }
            // a turn in Dst goes by way of SrcA and SrcB, which it waits for
            const uint32_t turns = across_ ? 1 + wide_in_ : 0;
            for (uint32_t i = 0; i < turns * batch.count; ++i) {
                _llk_unpack_set_srcb_dummy_valid_();
            }
#elif defined(TRISC_MATH)
            _llk_math_wait_for_dest_available_<kSync>();
            for (uint32_t i = 0; i < batch.count; ++i) {
                if (wide_in_) {
                    brought(i, true);
                } else {
                    copy_halves(i);
                }
            }
            if (across_ && wide_in_) {
                turn(batch.count);
            }
            for (uint32_t i = 0; i < batch.count; ++i) {
                _llk_math_eltwise_sfpu_start_(i);
                down_(batch.begins >> i & 1);
                math::clear_dst_reg_addr();
            }
            if (across_) {
                turn(batch.count);
            }
            _llk_math_dest_section_done_<kSync, true>();
#elif defined(TRISC_PACK)
            _llk_packer_wait_for_math_done_();
            for (uint32_t i = 0; i < batch.count; ++i) {
                pack_page(i, batch.to + i * (wide_out_ ? 4096 : 2048), wide_out_);
            }
            _llk_pack_dest_section_done_<kSync, true>();
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            ckernel::tensix_sync();
            return give(compute, done, reinterpret_cast<uint32_t>(&batch));
#endif
            return true;
        }

        // The unpacker turns no face of the next handler's, and what a product counts
        // on.
        void finish() {
            UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0)));
            MATH((math::_configure_default_zero_flag_state_()));
        }

    private:
#if defined(TRISC_MATH)
        // SrcA's faces, bf16, to register `to` as fp32.
        static void copy_halves(uint32_t to) {
            math::set_dst_write_addr<
                DstTileShape::Tile32x32,
                UnpackDestination::SrcRegs>(to);
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
            copy_face<0>();
            copy_face<16>();
            copy_face<32>();
            copy_face<48>();
        }

        template <uint32_t to>
        [[gnu::always_inline]] static void copy_face() {
            TTI_MOVA2D(p_mov::DEST_NORM, 0, ADDR_MOD_7, p_mova2d::MOV_8_ROWS, to);
            TTI_MOVA2D(p_mov::DEST_NORM, 8, ADDR_MOD_7, p_mova2d::MOV_8_ROWS, to + 8);
            TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB);
        }

        void turn(uint32_t count) {
            for (uint32_t i = 0; i < count; ++i) {
                halves_ ? _llk_math_transpose_dest_<true, false>(i)
                        : _llk_math_transpose_dest_<true, true>(i);
            }
        }
#endif

        const bool across_;
        const bool wide_in_, wide_out_;  // 32 bits an element
#if defined(TRISC_MATH)
        const running::Down down_;
        const bool halves_ = !wide_in_ &&
            !wide_out_;  // a turn takes the upper ones only
#endif
    };

    inline void scan_tiles(km::Compute& compute, uint32_t work, uint32_t done) {
        NN_PART();
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        TileScanCompute tiles(*reinterpret_cast<const TileScan*>(arena));
        while (take(compute, work, word) && word != kEnd) {
            invalidate_l1_cache();
            if (!tiles.run(
                compute, *reinterpret_cast<const TileScanBatch*>(word), done
            )) {
                break;
            }
        }
        tiles.finish();
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
