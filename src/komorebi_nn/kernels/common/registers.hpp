// A kernel's own use of the registers: pages brought from L1 as raw bits, 32, 16 or 8
// an element, and packed back; the formats are set only where they change.
#pragma once

#include <stdint.h>

#if defined(COMPILE_FOR_TRISC)

#if defined(TRISC_UNPACK)
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"
#elif defined(TRISC_MATH)
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_eltwise_unary_sfpu.h"
#elif defined(TRISC_PACK)
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif

namespace nn {

    // The bits of an element: `wide` as a bool is one of the first two.
    enum Width : uint8_t { kHalfWidth = 0, kFullWidth = 1, kByteWidth = 2 };

    // How the unpacker and packer name an element: its bits as they are. As a Float16_b
    // a NaN would become an infinity and -0 a 0. A byte is a 32-bit integer in a
    // register; pack makes 255 of what is over 255 or negative.
    constexpr uint32_t format_of(uint8_t width) {
        return (
            static_cast<uint32_t>(
                width == kFullWidth
                    ? DataFormat::Int32
                    : width == kByteWidth
                        ? DataFormat::UInt8
                        : DataFormat::UInt16
            )
        );
    }

    constexpr uint32_t page_words(uint8_t width) {
        return (width == kFullWidth ? 4096 : width == kByteWidth ? 1024 : 2048) / 16;
    }

    // The registers as two banks, or as one (kSync); kBytes: pages of bytes come too.
    template <DstSync kSync, bool kBytes = false>
    class Registers {
    public:
        Registers() {
#if defined(TRISC_MATH)
            _llk_math_pack_sync_init_<kSync, true>();
            _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, true>(
                4, format_of(kHalfWidth)
            );
            _llk_math_eltwise_unary_sfpu_init_once_();
#elif defined(TRISC_PACK)
            _llk_pack_dest_init_<kSync, true>();
            _llk_pack_init_<>(format_of(kFullWidth), 16, 32, 4, 1, false);
#endif
        }

        // The registers' halves are the next handler's again.
        void leave() {
            if constexpr (kSync != DstSync::SyncHalf) {
#if defined(TRISC_MATH)
                _llk_math_pack_sync_init_<DstSync::SyncHalf, true>();
#elif defined(TRISC_PACK)
                _llk_pack_dest_init_<DstSync::SyncHalf, true>();
#endif
            }
        }

    protected:
        // Whether the formats at hand are not those of such elements.
        bool changes(uint8_t width) {
            const bool changed = width != format_;
            format_ = width;
            return changed;
        }

        static constexpr uint32_t kHalves = (
            static_cast<uint32_t>(DataFormat::Float16_b)
        );

#if defined(TRISC_UNPACK)
        // For pages of bf16 that go to SrcA as numbers, `turned`: rows become columns.
        static void unpack_halves_init(bool turned) {
            _llk_unpack_reconfig_data_format_srca_impl_<
                true,
                p_dim_stride_target::FACE_ROW_MAJOR>(
                    kHalves, kHalves, page_words(kHalfWidth)
                );
            _llk_unpack_A_init_<
                BroadcastType::NONE,
                false,
                EltwiseBinaryReuseDestType::NONE,
                false>(turned, turned, ckernel::DEFAULT_TENSOR_SHAPE, kHalves, kHalves);
        }

        static void unpack_halves(uint32_t at) {
            _llk_unpack_A_<
                BroadcastType::NONE,
                false,
                EltwiseBinaryReuseDestType::NONE,
                false>((at >> 4) - 1, kHalves, kHalves);
        }

        void bring(uint32_t at, uint8_t width) {
            const uint32_t format = format_of(width);
            if (changes(width)) {
                _llk_unpack_reconfig_data_format_srca_impl_<
                    true,
                    p_dim_stride_target::FACE_ROW_MAJOR>(
                        format, format, page_words(width)
                    );
                // 32 bits go into Dst, others by way of SrcA: a program for each
                const uint8_t way = width == kFullWidth;
                if (way != way_) {
                    way_ = way;
                    _llk_unpack_A_init_<
                        BroadcastType::NONE,
                        false,
                        EltwiseBinaryReuseDestType::NONE,
                        true>(0, 0, ckernel::DEFAULT_TENSOR_SHAPE, format, format);
                }
            }
            _llk_unpack_A_<
                BroadcastType::NONE,
                false,
                EltwiseBinaryReuseDestType::NONE,
                true>((at >> 4) - 1, format, format);
        }
#elif defined(TRISC_MATH)
        // All bits pass as they are; a change of format sets that flag back.
        static void copy_halves_init() {
            _llk_math_reconfig_data_format_srca_<true>(kHalves);
            math::_configure_preserve_zero_flag_state_();
        }

        // Such a page, from SrcA to register `to`, as fp32.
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

        // The page unpack brings next, in register `to`; a bf16 in the low half.
        void brought(uint32_t to, uint8_t width) {
            const uint32_t format = format_of(width);
            if (changes(width)) {
                _llk_math_reconfig_data_format_srca_<true>(format);
            }
            if (kBytes && width == kByteWidth) {
                copy_bytes(to);
                return;
            }
            _llk_math_eltwise_unary_datacopy_<
                DataCopyType::A2D,
                kSync,
                true,
                BroadcastType::NONE,
                true>(to, format, format);
        }

        // The matrix unit's program copies 16 bits; bytes are added to 0, as integers.
        static void copy_bytes(uint32_t to) {
            math::set_dst_write_addr<
                DstTileShape::Tile32x32,
                UnpackDestination::SrcRegs>(to);
#pragma GCC unroll 4
            for (uint32_t face = 0; face < 4; ++face) {
                TTI_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0);
                TTI_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0);
                TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB);
            }
            math::clear_dst_reg_addr();
        }
#elif defined(TRISC_PACK)
        void pack_page(uint32_t from, uint32_t at, uint8_t width) {
            if (changes(width)) {
                const uint32_t format = format_of(width);
                _llk_pack_reconfig_data_format_<true>(
                    format, format, page_words(width)
                );
            }
            _llk_pack_<kSync, true>(from, (at >> 4) - 1);
        }
#endif

    private:
        uint8_t format_ = 0xFF;  // the last page's Width; none yet
        uint8_t way_ = 0xFF;     // how unpack's program brings a page
    };

}  // namespace nn

#endif
