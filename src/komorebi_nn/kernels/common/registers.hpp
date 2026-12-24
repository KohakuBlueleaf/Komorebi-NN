// A kernel's own use of the registers: pages brought from L1 as raw bits, 32 or 16 an
// element, and packed back; the formats are set only where they change.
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

    // How the unpacker and packer name an element: 32 or 16 bits as they are. As a
    // Float16_b a NaN would become an infinity and -0 a 0.
    constexpr uint32_t format_of(bool wide) {
        return static_cast<uint32_t>(wide ? DataFormat::Int32 : DataFormat::UInt16);
    }

    constexpr uint32_t page_words(bool wide) {
        return (wide ? 4096 : 2048) / 16;
    }

    // The registers as two banks, or as one (kSync).
    template <DstSync kSync>
    class Registers {
    public:
        Registers() {
#if defined(TRISC_MATH)
            _llk_math_pack_sync_init_<kSync, true>();
            _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, true>(
                4, format_of(false)
            );
            _llk_math_eltwise_unary_sfpu_init_once_();
#elif defined(TRISC_PACK)
            _llk_pack_dest_init_<kSync, true>();
            _llk_pack_init_<>(format_of(true), 16, 32, 4, 1, false);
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
        // Whether the formats at hand are not those of `wide` elements.
        bool changes(bool wide) {
            const uint8_t now = wide ? 2 : 1;
            const bool changed = now != format_;
            format_ = now;
            return changed;
        }

#if defined(TRISC_UNPACK)
        void bring(uint32_t at, bool wide) {
            const uint32_t format = format_of(wide);
            if (changes(wide)) {
                _llk_unpack_reconfig_data_format_srca_impl_<
                    true,
                    p_dim_stride_target::FACE_ROW_MAJOR>(
                        format, format, page_words(wide)
                    );
                _llk_unpack_A_init_<
                    BroadcastType::NONE,
                    false,
                    EltwiseBinaryReuseDestType::NONE,
                    true>(0, 0, ckernel::DEFAULT_TENSOR_SHAPE, format, format);
            }
            _llk_unpack_A_<
                BroadcastType::NONE,
                false,
                EltwiseBinaryReuseDestType::NONE,
                true>((at >> 4) - 1, format, format);
        }
#elif defined(TRISC_MATH)
        // The page unpack brings next, in register `to`; a bf16 in the low half.
        void brought(uint32_t to, bool wide) {
            const uint32_t format = format_of(wide);
            if (changes(wide)) {
                _llk_math_reconfig_data_format_srca_<true>(format);
            }
            _llk_math_eltwise_unary_datacopy_<
                DataCopyType::A2D,
                kSync,
                true,
                BroadcastType::NONE,
                true>(to, format, format);
        }
#elif defined(TRISC_PACK)
        void pack_page(uint32_t from, uint32_t at, bool wide) {
            if (changes(wide)) {
                const uint32_t format = format_of(wide);
                _llk_pack_reconfig_data_format_<true>(format, format, page_words(wide));
            }
            _llk_pack_<kSync, true>(from, (at >> 4) - 1);
        }
#endif

    private:
        uint8_t format_ = 0;  // of the last element: 1 bf16, 2 32 bits
    };

}  // namespace nn

#endif
