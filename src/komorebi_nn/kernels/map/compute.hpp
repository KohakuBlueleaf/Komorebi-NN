// Compute's part of a map: for each page unpack brings the inputs into registers, math
// runs the steps and pack writes the outputs, each step read from the block.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/tokens.hpp"
#include "arena.hpp"
#include "ops.hpp"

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

    template <DstSync kSync>
    class MapCompute {
    public:
        MapCompute(const Block& block, uint32_t held) :
            block_(block), areas_(block), held_(held) {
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

        void run(const Batch& batch) {
            for (uint32_t page = 0; page < batch.count; ++page) {
#if defined(TRISC_UNPACK)
                unpack(batch, page);
#elif defined(TRISC_MATH)
                calculate(batch.first + page);
#elif defined(TRISC_PACK)
                pack(batch, page);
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
        void unpack(const Batch& batch, uint32_t page) {
            const MapStep* step = block_.steps;
            for (uint32_t i = 0; i < block_.head->steps; ++i, ++step) {
                if (step->code != kInput) {
                    continue;
                }
                const MapInput& input = block_.inputs[step->a];
                const bool wide = input.type != kBf16;
                const uint32_t bytes = wide ? 4096 : 2048;
                const uint32_t at = (
                    input.reading == kHeld
                        ? held_ + step->a * 4096
                        : input.reading == kComposed
                            ? batch.composed[step->a][page]
                            : batch.data + areas_.inputs[step->a] + page * bytes
                );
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
        }
#endif

#if defined(TRISC_MATH)
        void calculate(uint32_t page) {
            _llk_math_wait_for_dest_available_<kSync>();
            steps(page);
            _llk_math_dest_section_done_<kSync, true>();
        }

        // The program on one page; the vector unit holds the registers after it.
        void steps(uint32_t page) {
            const MapHead& head = *block_.head;
            PagePlace place{page * kPageItems, 0, 0, 0};
            if (head.placed && head.tiles) {
                const uint32_t plane = head.wide * head.high;
                place.matrix = page / plane;
                const uint32_t rest = page - place.matrix * plane;
                place.row = rest / head.wide;
                place.column = (rest - place.row * head.wide) * 32;
                place.row *= 32;
            }
            const MapStep* step = block_.steps;
            bool vectors = false;  // whether the vector unit holds the registers
            for (uint32_t i = 0; i < head.steps; ++i, ++step) {
                if (step->code == kInput) {
                    if (vectors) {
                        TTI_STALLWAIT(
                            p_stall::STALL_MATH | p_stall::STALL_SYNC,
                            p_stall::WAIT_SFPU
                        );
                        vectors = false;
                    }
                    const bool wide = block_.inputs[step->a].type != kBf16;
                    const uint32_t format = format_of(wide);
                    if (changes(wide)) {
                        _llk_math_reconfig_data_format_srca_<true>(format);
                    }
                    _llk_math_eltwise_unary_datacopy_<
                        DataCopyType::A2D,
                        kSync,
                        true,
                        BroadcastType::NONE,
                        true>(step->dst, format, format);
                    if (!wide) {
                        _llk_math_eltwise_sfpu_start_(0);
                        vectors = true;
                        raise_half(step->dst);
                    }
                    continue;
                }
                if (!vectors) {
                    _llk_math_eltwise_sfpu_start_(0);
                    vectors = true;
                }
                run_step(*step, block_.scalars, place);
            }
            if (!vectors) {
                _llk_math_eltwise_sfpu_start_(0);
            }
        }
#endif

#if defined(TRISC_PACK)
        void pack(const Batch& batch, uint32_t page) {
            _llk_packer_wait_for_math_done_();
            for (uint32_t i = 0; i < block_.head->outputs; ++i) {
                const MapOutput& output = block_.outputs[i];
                const bool wide = output.type != kBf16;
                if (changes(wide)) {
                    const uint32_t format = format_of(wide);
                    _llk_pack_reconfig_data_format_<true>(
                        format, format, page_words(wide)
                    );
                }
                const uint32_t at = (
                    batch.data + areas_.outputs[i] + page * (wide ? 4096 : 2048)
                );
                _llk_pack_<kSync, true>(output.from, (at >> 4) - 1);
            }
            _llk_pack_dest_section_done_<kSync, true>();
        }

    public:
        // The batch's pages are packed: told to mover B, an output at a time.
        bool finish(km::Compute& compute, Batch& batch, uint32_t done) {
            for (uint32_t i = 0; i < block_.head->outputs; ++i) {
                const MapOutput& output = block_.outputs[i];
                const uint32_t data = batch.data + areas_.outputs[i];
                if (output.type == kU8) {
                    TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
                    ckernel::tensix_sync();
                    invalidate_l1_cache();
                    narrow(data, batch.count * kPageItems);
                }
                batch.slots[i] = {
                    data,
                    batch.first + output.first,
                    batch.count,
                    output.address,
                    kPageItems << item_shift(output.type),
                    {}
                };
                if (!give(compute, done, reinterpret_cast<uint32_t>(&batch.slots[i]))) {
                    return false;
                }
            }
            return true;
        }

    protected:
#endif

        const Block block_;
        const Areas areas_;
        const uint32_t held_;  // the pages of the held inputs
        uint8_t format_ = 0;   // of the last element: 1 bf16, 2 32 bits
    };

    // The work after the block, to its end; `Pages` is a MapCompute or a FoldCompute.
    template <typename Pages>
    __attribute__((noinline)) void run_batches(
        km::Compute& compute, uint32_t at, const MapTokens& tokens, uint32_t done
    ) {
        Pages map(Block(at), at - kBlockAt + kHeldAt);
        for (;;) {
            uint32_t word = 0;
            if (!take(compute, tokens.work, word) || word == kEnd) {
                break;
            }
            if ((word & 3) == kWorkList) {
#if defined(TRISC_PACK)
                if (!copy_list(compute, word, done, tokens.drained)) {
                    break;
                }
#endif
                continue;
            }
            // unpack reads what pack copied
            PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, word)));
            UNPACK((compute.handed(ckernel::ThreadId::PackThreadId)));
            invalidate_l1_cache();
            Batch& batch = *reinterpret_cast<Batch*>(word & ~3u);
            map.run(batch);
#if defined(TRISC_PACK)
            if (!map.finish(compute, batch, done)) {
                break;
            }
#endif
        }
        map.leave();
        PACK((give(compute, done, kEnd)));
    }

    // `Full`, `Half`: the work with the registers as one bank and as two.
    template <typename Full, typename Half>
    inline void run_block(
        km::Compute& compute, const MapTokens& tokens, uint32_t done
    ) {
        for (;;) {
            uint32_t word = 0;
            if (!take(compute, tokens.work, word)) {
                return;
            }
            if ((word & 3) == kWorkBlock) {
                const uint32_t at = word & ~3u;
                invalidate_l1_cache();
                if (reinterpret_cast<const MapHead*>(at)->full) {
                    run_batches<Full>(compute, at, tokens, done);
                } else {
                    run_batches<Half>(compute, at, tokens, done);
                }
                return;
            }
            // the held elements' lists come before the block
            PACK((copy_list(compute, word, done, tokens.drained)));
        }
    }

}  // namespace nn

#endif
