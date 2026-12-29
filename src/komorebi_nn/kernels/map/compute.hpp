// Compute's part of a map: for each page unpack brings the inputs into registers, math
// runs the steps and pack writes the outputs, each step read from the block.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "arena.hpp"
#include "ops.hpp"
#include "spread.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    template <DstSync kSync, bool kBasic = false>
    class MapCompute : public Registers<kSync> {
    public:
        static constexpr bool kJoins = false;  // work of the kind kWorkJoin

        MapCompute(const Block& block, uint32_t held) :
            block_(block), areas_(block), held_(held) {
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
                        : walked(input.reading)
                            ? batch.composed[step->a][page]
                            : batch.data + areas_.inputs[step->a] + page * bytes
                );
                this->bring(at, wide);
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
            PagePlace place{page * kPageItems, 0, 0, 0, head.tiles != 0};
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
                    const MapInput& input = block_.inputs[step->a];
                    const bool wide = input.type != kBf16;
                    this->brought(step->dst, wide);
                    if (input.reading > kComposed) {
                        _llk_math_eltwise_sfpu_start_(0);
                        vectors = true;
                        spread_row(step->dst, !wide, input.reading == kRowFaces);
                    } else if (!wide) {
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
                if constexpr (kBasic) {
                    run_basic(*step, block_.scalars);
                } else {
                    run_step(*step, block_.scalars, place);
                }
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
                const uint32_t at = (
                    batch.data + areas_.outputs[i] + page * (wide ? 4096 : 2048)
                );
                this->pack_page(output.from, at, wide);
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
            if constexpr (Pages::kJoins) {
                if ((word & 3) == kWorkJoin) {
#if defined(TRISC_PACK)
                    const uint32_t rank = word >> 2 & 0xFF, size = word >> 16;
                    if (!map.join(compute, rank, size, done)) {
                        break;
                    }
#endif
                    continue;
                }
            }
            // unpack reads what pack copied
            PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, word)));
            UNPACK((compute.handed(ckernel::ThreadId::PackThreadId)));
            invalidate_l1_cache();
            Batch& batch = *reinterpret_cast<Batch*>(word & ~3u);
            NN_EVENT(kStarts, batch.first);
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
        NN_PART();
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
