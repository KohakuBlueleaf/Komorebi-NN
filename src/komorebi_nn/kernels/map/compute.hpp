// Compute's part of a map: for each page unpack brings the inputs into registers, math
// runs the steps and pack writes the outputs, each step read from the block.
#pragma once

#include <stdint.h>

#include <type_traits>

#include "../common/copy.hpp"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "arena.hpp"
#include "functions.hpp"
#include "ops.hpp"
#include "spread.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    constexpr uint8_t width_of(uint8_t type) {
        return type == kBf16 ? kHalfWidth : type == kU8 ? kByteWidth : kFullWidth;
    }

    template <DstSync kSync, bool kBasic = false>
    class MapCompute : public Registers<kSync, true> {
    public:
        static constexpr bool kJoins = false;  // work of the kind kWorkJoin
        static constexpr bool kAllSteps = !kBasic;

        // arena: where the command's room begins, for the reductions.
        MapCompute(const Block& block, uint32_t) : block_(block), areas_(block) {
        }

        // The overlay of rare steps, loaded, for a program that has one.
        void take_rare(km::Overlay<km::Compute>& code) {
            rare_ = &code;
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
                if (input.reading == kHeld) {
                    continue;  // a number: math has it from the block
                }
                const uint32_t bytes = kPageItems << item_shift(input.type);
                uint32_t from = page;
                if (step->b != 0) {
                    from += (batch.first + page) / step->b & 1 ? -step->b : step->b;
                }
                const uint32_t at = (
                    walked(input.reading)
                        ? batch.composed[step->a][from]
                        : batch.data + areas_.inputs[step->a] + from * bytes
                );
                this->bring(at, width_of(input.type));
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
            if ((head.asks & kPlaces) && head.tiles) {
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
                const bool number = (
                    step->code == kInput && block_.inputs[step->a].reading == kHeld
                );
                if (step->code == kInput && !number) {
                    if (vectors) {
                        TTI_STALLWAIT(
                            p_stall::STALL_MATH | p_stall::STALL_SYNC,
                            p_stall::WAIT_SFPU
                        );
                        vectors = false;
                    }
                    const MapInput& input = block_.inputs[step->a];
                    const bool half = input.type == kBf16;
                    this->brought(step->dst, width_of(input.type));
                    if (input.reading > kComposed) {
                        _llk_math_eltwise_sfpu_start_(0);
                        vectors = true;
                        spread_row(step->dst, half, input.reading == kRowFaces);
                    } else if (half) {
                        _llk_math_eltwise_sfpu_start_(0);
                        vectors = true;
                        raise_half(step->dst);
                    }
                    continue;
                }
                if (step->code == kNegF && step->c != 0 && page / step->c & 1) {
                    continue;  // a second half
                }
                if (!vectors) {
                    _llk_math_eltwise_sfpu_start_(0);
                    vectors = true;
                }
                if (number) {
                    const uint32_t bits = block_.inputs[step->a].address;
                    copied(
                        step->dst * kVectors,
                        Operand(kScalarBit, &bits),
                        sfpi::SFPSTORE_MOD0_FMT_INT32
                    );
                    continue;
                }
                if constexpr (kBasic) {
                    run_basic(*step, block_.scalars);
                } else if (rare_ == nullptr || !rare_step(step->code)) {
                    run_step(*step, block_.scalars, place);
                } else {
                    if (step->code == kDrawNormal) {
                        run_step(*step, block_.scalars, place);
                    }
                    rare_->call(RareStep{*step, block_.scalars});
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
                const uint32_t bytes = kPageItems << item_shift(output.type);
                this->pack_page(
                    output.from,
                    batch.data + areas_.outputs[i] + page * bytes,
                    width_of(output.type)
                );
            }
            _llk_pack_dest_section_done_<kSync, true>();
        }

    public:
        // The batch's pages are packed: told to mover B, an output at a time.
        bool finish(km::Compute& compute, Batch& batch, uint32_t done) {
            for (uint32_t i = 0; i < block_.head->outputs; ++i) {
                const MapOutput& output = block_.outputs[i];
                const uint32_t data = batch.data + areas_.outputs[i];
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
        km::Overlay<km::Compute>* rare_ = nullptr;
    };

    // The work after the block, to its end; `Pages` is a MapCompute or a FoldCompute,
    // `rare` the first overlay of a map's rare steps (0: none is asked for).
    template <typename Pages>
    __attribute__((noinline)) void run_batches(
        km::Compute& compute,
        uint32_t at,
        const MapTokens& tokens,
        uint32_t done,
        uint32_t rare
    ) {
        Pages map(Block(at), at - kBlockAt);
        const uint8_t asks = reinterpret_cast<const MapHead*>(at)->asks;
        km::Overlay code(compute, rare + rare_overlay(asks));
        if constexpr (Pages::kAllSteps) {
            if (asks & kRareCode) {
                if (!code.load()) {
                    return;
                }
                map.take_rare(code);
            }
        }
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

    // `Full`, `Half`: the work with the registers as one bank and as two, which is the
    // same work for unpack.
    template <typename Full, typename Half>
    inline void run_block(
        km::Compute& compute, const MapTokens& tokens, uint32_t done, uint32_t rare = 0
    ) {
        NN_PART();
#if defined(TRISC_UNPACK)
        constexpr bool kOneWay = true;
#else
        constexpr bool kOneWay = std::is_same_v<Full, Half>;
#endif
        uint32_t word = 0;
        if (!take(compute, tokens.work, word)) {
            return;
        }
        const uint32_t at = word & ~3u;  // kWorkBlock: the first of every program
        invalidate_l1_cache();
        const uint8_t asks = reinterpret_cast<const MapHead*>(at)->asks;
        if (kOneWay || (asks & kOneBank)) {
            run_batches<Full>(compute, at, tokens, done, rare);
        } else {
            run_batches<Half>(compute, at, tokens, done, rare);
        }
    }

}  // namespace nn

#endif
