// Compute's part of a reduction of tiles: unpack brings a batch, math adds it to the
// sums that stay in the registers, and where a group ends folds them; only then pack
// has something to do: a line of 32 values, or a page.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "tiles.h"
#include "tiles_vector.hpp"

#if defined(TRISC_PACK)
#include <riscv_vector.h>
#endif

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    class TileCompute : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;
        static constexpr uint32_t kOne = 0x3F800000;  // fp32

    public:
        TileCompute(const TileFold& fold, uint32_t arena) : fold_(fold), arena_(arena) {
        }

        bool run(km::Compute& compute, const TileBatch& batch, uint32_t done) {
            const bool wide = fold_.type != kBf16 || batch.flags & kOfParts;
#if defined(TRISC_UNPACK)
            for (uint32_t i = 0; i < batch.count; ++i) {
                bring(batch.data + i * (wide ? 4096 : 2048), wide);
            }
#elif defined(TRISC_MATH)
            add(batch, wide);
            if (batch.flags & kGroupStops) {
                fold(batch, is_part(batch) ? kOne : fold_.scale);
                if (paged(batch) && !is_part(batch) && fold_.y.type == kBf16) {
                    rounded16(tiles::kNow * kVectors, Operand(tiles::kNow, nullptr));
                }
                _llk_math_dest_section_done_<kSync, true>();
            }
#elif defined(TRISC_PACK)
            if (fold_.shape == kAll && batch.flags & kUnitBegins) {
                clear_line();
            }
            if (batch.flags & kGroupStops) {
                return give_result(compute, batch, done);
            }
#endif
            return true;
        }

    private:
        // Whether others have parts too, which are still to be added.
        static bool is_part(const TileBatch& batch) {
            return (batch.flags & (kInParts | kOfParts)) == kInParts;
        }

        // Whether the registers' page is the result's, or the part: the parts of lines
        // lie in the rows of tiles, whatever the shape.
        bool paged(const TileBatch& batch) const {
            const bool turned = batch.flags & kOfParts && fold_.shape == kAcross;
            return fold_.shape == kEach || (fold_.paged && !is_part(batch) && !turned);
        }

#if defined(TRISC_MATH)
        void add(const TileBatch& batch, bool wide) {
            const bool begins = batch.flags & kGroupBegins;
            if (begins) {
                _llk_math_wait_for_dest_available_<kSync>();
            }
            TTI_STALLWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU
            );
            for (uint32_t i = 0; i < batch.count; ++i) {
                brought(i, wide);
            }
            _llk_math_eltwise_sfpu_start_(0);
            const uint32_t sign = batch.flags & kOfParts ? kOne : fold_.scale;
            // what changes no other: -0, or an infinity
            const uint32_t none = (
                fold_.most ? 0x7F800000 | ~sign & 0x80000000 : 1u << 31
            );
            for (uint32_t i = 0; i < batch.count; ++i) {
                const bool down = batch.short_down >> i & 1;
                const bool across = batch.short_across >> i & 1;
                if (down || across) {
                    tiles::leave_out(
                        i,
                        down ? batch.lines : 32,
                        across ? batch.lanes : 32,
                        wide ? none : none >> 16
                    );
                }
            }
            if (begins) {
                together_ = 0;
                merged_ = false;
            }
            if (fold_.most) {
                tiles::most(batch.count, !wide, begins, sign);
                return;
            }
            // four batches one after the other, then into the sums
            tiles::add(batch.count, !wide, together_ == 0);
            ++together_;
            const bool ends = batch.flags & kGroupStops;
            if (ends ? merged_ : together_ == 4) {
                tiles::merge(!merged_);
                merged_ = true;
                together_ = 0;
            }
        }

        // The group's result into register kNow.
        void fold(const TileBatch& batch, uint32_t scale) {
            const uint8_t shape = fold_.shape;
            const bool parts = batch.flags & kOfParts;
            const uint32_t from = merged_ ? tiles::kSums : tiles::kNow;
            if (shape == kEach) {
                tiles::finish(from, merged_, scale);
            } else if (parts || shape != kAcross) {
                const uint32_t bands = (
                    parts && batch.count == 1 ? (batch.lines + 3) / 4 : 8
                );
                const bool across = !parts && shape == kAll;
                fold_.most
                    ? tiles::fold_down<true>(from, bands, false, across, scale)
                    : tiles::fold_down<false>(from, bands, merged_, across, scale);
            } else {
                fold_.most ? tiles::fold_across<true>(from, false, scale)
                           : tiles::fold_across<false>(from, merged_, scale);
            }
        }
#endif

#if defined(TRISC_PACK)
        // The registers' page at `at`, there when this returns.
        void pack_sums(uint32_t at, bool wide) {
            _llk_packer_wait_for_math_done_();
            pack_page(tiles::kNow, at, wide);
            _llk_pack_dest_section_done_<kSync, true>();
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            ckernel::tensix_sync();
            invalidate_l1_cache();
        }

        // Two times 16 values, `step` bytes apart, the second ones `half` bytes behind
        // the first; side by side at `to`, and `to_half` behind.
        __attribute__((noinline)) static void copy_line(
            uint32_t from, uint32_t step, uint32_t half, uint32_t to, uint32_t to_half
        ) {
            const auto* const x = reinterpret_cast<const int32_t*>(from);
            const auto* const y = reinterpret_cast<const int32_t*>(from + half);
            const auto first = __riscv_vlse32_v_i32m4(x, step, 16);
            const auto second = __riscv_vlse32_v_i32m4(y, step, 16);
            __riscv_vse32_v_i32m4(reinterpret_cast<int32_t*>(to), first, 16);
            __riscv_vse32_v_i32m4(reinterpret_cast<int32_t*>(to + to_half), second, 16);
            settle_stores(to + to_half + 60);
        }

        // Such values as a line of results, or down the first column of a tile. They
        // are products of the vector unit: none is subnormal, and a NaN has one form.
        void give_line(uint32_t from, uint32_t step, uint32_t half, uint32_t to) {
            const bool narrow = fold_.y.type == kBf16;
            const bool down = fold_.home.to == kTileColumns;
            const uint32_t next = (down ? 512 : 16) << (narrow ? 1 : 2);
            const uint32_t apart = (down ? 16 : 1) << (narrow ? 1 : 2);
#pragma GCC unroll 0
            for (uint32_t i = 0; i < 2; ++i, from += half, to += next) {
                const auto* const x = reinterpret_cast<const uint32_t*>(from);
                const auto values = __riscv_vlse32_v_u32m4(x, step, 16);
                if (narrow) {  // to nearest even
                    __riscv_vsse16_v_u16m2(
                        reinterpret_cast<uint16_t*>(to),
                        apart,
                        __riscv_vnclipu_wx_u16m2(values, 16, __RISCV_VXRM_RNE, 16),
                        16
                    );
                } else {
                    __riscv_vsse32_v_u32m4(
                        reinterpret_cast<uint32_t*>(to), apart, values, 16
                    );
                }
            }
            settle_stores(to - next + 15 * apart);
        }

        // A unit's line of values that change no other.
        void clear_line() {
            const int32_t none = fold_.most ? 0xFF800000 : 0x80000000;
            const auto values = __riscv_vmv_v_x_i32m4(none, 16);
            int32_t* const line = reinterpret_cast<int32_t*>(arena_ + kTileLineAt);
            __riscv_vse32_v_i32m4(line, values, 16);
            __riscv_vse32_v_i32m4(line + 16, values, 16);
            settle_stores(arena_ + kTileLineAt + 124);
        }

        bool give_result(km::Compute& compute, const TileBatch& batch, uint32_t done) {
            const bool part = is_part(batch), own = part && batch.flags & kJoinsParts;
            const uint32_t place = made_ % kMostMade, line = arena_ + kTileLineAt;
            uint32_t to = arena_ + kTileResultsAt + place * 4096;
            if (own) {  // among the others'
                to = arena_ + kTilePartsAt;
                to += (
                    fold_.shape == kEach ? batch.member * 4096 : part_line(batch.member)
                );
            }
            if (paged(batch)) {
                pack_sums(to, part || fold_.y.type != kBf16);
            } else {
                const uint32_t page = arena_ + kTileStateAt;
                pack_sums(page, true);
                uint32_t from = page, step = 4, half = 1024;
                if (!(batch.flags & kOfParts) && fold_.shape == kAcross) {
                    step = 64;
                    half = 2048;
                } else if (!(batch.flags & kOfParts) && fold_.shape != kDown) {
                    l1_words(line)[batch.lane] = *l1_words(page);
                    settle_stores(line + batch.lane * 4);
                    if (!(batch.flags & kUnitStops)) {
                        return true;
                    }
                    from = line;
                    half = 64;
                }
                if (part) {
                    copy_line(from, step, half, to, own ? 1024 : 64);
                } else {
                    give_line(from, step, half, to);
                }
            }
            if (own) {
                return true;
            }
            ++made_;
            const uint32_t at = arena_ + kTileMadeAt + place * sizeof(TileMade);
            *reinterpret_cast<TileMade*>(at) = {to, batch.unit, part, 0};
            settle_stores(at + 8);
            return give(compute, done, at);
        }
#endif

        const TileFold& fold_;
        const uint32_t arena_;
#if defined(TRISC_MATH)
        uint32_t together_ = 0;  // batches in kNow
        bool merged_ = false;    // the group has some in kSums
#elif defined(TRISC_PACK)
        uint32_t made_ = 0;  // results and parts told to mover B
#endif
    };

    inline void fold_tiles(km::Compute& compute, uint32_t work, uint32_t done) {
        NN_PART();
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        const TileFold& fold = *reinterpret_cast<const TileFold*>(arena);
        TileCompute tiles(fold, arena);
        while (take(compute, work, word) && word != kEnd) {
            invalidate_l1_cache();
            const TileBatch& batch = *reinterpret_cast<const TileBatch*>(word);
            if (batch.flags & kOfParts) {  // one of them is what pack wrote
                PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, word)));
                UNPACK((compute.handed(ckernel::ThreadId::PackThreadId)));
            }
            NN_EVENT(kStarts, batch.unit);
            if (!tiles.run(compute, batch, done)) {
                break;
            }
            NN_EVENT(kEnds, batch.unit);
        }
        tiles.leave();
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
