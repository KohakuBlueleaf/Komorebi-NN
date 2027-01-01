// What the compute of an attention and of its gradients share.
#pragma once

#include <stdint.h>

#include "api/compute/experimental/reg_api.h"
#include "../contract/multiply.hpp"
#include "attention.h"
#include "matrix.hpp"
#include "vector.hpp"

namespace nn {

    constexpr uint8_t phases_of(uint8_t fidelity) {
        return fidelity == kLoFi ? 1 : fidelity + 2;
    }

    // What both directions of an attention do with a core's compute.
    class AttentionUnit {
    protected:
        AttentionUnit(
            km::Compute& compute,
            uint32_t arena,
            uint8_t fidelity,
            const Formats& formats,
            const Ready& ready
        ) :
            compute_(compute),
            arena_(arena),
            phases_(phases_of(fidelity)),
            ready_(ready),
            left_(formats.a[0]),
            right_(formats.b[0]),
            wide_(formats.sums) {
        }

        void begin(uint32_t factor) {
            reconfig_data_format<SrcOrder::Reverse>(left_, right_);
            pack_reconfig_data_format(left_);
            pack_reconfig_l1_acc(0);
            MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::exponential>()));
            MATH((vec::begin(factor)));
            PACK((vec::set_steps()));
        }

        // Dst's halves are left empty, the vector unit as others expect it; math waits
        // for pack, whose use of that unit is part of this command.
        void end() {
            for (uint32_t i = 0; i < 2; ++i) {
                tile_regs_acquire_math_clear();
                tile_regs_commit();
                tile_regs_wait();
                tile_regs_release();
            }
            pack_reconfig_l1_acc(0);
            PACK((vec::end()));
            PACK((tensix_sync()));
            PACK((compute_.hand(ckernel::ThreadId::MathThreadId, 1)));
            MATH((compute_.handed(ckernel::ThreadId::PackThreadId)));
        }

        // ---- the vector unit, which math and pack take in turns ----

        void math_begin() {
            MATH((
                TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH)
            ));
            MATH(
                (
                    math::set_dst_write_addr<
                        DstTileShape::Tile32x32,
                        UnpackDestination::SrcRegs>(0)
                )
            );
            MATH((t6_mutex_acquire(mutex::SFPU)));
        }

        void math_end() {
            MATH((TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::WAIT_SFPU)));
            MATH((t6_mutex_release(mutex::SFPU)));
        }

        void pack_begin() {
            PACK((TTI_SEMWAIT(
                p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                semaphore::t6_sem(semaphore::MATH_PACK),
                p_stall::STALL_ON_ZERO
            )));
            PACK(
                (
                    math::set_dst_write_addr<
                        DstTileShape::Tile32x32,
                        UnpackDestination::SrcRegs>(0)
                )
            );
            PACK((t6_mutex_acquire(mutex::SFPU)));
        }

        void pack_end() {
            PACK((TTI_STALLWAIT(
                p_stall::STALL_SYNC | p_stall::STALL_PACK, p_stall::WAIT_SFPU
            )));
            PACK((t6_mutex_release(mutex::SFPU)));
        }

        // ---- formats, set only where they change ----

        void pack_wide(bool wide) {
            if (wide != packs_wide_) {
                turn_pack();
            }
        }

        __attribute__((noinline, noclone)) void turn_pack() {
            packs_wide_ = !packs_wide_;
            pack_reconfig_data_format(
                packs_wide_ ? left_ : wide_, packs_wide_ ? wide_ : left_
            );
        }

        void pack_adds(bool adds) {
            if (adds != packs_add_) {
                pack_reconfig_l1_acc(adds);
                packs_add_ = adds;
            }
        }

        // ---- products into Dst from tile `to` on: `down` rows, `across` columns ----

        // One for all products: it is far longer than a call.
        __attribute__((noinline, noclone)) void product_begin(
            bool turned, uint32_t across, uint32_t inner, uint32_t down = 1
        ) {
            matrix::begin(left_, right_, turned, across, down, inner);
        }

        void product(
            uint32_t a,
            uint32_t b,
            uint32_t to,
            bool turned,
            uint32_t across,
            uint32_t inner
        ) {
            matrix::product(left_, right_, a, b, to, turned, across, 1, inner, phases_);
        }

        // One at HiFi2 whatever the call's.
        void product_exact(
            uint32_t a,
            uint32_t b,
            uint32_t to,
            bool turned,
            uint32_t across,
            uint32_t inner,
            uint32_t down = 1
        ) {
            matrix::product(left_, right_, a, b, to, turned, across, down, inner, 2);
        }

        // -1e30 into Dst tile `to`, where a row's last key tile needs any.
        void load_last(uint32_t which, uint32_t masks, uint32_t to) {
            if (which != kLastKeys) {
                read_at(right_, masks + which * kBf16Tile);
                copy_init(right_);
                copy_tile(right_, 0, to);
            }
        }

        // `count` tiles of a mask of either type; unpack's format is bf16's.
        void load_masks(uint32_t type, uint32_t from, uint32_t count) {
            begin_masks(type);
            load_tiles(type, from, count, 0);
            end_masks(type);
        }

        void begin_masks(uint32_t type) {
            type == kFp32 ? begin_wide() : begin_narrow();
        }

        void end_masks(uint32_t type) {
            if (type == kFp32) {
                end_wide();
            }
        }

        // Between those two, into Dst from tile `to` on.
        __attribute__((noinline, noclone)) void load_tiles(
            uint32_t type, uint32_t from, uint32_t count, uint32_t to
        ) {
            const uint32_t buffer = type == kFp32 ? wide_ : right_;
            read_at(buffer, from);
#pragma GCC unroll 1
            for (uint32_t i = 0; i < count; ++i) {
                copy_tile(buffer, i, to + i);
            }
        }

        // Dst's first `count` tiles, a mask's, made what the scores take, tile `rise`
        // beside them (Weights).
        void lay_masks(uint32_t count, uint32_t rise, uint32_t per) {
            math_begin();
            MATH((vec::lay_mask(count, rise, per)));
            math_end();
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        }

        // Pack's vector unit once the packer has read what it is to change.
        void pack_begin_again() {
            PACK((TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK)));
            pack_begin();
        }

        // Unpack takes fp32 tiles for Dst from here on, and bf16's again.
        __attribute__((noinline, noclone)) void begin_wide() {
            reconfig_data_format_srca(right_, wide_);
            copy_init(wide_);
        }

        __attribute__((noinline, noclone)) void begin_narrow() {
            copy_init(right_);
        }

        __attribute__((noinline, noclone)) void end_wide() {
            reconfig_data_format_srca(wide_, right_);
        }

        __attribute__((noinline, noclone)) void load_wide(uint32_t from, uint32_t to) {
            read_at(wide_, from);
            copy_tile(wide_, 0, to);
        }

        // Tells unpack that pack has written what it reads next.
        __attribute__((noinline, noclone)) bool settled() {
            if (!has_room(compute_, ready_.packed)) {
                return false;
            }
            cb_push_back(ready_.packed, 1);
            if (!has_tokens(compute_, ready_.packed)) {
                return false;
            }
            cb_pop_front(ready_.packed, 1);
            return true;
        }

        km::Compute& compute_;
        const uint32_t arena_;
        const uint8_t phases_;  // of a product
        const Ready ready_;
        const uint32_t left_, right_, wide_;  // buffers of a format: bf16, bf16, fp32
        bool packs_wide_ = false, packs_add_ = false;
    };

}  // namespace nn
