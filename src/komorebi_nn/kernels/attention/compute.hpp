// Compute's part of an attention: for three key tiles and a query row the scores in
// Dst, their exponentials in place, and P V and the rows' sums of P added in fp32 in
// L1.
#pragma once

#include <stdint.h>

#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/experimental/reg_api.h"
#include "../contract/multiply.hpp"
#include "attention.h"
#include "vector.hpp"

namespace nn {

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
            fidelity_(fidelity),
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
                pack_reconfig_data_format(wide ? left_ : wide_, wide ? wide_ : left_);
                packs_wide_ = wide;
            }
        }

        void pack_adds(bool adds) {
            if (adds != packs_add_) {
                pack_reconfig_l1_acc(adds);
                packs_add_ = adds;
            }
        }

        // ---- products into Dst from tile `to` on ----

        void product_begin(bool turned, uint32_t across, uint32_t inner) {
            if (fidelity_ == kHiFi2) {
                mm_no_mop_init_short_fidelity<MathFidelity::HiFi2>(
                    left_, right_, turned, across, 1, inner
                );
            } else {
                mm_no_mop_init_short_fidelity<MathFidelity::HiFi3>(
                    left_, right_, turned, across, 1, inner
                );
            }
        }

        void product(
            uint32_t a,
            uint32_t b,
            uint32_t to,
            bool turned,
            uint32_t across,
            uint32_t inner
        ) {
            if (fidelity_ == kHiFi2) {
                matmul_block_no_mop_fidelity<MathFidelity::HiFi2>(
                    left_, right_, a, b, to, turned, across, 1, inner
                );
            } else {
                matmul_block_no_mop_fidelity<MathFidelity::HiFi3>(
                    left_, right_, a, b, to, turned, across, 1, inner
                );
            }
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
            const bool wide = type == kFp32;
            const uint32_t buffer = wide ? wide_ : right_;
            if (wide) {
                reconfig_data_format_srca(right_, wide_);
            }
            copy_init(buffer);
            read_at(buffer, from);
            for (uint32_t i = 0; i < count; ++i) {
                copy_tile(buffer, i, i);
            }
            if (wide) {
                reconfig_data_format_srca(wide_, right_);
            }
        }

        // Pack's vector unit once the packer has read what it is to change.
        void pack_begin_again() {
            PACK((TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK)));
            pack_begin();
        }

        void load_wide(uint32_t from, uint32_t to) {
            read_at(wide_, from);
            copy_tile(wide_, 0, to);
        }

        // Tells unpack that pack has written what it reads next.
        bool settled() {
            if (!compute_.reserve_back(ready_.packed, 1)) {
                return false;
            }
            cb_push_back(ready_.packed, 1);
            if (!compute_.wait_front(ready_.packed, 1)) {
                return false;
            }
            cb_pop_front(ready_.packed, 1);
            return true;
        }

        km::Compute& compute_;
        const uint32_t arena_;
        const uint8_t fidelity_;
        const Ready ready_;
        const uint32_t left_, right_, wide_;  // buffers of a format: bf16, bf16, fp32
        bool packs_wide_ = false, packs_add_ = false;
    };

    class Attender : AttentionUnit {
    public:
        Attender(
            km::Compute& compute,
            const Attention& p,
            const AttentionSeat& here,
            uint32_t arena,
            const Formats& formats,
            const Ready& ready
        ) :
            AttentionUnit(compute, arena, p.fidelity, formats, ready),
            p_(p),
            here_(here) {
        }

        bool run() {
            begin(p_.scale);
            uint32_t block = 0, turn = 0;
            bool ok = true;
            for (Turns turns(p_, here_); ok && turns.next(); ++turn) {
                if (!NN_TIMED(kChunkA, compute_.wait_front(ready_.a, 1))) {
                    ok = false;
                    break;
                }
                q_ = (
                    arena_ + p_.at_q +
                    turn % p_.slots_q * p_.block_rows * p_.head * kBf16Tile
                );
                first_ = turns.first;
                head_ = w_.head_number(turns.run);
                for (uint32_t i = 0; ok && i < p_.blocks; ++i, ++block) {
                    ok = (
                        NN_TIMED(
                            kChunkB,
                            (
                                compute_.wait_front(ready_.b, 1) &&
                                (!w_.masked || compute_.wait_front(ready_.words, 1))
                            )
                        )
                    );
                    if (ok) {
                        NN_EVENT(kStarts, block);
                        ok = attend(turns.count, i, block);
                        cb_pop_front(ready_.b, 1);
                        if (w_.masked) {
                            cb_pop_front(ready_.words, 1);
                        }
                    }
                }
                cb_pop_front(ready_.a, 1);
                ok = ok && divide(turns.count);
                NN_EVENT(kEnds, turn);
            }
            end();
            return ok;
        }

    private:
        struct Keys {
            uint32_t row, step;     // the query row of the turn; of its steps
            uint32_t first, count;  // key tiles of the block
            uint32_t last;          // a LastKeys, of the last of them
        };

        // The tile row, of its head, of a row of the turn, and the keys it sees any of.
        uint32_t place(uint32_t row) const {
            return first_ + row * p_.strip;
        }

        uint32_t seen(uint32_t row) const {
            return w_.seen(place(row), p_.keys);
        }

        // A row's state after step `step`: the one before stays until the next.
        uint32_t state(uint32_t row, uint32_t step) const {
            return arena_ + p_.at_state + (2 * row + (step & 1)) * kSumBytes;
        }

        uint32_t sum(uint32_t row, uint32_t column) const {
            return arena_ + p_.at_sum + (row * (p_.value + 1u) + column) * kSumBytes;
        }

        uint32_t powers(uint32_t row) const {
            return arena_ + p_.at_p + (row & 1) * kStep * kBf16Tile;
        }

        // The weights the values meet.
        uint32_t kept(uint32_t row) const {
            return (
                w_.drops
                    ? arena_ + p_.at_kept + (row & 1) * kStep * kBf16Tile
                    : powers(row)
            );
        }

        bool attend(uint32_t rows, uint32_t number, uint32_t block) {
            const Band keys = key_block(p_, number);
            begin_ = keys.first;
            masks_ = w_.masked ? arena_ + mask_slot(p_, block) : 0;
            k_ = (
                arena_ + p_.at_k +
                block % p_.slots_k * block_tiles(p_, p_.block_keys) * kBf16Tile
            );
            tiles_ = keys.count;
            for (uint32_t at = 0; at < keys.count; at += kStep) {
                const uint32_t from = keys.first + at, step = from / kStep;
                // Two rows at a time: math makes one's scores while pack does the
                // other's powers.
                for (uint32_t row = 0; row < rows; row += 2) {
                    Keys some[2];
                    uint32_t count = 0;
                    for (uint32_t i = row; i < rows && i < row + 2; ++i) {
                        uint32_t end = keys.first + keys.count;
                        end = seen(i) < end ? seen(i) : end;
                        if (from < end) {
                            const uint32_t n = end - from < kStep ? end - from : kStep;
                            some[count++] = {
                                i,
                                step,
                                at,
                                n,
                                last_keys(w_, place(i), from + n - 1, p_.keys, p_.rest)
                            };
                        }
                    }
                    for (uint32_t i = 0; i < count; ++i) {
                        if (!score(some[i])) {
                            return false;
                        }
                    }
                    for (uint32_t i = 0; i < count; ++i) {
                        if (!add(some[i])) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        template <bool bounded>
        void make_powers(uint32_t tiles) {
            PACK(
                (
                    tiles == 3
                        ? vec::powers<3, bounded>()
                        : tiles == 2
                            ? vec::powers<2, bounded>()
                            : vec::powers<1, bounded>()
                )
            );
        }

        void pack_powers(uint32_t to, uint32_t count) {
            write_at(left_, to);
            for (uint32_t i = 0; i < count; ++i) {
                pack_tile<true>(i, left_, i);
            }
        }

        // The row's scores for the keys, its state, and the powers in L1.
        bool score(const Keys& keys) {
            tile_regs_acquire_math_clear();
            reconfig_data_format_srca(right_, wide_);
            copy_init(wide_);
            load_wide(
                state(keys.row, keys.step + 1), 3
            );  // the first step makes its own
            reconfig_data_format_srca(wide_, right_);
            load_last(keys.last, arena_ + p_.at_mask, keys.count - 1);
            if (w_.masked) {
                const uint32_t row = w_.mask_rows(keys.row + 1) - 1;
                load_masks(
                    w_.mask.type,
                    masks_ + (row * tiles_ + keys.first) * tile_bytes(w_.mask.type),
                    keys.count
                );
            }
            read_at(left_, q_ + keys.row * p_.head * kBf16Tile);
            read_at(right_, k_ + keys.first * kBf16Tile);
            product_begin(true, keys.count, p_.head);
            for (uint32_t i = 0; i < p_.head; ++i) {
                product(i, i * tiles_, 0, true, keys.count, p_.head);
            }
            math_begin();
            MATH(
                (
                    keys.count == 3
                        ? vec::lane_maxima<3>()
                        : keys.count == 2
                            ? vec::lane_maxima<2>()
                            : vec::lane_maxima<1>()
                )
            );
            math_end();
            tile_regs_commit();

            if (!NN_TIMED(kRoom, compute_.reserve_back(ready_.packed, 1))) {
                return false;
            }
            tile_regs_wait();
            pack_begin();
            PACK((keys.step == 0 ? vec::move_state<true>() : vec::move_state<false>()));
            w_.masked ? make_powers<true>(keys.count) : make_powers<false>(keys.count);
            pack_end();
            pack_wide(false);
            pack_adds(false);
            pack_powers(powers(keys.row), keys.count);
            if (w_.drops) {
                pack_begin_again();
                for (uint32_t i = 0; i < keys.count; ++i) {
                    PACK((vec::drop(
                        i,
                        w_.number(head_, place(keys.row), begin_ + keys.first + i),
                        w_
                    )));
                }
                pack_end();
                pack_powers(kept(keys.row), keys.count);
            }
            pack_wide(true);
            write_at(wide_, state(keys.row, keys.step));
            pack_tile<true>(3, wide_, 0);
            tile_regs_release_math_clear();
            cb_push_back(ready_.packed, 1);
            return true;
        }

        // Whether the step moved the row's v, from the state in L1, on all three CPUs.
        bool moved(const Keys& keys) {
            constexpr uint32_t kFlag = 257;  // the word of row 0, column 17
            uint32_t word = 0;
            UNPACK((invalidate_l1_cache()));
            UNPACK((word = l1_words(state(keys.row, keys.step))[kFlag]));
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, word)));
            UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, word)));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            return word != 0;
        }

        // P times columns [first, first + count) of v and the ones behind them.
        void multiply(const Keys& keys, uint32_t first, uint32_t count) {
            const uint32_t left = first >= p_.value ? 0 : p_.value - first;
            const uint32_t values = count < left ? count : left;
            if (values != 0) {
                read_at(left_, kept(keys.row));
                const uint32_t tile = tiles_ * p_.head + keys.first * p_.value + first;
                read_at(right_, k_ + tile * kBf16Tile);
                product_begin(false, values, keys.count);
                for (uint32_t i = 0; i < keys.count; ++i) {
                    product(i, i * p_.value, 0, false, values, keys.count);
                }
            }
            if (values != count) {
                read_at(left_, powers(keys.row));
                read_at(right_, arena_ + p_.at_ones);
                product_begin(false, 1, keys.count);
                for (uint32_t i = 0; i < keys.count; ++i) {
                    product(i, 0, values, false, 1, keys.count);
                }
            }
        }

        // The row's sums += P [v, 1], what they held rescaled first where v moved.
        bool add(const Keys& keys) {
            if (!NN_TIMED(kUnits, compute_.wait_front(ready_.packed, 1))) {
                return false;
            }
            const bool rescaled = keys.step != 0 && moved(keys);
            const uint32_t columns = p_.value + 1, most = rescaled ? 1 : kDstTiles;
            for (uint32_t j = 0; j < columns; j += most) {
                const uint32_t n = columns - j < most ? columns - j : most;
                tile_regs_acquire_math_clear();
                multiply(keys, j, n);
                if (rescaled) {
                    reconfig_data_format_srca(right_, wide_);
                    copy_init(wide_);
                    load_wide(sum(keys.row, j), 1);
                    load_wide(state(keys.row, keys.step), 2);
                    load_wide(state(keys.row, keys.step + 1), 3);
                    reconfig_data_format_srca(wide_, right_);
                }
                tile_regs_commit();
                tile_regs_wait();
                if (rescaled) {
                    pack_begin();
                    PACK((vec::rescale()));
                    pack_end();
                }
                pack_wide(true);
                pack_adds(!rescaled && keys.step != 0);
                write_at(wide_, sum(keys.row, j));
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, wide_, i);
                }
                tile_regs_release_math_clear();
            }
            cb_pop_front(ready_.packed, 1);
            return true;
        }

        // The turn's result: each row's sums of P V over that of P.
        bool divide(uint32_t rows) {
            if (!settled() || !compute_.reserve_back(ready_.made, 1)) {
                return false;  // the last turn's result is written
            }
            pack_wide(false);
            pack_adds(false);
            write_at(left_, arena_ + p_.at_out);
            reconfig_data_format_srca(right_, wide_);
            copy_init(wide_);
            const uint32_t most = w_.masked ? kStep - 1 : kStep;  // v's place in Dst
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t j = 0; j < p_.value; j += most) {
                    const uint32_t n = p_.value - j < most ? p_.value - j : most;
                    tile_regs_acquire_math_clear();
                    for (uint32_t i = 0; i < n; ++i) {
                        load_wide(sum(row, j + i), i);
                    }
                    if (w_.masked) {
                        load_wide(last_state(row), 2);
                    }
                    load_wide(sum(row, p_.value), 3);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_begin();
                    PACK((vec::divide(n, w_.times, w_.masked)));
                    pack_end();
                    for (uint32_t i = 0; i < n; ++i) {
                        pack_tile<true>(i, left_, row * p_.value + j + i);
                    }
                    tile_regs_release_math_clear();
                }
            }
            for (uint32_t row = 0; p_.lse != 0 && row < rows; ++row) {
                tile_regs_acquire_math_clear();
                load_wide(sum(row, p_.value), 0);
                load_wide(last_state(row), 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_begin();
                PACK((vec::logarithms()));
                pack_end();
                pack_wide(true);
                write_at(wide_, arena_ + p_.at_lse);
                pack_tile<true>(0, wide_, row);
                tile_regs_release_math_clear();
            }
            reconfig_data_format_srca(wide_, right_);
            cb_push_back(ready_.made, 1);
            return true;
        }

        // The state after the last keys the row sees.
        uint32_t last_state(uint32_t row) const {
            return state(row, (seen(row) - 1) / kStep);
        }

        const Attention& p_;
        const Weights& w_ = p_.weights;
        const AttentionSeat& here_;
        uint32_t q_ = 0, first_ = 0, head_ = 0;  // the turn's queries, their first tile
                                                 // row, their head's first number
        uint32_t k_ = 0, tiles_ = 0, begin_ = 0;  // the block's keys, their first
        uint32_t masks_ = 0;
    };

    __attribute__((noinline)) inline bool make_attention(
        km::Compute& compute,
        uint32_t core,
        uint32_t arena,
        const Formats& formats,
        const Ready& ready
    ) {
        NN_PART();
        Attention p;
        if (!copy_words(compute, ready.words, p)) {
            return false;
        }
        const AttentionSeat here(p, core);
        return !here.in || Attender(compute, p, here, arena, formats, ready).run();
    }

}  // namespace nn
