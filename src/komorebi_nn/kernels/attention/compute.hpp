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

        // Math's part is that of the call's phases; unpack's is the same for all.
        // HiFi2's is inline, the others a call away.
        template <MathFidelity phases>
        void begin_at(bool turned, uint32_t across, uint32_t inner) {
            mm_no_mop_init_short_fidelity<phases>(
                left_, right_, turned, across, 1, inner
            );
        }

        template <MathFidelity phases>
        void product_at(
            uint32_t a,
            uint32_t b,
            uint32_t to,
            bool turned,
            uint32_t across,
            uint32_t inner
        ) {
            matmul_block_no_mop_fidelity<phases>(
                left_, right_, a, b, to, turned, across, 1, inner
            );
        }

        __attribute__((noinline)) void begin_other(
            bool turned, uint32_t across, uint32_t inner
        ) {
            if (fidelity_ == kHiFi3) {
                begin_at<MathFidelity::HiFi3>(turned, across, inner);
            } else if (fidelity_ == kHiFi4) {
                begin_at<MathFidelity::HiFi4>(turned, across, inner);
            } else {
                begin_at<MathFidelity::LoFi>(turned, across, inner);
            }
        }

        __attribute__((noinline)) void product_other(
            uint32_t a,
            uint32_t b,
            uint32_t to,
            bool turned,
            uint32_t across,
            uint32_t inner
        ) {
            if (fidelity_ == kHiFi3) {
                product_at<MathFidelity::HiFi3>(a, b, to, turned, across, inner);
            } else if (fidelity_ == kHiFi4) {
                product_at<MathFidelity::HiFi4>(a, b, to, turned, across, inner);
            } else {
                product_at<MathFidelity::LoFi>(a, b, to, turned, across, inner);
            }
        }

        void product_begin(bool turned, uint32_t across, uint32_t inner) {
#if defined(TRISC_MATH)
            if (fidelity_ != kHiFi2) {
                begin_other(turned, across, inner);
                return;
            }
#endif
            begin_at<MathFidelity::HiFi2>(turned, across, inner);
        }

        void product(
            uint32_t a,
            uint32_t b,
            uint32_t to,
            bool turned,
            uint32_t across,
            uint32_t inner
        ) {
#if defined(TRISC_MATH)
            if (fidelity_ != kHiFi2) {
                product_other(a, b, to, turned, across, inner);
                return;
            }
#endif
            product_at<MathFidelity::HiFi2>(a, b, to, turned, across, inner);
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
                masked_ = w_.masked;
                blank_ = 0;
                if (
                    w_.lengths && !take_range(turn % p_.slots_q, turns.run, turns.count)
                ) {
                    ok = false;
                    break;
                }
                // the short form while the rows' and each block's norms allow it
                short_ = p_.short_limit >= 0 && turns.count != 0;
                short_rows_ = 0;
                if (short_) {
                    ok = norm_bits(q_, turns.count, p_.head, 1, rows_norm_);
                }
                for (uint32_t i = 0; ok && i < p_.blocks; ++i, ++block) {
                    ok = (
                        NN_TIMED(
                            kChunkB,
                            (
                                compute_.wait_front(ready_.b, 1) &&
                                (!words_ || compute_.wait_front(ready_.words, 1))
                            )
                        )
                    );
                    if (ok) {
                        NN_EVENT(kStarts, block);
                        ok = attend(turns.count, i, block);
                        cb_pop_front(ready_.b, 1);
                        if (words_) {
                            cb_pop_front(ready_.words, 1);
                        }
                    }
                }
                cb_pop_front(ready_.a, 1);
                ok = ok && divide(turns.count);
                NN_EVENT(kEnds, turn);
            }
            ok = ok && arrived(issued_);
            end();
            return ok;
        }

    private:
        // A row's powers of a block of keys: its steps and their key tiles.
        struct Row {
            uint32_t row, end;  // of the turn; the key tiles of the block it sees
            uint32_t at;        // where its powers lie in at_p: 0 or 1
            uint32_t item;      // of its last step
        };

        // The tile row, of its head, of a row of the turn, and the keys it sees any of.
        uint32_t place(uint32_t row) const {
            return first_ + row * p_.strip;
        }

        uint32_t seen(uint32_t row) const {
            if (!w_.lengths) {
                return w_.seen(place(row), p_.keys);
            }
            // from the turn's first key tile
            const uint32_t all = w_.seen(place(row), p_.keys);
            const uint32_t end = range_.first + range_.tiles;
            const uint32_t last = all < end ? all : end;
            return last > range_.first ? last - range_.first : 0;
        }

        // The turn's range, from mover A's table of the core's heads; rows that see no
        // key get sums of 0 and no v.
        bool take_range(uint32_t slot, uint32_t run, uint32_t rows) {
            uint32_t word = 0;
            const uint32_t at = (
                RowTable::entry(
                    arena_ + table_at(p_, 0), run - here_.rows.first / p_.rows
                )
            );
            UNPACK((invalidate_l1_cache()));
            UNPACK((word = *l1_words(at)));
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, word)));
            UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, word)));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            range_ = Range::of(word);
            masked_ = range_.general;
            turn_tiles_ = arena_ + turns_at(p_) + slot * kTurnBytes;
            for (uint32_t row = 0; row < rows; ++row) {
                // causal, a row of the first key tile may see no key of it: as masked
                masked_ |= w_.causal && range_.head && place(row) == range_.first;
                if (seen(row) != 0) {
                    continue;
                }
                blank_ |= 1u << row;
                tile_regs_acquire_math_clear();
                tile_regs_commit();
                tile_regs_wait();
                pack_wide(true);
                pack_adds(false);
                for (uint32_t j = 0; j <= p_.value; ++j) {
                    write_at(wide_, sum(row, j));
                    pack_tile<true>(0, wide_, 0);
                }
                tile_regs_release_math_clear();
                if (!settled()) {
                    return false;
                }
                make_state(row, kStates - 1);
            }
            return blank_ == 0 || settled();
        }

        // A row's state after step `step`; kStates of them are kept.
        uint32_t state(uint32_t row, uint32_t step) const {
            const uint32_t at = kStates * row + step % kStates;
            return arena_ + p_.at_state + at * kSumBytes;
        }

        uint32_t sum(uint32_t row, uint32_t column) const {
            return arena_ + p_.at_sum + (row * (p_.value + 1u) + column) * kSumBytes;
        }

        uint32_t powers(uint32_t at, uint32_t key) const {
            return arena_ + p_.at_p + (at * p_.block_keys + key) * kBf16Tile;
        }

        // The weights the values meet.
        uint32_t kept(uint32_t at, uint32_t key) const {
            return (
                w_.drops
                    ? arena_ + p_.at_kept + (at * p_.block_keys + key) * kBf16Tile
                    : powers(at, key)
            );
        }

        // Waits until pack has made the powers and state of item `item`, the items
        // numbered as they are issued.
        bool arrived(uint32_t item) {
            while (landed_ < item) {
                if (!NN_TIMED(kUnits, compute_.wait_front(ready_.stepped, 1))) {
                    return false;
                }
                cb_pop_front(ready_.stepped, 1);
                ++landed_;
            }
            return true;
        }

        // Into `bits`, the fp32 bits, shifted right by 8, of the largest |row|^2 of
        // `items` rows of tiles, item i's row of `head` tiles at
        // from + (i + h stride) tiles, h < head; kNoBound where it is not finite.
        // The products run at HiFi2 whatever the call's: the plan counts on its cut.
        bool norm_bits(
            uint32_t from, uint32_t items, uint32_t head, uint32_t stride, int32_t& bits
        ) {
            for (uint32_t i = 0; i < items; ++i) {
                // The row tile times itself turned: its largest element is a
                // diagonal one, the largest |row|^2.
                const uint32_t at = from + i * (stride == 1 ? head : 1) * kBf16Tile;
                tile_regs_acquire_math_clear();
                read_at(left_, at);
                read_at(right_, at);
                begin_at<MathFidelity::HiFi2>(true, 1, head);
                for (uint32_t h = 0; h < head; ++h) {
                    product_at<MathFidelity::HiFi2>(
                        h * stride, h * stride, 0, true, 1, head
                    );
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_begin();
                if (i == 0) {
                    PACK((vec::clear_largest()));
                }
                PACK((vec::largest()));
                if (i + 1 == items) {
                    PACK((vec::keep_largest()));
                }
                pack_end();
                if (i + 1 == items) {
                    pack_wide(true);
                    pack_adds(false);
                    write_at(wide_, arena_ + p_.at_norm);
                    pack_tile<true>(0, wide_, 0);
                }
                tile_regs_release_math_clear();
            }
            if (!settled()) {
                return false;
            }
            uint32_t word = 0;
            UNPACK((invalidate_l1_cache()));
            UNPACK(({
                const volatile tt_l1_ptr uint32_t* at = l1_words(arena_ + p_.at_norm);
                for (uint32_t r = 0; r < 4; ++r) {
                    const uint32_t x = at[16 * r] & 0x7FFFFFFF;
                    word = x > word ? x : word;
                }
            }));
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, word)));
            UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, word)));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            // exponent 255, inf or NaN, asked by itself
            bits = word >> 23 == 0xFF ? kNoBound : static_cast<int32_t>(word >> 8);
            return true;
        }

        // A row's state after step `step` from its sums, as the full form takes it up:
        // v at no shift, or unseen where nothing was added.
        void make_state(uint32_t row, uint32_t step) {
            tile_regs_acquire_math_clear();
            reconfig_data_format_srca(right_, wide_);
            copy_init(wide_);
            load_wide(sum(row, p_.value), 0);
            reconfig_data_format_srca(wide_, right_);
            tile_regs_commit();
            tile_regs_wait();
            pack_begin();
            PACK((vec::state_of_sum()));
            pack_end();
            pack_wide(true);
            pack_adds(false);
            write_at(wide_, state(row, step));
            pack_tile<true>(1, wide_, 0);
            tile_regs_release_math_clear();
        }

        // Math makes a step's scores while pack does the vector unit's work on the one
        // before; two rows take turns, and their values meet between the next two's.
        bool attend(uint32_t rows, uint32_t number, uint32_t block) {
            const Band keys = (
                key_block(p_, number, w_.lengths ? range_.tiles : p_.keys)
            );
            if (keys.count == 0) {
                return true;
            }
            block_first_ = keys.first;
            begin_ = (w_.lengths ? range_.first : 0) + keys.first;
            masks_ = masked_ ? arena_ + mask_slot(p_, block) : 0;
            k_ = (
                arena_ + p_.at_k +
                block % p_.slots_k * block_tiles(p_, p_.block_keys) * kBf16Tile
            );
            tiles_ = keys.count;
            if (short_) {
                int32_t keys_norm = 0;
                if (!norm_bits(k_, keys.count, p_.head, keys.count, keys_norm)) {
                    return false;
                }
                if (rows_norm_ + keys_norm > p_.short_limit) {
                    short_ = false;
                    if (keys.first != 0 && !take_up(rows, keys.first)) {
                        return false;
                    }
                }
            }
            Row done[2], pair[2];
            uint32_t waiting = 0, next = 0;  // rows of `done` whose values are to come
            for (uint32_t first = 0; first < rows; first += 2) {
                uint32_t count = 0;
                for (uint32_t i = first; i < rows && i < first + 2; ++i) {
                    uint32_t end = keys.first + keys.count;
                    end = seen(i) < end ? seen(i) : end;
                    if (keys.first < end) {
                        const uint32_t item = keys.first == 0 ? 0 : last_[i];
                        const uint32_t at = (first & 2) + count;
                        pair[count] = {i, end - keys.first, at, item};
                        ++count;
                    }
                }
                pack_wide(true);  // two items then end in fp32, as the sums are
                for (uint32_t at = 0; at < keys.count; at += kStep) {
                    for (uint32_t i = 0; i < count; ++i) {
                        if (at < pair[i].end && !step_of(pair[i], keys.first, at)) {
                            return false;
                        }
                    }
                    if (next < waiting && !add(done[next++])) {
                        return false;
                    }
                }
                while (next < waiting) {
                    if (!add(done[next++])) {
                        return false;
                    }
                }
                done[0] = pair[0];
                done[1] = pair[1];
                waiting = count;
                next = 0;
            }
            while (next < waiting) {
                if (!add(done[next++])) {
                    return false;
                }
            }
            return true;
        }

        // Makes the states of the rows the short form summed, for the block at
        // `first` that goes on in the full form.
        bool take_up(uint32_t rows, uint32_t first) {
            if (!arrived(issued_) || !settled()) {
                return false;  // the sums of the blocks before are in L1
            }
            for (uint32_t row = 0; row < rows; ++row) {
                if ((short_rows_ >> row & 1) != 0 && first < seen(row)) {
                    make_state(row, first / kStep - 1);
                    short_rows_ &= ~(1u << row);
                }
            }
            return settled();
        }

        // The item of a row's step at the block's key tile `at`, its keys from `first`.
        bool step_of(Row& row, uint32_t first, uint32_t at) {
            const uint32_t left = row.end - at;
            const uint32_t n = left < kStep ? left : kStep;
            const uint32_t step = (first + at) / kStep;
            if (step != 0 && !arrived(row.item)) {
                return false;  // the state the step begins from
            }
            const uint32_t last = (
                w_.lengths
                    ? hidden(row.row, first + at, n)
                    : last_keys(
                        w_, place(row.row), first + at + n - 1, p_.keys, p_.rest
                    )
            );
            if (!score(row, at, n, step, last)) {
                return false;
            }
            short_rows_ = (
                short_ ? short_rows_ | 1u << row.row : short_rows_ & ~(1u << row.row)
            );
            row.item = ++issued_;
            last_[row.row] = row.item;
            return true;
        }

        // The state from Dst's tile 3 to L1.
        void pack_state(uint32_t row, uint32_t step) {
            pack_wide(true);
            write_at(wide_, state(row, step));
            pack_tile<true>(3, wide_, 0);
        }

        // What pack packs from here on is what the vector unit has made until here.
        void after_vector() {
            PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
        }

        template <bool bounded, bool fixed = false>
        void make_power(uint32_t tile, uint32_t count) {
            PACK((vec::power<bounded, fixed>(tile, count)));
        }

        template <bool bounded, bool fixed = false>
        void make_powers(uint32_t tiles) {
            PACK(
                (
                    tiles == 3
                        ? vec::powers<3, bounded, fixed>()
                        : tiles == 2
                            ? vec::powers<2, bounded, fixed>()
                            : vec::powers<1, bounded, fixed>()
                )
            );
        }

        void pack_powers(uint32_t to, uint32_t count) {
            write_at(left_, to);
            for (uint32_t i = 0; i < count; ++i) {
                pack_tile<true>(i, left_, i);
            }
        }

        // The row's scores for `count` key tiles from the block's `at`, its state, and
        // the powers in L1. Math's part is the scores; the vector unit is pack's.
        bool score(
            const Row& row, uint32_t at, uint32_t count, uint32_t step, uint32_t last
        ) {
            tile_regs_acquire_math_clear();
            if (!short_) {
                reconfig_data_format_srca(right_, wide_);
                copy_init(wide_);  // the first step makes its own state
                load_wide(state(row.row, step + kStates - 1), 3);
                reconfig_data_format_srca(wide_, right_);
            }
            if (w_.lengths) {
                load_hidden(row.row, at, count, last);
            } else {
                load_last(last, arena_ + p_.at_mask, count - 1);
                if (w_.masked) {
                    const uint32_t line = w_.mask_rows(row.row + 1) - 1;
                    load_masks(
                        w_.mask.type,
                        masks_ + (line * tiles_ + at) * tile_bytes(w_.mask.type),
                        count
                    );
                }
            }
            read_at(left_, q_ + row.row * p_.head * kBf16Tile);
            read_at(right_, k_ + at * kBf16Tile);
            product_begin(true, count, p_.head);
            for (uint32_t i = 0; i < p_.head; ++i) {
                product(i, i * tiles_, 0, true, count, p_.head);
            }
            tile_regs_commit();

            if (!NN_TIMED(kRoom, compute_.reserve_back(ready_.stepped, 1))) {
                return false;
            }
            NN_TIMED(kWrites, tile_regs_wait());
            pack_begin();
            if (!short_) {
                PACK(
                    (
                        count == 3
                            ? vec::lane_maxima<3>()
                            : count == 2
                                ? vec::lane_maxima<2>()
                                : vec::lane_maxima<1>()
                    )
                );
                PACK((step == 0 ? vec::move_state<true>() : vec::move_state<false>()));
            }
            pack_adds(false);
            if (w_.drops) {
                if (short_) {
                    make_powers<false, true>(count);
                } else {
                    masked_ ? make_powers<true>(count) : make_powers<false>(count);
                }
                pack_end();
                pack_wide(false);
                pack_powers(powers(row.at, at), count);
                pack_begin_again();
                for (uint32_t i = 0; i < count; ++i) {
                    PACK((vec::drop(
                        i, w_.number(head_, place(row.row), begin_ + at + i), w_
                    )));
                }
                pack_end();
                pack_powers(kept(row.at, at), count);
                if (!short_) {
                    pack_state(row.row, step);
                }
            } else {
                // Each tile of powers is packed while the vector unit makes the next;
                // the state first or last, as the packer is at fp32 or not.
                const bool first = packs_wide_;
                after_vector();
                if (first && !short_) {
                    pack_state(row.row, step);
                }
                write_at(left_, powers(row.at, at));
                for (uint32_t i = 0; i < count; ++i) {
                    if (short_) {
                        make_power<false, true>(i, count);
                    } else {
                        masked_ ? make_power<true>(i, count)
                                : make_power<false>(i, count);
                    }
                    after_vector();
                    pack_wide(false);
                    pack_tile<true>(i, left_, i);
                }
                if (!first && !short_) {
                    pack_state(row.row, step);
                }
                pack_end();
            }
            tile_regs_release_math_clear();
            cb_push_back(ready_.stepped, 1);
            return true;
        }

        // Whether step `step` moved the row's v, from the state in L1, on all three
        // CPUs.
        bool moved(uint32_t row, uint32_t step) {
            constexpr uint32_t kFlag = 257;  // the number of row 0, column 17
            uint32_t word = 0;
            UNPACK((invalidate_l1_cache()));
            UNPACK((word = l1_words(state(row, step))[kFlag]));
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, word)));
            UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, word)));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            return word != 0;
        }

        // P of key tiles [at, at + keys) of the block times columns [first, first +
        // count) of v and the ones behind them.
        void multiply(
            const Row& row, uint32_t at, uint32_t keys, uint32_t first, uint32_t count
        ) {
            const uint32_t left = first >= p_.value ? 0 : p_.value - first;
            const uint32_t values = count < left ? count : left;
            if (values != 0) {
                read_at(left_, kept(row.at, at));
                const uint32_t tile = tiles_ * p_.head + at * p_.value + first;
                read_at(right_, k_ + tile * kBf16Tile);
                product_begin(false, values, keys);
                for (uint32_t i = 0; i < keys; ++i) {
                    product(i, i * p_.value, 0, false, values, keys);
                }
            }
            if (values != count) {
                read_at(left_, powers(row.at, at));
                read_at(right_, arena_ + p_.at_ones);
                product_begin(false, 1, keys);
                for (uint32_t i = 0; i < keys; ++i) {
                    product(i, 0, values, false, 1, keys);
                }
            }
        }

        // The row's sums += P [v, 1] of key tiles [at, end) of the block; `more`: they
        // hold some already.
        bool sum_keys(const Row& row, uint32_t at, uint32_t end, bool more) {
            const uint32_t columns = p_.value + 1u;
            for (uint32_t j = 0; j < columns; j += kDstTiles) {
                const uint32_t n = columns - j < kDstTiles ? columns - j : kDstTiles;
                tile_regs_acquire_math_clear();
                multiply(row, at, end - at, j, n);
                tile_regs_commit();
                NN_TIMED(kWrites, tile_regs_wait());
                pack_wide(true);
                pack_adds(more);
                write_at(wide_, sum(row.row, j));
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, wide_, i);
                }
                tile_regs_release_math_clear();
            }
            return true;
        }

        // The row's sums times 2^(v - v before), which step `step` moved.
        void rescale(uint32_t row, uint32_t step) {
            const uint32_t columns = p_.value + 1u;
            for (uint32_t j = 0; j < columns; ++j) {
                tile_regs_acquire_math_clear();
                reconfig_data_format_srca(right_, wide_);
                copy_init(wide_);
                load_wide(state(row, step), 2);
                load_wide(state(row, step + kStates - 1), 3);
                load_wide(sum(row, j), 1);
                reconfig_data_format_srca(wide_, right_);
                tile_regs_commit();
                tile_regs_wait();
                pack_begin();
                PACK((vec::rescale()));
                pack_end();
                pack_wide(true);
                pack_adds(false);
                write_at(wide_, sum(row, j));
                pack_tile<true>(0, wide_, 0);
                tile_regs_release_math_clear();
            }
        }

        // The block's powers of a row against its values, in parts where a step moved
        // v.
        bool add(const Row& row) {
            if (!arrived(row.item)) {
                return false;
            }
            const uint32_t start = block_first_ / kStep;
            if (short_) {
                return sum_keys(row, 0, row.end, start != 0);
            }
            uint32_t from = 0;
            bool more = start != 0;
            bool packed = false;  // this call's sums, not yet seen to be in L1
            for (uint32_t at = 0; at < row.end; at += kStep) {
                const uint32_t step = start + at / kStep;
                if (step != 0 && moved(row.row, step)) {
                    if (at != from) {
                        sum_keys(row, from, at, more);
                        packed = true;
                    }
                    if (more || at != from) {
                        // the sums of earlier blocks lie in L1 once row.item has
                        if (packed && !settled()) {
                            return false;
                        }
                        rescale(row.row, step);
                        more = packed = true;
                    }
                    from = at;
                }
            }
            return sum_keys(row, from, row.end, more);
        }

        // The turn's result: each row's sums of P V over that of P.
        bool divide(uint32_t rows) {
            if (!settled()) {
                return false;
            }
            for (uint32_t row = 0; row < rows; ++row) {
                if ((short_rows_ >> row & 1) != 0) {
                    make_state(row, (seen(row) - 1) / kStep);
                }
            }
            if (!settled() || !compute_.reserve_back(ready_.made, 1)) {
                return false;  // the last turn's result is written
            }
            pack_wide(false);
            pack_adds(false);
            write_at(left_, arena_ + p_.at_out);
            reconfig_data_format_srca(right_, wide_);
            copy_init(wide_);
            const bool blanks = masked_ || blank_ != 0;
            const uint32_t most = blanks ? kStep - 1 : kStep;  // v's place in Dst
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t j = 0; j < p_.value; j += most) {
                    const uint32_t n = p_.value - j < most ? p_.value - j : most;
                    tile_regs_acquire_math_clear();
                    for (uint32_t i = 0; i < n; ++i) {
                        load_wide(sum(row, j + i), i);
                    }
                    if (blanks) {
                        load_wide(last_state(row), 2);
                    }
                    load_wide(sum(row, p_.value), 3);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_begin();
                    PACK((vec::divide(n, w_.times, blanks)));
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
            if ((blank_ >> row & 1) != 0) {
                return state(row, kStates - 1);
            }
            return state(row, (seen(row) - 1) / kStep);
        }

        // What the step of key tiles [at, at + n) of the range hides, of a row: in its
        // last tile, and with one tile in its first too (TurnKeys).
        uint32_t hidden(uint32_t row, uint32_t at, uint32_t n) const {
            const uint32_t last = at + n - 1;
            if (range_.general) {
                return w_.causal && range_.first + last == place(row) ? kHideLater : 0;
            }
            uint32_t bits = range_.tail && last + 1 == range_.tiles ? kHideTail : 0;
            bits |= w_.causal && range_.first + last == place(row) ? kHideLater : 0;
            bits |= n == 1 && range_.head && last == 0 ? kHideHead : 0;
            return bits;
        }

        // The tiles added to a step's scores: of the range's first and last keys, or
        // of a general row, with the diagonal's last where `last` says so.
        void load_hidden(uint32_t row, uint32_t at, uint32_t count, uint32_t last) {
            if (range_.general) {
                load_masks(kFp32, masks_ + at * 4096, count);
                if (last != 0) {
                    reconfig_data_format_srca(right_, wide_);
                    load_wide(masks_ + (tiles_ + at + count - 1) * 4096, count - 1);
                    reconfig_data_format_srca(wide_, right_);
                }
                return;
            }
            if (count > 1 && range_.head && block_first_ + at == 0) {
                load_hidden_tile(kHideHead, 0);
            }
            if (last != 0) {
                load_hidden_tile(last, count - 1);
            }
        }

        void load_hidden_tile(uint32_t bits, uint32_t to) {
            read_at(right_, turn_tiles_ + bits * kBf16Tile);
            copy_init(right_);
            copy_tile(right_, 0, to);
        }

        const Attention& p_;
        const Weights& w_ = p_.weights;
        const AttentionSeat& here_;
        uint32_t q_ = 0, first_ = 0, head_ = 0;  // the turn's queries, their first tile
                                                 // row, their head's first number
        uint32_t k_ = 0, tiles_ = 0, begin_ = 0;  // the block's keys, their first
        uint32_t masks_ = 0;
        const bool words_ = w_.masked || w_.lengths;  // a token a block from mover A
        bool masked_ = false;       // the turn's scores get tiles added
        uint32_t blank_ = 0;        // rows of the turn that see no key
        Range range_{};             // of the turn, with a raw mask
        uint32_t turn_tiles_ = 0;   // its tiles
        uint32_t block_first_ = 0;  // the block's first key tile of the range
        static constexpr int32_t kNoBound = 1 << 28;  // above every short_limit
        bool short_ = false;                          // the block's form, no v
        uint32_t short_rows_ = 0;  // rows of the turn whose last step was short
        int32_t rows_norm_ = 0;    // the bits of the turn's largest |q row|^2
        uint32_t issued_ = 0, landed_ = 0;  // the steps given to pack, and done
        uint32_t last_[kTurnRows] = {};     // of each row of the turn, its last step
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
