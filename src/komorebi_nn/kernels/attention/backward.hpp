// Compute's part of an attention's gradients: P and D made a pair of tiles at a time
// and kept in L1 as bf16, the results summed there in fp32, dk and dv transposed.
#pragma once

#include <stdint.h>

#include "api/compute/eltwise_binary.h"
#include "api/compute/transpose_dest.h"
#include "backward.h"
#include "compute.hpp"

namespace nn {

    class BackwardAttender : AttentionUnit {
    public:
        BackwardAttender(
            km::Compute& compute,
            const AttentionBackward& p,
            const BackwardSeat& here,
            uint32_t arena,
            const Formats& formats,
            const Ready& ready,
            uint32_t given
        ) :
            AttentionUnit(compute, arena, p.fidelity, formats, ready),
            p_(p),
            here_(here) {
            // the buffer whose tokens count the places
            results_ = p.places == 2 ? given : ready.made;
        }

        bool run() {
            begin(p_.factor);
            const uint32_t blocks = key_blocks(p_);
            // One block with all the head's keys: D's rows can be made to sum to 0.
            const bool all_keys = (
                blocks == 1 && p_.dq.type != kFp32 && p_.pass == kNoPass
            );
            const bool pass = p_.pass == kMeansPass;
            BackwardTurns turns(p_, here_);
            uint32_t turn = 0, block = 0, masks = 0;
            bool ok = true;
            while (ok && turns.next()) {
                rows_ = turns.count;
                q_ = (
                    arena_ + p_.at_rows +
                    turn % p_.slots_rows * p_.block_rows * row_tiles(p_) * kBf16Tile
                );
                lse_ = (
                    arena_ + p_.at_lse +
                    turn % p_.slots_rows * p_.block_rows * kSumBytes
                );
                ++turn;
                first_ = turns.first;
                head_ = w_.head_number(turns.run);
                ok = wait(ready_.a) && (rows_ == 0 || prepare());
                range_ = w_.masked ? kAdded : 0;
                if (ok && w_.lengths) {
                    take_range((turn - 1) % p_.slots_rows, turns.run);
                }
                if (pass && ok && rows_ != 0) {
                    zero(r_row(0), rows_);  // the rows' -r, block by block
                }
                if (!pass && ok && (w_.causal || w_.lengths) && turns.begins) {
                    clear_sums();
                }
                // some rows see none of these keys: their dq is 0
                if (
                    !pass && ok && rows_ != 0 &&
                    (w_.lengths || (w_.causal && first_ < p_.key_first))
                ) {
                    clear_rows();
                }
                for (uint32_t i = 0; ok && i < blocks; ++i) {
                    ok = (wait(ready_.b) && (!words() || wait(ready_.words)));
                    if (!ok) {
                        break;
                    }
                    keys_ = key_block(p_, i);
                    masks_ = words() ? arena_ + mask_slot(p_, masks++) : 0;
                    k_ = (
                        arena_ + p_.at_keys +
                        block % p_.slots_keys * p_.block_keys * key_tiles(p_) *
                            kBf16Tile
                    );
                    if (rows_ != 0 && seen(rows_ - 1) != 0) {
                        ok = weigh() && settled() && (!all_keys || center());
                        if (ok && pass) {
                            add_r();
                        } else if (ok) {
                            add_rows(i != 0);
                            add_keys(!turns.begins || w_.causal || w_.lengths);
                        }
                    }
                    if (words()) {
                        pop(ready_.words);
                    }
                    if (blocks > 1 || turns.ends) {
                        pop(ready_.b);
                        ++block;
                    }
                }
                pop(ready_.a);
                ok = (
                    ok &&
                    (
                        rows_ == 0 || (settled() && (pass ? give_means() : give_rows()))
                    ) &&
                    (pass || !turns.ends || gather_keys())
                );
            }
            end();
            return ok;
        }

    private:
        // One copy of each primitive used in several places, not one for each constant
        // a caller gives: a part is read into a core when another kernel's lies there.

        __attribute__((noipa)) void pack_wide(bool wide) {
            AttentionUnit::pack_wide(wide);
        }

        __attribute__((noipa)) void pack_adds(bool adds) {
            AttentionUnit::pack_adds(adds);
        }

        // The token buffers, as compute_ waits for and fills them.
        __attribute__((noipa)) bool push(uint32_t buffer) {
            if (!compute_.reserve_back(buffer, 1)) {
                return false;
            }
            cb_push_back(buffer, 1);
            return true;
        }

        __attribute__((noipa)) bool wait(uint32_t buffer) {
            return compute_.wait_front(buffer, 1);
        }

        __attribute__((noipa)) void pop(uint32_t buffer) {
            cb_pop_front(buffer, 1);
        }

        // AttentionUnit's, of these.
        bool settled() {
            if (!push(ready_.packed) || !wait(ready_.packed)) {
                return false;
            }
            pop(ready_.packed);
            return true;
        }

        __attribute__((noipa)) void product_begin(
            bool turned, uint32_t across, uint32_t inner
        ) {
            AttentionUnit::product_begin(turned, across, inner);
        }

        // Unpack's format of source A: fp32's, or bf16's.
        __attribute__((noipa)) void unpack_wide(bool wide) {
            reconfig_data_format_srca(wide ? right_ : wide_, wide ? wide_ : right_);
        }

        __attribute__((noipa)) void unpack_init(uint32_t buffer) {
            copy_init(buffer);
        }

        __attribute__((noipa)) void load_wide(uint32_t from, uint32_t to) {
            read_at(wide_, from);
            copy_tile(wide_, 0, to);
        }

        // A row's fp32 tile into Dst tile 3, unpack's format bf16's before and after:
        // run for every pair of tiles, so in one call.
        __attribute__((noipa)) void load_row(uint32_t from) {
            reconfig_data_format_srca(right_, wide_);
            copy_init(wide_);
            AttentionUnit::load_wide(from, 3);
            reconfig_data_format_srca(wide_, right_);
        }

        // AttentionUnit's load_last and load_masks, of these.
        void load_last(uint32_t which, uint32_t masks, uint32_t to) {
            if (which != kLastKeys) {
                read_at(right_, masks + which * kBf16Tile);
                unpack_init(right_);
                copy_tile(right_, 0, to);
            }
        }

        void load_masks(uint32_t type, uint32_t from, uint32_t count) {
            const bool wide = type == kFp32;
            const uint32_t buffer = wide ? wide_ : right_;
            if (wide) {
                unpack_wide(true);
            }
            unpack_init(buffer);
            read_at(buffer, from);
#pragma GCC unroll 1
            for (uint32_t i = 0; i < count; ++i) {
                copy_tile(buffer, i, i);
            }
            if (wide) {
                unpack_wide(false);
            }
        }

        // Dst's tiles 0 .. count - 1 to the buffer's from `first` on.
        __attribute__((noipa)) void pack_tiles(
            uint32_t buffer, uint32_t first, uint32_t count
        ) {
#pragma GCC unroll 1
            for (uint32_t i = 0; i < count; ++i) {
                pack_tile<true>(i, buffer, first + i);
            }
        }

        // `count` bf16 tiles turned, tile (row, column) to place column rows + row.
        __attribute__((noipa)) void turn_tiles(
            uint32_t from, uint32_t to, uint32_t wide
        ) {
            read_at(right_, from);
            write_at(left_, to);
            const uint32_t count = rows_ * wide;
            for (uint32_t at = 0; at < count; at += kDstTiles) {
                const uint32_t n = count - at < kDstTiles ? count - at : kDstTiles;
                tile_regs_acquire_math_clear();
                for (uint32_t i = 0; i < n; ++i) {
                    copy_tile(right_, at + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t row = (at + i) / wide;
                    const uint32_t column = at + i - row * wide;
                    pack_tile<true>(i, left_, column * rows_ + row);
                }
                tile_regs_release_math_clear();
            }
        }

        // The turn's g cut where it lies to what the matrix unit takes of it in g v^T
        // and P^T g: then m = g . out is of the same g, and D's rows sum to 0 by as
        // much more (where tokens are alike, D is a small difference of large terms).
        __attribute__((noipa)) bool cut_g() {
            const uint32_t count = rows_ * p_.value;
            unpack_init(right_);
            read_at(right_, g());
            write_at(left_, g());
            for (uint32_t at = 0; at < count; at += kDstTiles) {
                const uint32_t n = count - at < kDstTiles ? count - at : kDstTiles;
                tile_regs_acquire_math_clear();
                for (uint32_t i = 0; i < n; ++i) {
                    copy_tile(right_, at + i, i);
                }
                math_begin();
                MATH((vec::cut_left(n)));
                math_end();
                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, left_, at + i);
                }
                tile_regs_release_math_clear();
            }
            return settled();
        }

        uint32_t fix_row(uint32_t row) const {
            return arena_ + p_.at_dq + (p_.block_rows * p_.head + row) * kSumBytes;
        }

        uint32_t turned_g() const {
            return arena_ + p_.at_turned + rows_ * p_.head * kBf16Tile;
        }

        uint32_t state(uint32_t row) const {
            return arena_ + p_.at_state + row * kSumBytes;
        }

        // The turn's q^T and g^T, and each row's v and m.
        bool prepare() {
            pack_wide(false);
            pack_adds(false);
            // HiFi3 and HiFi4 take all of g
            if ((p_.fidelity == kHiFi2 || p_.fidelity == kLoFi) && !cut_g()) {
                return false;
            }
            copy_init(right_, 1, 1);
            turn_tiles(q_, arena_ + p_.at_turned, p_.head);
            turn_tiles(g(), turned_g(), p_.value);
            pack_wide(true);
            for (uint32_t row = 0; row < rows_; ++row) {
                tile_regs_acquire_math_clear();
                unpack_init(right_);
                for (uint32_t i = 0; p_.pass != kGivenMeans && i < p_.value; ++i) {
                    read_at(right_, g() + (row * p_.value + i) * kBf16Tile);
                    copy_tile(right_, 0, 0);
                    read_at(right_, out() + (row * p_.value + i) * kBf16Tile);
                    copy_tile(right_, 0, 1);
                    math_begin();
                    MATH((i == 0 ? vec::add_dots<true>() : vec::add_dots<false>()));
                    math_end();
                    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                }
                load_row(lse_ + row * kSumBytes);
                math_begin();
                MATH((vec::set_rows()));
                math_end();
                if (p_.pass == kGivenMeans) {
                    // the means' tiles lie behind the logarithms'
                    const uint32_t means = p_.slots_rows * p_.block_rows * kSumBytes;
                    reconfig_data_format_srca(right_, wide_);
                    copy_init(wide_);
                    AttentionUnit::load_wide(lse_ + means + row * kSumBytes, 1);
                    reconfig_data_format_srca(wide_, right_);
                    math_begin();
                    MATH((vec::take_means()));
                    math_end();
                    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                }
                tile_regs_commit();
                tile_regs_wait();
                write_at(wide_, state(row));
                pack_tile<true>(3, wide_, 0);
                tile_regs_release_math_clear();
            }
            return settled();
        }

        // Of the block's key tiles, how many a row of the turn sees any of.
        uint32_t seen(uint32_t row) const {
            const uint32_t end = w_.seen(first_ + row, p_.key_first + p_.keys);
            const uint32_t begin = p_.key_first + keys_.first;
            const uint32_t last = w_.lengths ? p_.key_first + t1() : end;
            const uint32_t stop = end < last ? end : last;
            const uint32_t n = stop > begin ? stop - begin : 0;
            return n < keys_.count ? n : keys_.count;
        }

        // Whether a row sees key tile `key` of the block.
        bool sees(uint32_t row, uint32_t key) const {
            return key < seen(row) && (!w_.lengths || keys_.first + key >= t0());
        }

        static constexpr uint32_t kHeadHidden = 1 << 24;
        static constexpr uint32_t kTailHidden = 1 << 25;
        static constexpr uint32_t kAdded = 1 << 26;
        static constexpr uint32_t kSlotOne = 1 << 27;

        uint32_t t0() const {
            return range_ & 0xFFF;
        }

        uint32_t t1() const {
            return range_ >> 12 & 0xFFF;
        }

        bool words() const {  // a token a block from mover A
            return w_.masked || w_.lengths;
        }

        // The turn's range of the command's key tiles, from mover A's table.
        __attribute__((noinline)) void take_range(uint32_t slot, uint32_t run) {
            uint32_t word = 0;
            const uint32_t at = (
                RowTable::entry(
                    arena_ + table_at(p_, 0), run - here_.heads.first * p_.share
                )
            );
            UNPACK((invalidate_l1_cache()));
            UNPACK((word = *l1_words(at)));
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, word)));
            UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, word)));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            const Range range = Range::of(word);
            const uint32_t low = p_.key_first, high = p_.key_first + p_.keys;
            const uint32_t first = range.general ? low : range.first;
            const uint32_t last = range.general ? high : range.first + range.tiles;
            const uint32_t from = (
                (first < low        ? low : first > high ? high : first) - low
            );
            const uint32_t to = (last < low ? low : last > high ? high : last) - low;
            range_ = from | to << 12 | (slot != 0 ? kSlotOne : 0);
            if (range.general) {
                range_ |= kAdded;
                return;
            }
            range_ |= range.head && first >= low && first < high ? kHeadHidden : 0;
            range_ |= range.tail && last > low && last <= high ? kTailHidden : 0;
        }

        // The tiles added to pair (row, key) with a raw mask; true where one was.
        bool load_hidden(uint32_t row, uint32_t key) {
            const uint32_t tile = keys_.first + key;
            const bool later = w_.causal && p_.key_first + tile == first_ + row;
            if ((range_ & kAdded) != 0) {
                const uint32_t at = (later ? keys_.count : 0) + key;
                load_masks(kFp32, masks_ + at * 4096, 1);
                return true;
            }
            uint32_t bits = (
                (range_ & kTailHidden) != 0 && tile + 1 == t1() ? kHideTail : 0
            );
            bits |= later ? kHideLater : 0;
            bits |= (range_ & kHeadHidden) != 0 && tile == t0() ? kHideHead : 0;
            if (bits != 0) {
                const uint32_t slot = (range_ & kSlotOne) != 0 ? 1 : 0;
                read_at(right_, arena_ + turns_at(p_) + (slot * 8 + bits) * kBf16Tile);
                copy_init(right_);
                copy_tile(right_, 0, 0);
            }
            return bits != 0;
        }

        // The head's sums made 0: later keys are not added to for early rows.
        void clear_sums() {
            zero(arena_ + p_.at_sums, p_.keys * key_tiles(p_));
        }

        void clear_rows() {
            zero(arena_ + p_.at_dq, rows_ * p_.head);
        }

        // `count` tiles of sums made 0.
        __attribute__((noipa)) void zero(uint32_t at_sums, uint32_t count) {
            pack_wide(true);
            pack_adds(false);
            write_at(wide_, at_sums);
            for (uint32_t at = 0; at < count; at += kDstTiles) {
                tile_regs_acquire_math_clear();
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < kDstTiles && at + i < count; ++i) {
                    pack_tile<true>(i, wide_, at + i);
                }
                tile_regs_release_math_clear();
            }
        }

        // P and D of the turn's rows and the block's keys, [row][key] each.
        bool weigh() {
            pack_wide(false);
            pack_adds(false);
            for (uint32_t row = 0; row < rows_; ++row) {
                for (uint32_t key = 0; key < keys_.count; ++key) {
                    tile_regs_acquire();
                    clear_pair();
                    const bool live = sees(row, key);  // else both are 0
                    if (live) {
                        score(row, key);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if (live) {
                        pack_begin();
                        // no row here has a v that cancels its scores: no cap
                        PACK((vec::powers<1, false>()));
                        if (w_.drops) {
                            PACK((vec::fill_kept(w_.times)));
                            PACK((vec::drop(
                                2,
                                w_.number(
                                    head_,
                                    first_ + row,
                                    p_.key_first + keys_.first + key
                                ),
                                w_
                            )));
                            PACK((vec::differences<true>(p_.scale)));
                        } else {
                            PACK((vec::differences<false>(p_.scale)));
                        }
                        pack_end();
                    }
                    const uint32_t at = row * keys_.count + key;
                    write_at(left_, arena_ + p_.at_p);
                    pack_tile<true>(0, left_, at);
                    write_at(left_, arena_ + p_.at_d);
                    pack_tile<true>(1, left_, at);
                    tile_regs_release_math_clear();
                }
            }
            return true;
        }

        // Math zeroes tiles 0 and 1 of its half of Dst, where products are added. Tile
        // 3 keeps the row's state; tile 2 is written whole where it is used.
        void clear_pair() {
            MATH(({
                for (uint32_t face = 0; face < 8; ++face) {  // of Dst's half
                    TT_ZEROACC(p_zeroacc::CLR_16, true, 0, ADDR_MOD_1, face);
                }
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
                TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
            }));
        }

        // Dst: the scores, g v^T, and the row's state in tile 3, which the first two
        // pairs that see a key load, one into each half of Dst, the later ones find.
        void score(uint32_t row, uint32_t key) {
            const uint32_t before = w_.lengths && t0() > keys_.first  // hidden first
                ? t0() - keys_.first
                : 0;
            const bool loads = key < before + 2;
            // in line here: what a pair of tiles runs
            if (loads) {
                reconfig_data_format_srca(right_, wide_);
                copy_init(wide_);
                AttentionUnit::load_wide(state(row), 3);
                reconfig_data_format_srca(wide_, right_);
            }
            bool copied = false;
            if (w_.lengths) {
                copied = load_hidden(row, key);
            } else {
                const uint32_t last = last_keys(  // the row from these keys' first
                    w_,
                    first_ + row - p_.key_first,
                    keys_.first + key,
                    p_.keys,
                    p_.rest_keys
                );
                load_last(last, arena_ + p_.at_mask, 0);
                if (w_.masked) {
                    const uint32_t line = w_.mask_rows(row + 1) - 1;
                    load_masks(
                        w_.mask.type,
                        masks_ + (line * keys_.count + key) * tile_bytes(w_.mask.type),
                        1
                    );
                }
                copied = last != kLastKeys || w_.masked;
            }
            if (loads || copied) {  // a copy came between
                product_begin(true, 1, 1);
            }
            multiply_lines(q_, k_, row, key, p_.head, 0);
            multiply_lines(g(), v(), row, key, p_.value, 1);
        }

        // Tile `to` of Dst += row `row` of a times row `key` of b, transposed.
        void multiply_lines(
            uint32_t a,
            uint32_t b,
            uint32_t row,
            uint32_t key,
            uint32_t wide,
            uint32_t to
        ) {
            read_at(left_, a + row * wide * kBf16Tile);
            read_at(right_, b + key * wide * kBf16Tile);
            for (uint32_t i = 0; i < wide; ++i) {
                product(i, i, to, true, 1, 1);
            }
        }

        // One row of a product of `inner` tiles added to `columns` sums: b's tile
        // (i, j) at i stride + j.
        __attribute__((noipa)) void add_line(
            uint32_t a,
            uint32_t b,
            uint32_t stride,
            uint32_t inner,
            uint32_t columns,
            uint32_t sums
        ) {
            for (uint32_t j = 0; j < columns; j += kDstTiles) {
                const uint32_t n = columns - j < kDstTiles ? columns - j : kDstTiles;
                tile_regs_acquire_math_clear();
                read_at(left_, a);
                read_at(right_, b + j * kBf16Tile);
                product_begin(false, n, inner);
                for (uint32_t i = 0; i < inner; ++i) {
                    product(i, i * stride, 0, false, n, inner);
                }
                tile_regs_commit();
                tile_regs_wait();
                write_at(wide_, sums + j * kSumBytes);
                pack_tiles(wide_, 0, n);
                tile_regs_release_math_clear();
            }
        }

        // The pass's: -r += D (-1) over the block's keys, r D's sum of a row in every
        // column.
        void add_r() {
            pack_wide(true);
            pack_adds(true);
            for (uint32_t row = 0; row < rows_; ++row) {
                const uint32_t n = seen(row);
                if (n != 0) {
                    add_line(
                        arena_ + p_.at_d + row * keys_.count * kBf16Tile,
                        arena_ + p_.at_blank + kSumBytes,  // a tile of -1
                        0,
                        n,
                        1,
                        r_row(row)
                    );
                }
            }
        }

        // The pass's: each row's mean over all keys, in every column of a tile.
        bool give_means() {
            if (!compute_.reserve_back(results_, 1)) {
                return false;
            }
            const uint32_t place = given_++ % p_.places;
            const uint32_t to = arena_ + p_.at_out + place * result_bytes(p_);
            pack_wide(true);
            pack_adds(false);
            write_at(wide_, to);
            unpack_wide(true);
            for (uint32_t row = 0; row < rows_; ++row) {
                tile_regs_acquire_math_clear();
                unpack_init(wide_);
                load_wide(r_row(row), 0);
                load_wide(state(row), 1);
                math_begin();
                MATH((vec::means()));
                math_end();
                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(2, wide_, row);
                tile_regs_release_math_clear();
            }
            unpack_wide(false);
            cb_push_back(results_, 1);
            return true;
        }

        uint32_t r_row(uint32_t row) const {
            return arena_ + p_.at_dq + row * kSumBytes;
        }

        // Each row of D is made to sum to 0, as by mathematics it does, where `out`
        // was rounded: D - r P, r the row's sum of the D that was made (with dropout P
        // is of the kept weights, and the sum only nearly 0). Else what is left goes
        // into dq and dk along what the keys, and the queries, share.
        __attribute__((noipa)) bool center() {
            pack_wide(false);
            pack_adds(false);
            for (uint32_t row = 0; row < rows_; ++row) {
                const uint32_t n = seen(row);
                if (n == 0) {
                    continue;
                }
                tile_regs_acquire_math_clear();
                read_at(left_, arena_ + p_.at_d + row * keys_.count * kBf16Tile);
                read_at(right_, arena_ + p_.at_blank + kSumBytes);  // -1
                product_begin(false, 1, n);
                for (uint32_t i = 0; i < n; ++i) {
                    product(i, 0, 0, false, 1, n);
                }
                tile_regs_commit();
                tile_regs_wait();
                write_at(left_, fix_row(row));  // -r in every column
                pack_tile<true>(0, left_, 0);
                tile_regs_release_math_clear();
            }
            if (!settled()) {
                return false;
            }
            pack_adds(true);
            mul_init(left_, right_, false);  // = into Dst
            for (uint32_t row = 0; row < rows_; ++row) {
                for (uint32_t key = 0; key < seen(row); ++key) {
                    const uint32_t at = row * keys_.count + key;
                    tile_regs_acquire_math_clear();
                    read_at(left_, fix_row(row));  // -r
                    read_at(right_, arena_ + p_.at_p + at * kBf16Tile);
                    mul_tiles(left_, right_, 0, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    write_at(left_, arena_ + p_.at_d);
                    pack_tile<true>(0, left_, at);
                    tile_regs_release_math_clear();
                }
            }
            pack_adds(false);
            return settled();
        }

        // dq += D k.
        void add_rows(bool more) {
            pack_wide(true);
            pack_adds(more);
            for (uint32_t row = 0; row < rows_; ++row) {
                if (seen(row) == 0) {
                    continue;
                }
                add_line(
                    arena_ + p_.at_d + row * keys_.count * kBf16Tile,
                    k_,
                    p_.head,
                    seen(row),
                    p_.head,
                    arena_ + p_.at_dq + row * p_.head * kSumBytes
                );
            }
        }

        // dk^T += q^T D and dv^T += g^T P, of the block's keys.
        void add_keys(bool more) {
            pack_wide(true);
            pack_adds(more);
            for (uint32_t i = 0; i < key_tiles(p_); ++i) {
                const bool value = i >= p_.head;
                add_line(
                    arena_ + p_.at_turned + i * rows_ * kBf16Tile,
                    arena_ + (value ? p_.at_p : p_.at_d),
                    keys_.count,
                    rows_,
                    seen(rows_ - 1),
                    arena_ + p_.at_sums + (i * p_.keys + keys_.first) * kSumBytes
                );
            }
        }

        // `count` tiles of sums as the result's, turned or not.
        __attribute__((noipa)) bool give(
            uint32_t from, uint32_t count, bool turned, bool wide
        ) {
            // a place of its own: once an earlier result is written
            if (!compute_.reserve_back(results_, 1)) {
                return false;
            }
            pack_wide(wide);
            pack_adds(false);
            const uint32_t to = wide ? wide_ : left_;
            const uint32_t place = given_++ % p_.places;
            write_at(to, arena_ + p_.at_out + place * result_bytes(p_));
            unpack_wide(true);
            for (uint32_t at = 0; at < count; at += kDstTiles) {
                const uint32_t n = count - at < kDstTiles ? count - at : kDstTiles;
                unpack_init(wide_);
                tile_regs_acquire_math_clear();
                for (uint32_t i = 0; i < n; ++i) {
                    load_wide(from + (at + i) * kSumBytes, i);
                }
                if (turned) {
                    transpose_dest_init<true>();
                    for (uint32_t i = 0; i < n; ++i) {
                        transpose_dest<true>(i);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tiles(to, at, n);
                tile_regs_release_math_clear();
            }
            unpack_wide(false);
            cb_push_back(results_, 1);
            return true;
        }

        // Terms of a sum still to be made where the keys are some of the head's.
        bool give_rows() {
            const bool wide = p_.dq.type == kFp32;
            return give(arena_ + p_.at_dq, rows_ * p_.head, false, wide);
        }

        // After a head of k's last turn: the strip's sums of the tiles this core owns
        // added to its own, and dk and dv's of them made.
        bool gather_keys() {
            const Band own = band(sum_tiles(p_), p_.strip, here_.strip.rank);
            if (p_.strip > 1) {
                if (!settled() || !tell_summed()) {
                    return false;
                }
                const uint32_t rounds = sum_rounds(p_);
                for (uint32_t round = 0; round < rounds; ++round) {
                    if (!wait(ready_.came)) {
                        return false;
                    }
                    pop(ready_.came);
                    add_came(sum_round(p_, here_.strip.rank, round));
                    if (!settled() || !tell_summed()) {
                        return false;
                    }
                }
            }
            const uint32_t end = own.first + own.count;
            for (uint32_t at = own.first; at < end; at += p_.results) {
                const uint32_t n = end - at < p_.results ? end - at : p_.results;
                const uint32_t from = arena_ + p_.at_sums + at * kSumBytes;
                if (!give(from, n, true, false)) {
                    return false;
                }
            }
            return true;
        }

        // Tells mover B that the sums it sends, or has sent to it, are done with.
        bool tell_summed() {
            return push(ready_.summed);
        }

        // The other cores' tiles `tiles` of the sums, added to this core's.
        void add_came(const Band& tiles) {
            pack_wide(true);
            pack_adds(true);
            write_at(wide_, arena_ + p_.at_sums + tiles.first * kSumBytes);
            unpack_wide(true);
            for (uint32_t rank = 0; rank < p_.strip; ++rank) {
                if (rank == here_.strip.rank) {
                    continue;
                }
                const uint32_t from = arena_ + p_.at_came + rank * p_.chunk * kSumBytes;
                unpack_init(wide_);
                tile_regs_acquire_math_clear();
                for (uint32_t i = 0; i < tiles.count; ++i) {
                    load_wide(from + i * kSumBytes, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tiles(wide_, 0, tiles.count);
                tile_regs_release_math_clear();
            }
            unpack_wide(false);
        }

        // The turn's g and out behind its q, the block's v behind its k.
        uint32_t g() const {
            return q_ + rows_ * p_.head * kBf16Tile;
        }

        uint32_t out() const {
            return g() + rows_ * p_.value * kBf16Tile;
        }

        uint32_t v() const {
            return k_ + keys_.count * p_.head * kBf16Tile;
        }

        const AttentionBackward& p_;
        const Weights& w_ = p_.weights;
        const BackwardSeat& here_;
        uint32_t rows_ = 0, first_ = 0, head_ = 0;  // of the turn; its head's number
        uint32_t given_ = 0;                        // results so far
        uint32_t results_ = 0;                      // a token a place of them
        Band keys_{0, 0};                           // of the block
        uint32_t masks_ = 0;
        // The turn's, a word for the stack's sake: key tiles [t0, t1) seen (12 bits
        // each), head and tail hidden, tiles added, the slot (bits 24 on).
        uint32_t range_ = 0;
        uint32_t q_ = 0, lse_ = 0, k_ = 0;
    };

    __attribute__((noipa)) inline bool make_backward(
        km::Compute& compute,
        uint32_t core,
        uint32_t arena,
        const Formats& formats,
        const Ready& ready,
        uint32_t given
    ) {
        NN_PART();
        AttentionBackward p;
        if (!copy_words(compute, ready.words, p)) {
            return false;
        }
        const BackwardSeat here(p, core);
        return (
            !here.in ||
            BackwardAttender(compute, p, here, arena, formats, ready, given).run()
        );
    }

}  // namespace nn
