// Compute's part of what both ways of an attention's gradients do: the tiles of P and D
// of a block of pairs, made a pair at a time and kept in L1 as bf16, and sums of their
// products in fp32.
#pragma once

#include <stdint.h>

#include "api/compute/eltwise_binary.h"
#include "api/compute/transpose_dest.h"
#include "compute.hpp"
#include "pairs.h"

// What runs once a row or a turn, built for size on unpack: the gradients' parts are
// the largest there, and set the room that every core keeps for the kernels that take
// turns.
#ifdef TRISC_UNPACK
#define NN_SELDOM optimize("Os")
#else
#define NN_SELDOM
#endif

namespace nn {

    class PairUnit : protected AttentionUnit {
    protected:
        PairUnit(
            km::Compute& compute,
            const PairWork& p,
            uint32_t arena,
            const Formats& formats,
            const Ready& ready
        ) :
            AttentionUnit(compute, arena, p.fidelity, formats, ready), p_(p) {
        }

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
            if (!has_room(compute_, buffer)) {
                return false;
            }
            cb_push_back(buffer, 1);
            return true;
        }

        __attribute__((noipa)) bool wait(uint32_t buffer) {
            return has_tokens(compute_, buffer);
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

        // A row's fp32 tile into Dst tile 3, unpack's format bf16's before and after.
        __attribute__((noipa)) void load_row(uint32_t from) {
            unpack_wide(true);
            unpack_init(wide_);
            load_wide(from, 3);
            unpack_wide(false);
        }

        // AttentionUnit's load_last and load_masks of one tile, of these.
        void load_last(uint32_t which, uint32_t masks, uint32_t to) {
            if (which != kLastKeys) {
                read_at(right_, masks + which * kBf16Tile);
                unpack_init(right_);
                copy_tile(right_, 0, to);
            }
        }

        __attribute__((noipa)) void load_mask(
            uint32_t type, uint32_t from, uint32_t to
        ) {
            const bool wide = type == kFp32;
            const uint32_t buffer = wide ? wide_ : right_;
            if (wide) {
                unpack_wide(true);
            }
            unpack_init(buffer);
            read_at(buffer, from);
            copy_tile(buffer, 0, to);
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
            const uint32_t count = rows_.count * wide;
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
                    pack_tile<true>(i, left_, column * rows_.count + row);
                }
                tile_regs_release_math_clear();
            }
        }

        // The turn's g cut where it lies to what the matrix unit takes of it in g v^T
        // and P^T g: then m = g . out is of the same g, and D's rows sum to 0 by as
        // much more (where tokens are alike, D is a small difference of large terms).
        __attribute__((noipa, NN_SELDOM)) bool cut_g() {
            const uint32_t count = rows_.count * p_.value;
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

        // The rows' states, v and m, of their g, out and logarithms.
        __attribute__((noipa, NN_SELDOM)) bool make_states(uint32_t lse) {
            pack_wide(false);
            pack_adds(false);
            // HiFi3 and HiFi4 take all of g
            if ((p_.fidelity == kHiFi2 || p_.fidelity == kLoFi) && !cut_g()) {
                return false;
            }
            pack_wide(true);
            for (uint32_t row = 0; row < rows_.count; ++row) {
                tile_regs_acquire_math_clear();
                unpack_init(right_);
                for (uint32_t i = 0; i < p_.value; ++i) {
                    read_at(right_, g() + (row * p_.value + i) * kBf16Tile);
                    copy_tile(right_, 0, 0);
                    read_at(right_, out() + (row * p_.value + i) * kBf16Tile);
                    copy_tile(right_, 0, 1);
                    math_begin();
                    MATH((i == 0 ? vec::add_dots<true>() : vec::add_dots<false>()));
                    math_end();
                    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                }
                load_row(lse + row * kSumBytes);
                math_begin();
                MATH((vec::set_rows()));
                math_end();
                tile_regs_commit();
                tile_regs_wait();
                write_at(wide_, states_ + row * kSumBytes);
                pack_tile<true>(3, wide_, 0);
                tile_regs_release_math_clear();
            }
            return settled();
        }

        // The rows' q^T and g^T, to at_turned.
        void turn_rows() {
            pack_wide(false);
            pack_adds(false);
            copy_init(right_, 1, 1);
            turn_tiles(q_, arena_ + p_.at_turned, p_.head);
            turn_tiles(g(), turned_g(), p_.value);
        }

        uint32_t turned_g() const {
            return arena_ + p_.at_turned + rows_.count * p_.head * kBf16Tile;
        }

        // How many of the block's keys lie before the first that a query may see.
        uint32_t hidden() const {
            return w_.lengths ? keys_.before(range_.first) : 0;
        }

        // Of the block's key tiles, how many come before the last a row sees any of.
        uint32_t seen(uint32_t row) const {
            const uint32_t end = w_.seen(rows_.at(row), p_.keys);
            const uint32_t last = w_.lengths ? range_.first + range_.tiles : end;
            return keys_.before(end < last ? end : last);
        }

        bool words() const {  // a token a block from mover A
            return w_.masked || w_.lengths;
        }

        // What head `number` of the core's sees of its keys, from mover A's table.
        __attribute__((noinline, NN_SELDOM)) void take_range(uint32_t number) {
            uint32_t word = 0;
            const uint32_t at = RowTable::entry(arena_ + p_.at_table, number);
            UNPACK((invalidate_l1_cache()));
            UNPACK((word = *l1_words(at)));
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, word)));
            UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, word)));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            range_ = Range::of(word);
        }

        // Block `number` of the core's: where its mask's tiles lie.
        void take_masks(uint32_t number) {
            masks_ = arena_ + mask_slot(p_, number);
            hiding_ = arena_ + p_.at_mask + number % kMaskSlots * kTurnBytes;
        }

        // The tiles added to pair (row, key) with a raw mask; true where one was.
        bool load_hidden(uint32_t row, uint32_t key) {
            const uint32_t tile = keys_.at(key);
            const bool later = w_.causal && tile == rows_.at(row);
            if (range_.general) {
                const uint32_t at = (later ? keys_.count : 0) + key;
                load_mask(kFp32, masks_ + at * 4096, 0);
                return true;
            }
            const bool last = tile + 1 == range_.first + range_.tiles;
            uint32_t bits = range_.tail && last ? kHideTail : 0;
            bits |= later ? kHideLater : 0;
            bits |= range_.head && tile == range_.first ? kHideHead : 0;
            if (bits != 0) {
                read_at(right_, hiding_ + bits * kBf16Tile);
                copy_init(right_);
                copy_tile(right_, 0, 0);
            }
            return bits != 0;
        }

        // `count` tiles of sums made 0.
        __attribute__((noipa, NN_SELDOM)) void zero(uint32_t at_sums, uint32_t count) {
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
        __attribute__((noipa)) bool weigh() {
            pack_wide(false);
            pack_adds(false);
            for (uint32_t row = 0; row < rows_.count; ++row) {
                const uint32_t from = hidden(), end = seen(row);
                for (uint32_t key = 0; key < keys_.count; ++key) {
                    tile_regs_acquire();
                    clear_pair();
                    const bool live = key >= from && key < end;  // else both 0
                    if (live) {
                        score(row, key, key < from + 2);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if (live) {
                        pack_begin();
                        // no row here has a v that cancels its scores: no cap
                        PACK((vec::powers<false>(1)));
                        if (w_.drops) {
                            PACK((vec::fill_kept(w_.times)));
                            PACK((vec::drop(
                                2, w_.number(head_, rows_.at(row), keys_.at(key)), w_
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
        void score(uint32_t row, uint32_t key, bool loads) {
            if (loads) {
                load_row(states_ + row * kSumBytes);
            }
            bool copied = false;
            if (w_.lengths) {
                copied = load_hidden(row, key);
            } else {
                const uint32_t last = (
                    last_keys(w_, rows_.at(row), keys_.at(key), p_.keys, p_.rest_keys)
                );
                load_last(last, arena_ + p_.at_mask, 0);
                if (w_.masked) {
                    const uint32_t type = w_.mask.type, each = tile_bytes(type);
                    const uint32_t line = w_.mask_rows(row + 1) - 1;
                    load_mask(type, masks_ + (line * keys_.count + key) * each, 0);
                    if (w_.per != 0) {
                        const uint32_t rise = rows_.count * keys_.count + row;
                        load_mask(type, masks_ + rise * each, 2);
                        lay_masks(1, 2, w_.per);
                    }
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

        // dk^T += q^T D and dv^T += g^T P, of the block's keys: a line of `stride`
        // sums for each column of q and g.
        void add_keys(bool more, uint32_t stride) {
            pack_wide(true);
            pack_adds(more);
            for (uint32_t i = 0; i < key_tiles(p_); ++i) {
                const bool value = i >= p_.head;
                add_line(
                    arena_ + p_.at_turned + i * rows_.count * kBf16Tile,
                    arena_ + (value ? p_.at_p : p_.at_d),
                    keys_.count,
                    rows_.count,
                    seen(rows_.count - 1),
                    arena_ + p_.at_sums + i * stride * kSumBytes
                );
            }
        }

        // `count` tiles of sums at `from` as bf16 at `place`, turned or not.
        __attribute__((noipa)) void narrow(
            uint32_t from, uint32_t place, uint32_t count, bool turned
        ) {
            pack_wide(false);
            pack_adds(false);
            write_at(left_, place);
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
                pack_tiles(left_, at, n);
                tile_regs_release_math_clear();
            }
            unpack_wide(false);
        }

        // The rows' g behind their q, the keys' v behind their k.
        uint32_t g() const {
            return q_ + rows_.count * p_.head * kBf16Tile;
        }

        uint32_t out() const {
            return g() + rows_.count * p_.value * kBf16Tile;
        }

        uint32_t v() const {
            return k_ + keys_.count * p_.head * kBf16Tile;
        }

        const PairWork& p_;
        const Weights& w_ = p_.weights;
        HeadLines rows_{}, keys_{};  // of the block
        uint32_t head_ = 0;          // the head's first weight's number
        Range range_{};              // of the head, with a raw mask
        uint32_t masks_ = 0, hiding_ = 0;
        uint32_t q_ = 0, k_ = 0, states_ = 0;  // in L1
    };

}  // namespace nn
