// Compute's part of an attention's gradients: P and D made a pair of tiles at a time
// and kept in L1 as bf16, the results summed there in fp32, dk and dv transposed.
#pragma once

#include <stdint.h>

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
            const Ready& ready
        ) :
            AttentionUnit(compute, arena, p.fidelity, formats, ready),
            p_(p),
            here_(here) {
        }

        bool run() {
            begin(p_.factor);
            const uint32_t blocks = key_blocks(p_);
            BackwardTurns turns(p_, here_);
            uint32_t turn = 0, block = 0, masks = 0;
            bool ok = true;
            while (ok && turns.next()) {
                rows_ = turns.count;
                q_ = (
                    arena_ + p_.at_rows +
                    turn % p_.slots_rows * p_.block_rows * row_tiles(p_) * kBf16Tile
                );
                g_ = q_ + rows_ * p_.head * kBf16Tile;
                out_ = g_ + rows_ * p_.value * kBf16Tile;
                lse_ = (
                    arena_ + p_.at_lse +
                    turn % p_.slots_rows * p_.block_rows * kSumBytes
                );
                ++turn;
                first_ = turns.first;
                head_ = w_.head_number(turns.run);
                ok = compute_.wait_front(ready_.a, 1) && (rows_ == 0 || prepare());
                if (ok && w_.causal && turns.begins) {
                    clear_sums();
                }
                if (ok && w_.causal && first_ < p_.key_first && rows_ != 0) {
                    clear_rows();  // some see none of these keys: their dq is 0
                }
                for (uint32_t i = 0; ok && i < blocks; ++i) {
                    ok = (
                        compute_.wait_front(ready_.b, 1) &&
                        (!w_.masked || compute_.wait_front(ready_.words, 1))
                    );
                    if (!ok) {
                        break;
                    }
                    keys_ = key_block(p_, i);
                    masks_ = w_.masked ? arena_ + mask_slot(p_, masks++) : 0;
                    k_ = (
                        arena_ + p_.at_keys +
                        block % p_.slots_keys * p_.block_keys * key_tiles(p_) *
                            kBf16Tile
                    );
                    v_ = k_ + keys_.count * p_.head * kBf16Tile;
                    if (rows_ != 0 && seen(rows_ - 1) != 0) {
                        ok = weigh() && settled();
                        if (ok) {
                            add_rows(i != 0);
                            add_keys(!turns.begins || w_.causal);
                        }
                    }
                    if (w_.masked) {
                        cb_pop_front(ready_.words, 1);
                    }
                    if (blocks > 1 || turns.ends) {
                        cb_pop_front(ready_.b, 1);
                        ++block;
                    }
                }
                cb_pop_front(ready_.a, 1);
                ok = (
                    ok && (rows_ == 0 || (settled() && give_rows())) &&
                    (!turns.ends || gather_keys())
                );
            }
            end();
            return ok;
        }

    private:
        // `count` bf16 tiles turned, tile (row, column) to place column rows + row.
        void turn_tiles(uint32_t from, uint32_t to, uint32_t wide) {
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
            copy_init(right_, 1, 1);
            turn_tiles(q_, arena_ + p_.at_turned, p_.head);
            turn_tiles(g_, turned_g(), p_.value);
            pack_wide(true);
            for (uint32_t row = 0; row < rows_; ++row) {
                tile_regs_acquire_math_clear();
                copy_init(right_);
                for (uint32_t i = 0; i < p_.value; ++i) {
                    read_at(right_, g_ + (row * p_.value + i) * kBf16Tile);
                    copy_tile(right_, 0, 0);
                    read_at(right_, out_ + (row * p_.value + i) * kBf16Tile);
                    copy_tile(right_, 0, 1);
                    math_begin();
                    MATH((i == 0 ? vec::add_dots<true>() : vec::add_dots<false>()));
                    math_end();
                    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                }
                reconfig_data_format_srca(right_, wide_);
                copy_init(wide_);
                load_wide(lse_ + row * kSumBytes, 3);
                reconfig_data_format_srca(wide_, right_);
                math_begin();
                MATH((vec::set_rows()));
                math_end();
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
            const uint32_t n = end > begin ? end - begin : 0;
            return n < keys_.count ? n : keys_.count;
        }

        // The head's sums made 0: later keys are not added to for early rows.
        void clear_sums() {
            zero(arena_ + p_.at_sums, p_.keys * key_tiles(p_));
        }

        void clear_rows() {
            zero(arena_ + p_.at_dq, rows_ * p_.head);
        }

        // `count` tiles of sums made 0.
        void zero(uint32_t at_sums, uint32_t count) {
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
                    tile_regs_acquire_math_clear();
                    const bool sees = key < seen(row);  // else both are 0
                    if (sees) {
                        score(row, key);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if (sees) {
                        pack_begin();
                        PACK((vec::powers<1, true>()));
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

        // Dst: the scores, g v^T, and the row's state in tile 3.
        void score(uint32_t row, uint32_t key) {
            reconfig_data_format_srca(right_, wide_);
            copy_init(wide_);
            load_wide(state(row), 3);
            reconfig_data_format_srca(wide_, right_);
            load_last(
                last_keys(  // the row counted from these keys' first
                    w_,
                    first_ + row - p_.key_first,
                    keys_.first + key,
                    p_.keys,
                    p_.rest_keys
                ),
                arena_ + p_.at_mask,
                0
            );
            if (w_.masked) {
                const uint32_t line = w_.mask_rows(row + 1) - 1;
                load_masks(
                    w_.mask.type,
                    masks_ + (line * keys_.count + key) * tile_bytes(w_.mask.type),
                    1
                );
            }
            product_begin(true, 1, 1);
            multiply_lines(q_, k_, row, key, p_.head, 0);
            multiply_lines(g_, v_, row, key, p_.value, 1);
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
        void add_line(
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
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, wide_, i);
                }
                tile_regs_release_math_clear();
            }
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
        bool give(uint32_t from, uint32_t count, bool turned, bool wide) {
            if (!compute_.reserve_back(ready_.made, 1)) {  // the last one is written
                return false;
            }
            pack_wide(wide);
            pack_adds(false);
            const uint32_t to = wide ? wide_ : left_;
            write_at(to, arena_ + p_.at_out);
            reconfig_data_format_srca(right_, wide_);
            for (uint32_t at = 0; at < count; at += kDstTiles) {
                const uint32_t n = count - at < kDstTiles ? count - at : kDstTiles;
                copy_init(wide_);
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
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, to, at + i);
                }
                tile_regs_release_math_clear();
            }
            reconfig_data_format_srca(wide_, right_);
            cb_push_back(ready_.made, 1);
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
                    if (!compute_.wait_front(ready_.came, 1)) {
                        return false;
                    }
                    cb_pop_front(ready_.came, 1);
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
            if (!compute_.reserve_back(ready_.summed, 1)) {
                return false;
            }
            cb_push_back(ready_.summed, 1);
            return true;
        }

        // The other cores' tiles `tiles` of the sums, added to this core's.
        void add_came(const Band& tiles) {
            pack_wide(true);
            pack_adds(true);
            write_at(wide_, arena_ + p_.at_sums + tiles.first * kSumBytes);
            reconfig_data_format_srca(right_, wide_);
            for (uint32_t rank = 0; rank < p_.strip; ++rank) {
                if (rank == here_.strip.rank) {
                    continue;
                }
                const uint32_t from = arena_ + p_.at_came + rank * p_.chunk * kSumBytes;
                copy_init(wide_);
                tile_regs_acquire_math_clear();
                for (uint32_t i = 0; i < tiles.count; ++i) {
                    load_wide(from + i * kSumBytes, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < tiles.count; ++i) {
                    pack_tile<true>(i, wide_, i);
                }
                tile_regs_release_math_clear();
            }
            reconfig_data_format_srca(wide_, right_);
        }

        const AttentionBackward& p_;
        const Weights& w_ = p_.weights;
        const BackwardSeat& here_;
        uint32_t rows_ = 0, first_ = 0, head_ = 0;  // of the turn; its head's number
        Band keys_{0, 0};                           // of the block
        uint32_t masks_ = 0;
        uint32_t q_ = 0, g_ = 0, out_ = 0, lse_ = 0, k_ = 0, v_ = 0;
    };

    __attribute__((noinline)) inline bool make_backward(
        km::Compute& compute,
        uint32_t core,
        uint32_t arena,
        const Formats& formats,
        const Ready& ready
    ) {
        NN_PART();
        AttentionBackward p;
        if (!copy_words(compute, ready.words, p)) {
            return false;
        }
        const BackwardSeat here(p, core);
        return (
            !here.in || BackwardAttender(compute, p, here, arena, formats, ready).run()
        );
    }

}  // namespace nn
