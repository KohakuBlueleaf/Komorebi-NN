// Compute's part of an attention's gradients for long keys, by queries or by keys.
#pragma once

#include <stdint.h>

#include "long.h"
#include "pairs.hpp"

// For size on unpack, as NN_SELDOM's.
#ifdef TRISC_UNPACK
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif

namespace nn {

    class LongAttender : PairUnit {
    public:
        LongAttender(
            km::Compute& compute,
            const LongWork& p,
            const AttentionSeat& here,
            uint32_t arena,
            const Formats& formats,
            const Ready& ready
        ) :
            PairUnit(compute, p, arena, formats, ready), p_(p), here_(here) {
        }

        bool run() {
            begin(p_.factor);
            LongBlocks blocks(p_, here_);
            uint32_t turn = 0;
            bool ok = true;
            for (uint32_t block = 0; ok && blocks.next(); ++block) {
                rows_ = blocks.rows;
                keys_ = blocks.keys;
                if (blocks.begins) {
                    ok = wait(ready_.a) && begin_turn(turn % p_.slots_held);
                }
                ok = ok && wait(ready_.b) && (!words() || wait(ready_.words));
                if (!ok) {
                    break;
                }
                const uint32_t most = p_.by_keys ? p_.block_rows : p_.block_keys;
                const uint32_t cast = (
                    arena_ + p_.at_cast + block % p_.slots_cast * most * cast_bytes(p_)
                );
                (p_.by_keys ? q_ : k_) = cast;
                if (p_.by_keys) {
                    states_ = cast + rows_.count * key_tiles(p_) * kBf16Tile;
                }
                head_ = w_.head_number(blocks.run);
                take_masks(block);
                if (w_.lengths) {
                    take_range(blocks.run - first_run(p_, here_));
                }
                if (
                    rows_.count != 0 && keys_.count != 0 &&
                    (seen(rows_.count - 1) != 0 || p_.learns)
                ) {
                    ok = add_block();
                }
                if (words()) {
                    pop(ready_.words);
                }
                pop(ready_.b);
                if (ok && blocks.ends) {
                    pop(ready_.a);
                    ok = settled() && give_turn();
                    ++turn;
                }
            }
            end();
            return ok;
        }

    private:
        // Tile rows of the turn's that this core has.
        uint32_t held() const {
            return p_.by_keys ? keys_.count : rows_.count;
        }

        // The turn's sums: by queries of D k, of P k and of -r, by keys of dk and dv.
        bool begin_turn(uint32_t slot) {
            const Dealing all = dealing(p_);
            const uint32_t at = (
                arena_ + p_.at_held + slot * all.most * held_tiles(p_) * kBf16Tile
            );
            if (held() == 0) {
                return true;
            }
            zero(
                arena_ + p_.at_sums,
                held() * (p_.by_keys ? key_tiles(p_) : 2 * p_.head + 1)
            );
            if (p_.by_keys) {
                k_ = at;
                return true;
            }
            q_ = at;
            states_ = arena_ + p_.at_state;
            return make_states(arena_ + p_.at_lse + slot * all.most * kSumBytes);
        }

        __attribute__((noinline)) bool add_block() {
            if (p_.by_keys) {
                turn_rows();
            }
            // once the D before is written
            if (p_.learns && !has_room(compute_, ready_.made)) {
                return false;
            }
            if (!weigh() || !settled()) {
                return false;
            }
            if (p_.learns) {
                cb_push_back(ready_.made, 1);
            }
            if (p_.by_keys) {
                add_keys(true, keys_.count);
            } else {
                add_rows();
            }
            return true;
        }

        // The sums of row `row`: D k's tiles, then P k's.
        uint32_t row_sums(uint32_t row, bool weights) const {
            const uint32_t line = weights ? rows_.count + row : row;
            return arena_ + p_.at_sums + line * p_.head * kSumBytes;
        }

        uint32_t rest_sum(uint32_t row) const {
            return row_sums(rows_.count, true) + row * kSumBytes;
        }

        void add_rows() {
            pack_wide(true);
            pack_adds(true);
            for (uint32_t row = 0; row < rows_.count; ++row) {
                const uint32_t n = seen(row);
                if (n == 0) {
                    continue;
                }
                const uint32_t at = row * keys_.count * kBf16Tile;
                const uint32_t d = arena_ + p_.at_d + at, w = arena_ + p_.at_p + at;
                add_line(d, k_, p_.head, n, p_.head, row_sums(row, false));
                add_line(w, k_, p_.head, n, p_.head, row_sums(row, true));
                // a tile of -1: the row's sum in every column
                add_line(d, arena_ + p_.at_blank + kSumBytes, 0, n, 1, rest_sum(row));
            }
        }

        bool give_turn() {
            if (held() == 0) {
                return true;
            }
            if (!has_room(compute_, ready_.made)) {
                return false;
            }
            const uint32_t to = arena_ + p_.at_out;
            if (p_.by_keys) {
                narrow(arena_ + p_.at_sums, to, keys_.count * key_tiles(p_), true);
            } else {
                give_queries(to);
                give_states(to + rows_.count * p_.head * kBf16Tile);
            }
            cb_push_back(ready_.made, 1);
            return true;
        }

        // scale (D k - r P k) of each row.
        void give_queries(uint32_t to) {
            pack_wide(false);
            pack_adds(false);
            write_at(left_, to);
            unpack_wide(true);
            unpack_init(wide_);
            for (uint32_t i = 0; i < rows_.count * p_.head; ++i) {
                tile_regs_acquire_math_clear();
                load_wide(row_sums(0, false) + i * kSumBytes, 0);
                load_wide(row_sums(0, true) + i * kSumBytes, 1);
                load_wide(rest_sum(i / p_.head), 2);
                math_begin();
                MATH((vec::add_shares(p_.by_scale)));
                math_end();
                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, left_, i);
                tile_regs_release_math_clear();
            }
            unpack_wide(false);
        }

        void give_states(uint32_t to) {
            pack_wide(true);
            write_at(wide_, to);
            unpack_wide(true);
            unpack_init(wide_);
            for (uint32_t row = 0; row < rows_.count; ++row) {
                tile_regs_acquire_math_clear();
                load_wide(rest_sum(row), 0);
                load_wide(states_ + row * kSumBytes, 3);
                math_begin();
                MATH((vec::move_mean()));
                math_end();
                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(3, wide_, row);
                tile_regs_release_math_clear();
            }
            unpack_wide(false);
        }

        const LongWork& p_;
        const AttentionSeat& here_;
    };

    __attribute__((noipa)) inline bool make_long(
        km::Compute& compute,
        uint32_t core,
        uint32_t arena,
        const Formats& formats,
        const Ready& ready
    ) {
        NN_PART();
        LongWork p;
        if (!copy_words(compute, ready.words, p)) {
            return false;
        }
        const AttentionSeat here(p, core);
        return !here.in || LongAttender(compute, p, here, arena, formats, ready).run();
    }

}  // namespace nn

#ifdef TRISC_UNPACK
#pragma GCC pop_options
#endif
