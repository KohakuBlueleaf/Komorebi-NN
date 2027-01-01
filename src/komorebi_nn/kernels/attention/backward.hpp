// Compute's part of an attention's gradients in one command: P and D of a turn's rows
// and all keys, dq of the rows, and the keys' sums of dk and dv, transposed.
#pragma once

#include <stdint.h>

#include "backward.h"
#include "pairs.hpp"

// For size on unpack, as NN_SELDOM's, but what runs for each pair of tiles.
#ifdef TRISC_UNPACK
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif

namespace nn {

    class BackwardAttender : PairUnit {
    public:
        BackwardAttender(
            km::Compute& compute,
            const BackwardWork& p,
            const BackwardSeat& here,
            uint32_t arena,
            const Formats& formats,
            const Ready& ready,
            uint32_t given
        ) :
            PairUnit(compute, p, arena, formats, ready),
            p_(p),
            here_(here),
            // the buffer whose tokens count the places
            results_(p.places == 2 ? given : ready.made) {
        }

        bool run() {
            begin(p_.factor);
            states_ = arena_ + p_.at_state;
            BackwardTurns turns(p_, here_);
            uint32_t turn = 0, head = 0;
            bool ok = true;
            while (ok && turns.next()) {
                rows_ = turns.rows;
                keys_ = turns.keys;
                const uint32_t slot = turn % p_.slots_held * p_.block_rows;
                q_ = arena_ + p_.at_held + slot * held_tiles(p_) * kBf16Tile;
                k_ = (
                    arena_ + p_.at_cast +
                    head % p_.slots_cast * p_.keys * key_tiles(p_) * kBf16Tile
                );
                head_ = w_.head_number(turns.run);
                ok = wait(ready_.a);
                if (ok && rows_.count != 0) {
                    ok = make_states(arena_ + p_.at_lse + slot * kSumBytes);
                    turn_rows();
                }
                if (ok && w_.lengths) {
                    take_range(turns.run - here_.heads.first * p_.share);
                }
                const bool clears = w_.causal || w_.lengths;
                if (ok && clears && turns.begins) {
                    zero(arena_ + p_.at_sums, sum_tiles(p_));
                }
                // some rows see none of their keys: their dq is 0
                if (ok && w_.lengths && rows_.count != 0) {
                    zero(arena_ + p_.at_dq, rows_.count * p_.head);
                }
                ok = ok && wait(ready_.b) && (!words() || wait(ready_.words));
                take_masks(turn);
                if (ok && rows_.count != 0 && seen(rows_.count - 1) != 0) {
                    // once the D before is written, its token the ring's only one
                    ok = !p_.learns || has_room(compute_, results_);
                    ok = ok && weigh() && settled() && center();
                    if (ok) {
                        if (p_.learns) {
                            cb_push_back(results_, 1);
                        }
                        add_rows();
                        add_keys(!turns.begins || clears, p_.keys);
                    }
                }
                if (ok && words()) {
                    pop(ready_.words);
                }
                if (ok && turns.ends) {
                    pop(ready_.b);
                    ++head;
                }
                if (ok) {
                    pop(ready_.a);
                }
                ++turn;
                ok = (
                    ok && (rows_.count == 0 || (settled() && give_rows())) &&
                    (!turns.ends || gather_keys())
                );
            }
            end();
            return ok;
        }

    private:
        uint32_t fix_row(uint32_t row) const {
            return arena_ + p_.at_dq + (p_.block_rows * p_.head + row) * kSumBytes;
        }

        // Each row of D is made to sum to 0, as by mathematics it does, where `out`
        // was rounded: D - r P, r the row's sum of the D that was made (with dropout P
        // is of the kept weights, and the sum only nearly 0). Else what is left goes
        // into dq and dk along what the keys, and the queries, share.
        __attribute__((noipa, optimize("O3"))) bool center() {
            pack_wide(false);
            pack_adds(false);
            for (uint32_t row = 0; row < rows_.count; ++row) {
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
            for (uint32_t row = 0; row < rows_.count; ++row) {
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

        // dq = D k.
        void add_rows() {
            pack_wide(true);
            for (uint32_t row = 0; row < rows_.count; ++row) {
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

        // `count` tiles of sums as a result's, turned or not.
        bool give(uint32_t from, uint32_t count, bool turned) {
            // a place of its own: once an earlier result is written
            if (!compute_.reserve_back(results_, 1)) {
                return false;
            }
            const uint32_t place = given_++ % p_.places;
            narrow(
                arena_ + from,
                arena_ + p_.at_out + place * result_bytes(p_),
                count,
                turned
            );
            cb_push_back(results_, 1);
            return true;
        }

        bool give_rows() {
            return give(p_.at_dq, rows_.count * p_.head, false);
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
                if (!give(p_.at_sums + at * kSumBytes, n, true)) {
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

        const BackwardWork& p_;
        const BackwardSeat& here_;
        const uint32_t results_;  // a token a place of them
        uint32_t given_ = 0;      // results so far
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
        BackwardWork p;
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

#ifdef TRISC_UNPACK
#pragma GCC pop_options
#endif
