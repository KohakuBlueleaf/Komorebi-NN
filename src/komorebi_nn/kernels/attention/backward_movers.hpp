// The movers of an attention's gradients: mover A brings the rows' q, g, out and
// logarithms, mover B the blocks of keys and values, and writes the three results.
#pragma once

#include <stdint.h>

#include "backward.h"
#include "movers.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Reads the rows of each turn into the next free slot.
    template <typename Core>
    class BackwardRows {
    public:
        BackwardRows(
            Core& core, const AttentionBackward& p, uint32_t arena, uint32_t ready
        ) :
            p_(p), arena_(arena), ready_(ready), turns_(p, core.args().me) {
            core.produce(ready);
            more_ = turns_.next();
        }

        bool done() const {
            return !more_;
        }

        void clear() {
        }

        bool step() {
            if (!more_) {
                return false;
            }
            if (!reading_) {
                if (unread(ready_) == p_.slots_rows) {
                    return false;
                }
                reading_ = true;
                at_ = 0;
                read_lines();
            }
            const uint32_t pages = turns_.count * row_tiles(p_);
            if (at_ < pages) {
                noc_async_read_set_trid(kTagA);
                for (uint32_t i = 0; i < 8 && at_ < pages; ++i, ++at_) {
                    read_tile(at_);
                }
                noc_async_read_set_trid(0);
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagA)) {
                return false;
            }
            finish();
            cb_push_back(ready_, 1);
            ++given_;
            reading_ = false;
            more_ = turns_.next();
            return true;
        }

    private:
        uint32_t slot() const {
            return given_ % p_.slots_rows * p_.block_rows;
        }

        // q's tiles of all rows, then g's, then out's.
        uint32_t tile(uint32_t at) const {
            return (arena_ + p_.at_rows + (slot() * row_tiles(p_) + at) * kBf16Tile);
        }

        uint32_t line(uint32_t row) const {
            return arena_ + p_.at_lines + (slot() + row) * kLineBytes;
        }

        void read_lines() {
            noc_async_read_set_trid(kTagA);
            for (uint32_t i = 0; i < turns_.count; ++i) {
                const uint32_t at = turns_.run * p_.rows + turns_.first + i;
                const uint32_t each = kPageItems / 32;
                noc_async_read_one_packet(
                    page_noc(p_.lse, at / each, 4096, at % each * kLineBytes),
                    line(i),
                    kLineBytes
                );
            }
            noc_async_read_set_trid(0);
        }

        void read_tile(uint32_t at) {
            const uint32_t of_q = turns_.count * p_.head;
            const uint32_t of_g = turns_.count * p_.value;
            const HeadPages& from = (
                at < of_q              ? p_.q : at < of_q + of_g ? p_.g : p_.out
            );
            const uint32_t wide = at < of_q ? p_.head : p_.value;
            const uint32_t n = (
                at < of_q
                    ? at
                    : at < of_q + of_g
                        ? at - of_q
                        : at - of_q - of_g
            );
            const uint32_t row = n / wide, column = n - row * wide;
            const uint32_t page = (
                batch_page(from, turns_.run) +
                static_cast<int32_t>(turns_.first + row) * from.row +
                static_cast<int32_t>(column) * from.column
            );
            noc_async_read_one_packet(
                page_noc(from.address, page, kBf16Tile, 0), tile(at), kBf16Tile
            );
        }

        // Zeroes all three past the head's columns and the last row, and lays the
        // logarithms in the first column of a tile; rows that do not exist weigh 0.
        void finish() {
            invalidate_l1_cache();
            const uint32_t of_q = turns_.count * p_.head;
            for (uint32_t row = 0; row < turns_.count; ++row) {
                const uint32_t q = row * p_.head, g = of_q + row * p_.value;
                if (p_.rest_head != 0) {
                    clear_tile(tile(q + p_.head - 1), 1, p_.rest_head, false);
                }
                if (p_.rest_value != 0) {
                    const uint32_t out = g + turns_.count * p_.value;
                    clear_tile(tile(g + p_.value - 1), 1, p_.rest_value, false);
                    clear_tile(tile(out + p_.value - 1), 1, p_.rest_value, false);
                }
                uint32_t rows = 32;
                if (p_.rest_rows != 0 && turns_.first + row + 1 == p_.rows) {
                    rows = p_.rest_rows;
                    for (uint32_t i = 0; i < p_.head; ++i) {
                        clear_tile(tile(q + i), 1, rows, true);
                    }
                    for (uint32_t i = 0; i < p_.value; ++i) {
                        const uint32_t out = g + turns_.count * p_.value;
                        clear_tile(tile(g + i), 1, rows, true);
                        clear_tile(tile(out + i), 1, rows, true);
                    }
                }
                const uint32_t to = arena_ + p_.at_lse + (slot() + row) * kSumBytes;
                for (uint32_t i = 0; i < 32; ++i) {
                    l1_words(to)[(i & 16) * 32 + (i & 15) * 16] = (
                        i < rows ? l1_words(line(row))[i] : 0x7149F2CA  // 1e30
                    );
                }
            }
        }

        const AttentionBackward& p_;
        const uint32_t arena_, ready_;
        BackwardTurns turns_;
        uint32_t given_ = 0, at_ = 0;
        bool more_ = false, reading_ = false;
    };

    // Reads the blocks of keys and values, k's tiles [key][head], then v's.
    template <typename Core>
    class BackwardKeys {
    public:
        BackwardKeys(
            Core& core, const AttentionBackward& p, uint32_t arena, uint32_t ready
        ) :
            p_(p),
            arena_(arena),
            ready_(ready),
            blocks_(key_blocks(p)),
            turns_(p, core.args().me) {
            core.produce(ready);
            more_ = turns_.next();
        }

        bool done() const {
            return !more_;
        }

        void clear() {
        }

        bool step() {
            if (!more_) {
                return false;
            }
            if (!reading_) {
                if (unread(ready_) == p_.slots_keys) {
                    return false;
                }
                reading_ = true;
                at_ = 0;
                keys_ = key_block(p_, block_);
            }
            const uint32_t pages = keys_.count * key_tiles(p_);
            if (at_ < pages) {
                noc_async_read_set_trid(kTagB);
                for (uint32_t i = 0; i < 8 && at_ < pages; ++i, ++at_) {
                    read_tile(at_);
                }
                noc_async_read_set_trid(0);
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagB)) {
                return false;
            }
            finish();
            cb_push_back(ready_, 1);
            ++given_;
            reading_ = false;
            if (++block_ == blocks_) {
                block_ = 0;
                do {  // one block stays for all turns of its head
                    more_ = turns_.next();
                } while (more_ && blocks_ == 1 && !turns_.begins);
            }
            return true;
        }

    private:
        uint32_t tile(uint32_t at) const {
            const uint32_t slot = (
                given_ % p_.slots_keys * p_.block_keys * key_tiles(p_)
            );
            return arena_ + p_.at_keys + (slot + at) * kBf16Tile;
        }

        void read_tile(uint32_t at) {
            const uint32_t of_k = keys_.count * p_.head;
            const HeadPages& from = at < of_k ? p_.k : p_.v;
            const uint32_t run = turns_.run / p_.share;
            const uint32_t wide = at < of_k ? p_.head : p_.value;
            const uint32_t n = at < of_k ? at : at - of_k;
            const uint32_t key = n / wide, column = n - key * wide;
            const uint32_t page = (
                batch_page(from, run) +
                static_cast<int32_t>(keys_.first + key) * from.row +
                static_cast<int32_t>(column) * from.column
            );
            noc_async_read_one_packet(
                page_noc(from.address, page, kBf16Tile, 0), tile(at), kBf16Tile
            );
        }

        // Zeroes the columns past the head's, and the last tile's rows past the last
        // key.
        void finish() {
            const uint32_t values = keys_.count * p_.head;
            for (uint32_t i = 0; i < keys_.count; ++i) {
                if (p_.rest_head != 0) {
                    const uint32_t last = (i + 1) * p_.head - 1;
                    clear_tile(tile(last), 1, p_.rest_head, false);
                }
                if (p_.rest_value != 0) {
                    const uint32_t last = values + (i + 1) * p_.value - 1;
                    clear_tile(tile(last), 1, p_.rest_value, false);
                }
            }
            if (p_.rest_keys == 0 || keys_.first + keys_.count != p_.keys) {
                return;
            }
            const uint32_t of_k = keys_.count * p_.head;
            for (uint32_t i = 0; i < p_.head; ++i) {
                clear_tile(tile(of_k - 1 - i), 1, p_.rest_keys, true);
            }
            for (uint32_t i = 0; i < p_.value; ++i) {
                const uint32_t last = keys_.count * key_tiles(p_) - 1;
                clear_tile(tile(last - i), 1, p_.rest_keys, true);
            }
        }

        const AttentionBackward& p_;
        const uint32_t arena_, ready_, blocks_;
        BackwardTurns turns_;
        Band keys_{0, 0};
        uint32_t block_ = 0, given_ = 0, at_ = 0;
        bool more_ = false, reading_ = false;
    };

    // Writes each turn's dq, and after a head's last turn its dk and dv, as made.
    template <typename Core>
    class BackwardResults {
    public:
        BackwardResults(
            Core& core, const AttentionBackward& p, uint32_t arena, uint32_t made
        ) :
            p_(p), arena_(arena), made_(made), turns_(p, core.args().me) {
            core.consume(made);
            more_ = turns_.next();
        }

        bool done() const {
            return !more_;
        }

        void clear() {
        }

        bool step() {
            if (!more_) {
                return false;
            }
            if (!written_) {
                if (unread(made_) == 0) {
                    return false;
                }
                at_ < 0 ? write_rows() : write_keys();
                written_ = true;
                return true;
            }
            if (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
                return false;
            }
            cb_pop_front(made_, 1);
            written_ = false;
            const int32_t all = p_.keys * key_tiles(p_);
            at_ = at_ < 0 ? 0 : at_ + p_.results;
            if (!turns_.ends || at_ >= all) {
                at_ = -1;
                more_ = turns_.next();
            }
            return true;
        }

    private:
        void write(const HeadPages& to, uint32_t run, uint32_t row, uint32_t column) {
            const uint32_t bytes = tile_bytes(to.type);
            const uint32_t page = (
                batch_page(to, run) + static_cast<int32_t>(row) * to.row +
                static_cast<int32_t>(column) * to.column
            );
            noc_async_write(from_, page_noc(to.address, page, bytes, 0), bytes);
            from_ += bytes;
        }

        void write_rows() {
            from_ = arena_ + p_.at_out;
            for (uint32_t i = 0; i < turns_.count; ++i) {
                for (uint32_t j = 0; j < p_.head; ++j) {
                    write(p_.dq, turns_.run, turns_.first + i, j);
                }
            }
        }

        // Tiles at_ on of dk's [head][keys] and dv's [value][keys].
        void write_keys() {
            from_ = arena_ + p_.at_out;
            const uint32_t all = p_.keys * key_tiles(p_);
            const uint32_t run = (
                turns_.part * (p_.runs / p_.share) + turns_.run / p_.share
            );
            for (uint32_t i = 0; i < p_.results && at_ + i < all; ++i) {
                const uint32_t column = (at_ + i) / p_.keys;
                const uint32_t key = at_ + i - column * p_.keys;
                const bool value = column >= p_.head;
                write(
                    value ? p_.dv : p_.dk, run, key, value ? column - p_.head : column
                );
            }
        }

        const AttentionBackward& p_;
        const uint32_t arena_, made_;
        BackwardTurns turns_;
        int32_t at_ = -1;  // -1: the turn's rows; then the tile of dk and dv
        uint32_t from_ = 0;
        bool more_ = false, written_ = false;
    };

    // Mover A's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_backward_rows(
        Core& core,
        const AttentionBackward& p,
        uint32_t at,
        uint32_t arena,
        uint32_t words,
        uint32_t ready
    ) {
        fill_last_keys(arena + p.at_mask, p.rest_keys, p.weights.causal);
        // -1e30 where a tile of logarithms holds none: their largest is the row's
        for (uint32_t i = 0; i < kSumBytes / 4; ++i) {
            l1_words(arena + p.at_blank)[i] = 0xF149F2CA;
        }
        static_cast<void>(*l1_words(arena + p.at_blank + kSumBytes - 4));
        const uint32_t tiles = uint32_t(p.slots_rows) * p.block_rows;
        for (uint32_t i = 0; i < tiles; ++i) {
            noc_async_read(
                core.core_noc(core.args().me, arena + p.at_blank),
                arena + p.at_lse + i * kSumBytes,
                kSumBytes
            );
        }
        if (!core.flushed(km::kFlushReads, km::kStReader) || !give(core, words, at) ||
            !core.wait([&] {
                return unread(words) == 0;
            })) {
            return false;
        }
        BackwardRows<Core> rows(core, p, arena, ready);
        MaskBlocks<Core, AttentionBackward, BackwardTurns> masks(
            core,
            p,
            BackwardTurns(p, core.args().me),
            1,
            p.rest_keys,
            p.rest_rows,
            arena,
            words
        );
        return run_all(core, rows, masks);
    }

    // Mover B's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_backward_keys(
        Core& core,
        const AttentionBackward& p,
        uint32_t arena,
        uint32_t ready,
        uint32_t made
    ) {
        BackwardKeys<Core> keys(core, p, arena, ready);
        BackwardResults<Core> results(core, p, arena, made);
        return run_all(core, keys, results);
    }

}  // namespace nn

#endif
