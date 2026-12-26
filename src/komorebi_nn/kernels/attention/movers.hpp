// The two movers of an attention: mover A brings each turn's queries, mover B casts the
// blocks of keys and values and writes the result.
#pragma once

#include <stdint.h>

#include "../contract/movers.hpp"
#include "attention.h"
#include "lengths.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // A transaction id counts 255 reads under way at most, and a step asks for 8: a
    // turn of wide heads or a block of long keys has more, so each step waits for room.
    inline bool has_room(uint32_t tag) {
        return noc_available_transactions(noc_index, tag) >= 8;
    }

    // A tile whose elements in columns from `rest` on are `word`'s halves, others 0.
    inline void fill_tile(uint32_t at, uint32_t word, uint32_t rest) {
        for (uint32_t i = 0; i < 512; ++i) {
            *l1_words(at + 4 * i) = word;
        }
        for (uint32_t face = 0; rest != 0 && face < 4; ++face) {
            const uint32_t begin = (face & 1) * 16;
            const uint32_t end = (
                rest <= begin           ? 0 : rest - begin < 16 ? rest - begin : 16
            );
            for (uint32_t i = 0; i < 16 * end; ++i) {
                const uint32_t element = face * 256 + i / end * 16 + i % end;
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(at)[element] = 0;
            }
        }
    }

    // Makes the tiles that hide a row's last keys, by LastKeys.
    inline void fill_last_keys(uint32_t at, uint32_t rest, bool causal) {
        fill_tile(at, rest == 0 ? 0 : 0xF149F149, rest);
        if (!causal) {
            return;
        }
        fill_tile(at + kLaterKeys * kBf16Tile, 0, 0);
        fill_tile(at + kRestAndLater * kBf16Tile, rest == 0 ? 0 : 0xF149F149, rest);
        for (const uint32_t which : {kLaterKeys, kRestAndLater}) {
            const auto tile = (
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(at + which * kBf16Tile)
            );
            for (uint32_t row = 0; row < 32; ++row) {
                for (uint32_t key = row + 1; key < 32; ++key) {
                    const uint32_t face = (row >> 4) * 2 + (key >> 4);
                    tile[face * 256 + (row & 15) * 16 + (key & 15)] = 0xF149;
                }
            }
        }
    }

    // -1e30 in a mask tile's columns from `rest` on, 0 in its rows from `rows` on.
    inline void finish_mask(uint32_t at, uint8_t type, uint32_t rest, uint32_t rows) {
        for (uint32_t i = 0; rest != 0 && i < 32; ++i) {
            for (uint32_t key = rest; key < 32; ++key) {
                const uint32_t element = (
                    ((i >> 4) * 2 + (key >> 4)) * 256 + (i & 15) * 16 + (key & 15)
                );
                if (type == kFp32) {
                    l1_words(at)[element] = 0xF149F2CA;
                } else {
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                        at
                    )[element] = 0xF149;
                }
            }
        }
        if (rows != 0) {
            clear_tile(at, item_shift(type), rows, true);
        }
    }

    // Reads the mask's tiles of each turn's rows and each block of keys, for an
    // attention or its gradients; the turn's rows lie `stride` apart.
    template <typename Core, typename Shape, typename Turn>
    class MaskBlocks {
    public:
        MaskBlocks(
            Core& core,
            const Shape& p,
            const Turn& turns,
            uint32_t stride,
            uint32_t rest_keys,
            uint32_t rest_rows,
            uint32_t arena,
            uint32_t ready
        ) :
            p_(p),
            mask_(p.weights.mask),
            turns_(turns),
            stride_(stride),
            rest_keys_(rest_keys),
            rest_rows_(rest_rows),
            arena_(arena),
            ready_(ready),
            blocks_(key_blocks_of(p)) {
            core.produce(ready);
            more_ = p.weights.masked && turns_.next();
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
                if (unread(ready_) == kMaskSlots) {
                    return false;
                }
                reading_ = true;
                at_ = 0;
                keys_ = key_block(p_, block_);
                rows_ = p_.weights.mask_rows(turns_.count);
            }
            const uint32_t pages = rows_ * keys_.count;
            if (at_ < pages) {
                if (!has_room(kTagGather)) {
                    return true;
                }
                noc_async_read_set_trid(kTagGather);
                for (uint32_t i = 0; i < 8 && at_ < pages; ++i, ++at_) {
                    read_tile(at_);
                }
                noc_async_read_set_trid(0);
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagGather)) {
                return false;
            }
            finish();
            cb_push_back(ready_, 1);
            ++given_;
            reading_ = false;
            if (++block_ == blocks_) {
                block_ = 0;
                more_ = turns_.next();
            }
            return true;
        }

    private:
        uint32_t tile(uint32_t at) const {
            return arena_ + mask_slot(p_, given_) + at * tile_bytes(mask_.type);
        }

        void read_tile(uint32_t at) {
            const uint32_t row = at / keys_.count, key = at - row * keys_.count;
            const uint32_t page = (
                batch_page(mask_, turns_.run) +
                static_cast<int32_t>(turns_.first + row * stride_) * mask_.row +
                static_cast<int32_t>(keys_.first + key) * mask_.column
            );
            const uint32_t bytes = tile_bytes(mask_.type);
            noc_async_read_one_packet(
                page_noc(mask_.address, page, bytes, 0), tile(at), bytes
            );
        }

        void finish() {
            const bool ends = keys_.first + keys_.count == p_.keys;
            const uint32_t rest = ends ? rest_keys_ : 0;
            for (uint32_t row = 0; row < rows_; ++row) {
                const bool last = (
                    mask_.row != 0 && turns_.first + row * stride_ + 1 == p_.rows
                );
                const uint32_t rows = last ? rest_rows_ : 0;
                for (uint32_t key = 0; key < keys_.count; ++key) {
                    const uint32_t past = key + 1 == keys_.count ? rest : 0;
                    if (past != 0 || rows != 0) {
                        finish_mask(
                            tile(row * keys_.count + key), mask_.type, past, rows
                        );
                    }
                }
            }
        }

        const Shape& p_;
        const HeadPages& mask_;
        Turn turns_;
        const uint32_t stride_, rest_keys_, rest_rows_, arena_, ready_, blocks_;
        Band keys_{0, 0};
        uint32_t rows_ = 0, block_ = 0, given_ = 0, at_ = 0;
        bool more_ = false, reading_ = false;
    };

    // Reads the queries of each turn into the next free slot.
    template <typename Core>
    class Queries {
    public:
        Queries(
            Core& core,
            const Attention& p,
            const AttentionSeat& here,
            uint32_t arena,
            uint32_t ready,
            Table& table
        ) :
            p_(p),
            arena_(arena),
            ready_(ready),
            turns_(p, here),
            total_(turns_of(p, here)),
            table_(table) {
            core.produce(ready);
            filled_[0] = filled_[1] = ~0u;
        }

        bool done() const {
            return given_ == total_;
        }

        void clear() {
        }

        // Asks for the first turn's q, so that a raw mask's rows are read with it.
        void ask() {
            if (done()) {
                return;
            }
            turns_.next();
            reading_ = true;
            at_ = 0;
            while (at_ < turns_.count * p_.head) {
                read_some();
            }
        }

        bool step() {
            if (done()) {
                return false;
            }
            if (!reading_) {
                if (unread(ready_) == p_.slots_q) {
                    return false;
                }
                turns_.next();
                reading_ = true;
                at_ = 0;
            }
            const uint32_t tag = kTagA, pages = turns_.count * p_.head;
            if (at_ < pages) {
                read_some();
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, tag)) {
                return false;
            }
            if (p_.weights.lengths) {
                fill_tiles(given_ % p_.slots_q);
            }
            const uint32_t slot = given_ % p_.slots_q * p_.block_rows * p_.head;
            for (uint32_t i = 1; p_.rest_head != 0 && i <= turns_.count; ++i) {
                const uint32_t last = slot + i * p_.head - 1;
                clear_tile(arena_ + p_.at_q + last * kBf16Tile, 1, p_.rest_head, false);
            }
            // rows past the last query, whose norms the short form reads: 0
            for (uint32_t i = 0; p_.rest_rows != 0 && i < turns_.count; ++i) {
                if (turns_.first + i * p_.strip + 1 != p_.rows) {
                    continue;
                }
                for (uint32_t j = 0; j < p_.head; ++j) {
                    const uint32_t at = slot + i * p_.head + j;
                    clear_tile(
                        arena_ + p_.at_q + at * kBf16Tile, 1, p_.rest_rows, true
                    );
                }
            }
            cb_push_back(ready_, 1);
            ++given_;
            reading_ = false;
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : reading_ ? watch::kDram : watch::kCompute;
        }
#endif

    private:
        // Asks for some more pages of the turn's q.
        void read_some() {
            if (!has_room(kTagA)) {
                return;
            }
            const uint32_t pages = turns_.count * p_.head;
            const uint32_t slot = given_ % p_.slots_q * p_.block_rows * p_.head;
            noc_async_read_set_trid(kTagA);
            for (uint32_t i = 0; i < 8 && at_ < pages; ++i, ++at_) {
                const uint32_t row = at_ / p_.head, column = at_ - row * p_.head;
                const uint32_t page = (
                    batch_page(p_.q, turns_.run) +
                    static_cast<int32_t>(turns_.first + row * p_.strip) * p_.q.row +
                    static_cast<int32_t>(column) * p_.q.column
                );
                noc_async_read_one_packet(
                    page_noc(p_.q.address, page, kBf16Tile, 0),
                    arena_ + p_.at_q + (slot + at_) * kBf16Tile,
                    kBf16Tile
                );
            }
            noc_async_read_set_trid(0);
        }

        // The tiles the turn's steps may add, unless the slot holds them.
        void fill_tiles(uint32_t slot) {
            const uint32_t at = table_.entry(turns_.run);
            const Range range = Range::of(*l1_words(at));
            const uint32_t hides = *l1_words(at + 4);
            const uint32_t made = hides | uint32_t(range.general) << 16;
            if (!range.general && made != filled_[slot]) {
                filled_[slot] = made;
                fill_turn_tiles(
                    arena_ + turns_at(p_) + slot * kTurnBytes,
                    hides & 0xFF,
                    hides >> 8 & 0xFF,
                    p_.weights.causal
                );
            }
        }

        const Attention& p_;
        const uint32_t arena_, ready_;
        Turns turns_;
        const uint32_t total_;
        uint32_t given_ = 0, at_ = 0;
        uint32_t filled_[2];  // of each slot's tiles: the columns they hide
        Table& table_;
        bool reading_ = false;
    };

    // Reads blocks of keys and values, a Maker's fill.
    class KeyBlocks {
    public:
        // Whether a maker may have several parts under way.
        static constexpr bool several() {
            return true;
        }

        KeyBlocks(const Attention& p, const AttentionSeat& here, Table& table) :
            p_(p), turns_(p, here), table_(table) {
        }

        uint32_t bytes(uint32_t number) {
            const uint32_t turn = number / p_.blocks;
            const Range range = walk(turn);
            const Band keys = key_block(p_, number - turn * p_.blocks, range.tiles);
            return block_tiles(p_, keys.count) * kBf16Tile;
        }

        // A chunk is one part.
        uint32_t offset(uint32_t, uint32_t) const {
            return 0;
        }

        uint32_t begin(uint32_t number, uint32_t to, uint32_t place) {
            const uint32_t turn = number / p_.blocks;
            const Range range = walk(turn);
            place_ = place;
            to_[place] = to;
            run_[place] = runs_[turn % kTurns];
            keys_[place] = key_block(p_, number - turn * p_.blocks, range.tiles);
            keys_[place].first += range.first;
            at_ = 0;
            return block_tiles(p_, keys_[place].count) * kBf16Tile;
        }

        bool issue() {
            const Band& keys = keys_[place_];
            const uint32_t of_k = keys.count * p_.head;
            const uint32_t tiles = block_tiles(p_, keys.count);
            if (!has_room(kTagB + place_)) {
                return true;
            }
            noc_async_read_set_trid(kTagB + place_);
            for (uint32_t i = 0; i < 8 && at_ < tiles; ++i, ++at_) {
                const bool value = at_ >= of_k;
                const HeadPages& from = value ? p_.v : p_.k;
                const uint32_t n = value ? at_ - of_k : at_;
                const uint32_t wide = value ? p_.value : keys.count;
                const uint32_t line = n / wide, in = n - line * wide;
                const uint32_t key = keys.first + (value ? line : in);
                const uint32_t page = (
                    batch_page(from, run_[place_] / p_.share) +
                    static_cast<int32_t>(key) * from.row +
                    static_cast<int32_t>(value ? in : line) * from.column
                );
                noc_async_read_one_packet(
                    page_noc(from.address, page, kBf16Tile, 0),
                    to_[place_] + at_ * kBf16Tile,
                    kBf16Tile
                );
            }
            noc_async_read_set_trid(0);
            return at_ < tiles;
        }

        bool landed(uint32_t place) const {
            return (
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagB + place)
            );
        }

        // Zeroes k's columns past the head's, and the last tile's rows past the last
        // key.
        void finish(uint32_t place) {
            const Band& keys = keys_[place];
            for (uint32_t i = 0; p_.rest_head != 0 && i < keys.count; ++i) {
                const uint32_t tile = (p_.head - 1) * keys.count + i;
                clear_tile(to_[place] + tile * kBf16Tile, 1, p_.rest_head, false);
            }
            if (p_.rest == 0 || keys.first + keys.count != p_.keys) {
                return;
            }
            const uint32_t of_k = keys.count * p_.head;
            for (uint32_t i = 0; i < p_.head; ++i) {
                clear(place, (i + 1) * keys.count - 1);
            }
            for (uint32_t i = 0; i < p_.value; ++i) {
                clear(place, of_k + (keys.count - 1) * p_.value + i);
            }
        }

    private:
        void clear(uint32_t place, uint32_t tile) {
            clear_tile(to_[place] + tile * kBf16Tile, 1, p_.rest, true);
        }

        // Turns a maker or its caster may be apart.
        static constexpr uint32_t kTurns = 8;

        // The range of turn `turn`, walked to in order.
        Range walk(uint32_t turn) {
            for (; turned_ <= turn; ++turned_) {
                turns_.next();
                Range range{0, p_.keys, false, false, false};
                if (p_.weights.lengths) {
                    range = Range::of(*l1_words(table_.entry(turns_.run)));
                }
                ranges_[turned_ % kTurns] = range.word();
                runs_[turned_ % kTurns] = turns_.run;
            }
            return Range::of(ranges_[turn % kTurns]);
        }

        const Attention& p_;
        Turns turns_;
        Table& table_;
        Band keys_[kMostSlots] = {};
        uint32_t to_[kMostSlots] = {}, run_[kMostSlots] = {};
        uint32_t ranges_[kTurns] = {}, runs_[kTurns] = {};
        uint32_t turned_ = 0, place_ = 0, at_ = 0;
    };

    // Writes each turn's rows when compute has made them.
    template <typename Core>
    class Attended {
    public:
        Attended(
            Core& core,
            const Attention& p,
            const AttentionSeat& here,
            uint32_t arena,
            uint32_t made
        ) :
            p_(p),
            arena_(arena),
            made_(made),
            turns_(p, here),
            left_(turns_of(p, here)) {
            core.consume(made);
        }

        bool done() const {
            return left_ == 0;
        }

        void clear() {
        }

        bool step() {
            if (done()) {
                return false;
            }
            if (!written_) {
                if (unread(made_) == 0) {
                    return false;
                }
                write();
                written_ = true;
                return true;
            }
            if (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
                return false;
            }
            cb_pop_front(made_, 1);
            NN_EVENT(kWritten, left_);
            written_ = false;
            --left_;
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : written_ ? watch::kSends : watch::kCompute;
        }
#endif

    private:
        void write() {
            turns_.next();
            invalidate_l1_cache();
            uint32_t at = arena_ + p_.at_out;
            for (uint32_t i = 0; i < turns_.count; ++i) {
                const int32_t row = (
                    batch_page(p_.out, turns_.run) +
                    static_cast<int32_t>(turns_.first + i * p_.strip) * p_.out.row
                );
                for (uint32_t j = 0; j < p_.value; ++j, at += kBf16Tile) {
                    const uint32_t page = row + static_cast<int32_t>(j) * p_.out.column;
                    noc_async_write(
                        at, page_noc(p_.out.address, page, kBf16Tile, 0), kBf16Tile
                    );
                }
            }
            for (uint32_t i = 0; p_.lse != 0 && i < turns_.count; ++i) {
                write_line(i);
            }
        }

        // The first column of a tile of logarithms, a line of 32.
        void write_line(uint32_t i) {
            const uint32_t from = arena_ + p_.at_lse + i * kSumBytes;
            const uint32_t line = arena_ + p_.at_line + i * kLineBytes;
            for (uint32_t row = 0; row < 32; ++row) {
                l1_words(line)[row] = l1_words(from)[(row & 16) * 32 + (row & 15) * 16];
            }
            static_cast<void>(*l1_words(line + kLineBytes - 4));  // it is in L1
            const uint32_t at = turns_.run * p_.rows + turns_.first + i * p_.strip;
            const uint32_t each = kPageItems / 32;
            noc_async_write(
                line,
                page_noc(p_.lse, at / each, 4096, at % each * kLineBytes),
                kLineBytes
            );
        }

        const Attention& p_;
        const uint32_t arena_, made_;
        Turns turns_;
        uint32_t left_;
        bool written_ = false;
    };

    inline Route route_k(
        const Attention& p, const AttentionSeat& here, uint32_t arena, uint32_t cells
    ) {
        return (
            whole_chunks(
                here.strip,
                here.x,
                p.grid_x,
                arena + p.at_k,
                p.slots_k,
                block_tiles(p, p.block_keys) * kBf16Tile,
                arena + p.at_stage,
                p.stages,
                p.lanes,
                cells
            )
        );
    }

    // Mover A's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_queries(
        Core& core,
        const Attention& p,
        uint32_t at,
        uint32_t arena,
        uint32_t cells,
        uint32_t words,
        uint32_t ready
    ) {
        NN_PART();
        const AttentionSeat here(p, core.args().me);
        if (here.in) {
            fill_tile(arena + p.at_ones, 0x3F803F80, 0);
            if (!p.weights.lengths) {
                fill_last_keys(arena + p.at_mask, p.rest, p.weights.causal);
            }
        }
        if (!give(core, words, at) || !core.wait([&] {
            return unread(words) == 0;
        })) {
            return false;
        }
        if (!here.in) {
            return true;
        }
        const Route route = route_k(p, here, arena, cells);
        const uint32_t total = turns_of(p, here) * p.blocks;
        const uint32_t first_run = here.rows.first / p.rows;
        Table table(
            rows_of(p.weights),
            first_run,
            here.rows.count == 0
                ? first_run
                : (here.rows.first + here.rows.count - 1) / p.rows + 1,
            arena + table_at(p, 2),
            arena + table_at(p, 0)
        );
        Queries<Core> queries(core, p, here, arena, ready, table);
        if (p.weights.lengths) {
            table.ask();
            queries.ask();
            table.make();
        }
        MaskBlocks<Core, Attention, Turns> masks(
            core, p, Turns(p, here), p.strip, p.rest, 0, arena, words
        );
        RowSeen row;
        RowMasks<Core, Attention, Turns> rows(
            core, p, Turns(p, here), arena, words, row
        );
        KeyBlocks blocks(p, here, table);
        Maker<Core, KeyBlocks> maker(core, route, blocks, 1, total);
        return (
            run_all(core, queries, masks, rows, maker) &&
            core.flushed(km::kFlushAtomics, km::kStReader)
        );
    }

    // Mover B's part.
    template <typename Core>
    __attribute__((noinline)) bool cast_keys(
        Core& core,
        const Attention& p,
        uint32_t arena,
        uint32_t cells,
        uint32_t ready,
        uint32_t made
    ) {
        NN_PART();
        const AttentionSeat here(p, core.args().me);
        if (!here.in) {
            return true;
        }
        const Route route = route_k(p, here, arena, cells);
        const uint32_t total = turns_of(p, here) * p.blocks;
        const uint32_t first_run = here.rows.first / p.rows;
        Table table(
            rows_of(p.weights),
            first_run,
            here.rows.count == 0
                ? first_run
                : (here.rows.first + here.rows.count - 1) / p.rows + 1,
            arena + table_at(p, 2) + row_bytes(p.weights),
            arena + table_at(p, 1)
        );
        if (p.weights.lengths) {
            table.ask();
            table.make();
        }
        Receiver<Core> keys(core, route, total, ready);
        KeyBlocks blocks(p, here, table);
        Maker<Core, KeyBlocks> maker(core, route, blocks, 0, total);
        Attended<Core> results(core, p, here, arena, made);
        return (
            run_all(core, keys, results, maker) &&
            core.flushed(km::kFlushAtomics, km::kStWriter)
        );
    }

}  // namespace nn

#endif
