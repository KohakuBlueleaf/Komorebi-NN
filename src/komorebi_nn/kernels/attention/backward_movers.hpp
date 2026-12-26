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
            Core& core,
            const AttentionBackward& p,
            const BackwardSeat& here,
            uint32_t arena,
            uint32_t ready,
            const Table& table
        ) :
            p_(p), arena_(arena), ready_(ready), turns_(p, here), table_(table) {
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
            const uint32_t pages = (
                turns_.count *
                (p_.pass == kGivenMeans ? uint32_t(p_.head) + p_.value : row_tiles(p_))
            );
            if (at_ < pages) {
                if (!has_room(kTagA)) {
                    return true;
                }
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
            if (p_.weights.lengths) {
                fill_tiles(given_ % p_.slots_rows);
            }
            cb_push_back(ready_, 1);
            ++given_;
            reading_ = false;
            more_ = turns_.next();
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : reading_ ? watch::kDram : watch::kCompute;
        }
#endif

    private:
        // The tiles the turn's pairs may add, unless the slot holds them.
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

        // At most a turn's 8 rows: they have room.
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
                if (p_.pass == kGivenMeans) {
                    noc_async_read_one_packet(
                        page_noc(
                            p_.out.address, at / each, 4096, at % each * kLineBytes
                        ),
                        mean_line(i),
                        kLineBytes
                    );
                }
            }
            noc_async_read_set_trid(0);
        }

        // The pass's means, behind the logarithms' lines.
        uint32_t mean_line(uint32_t row) const {
            return line(row) + p_.slots_rows * p_.block_rows * kLineBytes;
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
                    if (p_.pass != kGivenMeans) {
                        clear_tile(tile(out + p_.value - 1), 1, p_.rest_value, false);
                    }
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
                        if (p_.pass != kGivenMeans) {
                            clear_tile(tile(out + i), 1, rows, true);
                        }
                    }
                }
                const uint32_t to = arena_ + p_.at_lse + (slot() + row) * kSumBytes;
                for (uint32_t i = 0; i < 32; ++i) {
                    l1_words(to)[(i & 16) * 32 + (i & 15) * 16] = (
                        i < rows ? l1_words(line(row))[i] : 0x7149F2CA  // 1e30
                    );
                }
                if (p_.pass == kGivenMeans) {
                    const uint32_t means = (
                        to + p_.slots_rows * p_.block_rows * kSumBytes
                    );
                    for (uint32_t i = 0; i < 32; ++i) {
                        l1_words(
                            means
                        )[
                            (i & 16) * 32 + (i & 15) * 16
                        ] = (i < rows ? l1_words(mean_line(row))[i] : 0);
                    }
                }
            }
        }

        const AttentionBackward& p_;
        const uint32_t arena_, ready_;
        BackwardTurns turns_;
        const Table& table_;
        uint32_t given_ = 0, at_ = 0;
        uint32_t filled_[2] = {~0u, ~0u};  // of each slot's tiles: what they hide
        bool more_ = false, reading_ = false;
    };

    // Reads blocks of keys and values, k's tiles [key][head], then v's: a Maker's
    // fill.
    class BackwardKeys {
    public:
        // Whether a maker may have several parts under way.
        static constexpr bool several() {
            return true;
        }

        BackwardKeys(const AttentionBackward& p, const BackwardSeat& here) :
            p_(p), heads_(here.heads), blocks_(key_blocks(p)) {
        }

        uint32_t bytes(uint32_t number) const {
            return key_block(p_, number % blocks_).count * key_tiles(p_) * kBf16Tile;
        }

        // A chunk is one part.
        uint32_t offset(uint32_t, uint32_t) const {
            return 0;
        }

        uint32_t begin(uint32_t number, uint32_t to, uint32_t place) {
            const uint32_t each = (
                blocks_ == 1 ? 1 : p_.share * head_turns(p_) * blocks_
            );
            const uint32_t head = number / each;
            place_ = place;
            to_[place] = to;
            heads_at_[place] = heads_.first + head;
            keys_[place] = key_block(p_, number % blocks_);
            at_ = 0;
            return keys_[place].count * key_tiles(p_) * kBf16Tile;
        }

        bool issue() {
            const Band& keys = keys_[place_];
            const uint32_t of_k = keys.count * p_.head;
            const uint32_t tiles = keys.count * key_tiles(p_);
            if (!has_room(kTagB + place_)) {
                return true;
            }
            noc_async_read_set_trid(kTagB + place_);
            for (uint32_t i = 0; i < 8 && at_ < tiles; ++i, ++at_) {
                const HeadPages& from = at_ < of_k ? p_.k : p_.v;
                const uint32_t wide = at_ < of_k ? p_.head : p_.value;
                const uint32_t n = at_ < of_k ? at_ : at_ - of_k;
                const uint32_t key = n / wide, column = n - key * wide;
                const uint32_t page = (
                    batch_page(from, heads_at_[place_]) +
                    static_cast<int32_t>(keys.first + key) * from.row +
                    static_cast<int32_t>(column) * from.column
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

        // Zeroes the columns past the head's, and the last tile's rows past the last
        // key.
        void finish(uint32_t place) {
            const Band& keys = keys_[place];
            const uint32_t values = keys.count * p_.head;
            for (uint32_t i = 0; i < keys.count; ++i) {
                if (p_.rest_head != 0) {
                    const uint32_t last = (i + 1) * p_.head - 1;
                    clear_tile(tile(place, last), 1, p_.rest_head, false);
                }
                if (p_.rest_value != 0) {
                    const uint32_t last = values + (i + 1) * p_.value - 1;
                    clear_tile(tile(place, last), 1, p_.rest_value, false);
                }
            }
            if (p_.rest_keys == 0 || keys.first + keys.count != p_.keys) {
                return;
            }
            for (uint32_t i = 0; i < p_.head; ++i) {
                clear_tile(tile(place, values - 1 - i), 1, p_.rest_keys, true);
            }
            for (uint32_t i = 0; i < p_.value; ++i) {
                const uint32_t last = keys.count * key_tiles(p_) - 1;
                clear_tile(tile(place, last - i), 1, p_.rest_keys, true);
            }
        }

    private:
        uint32_t tile(uint32_t place, uint32_t at) const {
            return to_[place] + at * kBf16Tile;
        }

        const AttentionBackward& p_;
        const Band heads_;
        const uint32_t blocks_;
        Band keys_[kMostSlots] = {};
        uint32_t to_[kMostSlots] = {}, heads_at_[kMostSlots] = {};
        uint32_t place_ = 0, at_ = 0;
    };

    // Writes each turn's dq, and after a head of k's last turn its dk and dv, which the
    // strip's cores sum by sending each other their parts.
    template <typename Core>
    class BackwardResults {
    public:
        BackwardResults(
            Core& core,
            const AttentionBackward& p,
            const BackwardSeat& here,
            uint32_t arena,
            uint32_t cells,
            uint32_t made,
            uint32_t summed,
            uint32_t came
        ) :
            core_(core),
            p_(p),
            here_(here),
            arena_(arena),
            cells_(cells),
            made_(made),
            summed_(summed),
            came_(came),
            own_(band(sum_tiles(p), p.strip, here.strip.rank)),
            rounds_(sum_rounds(p)),
            turns_(p, here) {
            core.consume(made);
            if (p.strip > 1) {
                core.consume(summed);
                core.produce(came);
            }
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
            invalidate_l1_cache();
            switch (state_) {
                case kRows:
                    if (turns_.count != 0) {
                        if (unread(made_) == 0) {
                            return false;
                        }
                        write_rows();
                        state_ = kRowsSent;
                        return true;
                    }
                    turned();
                    return true;
                case kRowsSent:  // out of L1: the place is free
                    if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                        return false;
                    }
                    cb_pop_front(made_, 1);
                    turned();
                    return true;
                case kWhole:  // this core's sums are whole
                    if (unread(summed_) == 0) {
                        return false;
                    }
                    cb_pop_front(summed_, 1);
                    round_ = 0;
                    state_ = kSend;
                    return true;
                case kSend:
                    send();
                    state_ = kArrive;
                    return true;
                case kArrive:
                    if (
                        cell(cells_, kArrived) != p_.strip - 1u ||
                        !ncrisc_noc_nonposted_writes_sent(noc_index)
                    ) {
                        return false;
                    }
                    set_cell(cells_, kArrived, 0);
                    cb_push_back(came_, 1);
                    state_ = kAdded;
                    return true;
                case kAdded:
                    if (unread(summed_) == 0) {
                        return false;
                    }
                    cb_pop_front(summed_, 1);
                    for (uint32_t r = 0; r < p_.strip; ++r) {
                        if (r != here_.strip.rank) {
                            count(core_, here_.core_of(p_, r), cells_, kEmptied);
                        }
                    }
                    state_ = kEmpty;
                    return true;
                case kEmpty:
                    if (cell(cells_, kEmptied) != p_.strip - 1u) {
                        return false;
                    }
                    set_cell(cells_, kEmptied, 0);
                    state_ = ++round_ < rounds_ ? kSend : kKeys;
                    at_ = own_.first;
                    return true;
                case kKeys:
                    if (at_ == own_.first + own_.count) {
                        next_turn();
                        return true;
                    }
                    if (unread(made_) == 0) {
                        return false;
                    }
                    write_keys();
                    state_ = kKeysSent;
                    return true;
                default:
                    if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                        return false;
                    }
                    cb_pop_front(made_, 1);
                    at_ += p_.results;
                    at_ = at_ < own_.first + own_.count ? at_ : own_.first + own_.count;
                    state_ = kKeys;
                    return true;
            }
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            if (done()) {
                return watch::kDone;
            }
            return (
                state_ == kRowsSent || state_ == kKeysSent
                    ? watch::kSends
                    : state_ == kArrive
                        ? watch::kArrival
                        : state_ == kEmpty
                            ? watch::kPlace
                            : watch::kCompute
            );
        }
#endif

    private:
        enum State : uint32_t {
            kRows,
            kRowsSent,
            kWhole,
            kSend,
            kArrive,
            kAdded,
            kEmpty,
            kKeys,
            kKeysSent
        };

        // After a turn's rows: the head's keys, or the next turn. The pass has no
        // sums of keys.
        void turned() {
            if (!turns_.ends || p_.pass == kMeansPass) {
                next_turn();
                return;
            }
            at_ = own_.first;
            state_ = p_.strip > 1 ? kWhole : kKeys;
        }

        void next_turn() {
            more_ = turns_.next();
            state_ = kRows;
        }

        // The other cores' tiles of this round, to their places at them.
        void send() {
            for (uint32_t r = 0; r < p_.strip; ++r) {
                if (r == here_.strip.rank) {
                    continue;
                }
                const uint32_t to = here_.core_of(p_, r);
                const Band theirs = sum_round(p_, r, round_);
                if (theirs.count != 0) {
                    const uint32_t place = (
                        p_.at_came + here_.strip.rank * p_.chunk * kSumBytes
                    );
                    noc_async_write(
                        arena_ + p_.at_sums + theirs.first * kSumBytes,
                        core_.core_noc(to, arena_ + place),
                        theirs.count * kSumBytes
                    );
                }
                count(core_, to, cells_, kArrived);
            }
        }

        void write(const HeadPages& to, uint32_t run, uint32_t row, uint32_t column) {
            const uint32_t bytes = tile_bytes(to.type);
            const uint32_t page = (
                batch_page(to, run) + static_cast<int32_t>(row) * to.row +
                static_cast<int32_t>(column) * to.column
            );
            noc_async_write(from_, page_noc(to.address, page, bytes, 0), bytes);
            from_ += bytes;
        }

        // The pass's: each row's tile's first column as its line. The line is gathered
        // in the tile's last face, which holds none of the column.
        void write_means() {
            const uint32_t each = kPageItems / 32;
            for (uint32_t i = 0; i < turns_.count; ++i) {
                const uint32_t tile = from_ + i * kSumBytes;
                const uint32_t line = tile + kSumBytes - kLineBytes;
                for (uint32_t row = 0; row < 32; ++row) {
                    l1_words(line)[row] = l1_words(
                        tile
                    )[(row & 16) * 32 + (row & 15) * 16];
                }
                static_cast<void>(*l1_words(line + kLineBytes - 4));  // it is in L1
                const uint32_t at = turns_.run * p_.rows + turns_.first + i;
                noc_async_write(
                    line,
                    page_noc(p_.dq.address, at / each, 4096, at % each * kLineBytes),
                    kLineBytes
                );
            }
        }

        void write_rows() {
            from_ = next_result();
            if (p_.pass == kMeansPass) {
                write_means();
                return;
            }
            for (uint32_t i = 0; i < turns_.count; ++i) {
                for (uint32_t j = 0; j < p_.head; ++j) {
                    write(p_.dq, turns_.run, turns_.first + i, j);
                }
            }
        }

        // Where the next result lies, in the order compute makes them.
        uint32_t next_result() {
            const uint32_t place = written_++ % p_.places;
            return arena_ + p_.at_out + place * result_bytes(p_);
        }

        // Tiles at_ on of dk's [head][keys] and dv's [value][keys].
        void write_keys() {
            from_ = next_result();
            const uint32_t end = own_.first + own_.count;
            for (uint32_t i = 0; i < p_.results && at_ + i < end; ++i) {
                const uint32_t column = (at_ + i) / p_.keys;
                const uint32_t key = at_ + i - column * p_.keys;
                const bool value = column >= p_.head;
                write(
                    value ? p_.dv : p_.dk,
                    turns_.head,
                    key,
                    value ? column - p_.head : column
                );
            }
        }

        Core& core_;
        const AttentionBackward& p_;
        const BackwardSeat& here_;
        const uint32_t arena_, cells_, made_, summed_, came_;
        const Band own_;  // the tiles of a head's sums this core writes
        const uint32_t rounds_;
        BackwardTurns turns_;
        uint32_t at_ = 0, round_ = 0, from_ = 0, written_ = 0;
        State state_ = kRows;
        bool more_ = false;
    };

    inline Route route_backward(
        const AttentionBackward& p,
        const BackwardSeat& here,
        uint32_t arena,
        uint32_t cells
    ) {
        return (
            whole_chunks(
                here.strip,
                here.x,
                p.grid_x,
                arena + p.at_keys,
                p.slots_keys,
                p.block_keys * key_tiles(p) * kBf16Tile,
                arena + p.at_stage,
                p.stages,
                p.lanes,
                cells
            )
        );
    }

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
        NN_PART();
        const BackwardSeat here(p, core.args().me);
        if (!p.weights.lengths) {
            fill_last_keys(arena + p.at_mask, p.rest_keys, p.weights.causal);
        }
        // -1e30 where a tile of logarithms holds none: their largest is the row's
        for (uint32_t i = 0; i < kSumBytes / 4; ++i) {
            l1_words(arena + p.at_blank)[i] = 0xF149F2CA;
        }
        static_cast<void>(*l1_words(arena + p.at_blank + kSumBytes - 4));
        fill_tile(arena + p.at_blank + kSumBytes, 0xBF80BF80, 0);  // -1
        const uint32_t tiles = (
            here.in
                ? uint32_t(p.slots_rows) * p.block_rows *
                    (p.pass == kGivenMeans ? 2 : 1)
                : 0
        );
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
        if (!here.in) {
            return true;
        }
        const uint32_t first_run = here.heads.first * p.share;
        Table table(
            rows_of(p.weights),
            first_run,
            first_run + here.heads.count * p.share,
            arena + table_at(p, 0) + table_bytes(p),
            arena + table_at(p, 0)
        );
        if (p.weights.lengths) {
            table.ask();
            table.make();
        }
        BackwardRows<Core> rows(core, p, here, arena, ready, table);
        MaskBlocks<Core, AttentionBackward, BackwardTurns> masks(
            core, p, BackwardTurns(p, here), 1, p.rest_keys, p.rest_rows, arena, words
        );
        RowSeen row;
        RowMasks<Core, AttentionBackward, BackwardTurns> lengths(
            core, p, BackwardTurns(p, here), arena, words, row
        );
        return run_all(core, rows, masks, lengths);
    }

    // Mover B's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_backward_keys(
        Core& core,
        const AttentionBackward& p,
        uint32_t arena,
        uint32_t cells,
        uint32_t ready,
        uint32_t made,
        uint32_t given,
        uint32_t summed,
        uint32_t came
    ) {
        NN_PART();
        const BackwardSeat here(p, core.args().me);
        if (!here.in) {
            return true;
        }
        const Route route = route_backward(p, here, arena, cells);
        const uint32_t total = key_chunks(p, here);
        Receiver<Core> keys(core, route, total, ready);
        BackwardKeys blocks(p, here);
        Maker<Core, BackwardKeys> maker(core, route, blocks, 0, total);
        BackwardResults<Core> results(
            core, p, here, arena, cells, p.places == 2 ? given : made, summed, came
        );
        return (
            run_all(core, keys, results, maker) &&
            core.flushed(km::kFlushWrites, km::kStWriter) &&  // the results are there
            core.flushed(km::kFlushAtomics, km::kStWriter)
        );
    }

}  // namespace nn

#endif
