// The two movers of an attention: mover A brings each turn's queries, mover B casts the
// blocks of keys and values and writes the result.
#pragma once

#include <stdint.h>

#include "../contract/movers.hpp"
#include "attention.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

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

    // Reads the queries of each turn into the next free slot.
    template <typename Core>
    class Queries {
    public:
        Queries(
            Core& core,
            const Attention& p,
            const AttentionSeat& here,
            uint32_t arena,
            uint32_t ready
        ) :
            p_(p),
            arena_(arena),
            ready_(ready),
            turns_(p, here),
            total_(turns_of(p, here)) {
            core.produce(ready);
        }

        bool done() const {
            return given_ == total_;
        }

        void clear() {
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
                const uint32_t slot = given_ % p_.slots_q * p_.block_rows * p_.head;
                noc_async_read_set_trid(tag);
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
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, tag)) {
                return false;
            }
            const uint32_t slot = given_ % p_.slots_q * p_.block_rows * p_.head;
            for (uint32_t i = 1; p_.rest_head != 0 && i <= turns_.count; ++i) {
                const uint32_t last = slot + i * p_.head - 1;
                clear_tile(arena_ + p_.at_q + last * kBf16Tile, 1, p_.rest_head, false);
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
        const Attention& p_;
        const uint32_t arena_, ready_;
        Turns turns_;
        const uint32_t total_;
        uint32_t given_ = 0, at_ = 0;
        bool reading_ = false;
    };

    // Reads blocks of keys and values, a Maker's fill.
    class KeyBlocks {
    public:
        static constexpr bool kPages = true;

        KeyBlocks(const Attention& p, const AttentionSeat& here) :
            p_(p), turns_(p, here) {
        }

        uint32_t begin(uint32_t number, uint32_t to, uint32_t place) {
            const uint32_t turn = number / p_.blocks;
            for (; turned_ <= turn; ++turned_) {
                turns_.next();
            }
            place_ = place;
            to_[place] = to;
            keys_[place] = key_block(p_, number - turn * p_.blocks);
            at_ = 0;
            return block_tiles(p_, keys_[place].count) * kBf16Tile;
        }

        bool issue() {
            const Band& keys = keys_[place_];
            const uint32_t of_k = keys.count * p_.head;
            const uint32_t tiles = block_tiles(p_, keys.count);
            noc_async_read_set_trid(kTagB + place_);
            for (uint32_t i = 0; i < 8 && at_ < tiles; ++i, ++at_) {
                const bool value = at_ >= of_k;
                const Pages& from = value ? p_.v : p_.k;
                const uint32_t n = value ? at_ - of_k : at_;
                const uint32_t wide = value ? p_.value : keys.count;
                const uint32_t line = n / wide, in = n - line * wide;
                const uint32_t key = keys.first + (value ? line : in);
                const uint32_t page = (
                    batch_page(from, turns_.run) +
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

        const Attention& p_;
        Turns turns_;
        Band keys_[kMostSlots] = {};
        uint32_t to_[kMostSlots] = {};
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
        return {
            here.strip,
            {1, {here.strip.count}},
            here.strip.first * p.grid_x + here.x,
            p.grid_x,
            arena + p.at_k,
            p.slots_k,
            block_tiles(p, p.block_keys) * kBf16Tile,
            arena + p.at_stage,
            p.stages,
            p.lanes,
            cells
        };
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
            fill_tile(arena + p.at_mask, p.rest == 0 ? 0 : 0xF149F149, p.rest);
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
        Queries<Core> queries(core, p, here, arena, ready);
        KeyBlocks blocks(p, here);
        Maker<Core, KeyBlocks> maker(core, route, blocks, 1, total, p.slots_k);
        return (
            run_all(core, queries, maker) &&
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
        Receiver<Core> keys(core, route, total, ready);
        KeyBlocks blocks(p, here);
        Maker<Core, KeyBlocks> maker(core, route, blocks, 0, total, p.slots_k);
        Attended<Core> results(core, p, here, arena, made);
        return (
            run_all(core, keys, results, maker) &&
            core.flushed(km::kFlushAtomics, km::kStWriter)
        );
    }

}  // namespace nn

#endif
