// What the movers of both ways of an attention's gradients do: tiles of a head's rows
// read into a slot, and what compute's words come with.
#pragma once

#include <stdint.h>

#include "../contract/movers.hpp"
#include "movers.hpp"
#include "pairs.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    inline uint32_t head_page(
        const HeadPages& of, uint32_t run, uint32_t row, uint32_t column
    ) {
        return (
            batch_page(of, run) + static_cast<int32_t>(row) * of.row +
            static_cast<int32_t>(column) * of.column
        );
    }

    inline void write_head_tile(
        const HeadPages& to, uint32_t run, uint32_t row, uint32_t column, uint32_t from
    ) {
        const uint32_t bytes = tile_bytes(to.type);
        noc_async_write(
            from, page_noc(to.address, head_page(to, run, row, column), bytes, 0), bytes
        );
    }

    // Writes some more of D's tiles of a block of pairs, from the `at`-th on; false:
    // all are on their way.
    template <typename Shape>
    inline bool write_scores(
        const Shape& p,
        uint32_t arena,
        uint32_t run,
        const HeadLines& rows,
        const HeadLines& keys,
        uint32_t& at
    ) {
        const uint32_t all = rows.count * keys.count;
        for (uint32_t i = 0; i < 8 && at < all; ++i, ++at) {
            const uint32_t row = at / keys.count, key = at - row * keys.count;
            write_head_tile(
                p.scores,
                run,
                rows.at(row),
                keys.at(key),
                arena + p.at_d + at * kBf16Tile
            );
        }
        return at < all;
    }

    // Reads some tile rows of a head of up to four operands, [row][column] of one
    // behind those of another; the bf16 ones come first.
    class HeadRows {
    public:
        struct Part {
            const HeadPages* pages;
            uint32_t wide;  // tiles
            uint32_t rest;  // columns of the last one; 0: all 32
        };

        void begin(uint32_t run, const HeadLines& lines, uint32_t to) {
            run_ = run;
            lines_ = lines;
            next_ = to;
            part_ = row_ = column_ = 0;
        }

        void add(const HeadPages& pages, uint32_t wide, uint32_t rest) {
            parts_[count_++] = {&pages, wide, rest};
        }

        uint32_t bytes(uint32_t lines) const {
            uint32_t sum = 0;
            for (uint32_t i = 0; i < count_; ++i) {
                sum += parts_[i].wide * tile_bytes(parts_[i].pages->type);
            }
            return lines * sum;
        }

        // Asks for some more tiles, where the id has room; false: all are asked for.
        bool issue(uint32_t tag) {
            if (lines_.count == 0 || part_ == count_) {
                return false;
            }
            if (!has_room(tag)) {
                return true;
            }
            noc_async_read_set_trid(tag);
            for (uint32_t i = 0; i < 8 && part_ != count_; ++i) {
                const Part& part = parts_[part_];
                const HeadPages& from = *part.pages;
                const uint32_t each = tile_bytes(from.type);
                const uint32_t page = head_page(from, run_, lines_.at(row_), column_);
                noc_async_read_one_packet(
                    page_noc(from.address, page, each, 0), next_, each
                );
                next_ += each;
                if (++column_ == part.wide) {
                    column_ = 0;
                    if (++row_ == lines_.count) {
                        row_ = 0;
                        ++part_;
                    }
                }
            }
            noc_async_read_set_trid(0);
            return part_ != count_;
        }

        // Of the rows `lines` that lie at `at`: zeroes the bf16 operands' columns past
        // the last, and their rows from `rest` on (0: none) of tile row `last`.
        void finish(
            const HeadLines& lines, uint32_t at, uint32_t last, uint32_t rest
        ) const {
            for (uint32_t i = 0; i < count_; ++i) {
                const Part& part = parts_[i];
                if (part.pages->type != kBf16) {
                    return;
                }
                for (uint32_t row = 0; row < lines.count; ++row) {
                    if (part.rest != 0) {
                        const uint32_t tile = at + (part.wide - 1) * kBf16Tile;
                        clear_tile(tile, 1, part.rest, false);
                    }
                    const bool ends = rest != 0 && lines.at(row) == last;
                    for (uint32_t j = 0; ends && j < part.wide; ++j) {
                        clear_tile(at + j * kBf16Tile, 1, rest, true);
                    }
                    at += part.wide * kBf16Tile;
                }
            }
        }

    private:
        Part parts_[4] = {};
        uint32_t count_ = 0;
        HeadLines lines_{};
        uint32_t run_ = 0, next_ = 0;
        uint32_t part_ = 0, row_ = 0, column_ = 0;
    };

    // Reads the queries' rows of each turn into the next free slot: q, g and out, and
    // the logarithms, laid in the first column of a tile.
    template <typename Core, typename Shape, typename Turn>
    class QueryRows {
    public:
        QueryRows(
            Core& core,
            const Shape& p,
            const Turn& turns,
            uint32_t arena,
            uint32_t ready
        ) :
            p_(p), arena_(arena), ready_(ready), turns_(turns) {
            core.produce(ready);
            rows_.add(p.q, p.head, p.rest_head);
            rows_.add(p.g, p.value, p.rest_value);
            rows_.add(p.out, p.value, p.rest_value);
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
                if (unread(ready_) == p_.slots_held) {
                    return false;
                }
                reading_ = true;
                rows_.begin(turns_.run, turns_.lines(), place());
                read_lines();
                asks_ = true;
            }
            if (asks_) {
                asks_ = rows_.issue(kTagA);
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagA)) {
                return false;
            }
            invalidate_l1_cache();
            rows_.finish(turns_.lines(), place(), p_.rows - 1, p_.rest_rows);
            lay_lines();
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
        uint32_t slot() const {
            return given_ % p_.slots_held * p_.block_rows;
        }

        uint32_t place() const {
            return arena_ + p_.at_held + rows_.bytes(slot());
        }

        // The logarithms of tile row i of the turn: the first's element in the storage.
        uint32_t element(uint32_t i) const {
            return p_.lse_first + turns_.run * p_.lse_step + turns_.lines().at(i) * 32;
        }

        // Where they come to: as far from a multiple of 64 as they lie in their page.
        uint32_t line(uint32_t i) const {
            const uint32_t at = p_.at_lines + (slot() + i) * 2 * kLineBytes;
            return arena_ + at + (element(i) * 4 & 63);
        }

        // Rows of tile row i of the turn that exist.
        uint32_t many(uint32_t i) const {
            const bool last = turns_.lines().at(i) + 1 == p_.rows;
            return last && p_.rest_rows != 0 ? p_.rest_rows : 32;
        }

        // At most a turn's 8 rows, each in two pages at most: they have room.
        void read_lines() {
            const HeadLines rows = turns_.lines();
            noc_async_read_set_trid(kTagA);
            for (uint32_t i = 0; i < rows.count; ++i) {
                for (uint32_t k = 0; k < many(i);) {
                    const uint32_t at = element(i) + k, in = at % kPageItems;
                    const uint32_t left = many(i) - k, here = kPageItems - in;
                    const uint32_t n = here < left ? here : left;
                    noc_async_read_one_packet(
                        page_noc(p_.lse, at / kPageItems, 4096, in * 4),
                        line(i) + k * 4,
                        n * 4
                    );
                    k += n;
                }
            }
            noc_async_read_set_trid(0);
        }

        // Rows that do not exist weigh 0.
        void lay_lines() {
            const HeadLines rows = turns_.lines();
            for (uint32_t row = 0; row < rows.count; ++row) {
                const uint32_t from = line(row), end = many(row);
                const uint32_t to = arena_ + p_.at_lse + (slot() + row) * kSumBytes;
                for (uint32_t i = 0; i < 32; ++i) {
                    l1_words(to)[(i & 16) * 32 + (i & 15) * 16] = (
                        i < end ? l1_words(from)[i] : 0x7149F2CA  // 1e30
                    );
                }
            }
        }

        const Shape& p_;
        const uint32_t arena_, ready_;
        Turn turns_;
        HeadRows rows_;
        uint32_t given_ = 0;
        bool more_ = false, reading_ = false, asks_ = false;
    };

    // The way of what is cast down a core's strip, blocks of at most `bytes`.
    template <typename Seat>
    inline Route route_cast(
        const PairWork& p,
        const Seat& here,
        uint32_t bytes,
        uint32_t arena,
        uint32_t cells
    ) {
        return (
            whole_chunks(
                here.strip,
                here.x,
                p.grid_x,
                arena + p.at_cast,
                p.slots_cast,
                bytes,
                arena + p.at_stage,
                p.stages,
                p.lanes,
                cells
            )
        );
    }

    // What compute finds in L1 from the start: the tiles that hide a row's last keys,
    // a blank tile of logarithms and `lines` copies of it, a tile of -1; and its words.
    // With a raw mask then the table of what each head from `first_run` on sees.
    template <typename Core, typename Shape>
    inline bool begin_pairs(
        Core& core,
        const Shape& p,
        uint32_t first_run,
        uint32_t runs,
        uint32_t lines,
        uint32_t at,
        uint32_t arena,
        uint32_t words
    ) {
        if (!p.weights.lengths) {
            fill_last_keys(arena + p.at_mask, p.rest_keys, p.weights.causal);
        }
        // -1e30 where a tile of logarithms holds none: their largest is the row's
        for (uint32_t i = 0; i < kSumBytes / 4; ++i) {
            l1_words(arena + p.at_blank)[i] = 0xF149F2CA;
        }
        static_cast<void>(*l1_words(arena + p.at_blank + kSumBytes - 4));
        fill_tile(arena + p.at_blank + kSumBytes, 0xBF80BF80, 0);  // -1
        for (uint32_t i = 0; i < lines; ++i) {
            noc_async_read(
                core.core_noc(core.args().me, arena + p.at_blank),
                arena + p.at_lse + i * kSumBytes,
                kSumBytes
            );
        }
        if (!core.flushed(km::kFlushReads, km::kStReader)) {
            return false;
        }
        if (!give(core, words, at) || !core.wait([&] {
            return unread(words) == 0;
        })) {
            return false;
        }
        if (p.weights.lengths && runs != 0) {
            const auto heads = [&](uint32_t i) {
                return first_run + i;
            };
            Table table(
                rows_of(p.weights), runs, heads, arena + p.at_row, arena + p.at_table
            );
            table.ask();
            table.make();
        }
        return true;
    }

}  // namespace nn

#endif
