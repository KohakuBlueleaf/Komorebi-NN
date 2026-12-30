// Mover A's part of a normalisation of rows, and reads of dense storages.
#pragma once

#include <stdint.h>

#include "../common/reads.hpp"
#include "../common/team.hpp"
#include "../common/tokens.hpp"
#include "../common/write.hpp"
#include "../contract/cells.hpp"
#include "row_norm.h"

namespace nn {

    // `count` pages of a dense storage from page `first` on.
    inline void read_dense(
        uint32_t address, uint32_t first, uint32_t count, uint8_t type, uint32_t to
    ) {
        const uint32_t bytes = kPageItems << item_shift(type);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read(
                page_noc(address, first + i, bytes, 0), to + i * bytes, bytes
            );
        }
    }

    // Mover A's part of a normalisation of rows: a core's own, as common/place.h deals
    // them. A row's tiles go to compute as they land.
    template <typename Core>
    class RowReader {
        // transaction ids: a batch is 8 reads at most; the values of the rows held are
        // 3 x 2 x 12 pages, each in two parts, where rows as wide as fit have their own
        static constexpr uint32_t kTags = 8, kValuesTag = 9;

    public:
        RowReader(
            Core& core,
            const RowNorm& p,
            uint32_t arena,
            uint32_t work,
            uint32_t drained,
            uint32_t freed,
            uint32_t cells,
            uint32_t rank,
            uint32_t size
        ) :
            core_(core),
            p_(p),
            arena_(arena),
            work_(work),
            drained_(drained),
            freed_(freed),
            cell_(cell_at(cells, kTeams)),
            first_(rank - p.member),
            own_(p.rows_of(rank, size)),
            batches_(p.batches()),
            writes_(p.writes()),
            apart_(p.tells_values()) {
            core.produce(work);
            core.consume(freed);
            core.consume(drained);
            depth_ = get_local_cb_interface(work).fifo_num_pages;
            shares_ = p.parts > 1 && own_.count != 0;
        }

        bool run() {
            if (own_.count != 0) {  // before the wait is set up, which takes a while
                begin_row();
                begin_batch();
                if (begun_ == batches_) {
                    read_values();
                }
            }
            if (!give(core_, work_, arena_)) {  // compute begins
                return false;
            }
            const bool done = core_.wait([&] {
                return step();
            });
            noc_async_read_set_trid(0);
            return done && core_.flushed(km::kFlushSent, km::kStReader);
        }

    private:
        // Whether all rows are read and written: one wait for all, for each is long.
        bool step() {
            while (unread(freed_) != 0) {
                cb_pop_front(freed_, 1);
                ++written_;
            }
            if (unread(drained_) != 0) {  // a part of the last row that is this mover's
                invalidate_l1_cache();
                const uint32_t word = *l1_words(get_read_ptr(drained_));
                if (word == kShare) {
                    share();
                } else {
                    write_slot(*reinterpret_cast<const Slot*>(word));
                    ++written_;
                }
                cb_pop_front(drained_, 1);
            }
            if (owes_) {
                read_values();
                if (unread(work_) != depth_ && valued((given_ - 1) / batches_)) {
                    push(kTold);
                    owes_ = false;
                }
                return false;
            }
            if (given_ == own_.count * batches_) {
                if (shares_) {
                    if (
                        unread(work_) != depth_ && valued(0) &&
                        heard_all(cell_, p_.parts, 31)
                    ) {
                        *l1_words(cell_) = 0;
                        push(kTold);
                        shares_ = false;
                    }
                    read_values();
                    return false;
                }
                if (!ended_ && unread(work_) != depth_) {
                    push(kEnd);
                    ended_ = true;
                }
                return ended_ && written_ == rows_ * writes_;
            }
            give_landed();
            if (begun_ == rows_ * batches_) {
                read_values();
                if (rows_ < own_.count && rows_ - written_ / writes_ < p_.held) {
                    begin_row();
                }
            } else if (begun_ - given_ < p_.ahead) {
                begin_batch();
            }
            return false;
        }

        // The core's part to all that have tiles of its row, itself the last.
        void share() {
            const uint32_t at = arena_ + p_.at_sums;
            const uint32_t place = at + 4096 + p_.member * kRowPartBytes;
            const auto each = [&](auto one) {
                for (uint32_t i = 0, to = p_.member; i < p_.parts; ++i) {
                    to = to + 1 == p_.parts ? 0 : to + 1;
                    one(first_ + to);
                }
            };
            each([&](uint32_t to) {
                noc_async_write(at, core_.core_noc(to, place), kRowPartBytes);
            });
            (void)wake_when_sent(core_, km::kStReader, [&] {
                each([&](uint32_t to) {
                    tell_part(core_, to, cell_, p_.member);
                });
            });
        }

        __attribute__((noinline)) void begin_row() {
            const uint32_t seat = rows_ % p_.held;
            *row_at(seat) = {
                arena_ + p_.at_rows + seat * p_.row_bytes(), own_.first + rows_, seat, 0
            };
            ++rows_;
        }

        // Tile `t` of a row of x whose first is page `page`, to `to`; of a dense row
        // the 32 elements: DRAM gives 64 bytes at least, in bf16 those of both upper
        // faces.
        void read_tile(uint32_t page, uint32_t t, uint32_t to) {
            const uint32_t bytes = p_.page_bytes();
            if (!p_.dense) {
                read_page(p_.x, page + t, bytes, to, bytes);
                return;
            }
            const uint32_t at = page + t * 32, first = at / kPageItems;
            const uint32_t in = at % kPageItems << item_shift(p_.type);
            read_page(p_.x, first, bytes, to, 64, in);
            if (p_.type != kBf16) {
                read_page(p_.x, first, bytes, to + bytes / 4, 64, in + 64);
            }
        }

        // The elements that `read_tile` left behind those of the first face, to the
        // second one.
        static void part_tile(uint32_t at) {
            volatile uint32_t* const from = l1_words(at + 32);
            volatile uint32_t* const to = from + (512 - 32) / 4;
            for (uint32_t i = 0; i < 8; ++i) {
                to[i] = from[i];
            }
            (void)to[7];  // they are there before the token
        }

        void part_batch(const NormRow& row, uint32_t i) {
            if (!p_.dense || p_.type != kBf16) {
                return;
            }
            invalidate_l1_cache();
            const Band tiles = p_.batch(row.row, i);
            for (uint32_t t = 0; t < tiles.count; ++t) {
                part_tile(row.data + (tiles.first - p_.begin + t) * 2048);
            }
            if (i == 0 && p_.shares_pivot()) {
                part_tile(arena_ + p_.at_pivot);
            }
        }

        // Where a core is about to read a piece of x.
        __attribute__((noinline)) void begin_batch() {
            const NormRow& row = *row_at((rows_ - 1) % p_.held);
            const uint32_t i = begun_ - (rows_ - 1) * batches_;
            const uint32_t bytes = p_.page_bytes();
            const Band tiles = p_.batch(row.row, i);
            NN_EVENT(kBegun, begun_);
            noc_async_read_set_trid(tag(begun_));
            const uint32_t page = p_.x_page + row.row * p_.wide;
            for (uint32_t t = tiles.first; t < tiles.first + tiles.count; ++t) {
                read_tile(page, t, row.data + (t - p_.begin) * bytes);
                if (p_.flags & kPaired) {
                    const uint32_t to = row.data + (p_.wide + t) * bytes;
                    const uint32_t from = p_.with_page + row.row * p_.wide + t;
                    read_page(p_.with, from, bytes, to, bytes);
                }
            }
            if (i == 0 && p_.shares_pivot()) {
                read_tile(page, p_.pivot_tile(row.row), arena_ + p_.at_pivot);
            }
            noc_async_read_set_trid(0);  // only then is the id's count whole (ReadRoom)
            ++begun_;
        }

        __attribute__((noinline)) void read_values() {
            if (valued_ < (p_.each != 0 ? rows_ : rows_ != 0)) {
                read_affine();
            }
        }

        // The weight's and the bias' values for the next row that has its own, or for
        // all, behind that row's tiles: only y needs them.
        void read_affine() {
            const uint32_t seat = valued_ % p_.held, row = own_.first + valued_;
            const uint32_t to = arena_ + p_.affine_at(seat);
            const uint32_t line = p_.each != 0 ? row / p_.each : 0;
            ++valued_;
            noc_async_read_set_trid(kValuesTag);
            if (p_.flags & kWeighted) {
                const uint32_t first = p_.weight_first + line * p_.weight_step;
                read_line(p_.weight, first, p_.weight_type, to);
            }
            if (p_.flags & kBiased) {
                const uint32_t first = p_.bias_first + line * p_.bias_step;
                read_line(p_.bias, first, p_.bias_type, to + p_.affine_pages() * 4096);
            }
            noc_async_read_set_trid(0);
        }

        // The core's columns of the row's values, which stand from element `first` of a
        // dense storage on, a multiple of 32 as DRAM gives them, in pages whose first
        // is the row's first column.
        void read_line(uint32_t address, uint32_t first, uint8_t type, uint32_t to) {
            const uint32_t shift = item_shift(type);
            const uint32_t end = p_.begin * 32 + p_.columns();
            for (uint32_t at = p_.begin * 32, n; at < end; at += n) {
                const uint32_t in = at % kPageItems, from = (first + at) % kPageItems;
                n = kPageItems - (in > from ? in : from);
                n = n < end - at ? n : end - at;
                read_page(
                    address,
                    (first + at) / kPageItems,
                    kPageItems << shift,
                    to + at / kPageItems * 4096 + (in << shift),
                    (n << shift) + 63 & ~63u,
                    from << shift
                );
            }
        }

        // Whether the weight's and the bias' values for row `of` are here.
        bool valued(uint32_t of) {
            return valued_ > (p_.each != 0 ? of : 0) && flushed(kValuesTag);
        }

        void give_landed() {
            if (given_ == begun_ || unread(work_) == depth_ || !flushed(tag(given_))) {
                return;
            }
            const uint32_t of = given_ / batches_;
            const bool ends = given_ + 1 == (of + 1) * batches_;
            if (ends && !shares_ && !apart_ && !valued(of)) {
                return;  // y comes next
            }
            NormRow* const row = row_at(of % p_.held);
            part_batch(*row, given_ - of * batches_);
            if (ends) {
                row->helped = of + 1 == own_.count;
                invalidate_l1_cache();
            }
            NN_EVENT(kLanded, given_);
            push(reinterpret_cast<uint32_t>(row));
            owes_ = apart_;
            ++given_;
        }

        // Starts to read `count` bytes of a page of `bytes`: one place for all, for the
        // address and the command are long.
        __attribute__((noinline)) static void read_page(
            uint32_t address,
            uint32_t page,
            uint32_t bytes,
            uint32_t to,
            uint32_t count,
            uint32_t offset = 0
        ) {
            noc_async_read_one_packet(
                page_noc(address, page, bytes, offset), to, count
            );
        }

        // A word to compute, where there is room for it.
        __attribute__((noinline)) void push(uint32_t word) {
            *l1_words(get_write_ptr(work_)) = word;
            invalidate_l1_cache();
            cb_push_back(work_, 1);
        }

        NormRow* row_at(uint32_t seat) const {
            return reinterpret_cast<NormRow*>(arena_ + kNormRowsAt) + seat;
        }

        static uint32_t tag(uint32_t number) {
            return 1 + number % kTags;
        }

        static bool flushed(uint32_t id) {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
        }

        Core& core_;
        const RowNorm& p_;
        const uint32_t arena_, work_, drained_, freed_;
        const uint32_t cell_, first_;      // the others' word; the row's first core
        const Band own_;                   // rows
        const uint32_t batches_, writes_;  // of a row
        const bool apart_;                 // compute is told of a row's values apart
        bool owes_ = false;                // and that is still to be done
        bool ended_ = false;
        bool shares_;          // its sums are still to be joined with others'
        uint32_t valued_ = 0;  // rows whose values are asked for, or 1
        uint32_t depth_;
        uint32_t rows_ = 0;               // begun
        uint32_t begun_ = 0, given_ = 0;  // batches
        uint32_t written_ = 0;            // slots
    };

    template <typename Core>
    __attribute__((noinline)) bool read_rows(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank,
        uint32_t size,
        uint32_t cells = 0
    ) {
        NN_PART();
        if (block.bytes != sizeof(RowNorm)) {
            return false;
        }
        copy_block(block.words, sizeof(RowNorm), arena);
        RowNorm& p = *reinterpret_cast<RowNorm*>(arena);
        if (p.parts > 1) {
            p.member = rank % p.parts;
            const Band tiles = p.tiles_of(p.member);
            p.begin = tiles.first;
            p.end = tiles.first + tiles.count;
            if (p.member != 0) {
                p.flags &= ~(kKeepMean | kKeepRstd);  // the first writes them
            }
        }
        return (
            RowReader<Core>(core, p, arena, work, drained, freed, cells, rank, size)
                .run()
        );
    }

    // Starts to read `count` fp32 of a dense storage from element `first` on; returns
    // where the first one will be: DRAM is read by 64 bytes from a multiple of 64.
    inline uint32_t read_values(
        uint32_t address, uint32_t first, uint32_t count, uint32_t to
    ) {
        uint32_t at = first * 4 & ~63u;
        const uint32_t found = to + (first * 4 - at), end = (first + count) * 4;
        while (at < end) {
            const uint32_t page = at / 4096, in = at % 4096;
            uint32_t bytes = (end - at + 63) & ~63u;
            bytes = bytes < 4096 - in ? bytes : 4096 - in;
            noc_async_read(page_noc(address, page, 4096, in), to, bytes);
            at += bytes;
            to += bytes;
        }
        return found;
    }

}  // namespace nn
