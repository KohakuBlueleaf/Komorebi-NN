// Mover A's part of a normalisation of rows, and reads of dense storages.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/write.hpp"
#include "../common/place.h"
#include "row_norm.h"

namespace nn {

    // The hardware counts at most 255 reads under way of a transaction id: at 256 it
    // says that all have landed. This counts those asked of one, and lets them land
    // before they are more.
    struct ReadsOf {
        uint32_t id, asked = 0;

        void take(uint32_t count) {
            asked += count;
            if (asked > 255) {
                noc_async_read_barrier_with_trid(id, noc_index);
                asked = count;
            }
        }
    };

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
        // transaction ids: a batch is 8 reads at most; the pages of weight and bias are
        // 22 of the widest row that fits, 11,040 columns
        static constexpr uint32_t kTags = 8, kValuesTag = 9;

    public:
        RowReader(
            Core& core,
            const RowNorm& p,
            uint32_t arena,
            uint32_t work,
            uint32_t drained,
            uint32_t freed,
            const Band& rows
        ) :
            core_(core),
            p_(p),
            arena_(arena),
            work_(work),
            drained_(drained),
            freed_(freed),
            own_(rows),
            batches_(p.batches()),
            writes_(p.writes()) {
            core.produce(work);
            core.consume(freed);
            core.consume(drained);
            depth_ = get_local_cb_interface(work).fifo_num_pages;
        }

        bool run() {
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
                write_slot(
                    *reinterpret_cast<const Slot*>(*l1_words(get_read_ptr(drained_)))
                );
                cb_pop_front(drained_, 1);
                ++written_;
            }
            if (given_ == own_.count * batches_) {
                if (!ended_ && unread(work_) != depth_) {
                    push(kEnd);
                    ended_ = true;
                }
                return ended_ && written_ == rows_ * writes_;
            }
            give_landed();
            if (begun_ == rows_ * batches_) {
                if (rows_ != 0 && !values_) {
                    read_affine();
                }
                if (rows_ < own_.count && rows_ - written_ / writes_ < p_.held) {
                    begin_row();
                }
            } else if (begun_ - given_ < p_.ahead) {
                begin_batch();
            }
            return false;
        }

        void begin_row() {
            const uint32_t seat = rows_ % p_.held;
            *row_at(seat) = {
                arena_ + p_.at_rows + seat * p_.row_bytes(), own_.first + rows_, seat, 0
            };
            ++rows_;
        }

        // Where a core is about to read a piece of x.
        void begin_batch() {
            const NormRow& row = *row_at((rows_ - 1) % p_.held);
            const uint32_t i = begun_ - (rows_ - 1) * batches_;
            const uint32_t bytes = p_.page_bytes();
            const Band tiles = p_.batch(row.row, i);
            NN_EVENT(kBegun, begun_);
            noc_async_read_set_trid(tag(begun_));
            const uint32_t page = p_.x_page + row.row * p_.wide;
            for (uint32_t t = tiles.first; t < tiles.first + tiles.count; ++t) {
                read_page(p_.x, page + t, bytes, row.data + t * bytes, bytes);
                if (p_.flags & kPaired) {
                    const uint32_t to = row.data + (p_.wide + t) * bytes;
                    const uint32_t from = p_.with_page + row.row * p_.wide + t;
                    read_page(p_.with, from, bytes, to, bytes);
                }
            }
            ++begun_;
        }

        // The weight and the bias, behind the first row: only y needs them.
        void read_affine() {
            values_ = true;
            noc_async_read_set_trid(kValuesTag);
            for (uint32_t which = 0; which < 2; ++which) {
                if (!(p_.flags & (which == 0 ? kWeighted : kBiased))) {
                    continue;
                }
                const uint32_t shift = (
                    item_shift(which == 0 ? p_.weight_type : p_.bias_type)
                );
                const uint32_t to = (
                    arena_ + p_.at_affine + which * p_.affine_pages() * 4096
                );
                const uint32_t page = kPageItems << shift;
                for (uint32_t i = 0; i < p_.affine_pages(); ++i) {
                    const uint32_t rest = ((p_.width << shift) + 63 & ~63u) - i * page;
                    read_page(
                        which == 0 ? p_.weight : p_.bias,
                        (which == 0 ? p_.weight_page : p_.bias_page) + i,
                        page,
                        to + i * 4096,
                        rest < page ? rest : page
                    );
                }
            }
        }

        void give_landed() {
            if (given_ == begun_ || unread(work_) == depth_ || !flushed(tag(given_))) {
                return;
            }
            const uint32_t of = given_ / batches_;
            const bool ends = given_ + 1 == (of + 1) * batches_;
            if (ends && (!values_ || !flushed(kValuesTag))) {
                return;  // y comes next
            }
            NormRow* const row = row_at(of % p_.held);
            if (ends) {
                row->helped = of + 1 == own_.count;
                invalidate_l1_cache();
            }
            NN_EVENT(kLanded, given_);
            push(reinterpret_cast<uint32_t>(row));
            ++given_;
        }

        // Starts to read `count` bytes of a page of `bytes`: one place for all, for the
        // address and the command are long.
        __attribute__((noinline)) static void read_page(
            uint32_t address, uint32_t page, uint32_t bytes, uint32_t to, uint32_t count
        ) {
            noc_async_read_one_packet(page_noc(address, page, bytes, 0), to, count);
        }

        // A word to compute, where there is room for it.
        void push(uint32_t word) {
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
        const Band own_;                   // rows
        const uint32_t batches_, writes_;  // of a row
        bool values_ = false, ended_ = false;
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
        uint32_t size
    ) {
        NN_PART();
        if (block.bytes != sizeof(RowNorm)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(RowNorm) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        const RowNorm& p = *reinterpret_cast<const RowNorm*>(arena);
        if (!give(core, work, arena)) {
            return false;
        }
        const Band rows = dealt(p.rows, rank, size);
        return RowReader<Core>(core, p, arena, work, drained, freed, rows).run();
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
