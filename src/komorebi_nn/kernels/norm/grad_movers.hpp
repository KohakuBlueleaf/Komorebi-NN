// Mover A's part of a normalisation's gradients: the weight once, then each tile row of
// x and g with its statistics.
#pragma once

#include <stdint.h>

#include "../common/place.h"
#include "../common/tokens.hpp"
#include "../common/write.hpp"
#include "read.hpp"
#include "row_grad.h"
#include "sums.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // A core's rows, as common/place.h deals them. A pair of tile columns goes to
    // compute, x's tiles and g's together, as they land.
    template <typename Core>
    class GradReader {
        // transaction ids: a pair of tile columns is 4 reads; the weight's pages, 6 at
        // most, and two a statistic of each row held are 18
        static constexpr uint32_t kTags = 8, kValuesTag = 9;

    public:
        GradReader(
            Core& core,
            const RowGrad& p,
            uint32_t arena,
            uint32_t work,
            uint32_t freed,
            const Band& rows,
            uint32_t rank
        ) :
            core_(core),
            p_(p),
            arena_(arena),
            work_(work),
            freed_(freed),
            own_(rows),
            pairs_(p.pairs()),
            writes_(p.writes()),
            start_(rank % p.pairs()) {
            core.produce(work);
            core.consume(freed);
            depth_ = get_local_cb_interface(work).fifo_num_pages;
        }

        bool run() {
            const bool done = NN_TIMED(kReads, core_.wait([&] {
                return step();
            }));
            noc_async_read_set_trid(0);
            return done;
        }

    private:
        // Whether all rows are read, and their dx written.
        bool step() {
            while (unread(freed_) != 0) {
                cb_pop_front(freed_, 1);
                ++written_;
            }
            if (given_ == own_.count * pairs_) {
                if (!ended_ && unread(work_) != depth_) {
                    push(kEnd);
                    ended_ = true;
                }
                return ended_ && written_ == rows_ * writes_;
            }
            give_landed();
            if (begun_ == rows_ * pairs_) {
                if (rows_ < own_.count && rows_ - written_ / writes_ < p_.held) {
                    begin_row();
                }
            } else if (begun_ - given_ < p_.ahead) {
                begin_pair();
            }
            return false;
        }

        // A row's place, and its statistics' reads; before the first the weight's.
        void begin_row() {
            const uint32_t seat = rows_ % p_.held, row = own_.first + rows_;
            const uint32_t lines = p_.lines_of(row);
            const uint32_t matrix = row / p_.high, tr = row - matrix * p_.high;
            const uint32_t x = (
                arena_ + p_.at_rows + seat * 2 * p_.wide * p_.page_bytes()
            );
            const uint32_t space = arena_ + p_.at_lines + seat * 2 * kGradLineBytes;
            noc_async_read_set_trid(kValuesTag);
            if (rows_ == 0 && p_.flags & kGradWeighted) {
                read_dense(
                    p_.weight,
                    p_.weight_page,
                    p_.weight_pages(),
                    p_.weight_type,
                    arena_ + p_.at_weight
                );
            }
            rstd_[seat] = (
                read_values(
                    p_.rstd, p_.rstd_first + matrix * p_.rstd_step + tr * 32, lines, space
                )
            );
            mean_[seat] = 0;
            if (p_.flags & kGradCentred) {
                mean_[seat] = (
                    read_values(
                        p_.mean,
                        p_.mean_first + matrix * p_.mean_step + tr * 32,
                        lines,
                        space + kGradLineBytes
                    )
                );
            }
            noc_async_read_set_trid(0);  // only then is the id's count whole (ReadRoom)
            *piece_at(seat) = {
                x + p_.wide * p_.page_bytes(),
                x,
                x,
                arena_ + p_.at_state + seat * kStateBytes,
                row,
                seat,
                lines,
                rows_ == 0,
                rows_ + 1 == own_.count,
                // the last row's whole sums leave the registers a page at a time
                rows_ + 1 == own_.count && pairs_ > 16 ? 0 : start_
            };
            ++rows_;
        }

        void begin_pair() {
            const GradPiece& piece = *piece_at((rows_ - 1) % p_.held);
            const uint32_t i = begun_ - (rows_ - 1) * pairs_;
            const uint32_t first = pair_of(p_, piece.start, i) * 2;
            const uint32_t bytes = p_.page_bytes(), used = p_.used_bytes(piece.lines);
            NN_EVENT(kBegun, begun_);
            noc_async_read_set_trid(tag(begun_));
            for (uint32_t t = first; t < first + 2 && t < p_.wide; ++t) {
                const uint32_t page = piece.row * p_.wide + t;
                read_page(p_.x, p_.x_page + page, piece.x + t * bytes, used);
                read_page(p_.g, p_.g_page + page, piece.g + t * bytes, used);
            }
            noc_async_read_set_trid(0);
            ++begun_;
        }

        void give_landed() {
            if (given_ == begun_ || unread(work_) == depth_ || !flushed(tag(given_))) {
                return;
            }
            const uint32_t of = given_ / pairs_, seat = of % p_.held;
            if (given_ == of * pairs_) {
                if (!flushed(kValuesTag)) {
                    return;
                }
                lay_state(*piece_at(seat));
            }
            NN_EVENT(kLanded, given_);
            push(reinterpret_cast<uint32_t>(piece_at(seat)));
            ++given_;
        }

        // A row's statistics where compute takes them. A band's rows past the last are
        // 0: math adds up whole bands.
        void lay_state(const GradPiece& piece) {
            invalidate_l1_cache();
            const uint32_t mean = mean_[piece.seat], rstd = rstd_[piece.seat];
            for (uint32_t i = 0; i < ((piece.lines + 3) & ~3u); ++i) {
                volatile tt_l1_ptr uint32_t*
                    to = (l1_words(piece.state) + (i >> 4) * 512 + (i & 15) * 16);
                to[0] = mean == 0 || i >= piece.lines ? 0 : l1_words(mean)[i];
                to[1] = i >= piece.lines ? 0 : l1_words(rstd)[i];
            }
        }

        // Starts to read the first `count` bytes of a page.
        __attribute__((noinline)) void read_page(
            uint32_t address, uint32_t page, uint32_t to, uint32_t count
        ) const {
            noc_async_read_one_packet(
                page_noc(address, page, p_.page_bytes(), 0), to, count
            );
        }

        // A word to compute, where there is room for it.
        void push(uint32_t word) {
            *l1_words(get_write_ptr(work_)) = word;
            invalidate_l1_cache();
            cb_push_back(work_, 1);
        }

        GradPiece* piece_at(uint32_t seat) const {
            return reinterpret_cast<GradPiece*>(arena_ + kGradPiecesAt) + seat;
        }

        static uint32_t tag(uint32_t number) {
            return 1 + number % kTags;
        }

        static bool flushed(uint32_t id) {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
        }

        Core& core_;
        const RowGrad& p_;
        const uint32_t arena_, work_, freed_;
        const Band own_;                         // rows
        const uint32_t pairs_, writes_, start_;  // of a row
        bool ended_ = false;
        uint32_t depth_;
        uint32_t rows_ = 0;               // begun
        uint32_t begun_ = 0, given_ = 0;  // pairs
        uint32_t written_ = 0;            // slots
        uint32_t mean_[kMostPieces], rstd_[kMostPieces];
    };

    template <typename Core>
    __attribute__((noinline)) bool read_gradients(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        if (block.bytes != sizeof(RowGrad)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(RowGrad) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        const RowGrad& p = *reinterpret_cast<const RowGrad*>(arena);
        if (!give(core, work, arena)) {
            return false;
        }
        const Band rows = dealt(p.rows, rank, size);
        return GradReader<Core>(core, p, arena, work, freed, rows, rank).run();
    }

    // Mover B's part: dx's pages as they are made, and the core's sums to its line as
    // soon as they are whole; then the sums that other cores sent.
    template <typename Core>
    __attribute__((noinline)) bool write_gradients(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t cells,
        uint32_t done,
        uint32_t freed,
        uint32_t came
    ) {
        NN_PART();
        if (block.bytes != sizeof(RowGrad)) {
            return false;
        }
        const Sums sums = (
            reinterpret_cast<const RowGrad*>(reinterpret_cast<uint32_t>(block.words))
                ->sums
        );
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return (
                    sums.cores == 0 || join_sums(core, sums, arena, cells, done, came)
                );
            }
            if (at == kSumsWhole) {
                if (!send_line(core, sums, arena, cells)) {
                    return false;
                }
                continue;
            }
            write_slot(*reinterpret_cast<const Slot*>(at));
            if (
                !NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter)) ||
                !give(core, freed, 1)
            ) {
                return false;
            }
        }
    }

}  // namespace nn

#endif
