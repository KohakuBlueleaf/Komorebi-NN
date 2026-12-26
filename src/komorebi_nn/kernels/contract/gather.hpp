// Makes a's tiles of rows of its storage: the source tile rows a chunk needs are read
// once however many of its taps meet them, and the table's runs copied from them in L1.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/watch.hpp"
#include "pages.hpp"
#include "product.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(NN_HOST_CARD)

namespace nn {

#if !defined(NN_HOST_CARD)
    // Reads from one core or bank write three registers each; its coordinates are told
    // once, and the length where it changes.
    inline void local_reads_begin(uint64_t self) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            ;
        }
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            read_cmd_buf,
            NOC_TARG_ADDR_COORDINATE,
            static_cast<uint32_t>(self >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK
        );
    }

    inline void local_read(
        uint64_t, uint32_t from, uint32_t to, uint32_t bytes, bool told
    ) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            ;
        }
        if (!told) {
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, bytes);
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, to);
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, from);
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        noc_reads_num_issued[noc_index] += 1;
    }
#endif

    // Copies inside this core's L1, by its own NoC interface.
    class L1Copies {
    public:
        L1Copies(uint64_t self, uint32_t tag) : self_(self) {
            noc_async_read_set_trid(tag);
            local_reads_begin(self);
        }

        ~L1Copies() {
            noc_async_read_set_trid(0);
        }

        void copy(uint32_t from, uint32_t to, uint32_t bytes) {
            local_read(self_, from, to, bytes, bytes == told_);
            told_ = bytes;
        }

    private:
        const uint64_t self_;
        uint32_t told_ = 0;  // the length the read's register holds
    };

    class Gather {
    public:
        static constexpr bool kPages = false;
        static constexpr uint32_t kTilesAStep = 4;  // the mover looks up between them
        static constexpr uint32_t kRowsAStep = 4;

        // `self`: the NoC address of this core's L1.
        Gather(
            const Product& p,
            const Seat& here,
            uint32_t arena,
            uint64_t self,
            uint32_t lane
        ) :
            p_(p),
            here_(here),
            table_(arena + p.at_table + lane * p.table_pages * kTablePage),
            raw_(
                arena + p.at_raw + lane * p.raw_rows * p.block_c * tile_bytes(p.a.type)
            ),
            zero_(arena + p.at_zero + lane * kZeroBytes),
            self_(self),
            line_(16u << item_shift(p.a.type)) {
            if (lane >= p.hands) {
                return;  // no hand of the plan: past the zeros the source rows begin
            }
            for (uint32_t at = 0; at < kZeroBytes; at += 4) {
                *l1_words(zero_ + at) = 0;
            }
        }

        uint32_t lines(const Chunk& chunk) const {
            return chunk.block.rows.count;
        }

        uint32_t tile() const {
            return line_ * 64;
        }

        // Begins to make a whole chunk at `to`.
        uint32_t begin(const Chunk& chunk, Band, uint32_t to, uint32_t) {
            to_ = to;
            channels_ = chunk.channels;
            left_ = chunk.block.rows.count * chunk.taps.count;
            run_ = chunk.block.run;
            piece_ = chunk.piece;
            if (chunk.block.row_block == held_) {
                start_rows();
            } else {
                held_ = chunk.block.row_block;
                const uint32_t first = (
                    (here_.row_band * p_.down + held_) * p_.table_pages
                );
                noc_async_read_set_trid(kTagGather);
                for (uint32_t i = 0; i < p_.table_pages; ++i) {
                    noc_async_read_one_packet(
                        page_noc(p_.table, first + i, kTablePage, 0),
                        table_ + i * kTablePage,
                        kTablePage
                    );
                }
                noc_async_read_set_trid(0);
                state_ = kTable;
            }
            return chunk.block.rows.count * chunk.inner() * line_ * 64;
        }

        bool issue() {
            switch (state_) {
                case kTable:
                    if (landed(0)) {
                        invalidate_l1_cache();
                        start_rows();
                    }
                    return true;
                case kRows:
                    for (uint32_t i = 0; i < kRowsAStep && state_ == kRows; ++i) {
                        read_row();
                    }
                    return true;
                case kRowsCome:
                    if (landed(0)) {
                        NN_SINCE(kReads, asked_);
                        state_ = kMake;
                    }
                    return true;
                default:
                    return make_tiles();
            }
        }

        bool landed(uint32_t) const {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagGather);
        }

        void finish(uint32_t) {
        }

    private:
        void start_rows() {
            // The table begins with where each piece's part does.
            rows_at_ = table_ + *l1_words(table_ + piece_ * 4) * 4;
            sources_ = *l1_words(rows_at_);
            rows_at_ += 4;
            runs_ = rows_at_ + sources_ * 4;
            source_ = 0;
            batch_ = batch_page(p_.a, run_);
            state_ = sources_ != 0 ? kRows : kMake;
        }

        // The rows of a group of channels lie in planes of sixteen columns.
        uint32_t plane(uint32_t channel, uint32_t side) const {
            return raw_ + (channel * 2 + side) * p_.raw_rows * 32 * line_;
        }

        void read_row() {
            const uint32_t word = *l1_words(rows_at_ + source_ * 4);
            const uint32_t row = word & ((1u << kRowBits) - 1);
            const uint32_t place = word >> kRowBits;
            const uint32_t face = 16 * line_;
            noc_async_read_set_trid(kTagGather);
            for (uint32_t c = 0; c < channels_.count; ++c) {
                const uint32_t page = (
                    batch_ + static_cast<int32_t>(row) * p_.a.row +
                    static_cast<int32_t>(channels_.first + c) * p_.a.column
                );
                const uint64_t from = page_noc(p_.a.address, page, 4 * face, 0);
                const uint32_t near = plane(c, 0) + place * 2 * face;
                const uint32_t far = plane(c, 1) + place * 2 * face;
                // The other faces are of the same bank and length.
                noc_async_read_one_packet(from, near, face);
                const uint32_t at = static_cast<uint32_t>(from);
                const uint64_t bank = from - at;
                local_read(bank, at + face, far, face, true);
                local_read(bank, at + 2 * face, near + face, face, true);
                local_read(bank, at + 3 * face, far + face, face, true);
            }
            noc_async_read_set_trid(0);
            if (++source_ == sources_) {
                NN_MARK(asked_);
                state_ = kRowsCome;
            }
        }

        // Some of the chunk's tiles; false: the last is made.
        bool make_tiles() {
            NN_SPAN(kMakes);
            const uint32_t face = 16 * line_, tiles = channels_.count * 4 * face;
            const uint32_t plane_bytes = p_.raw_rows * 32 * line_;
            const uint32_t* run_at = (
                reinterpret_cast<const uint32_t*>(uintptr_t(runs_))
            );
            L1Copies copies(self_, kTagGather);
            for (uint32_t i = 0; i < kTilesAStep && left_ != 0; ++i, --left_) {
                for (bool last = false; !last;) {  // a tile of each channel, the same
                                                   // runs
                    const Span run{*run_at++};
                    last = run.word & Span::kLast;
                    const uint32_t bytes = run.rows() * line_, row = run.to();
                    const uint32_t in = to_ + ((row & 16) * 2 + (row & 15)) * line_;
                    const bool zero = run.word & Span::kZero;
                    const uint32_t step = zero ? 0 : plane_bytes;
                    uint32_t from = zero ? zero_ : raw_ + run.from() * line_;
                    for (uint32_t to = in; to < in + tiles; to += 4 * face) {
                        copies.copy(from, to, bytes);
                        copies.copy(from + step, to + face, bytes);
                        from += 2 * step;
                    }
                }
                to_ += tiles;
            }
            runs_ = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(run_at));
            return left_ != 0;
        }

        enum State : uint32_t { kTable, kRows, kRowsCome, kMake };

        const Product& p_;
        const Seat& here_;
        const uint32_t table_, raw_, zero_;
        const uint64_t self_;
        const uint32_t line_;  // bytes of a row of a face
        uint32_t held_ = ~0u;  // the block row whose table is in L1
        uint32_t to_ = 0, left_ = 0,
                 run_ = 0;  // where the next tile goes, tiles to make
        uint32_t piece_ = 0, rows_at_ = 0, sources_ = 0, source_ = 0, runs_ = 0;
        int32_t batch_ = 0;
        Band channels_{};
        State state_ = kMake;
#if defined(NN_WATCH)
        uint32_t asked_ = 0;  // the clock when the rows were
#endif
    };

}  // namespace nn

#endif
