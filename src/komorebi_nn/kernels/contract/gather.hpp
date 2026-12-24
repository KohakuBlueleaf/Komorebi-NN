// Makes a's tiles of rows of its storage: the source tile rows a block row needs are
// read once for a group of channels, and the table's runs copied from them in L1.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "product.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(NN_HOST_CARD)

namespace nn {

    class Gather {
    public:
        // `self`: the NoC address of this core's L1.
        Gather(const Product& p, const Seat& here, uint32_t arena, uint64_t self)
            : p_(p),
              here_(here),
              table_(arena + p.at_table),
              raw_(arena + p.at_raw),
              zero_(arena + p.at_zero),
              self_(self),
              line_(16u << item_shift(p.a.type)) {
            for (uint32_t at = 0; at < kZeroBytes; at += 4) {
                *l1_words(zero_ + at) = 0;
            }
        }

        uint32_t begin(const Chunk& chunk, uint32_t to) {
            to_ = to;
            channels_ = chunk.channels;
            taps_ = chunk.taps.count;
            rows_ = chunk.block.rows.count;
            run_ = chunk.block.run;
            row_ = tap_ = 0;
            if (chunk.piece != 0) {
                state_ = kMake;  // the rows of this group of channels are here
            } else if (chunk.block.row_block == held_) {
                start_rows();
            } else {
                held_ = chunk.block.row_block;
                const uint32_t first = (here_.row_band * p_.down + held_) * p_.table_pages;
                for (uint32_t i = 0; i < p_.table_pages; ++i) {
                    noc_async_read_one_packet(
                        page_noc(p_.table, first + i, kTablePage, 0),
                        table_ + i * kTablePage,
                        kTablePage
                    );
                }
                state_ = kTable;
            }
            return rows_ * chunk.inner() * line_ * 64;
        }

        bool more() {
            switch (state_) {
                case kTable:
                    if (ncrisc_noc_reads_flushed(noc_index)) {
                        invalidate_l1_cache();
                        start_rows();
                    }
                    return true;
                case kRows:
                    read_row();
                    return true;
                case kRowsCome:
                    if (ncrisc_noc_reads_flushed(noc_index)) {
                        state_ = kMake;
                    }
                    return true;
                case kMake:
                    make_tile();
                    return true;
                default:
                    return !ncrisc_noc_reads_flushed(noc_index);
            }
        }

    private:
        void start_rows() {
            sources_ = *l1_words(table_);
            runs_ = table_ + 4 + sources_ * 4;
            source_ = 0;
            batch_ = batch_page(p_.a, run_);
            state_ = sources_ != 0 ? kRows : kMake;
        }

        // The rows of a group of channels lie in planes of sixteen columns.
        uint32_t plane(uint32_t channel, uint32_t side) const {
            return raw_ + (channel * 2 + side) * p_.raw_rows * 32 * line_;
        }

        void read_row() {
            const uint32_t row = *l1_words(table_ + 4 + source_ * 4);
            const uint32_t face = 16 * line_;
            for (uint32_t c = 0; c < channels_.count; ++c) {
                const uint32_t page = batch_ + static_cast<int32_t>(row) * p_.a.row +
                    static_cast<int32_t>(channels_.first + c) * p_.a.column;
                const uint64_t from = page_noc(p_.a.address, page, 4 * face, 0);
                for (uint32_t i = 0; i < 4; ++i) {
                    noc_async_read_one_packet(
                        from + i * face,
                        plane(c, i & 1) + (source_ * 2 + (i >> 1)) * face,
                        face
                    );
                }
            }
            if (++source_ == sources_) {
                state_ = kRowsCome;
            }
        }

        // One tile of each channel: the same runs.
        void make_tile() {
            const uint32_t inner = taps_ * channels_.count;
            const uint32_t to = (
                to_ + (row_ * inner + tap_ * channels_.count) * 64 * line_
            );
            for (;;) {
                const Span run{*l1_words(runs_)};
                runs_ += 4;
                const uint32_t bytes = run.rows() * line_;
                const uint32_t row = run.to();
                const uint32_t in = ((row & 16) * 2 + (row & 15)) * line_;
                const uint32_t from = run.from() * line_;
                for (uint32_t c = 0; c < channels_.count; ++c) {
                    for (uint32_t side = 0; side < 2; ++side) {
                        noc_async_read_one_packet(
                            self_ + (run.word & Span::kZero ? zero_ : plane(c, side) + from),
                            to + c * 64 * line_ + side * 16 * line_ + in,
                            bytes
                        );
                    }
                }
                if (run.word & Span::kLast) {
                    break;
                }
            }
            if (++tap_ == taps_) {
                tap_ = 0;
                if (++row_ == rows_) {
                    state_ = kMade;
                }
            }
        }

        enum State : uint32_t { kTable, kRows, kRowsCome, kMake, kMade };

        const Product& p_;
        const Seat& here_;
        const uint32_t table_, raw_, zero_;
        const uint64_t self_;
        const uint32_t line_;  // bytes of a row of a face
        uint32_t held_ = ~0u;  // the block row whose table is in L1
        uint32_t to_ = 0, taps_ = 0, rows_ = 0, run_ = 0, row_ = 0, tap_ = 0;
        uint32_t sources_ = 0, source_ = 0, runs_ = 0;
        int32_t batch_ = 0;
        Band channels_{};
        State state_ = kMade;
    };

}  // namespace nn

#endif
