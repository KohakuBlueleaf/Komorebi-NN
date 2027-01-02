// Makes an operand's tiles of rows of its storage: the source tile rows a chunk needs
// are read once however many of its taps meet them, and the table's runs copied from
// them in L1.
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
        L1Copies(uint64_t self, uint32_t tag, ReadRoom& room) :
            self_(self), room_(room) {
            noc_async_read_set_trid(tag);
            local_reads_begin(self);
        }

        ~L1Copies() {
            noc_async_read_set_trid(0);
        }

        void copy(uint32_t from, uint32_t to, uint32_t bytes) {
            room_.take(1);
            local_read(self_, from, to, bytes, bytes == told_);
            told_ = bytes;
        }

    private:
        const uint64_t self_;
        ReadRoom& room_;
        uint32_t told_ = 0;  // the length the read's register holds
    };

    constexpr uint32_t kStages = 2;  // the plan's most, and the pages of these tokens

    // Tokens of a product whose cores select in turns.
    struct SelectTokens {
        uint32_t sources = 0, made = 0;  // a chunk's source tiles are here; it is made
    };

    class Gather {
    public:
        static constexpr uint32_t kTilesAStep = 4;  // the mover looks up between them
        static constexpr uint32_t kRowsAStep = 4;

        // `self`: the NoC address of this core's L1.
        Gather(
            const Product& p,
            const Seat& here,
            uint32_t arena,
            uint64_t self,
            uint32_t lane,
            const SelectTokens& tokens
        ) :
            p_(p),
            here_(here),
            pages_(p.gather == kOfB ? p.b : p.a),
            table_(arena + p.at_table + lane * p.table_pages * kTablePage),
            raw_(
                arena + p.at_raw +
                lane * p.raw_rows * p.raw_wide * tile_bytes(pages_.type)
            ),
            zero_(arena + p.at_zero + lane * kZeroBytes),
            self_(self),
            line_(16u << item_shift(pages_.type)),
            tokens_(tokens) {
            if (!p.gather || p.selects || lane >= p.hands) {
                return;  // no hand of the plan: past the zeros the source rows begin
            }
            for (uint32_t at = 0; at < kZeroBytes; at += 4) {
                *l1_words(zero_ + at) = 0;
            }
        }

        // Begins to make a whole chunk at `to`, or to read what compute makes stage
        // `place` of.
        uint32_t begin(const Chunk& chunk, uint32_t to, uint32_t place) {
            to_ = takes_turns(p_) ? raw_ + place * raw_bytes(p_) : to;
            run_ = chunk.block.run;
            const bool of_b = p_.gather == kOfB;
            const Band& lines = of_b ? chunk.block.columns : chunk.block.rows;
            uint32_t part = 0;  // of the table
            if (of_b) {
                channels_ = channels_of(p_, lines);
                columns_ = lines;
                inner_ = chunk.channels.count;
                left_ = inner_ * p_.fan;
                line_at_ = tap_ = 0;
                const uint32_t number = (
                    here_.share * p_.groups +
                    (chunk.channels.first - here_.channels.first) / p_.block_c
                );
                part = number / p_.table_each;
                piece_ = number - part * p_.table_each;
            } else {
                channels_ = chunk.channels;
                left_ = lines.count * chunk.taps.count;
                part = here_.row_band * p_.down + chunk.block.row_block;
                piece_ = chunk.piece;
            }
            if (p_.selects) {
                table_at_ = (
                    part_at(p_, table_ - p_.at_table, to_, chunk.block.row_block)
                );
            }
            if (takes_turns(p_)) {
                part = part * p_.pieces + piece_;
                piece_ = 0;
            }
            if (part == held_ && (!p_.selects || p_.tables != 0)) {
                start_rows();
            } else {
                held_ = part;
                if (p_.indexed) {  // its entry first, where the part will lie
                    const uint32_t page = part / (kTablePage / 8);
                    const uint32_t at = (part - page * (kTablePage / 8)) * 8;
                    entry_ = table_at_ + at % 64;
                    read_table(page, at - at % 64, 1, 64);
                    state_ = kIndex;
                } else {
                    read_table(part * p_.table_pages, 0, p_.table_pages, kTablePage);
                    state_ = kTable;
                }
            }
            return lines.count * chunk.inner() * line_ * 64;
        }

        bool issue() {
            switch (state_) {
                case kIndex:
                    if (landed()) {
                        invalidate_l1_cache();
                        moved_ = *l1_words(entry_ + 4);
                        read_table(
                            *l1_words(entry_), 0, p_.table_pages, kTablePage
                        );
                        state_ = kTable;
                    }
                    return true;
                case kTable:
                    if (landed()) {
                        invalidate_l1_cache();
                        start_rows();
                    }
                    return true;
                case kRows:
                    for (uint32_t i = 0; i < kRowsAStep && state_ == kRows; ++i) {
                        read_row();
                    }
                    return !p_.selects || takes_turns(p_) || state_ == kRows;
                case kRowsCome:
                    if (landed()) {
                        NN_SINCE(kReads, asked_);
                        state_ = kMake;
                    }
                    return true;
                default:
                    if (takes_turns(p_)) {  // a chunk of padding too, which reads none
                        // Compute tells of a chunk before it takes its token out.
                        if (unread(tokens_.sources) == kStages) {
                            return true;
                        }
                        cb_push_back(tokens_.sources, 1);
                    }
                    if (p_.selects) {
                        return false;  // compute makes them
                    }
                    return p_.gather == kOfB ? make_tiles<true>() : make_tiles<false>();
            }
        }

        // Whether the oldest chunk under way is made, or its rows are here.
        bool made() const {
            return takes_turns(p_) ? unread(tokens_.made) != 0 : landed();
        }

        void finish() {
            if (takes_turns(p_)) {
                cb_pop_front(tokens_.made, 1);
            }
        }

        bool landed() const {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagGather);
        }

    private:
        // Reads `bytes` of each of `count` pages of the table to where its part lies.
        __attribute__((noinline)) void read_table(
            uint32_t page, uint32_t from, uint32_t count, uint32_t bytes
        ) {
            noc_async_read_set_trid(kTagGather);
            for (uint32_t i = 0; i < count; ++i) {
                room_.take(1);
                noc_async_read_one_packet(
                    page_noc(p_.table, page + i, kTablePage, from),
                    table_at_ + i * kTablePage,
                    bytes
                );
            }
            noc_async_read_set_trid(0);
        }

        void start_rows() {
            // The table begins with where each piece's part does.
            rows_at_ = table_at_ + *l1_words(table_at_ + piece_ * 4) * 4;
            sources_ = *l1_words(rows_at_);
            rows_at_ += 4;
            runs_ = rows_at_ + sources_ * 4;
            source_ = 0;
            batch_ = batch_page(pages_, run_);
            state_ = sources_ != 0 ? kRows : kMake;
        }

        // The rows of a group of channels lie in planes of sixteen columns.
        uint32_t plane(uint32_t channel, uint32_t side) const {
            return raw_ + (channel * 2 + side) * p_.raw_rows * 32 * line_;
        }

        void read_row() {
            const uint32_t word = *l1_words(rows_at_ + source_ * 4);
            const uint32_t row = (word + moved_) & ((1u << kRowBits) - 1);
            const uint32_t place = word >> kRowBits;
            const uint32_t face = 16 * line_;
            noc_async_read_set_trid(kTagGather);
            for (uint32_t c = 0; c < channels_.count; ++c) {
                const uint32_t page = (
                    batch_ + static_cast<int32_t>(row) * pages_.row +
                    static_cast<int32_t>(channels_.first + c) * pages_.column
                );
                const uint64_t from = page_noc(pages_.address, page, 4 * face, 0);
                if (p_.selects) {
                    const uint32_t tile = place * channels_.count + c;
                    room_.take(1);
                    noc_async_read_one_packet(from, to_ + tile * 4 * face, 4 * face);
                    continue;
                }
                const uint32_t near = plane(c, 0) + place * 2 * face;
                const uint32_t far = plane(c, 1) + place * 2 * face;
                // The other faces are of the same bank and length.
                room_.take(4);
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

        // Tiles of the same runs: where the first one goes, the bytes to the next and
        // of all, and how many of the held channels come before them.
        struct Alike {
            uint32_t to, step, bytes, skipped;
        };

        // Those of a gathered b.
        Alike next_tiles() {
            const uint32_t tile = 64 * line_;
            // Column (c, t) of the block's: its lines (`inner_`) side by side.
            const uint32_t fan = p_.fan, first = channels_.first * fan + tap_;
            const uint32_t end = columns_.first + columns_.count;
            const uint32_t skipped = first < columns_.first;
            const uint32_t last = first + (channels_.count - 1) * fan;
            const uint32_t past = skipped + (last >= end);
            const uint32_t column = first + skipped * fan - columns_.first;
            const uint32_t step = fan * inner_ * tile;
            const Alike made{
                to_ + (column * inner_ + line_at_) * tile,
                step,
                past < channels_.count ? (channels_.count - past) * step : 0,
                skipped
            };
            if (++tap_ == fan) {
                tap_ = 0;
                ++line_at_;
            }
            return made;
        }

        // Some of the chunk's tiles; false: the last is made. The two are apart because
        // the inner loop is what a convolution of stride 2 waits for.
        template <bool of_b>
        bool make_tiles() {
            NN_SPAN(kMakes);
            const uint32_t face = 16 * line_, wide = channels_.count * 4 * face;
            const uint32_t plane_bytes = p_.raw_rows * 32 * line_;
            const uint32_t* run_at = (
                reinterpret_cast<const uint32_t*>(uintptr_t(runs_))
            );
            L1Copies copies(self_, kTagGather, room_);
            for (uint32_t i = 0; i < kTilesAStep && left_ != 0; ++i, --left_) {
                const Alike tiles = of_b ? next_tiles() : Alike{to_, 4 * face, wide, 0};
                for (bool last = false; !last;) {
                    const Span run{*run_at++};
                    last = run.word & Span::kLast;
                    const uint32_t bytes = run.rows() * line_, row = run.to();
                    const uint32_t in = (
                        tiles.to + ((row & 16) * 2 + (row & 15)) * line_
                    );
                    const bool zero = run.word & Span::kZero;
                    const uint32_t step = zero ? 0 : plane_bytes;
                    uint32_t from = zero ? zero_ : raw_ + run.from() * line_;
                    from += tiles.skipped * 2 * step;
                    const uint32_t end = in + tiles.bytes;
                    for (uint32_t to = in; to < end; to += tiles.step) {
                        copies.copy(from, to, bytes);
                        copies.copy(from + step, to + face, bytes);
                        from += 2 * step;
                    }
                }
                if constexpr (!of_b) {
                    to_ += wide;
                }
            }
            runs_ = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(run_at));
            return left_ != 0;
        }

        enum State : uint32_t { kIndex, kTable, kRows, kRowsCome, kMake };

        const Product& p_;
        const Seat& here_;
        const Pages& pages_;
        const uint32_t table_, raw_, zero_;
        const uint64_t self_;
        const uint32_t line_;  // bytes of a row of a face
        const SelectTokens tokens_;
        uint32_t held_ = ~0u;  // the part of the table that is in L1
        uint32_t table_at_ = table_;
        uint32_t entry_ = 0, moved_ = 0;  // of an index; tiles to add to the part's rows
        uint32_t to_ = 0, left_ = 0,
                 run_ = 0;  // where the next tile goes, tiles to make
        uint32_t piece_ = 0, rows_at_ = 0, sources_ = 0, source_ = 0, runs_ = 0;
        int32_t batch_ = 0;
        Band channels_{}, columns_{};  // held; of a gathered b, the block's
        uint32_t inner_ = 0, line_at_ = 0,
                 tap_ = 0;  // lines of its chunk, the next tile's
        State state_ = kMake;
        ReadRoom room_{kTagGather};
#if defined(NN_WATCH)
        uint32_t asked_ = 0;  // the clock when the rows were
#endif
    };

}  // namespace nn

#endif
