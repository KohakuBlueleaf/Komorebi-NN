// Reads a chunk of an operand whose tiles are whole pages of its storage.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "product.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(NN_HOST_CARD)

namespace nn {

    // Zeroes a tile's rows, or columns, from `first` on.
    inline void clear_tile(uint32_t at, uint32_t item, uint32_t first, bool rows) {
        const uint32_t line = 16u << item;  // bytes of a row of a face
        for (uint32_t face = 0; face < 4; ++face) {
            const uint32_t begin = (rows ? face >> 1 : face & 1) * 16;
            const uint32_t from = first <= begin ? 0 : first - begin;
            if (from >= 16) {
                continue;
            }
            const uint32_t base = at + face * 16 * line;
            const uint32_t skip = rows ? 0 : from << item;
            for (uint32_t row = rows ? from : 0; row < 16; ++row) {
                uint32_t to = base + row * line + skip;
                const uint32_t end = base + (row + 1) * line;
                if (to & 2) {
                    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(to) = 0;
                    to += 2;
                }
                for (; to != end; to += 4) {
                    *l1_words(to) = 0;
                }
            }
        }
    }

    // Transaction ids of a mover's reads: of the chunk at place 0 of a, of b, then
    // others.
    constexpr uint32_t kTagA = 1;
    constexpr uint32_t kTagB = kTagA + kMostSlots;
    constexpr uint32_t kTagGather = 9;
    constexpr uint32_t kTagBias = 10;

    // Whether a chunk has tiles of a maker's operand: the other operand is not asked,
    // for other cores of the strip may have tiles where the maker has none.
    template <typename Fill>
    inline bool holds(const Fill& fill, const Chunk& chunk) {
        return fill.lines(chunk) * chunk.inner() != 0;
    }

    // Reads chunks of whole pages, those at one place under a transaction id of their
    // own: a chunk's lines are rows of a, or columns of b.
    class Pager {
    public:
        static constexpr bool kPages = true;

        Pager(const Product& p, const Pages& pages, bool left) :
            p_(p),
            pages_(pages),
            left_(left),
            bytes_(tile_bytes(pages.type)),
            tag_(left ? kTagA : kTagB) {
        }

        // The chunk's rows of a, or columns of b.
        uint32_t lines(const Chunk& chunk) const {
            return left_ ? chunk.block.rows.count : chunk.block.columns.count;
        }

        uint32_t begin(const Chunk& chunk, uint32_t to, uint32_t place) {
            const Band& lines = left_ ? chunk.block.rows : chunk.block.columns;
            place_ = place;
            part_ = &parts_[place];
            *part_ = {chunk.channels, chunk.taps, lines, chunk.block.run, to};
            line_ = tap_ = channel_ = 0;
            start_line();
            return lines.count * chunk.inner() * bytes_;
        }

        bool issue() {
            noc_async_read_set_trid(tag_ + place_);
            bool more = true;
            for (uint32_t i = 0; i < 8 && more; ++i) {
                const uint32_t page = (
                    base_ +
                    static_cast<int32_t>(part_->taps.first + tap_) * pages_.tap +
                    static_cast<int32_t>(part_->channels.first + channel_) * along()
                );
                noc_async_read_one_packet(
                    page_noc(pages_.address, page, bytes_, 0),
                    tile(*part_, line_, tap_, channel_),
                    bytes_
                );
                more = advance();
            }
            noc_async_read_set_trid(0);
            return more;
        }

        bool landed(uint32_t place) const {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, tag_ + place);
        }

        // Zeroes the elements past the channels' end, of each matrix.
        void finish(uint32_t place) {
            const Part& part = parts_[place];
            if (!pages_.clear) {
                return;
            }
            const uint32_t first = p_.each - 1 - part.channels.first % p_.each;
            for (uint32_t at = first; at < part.channels.count; at += p_.each) {
                for (uint32_t tap = 0; tap < part.taps.count; ++tap) {
                    for (uint32_t line = 0; line < part.lines.count; ++line) {
                        clear_tile(
                            tile(part, line, tap, at),
                            item_shift(pages_.type),
                            p_.rest,
                            left_ == pages_.turned
                        );
                    }
                }
            }
        }

    private:
        struct Part {
            Band channels, taps, lines;
            uint32_t run, to;
        };

        int32_t along() const {
            return left_ ? pages_.column : pages_.row;
        }

        uint32_t tile(
            const Part& part, uint32_t line, uint32_t tap, uint32_t channel
        ) const {
            const uint32_t k = tap * part.channels.count + channel;
            return (
                part.to +
                bytes_ *
                    (
                        left_
                            ? line * part.taps.count * part.channels.count + k
                            : k * part.lines.count + line
                    )
            );
        }

        void start_line() {
            const uint32_t line = part_->lines.first + line_;
            if (left_) {  // rows go on through the batches where b has none
                const uint32_t matrix = line / p_.matrix;
                base_ = (
                    batch_page(pages_, part_->run + matrix) +
                    static_cast<int32_t>(line - matrix * p_.matrix) * pages_.row
                );
            } else {
                base_ = (
                    batch_page(pages_, part_->run) +
                    static_cast<int32_t>(line) * pages_.column
                );
            }
        }

        // To the next tile; false: there is none.
        bool advance() {
            if (++channel_ < part_->channels.count) {
                return true;
            }
            channel_ = 0;
            if (++tap_ < part_->taps.count) {
                return true;
            }
            tap_ = 0;
            if (++line_ < part_->lines.count) {
                start_line();
                return true;
            }
            return false;
        }

        const Product& p_;
        const Pages& pages_;
        const bool left_;
        const uint32_t bytes_, tag_;
        Part parts_[kMostSlots] = {};
        Part* part_ = parts_;
        uint32_t place_ = 0, line_ = 0, tap_ = 0, channel_ = 0;
        int32_t base_ = 0;
    };

}  // namespace nn

#endif
