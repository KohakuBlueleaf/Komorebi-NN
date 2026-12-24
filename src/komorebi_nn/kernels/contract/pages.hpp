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

    // Reads a chunk of whole pages: `lines` x `inner` tiles for a, the reverse for b.
    class Pager {
    public:
        Pager(const Product& p, const Pages& pages, bool left)
            : p_(p), pages_(pages), left_(left), bytes_(tile_bytes(pages.type)) {}

        uint32_t begin(const Chunk& chunk, uint32_t to) {
            const Band& lines = left_ ? chunk.block.rows : chunk.block.columns;
            chunk_ = {chunk.channels, chunk.taps, lines, chunk.block.run};
            to_ = to;
            line_ = tap_ = channel_ = 0;
            start_line();
            reading_ = true;
            return lines.count * chunk.inner() * bytes_;
        }

        bool more() {
            if (!reading_) {
                if (!ncrisc_noc_reads_flushed(noc_index)) {
                    return true;
                }
                if (pages_.clear) {
                    clear();
                }
                return false;
            }
            for (uint32_t i = 0; i < 8 && reading_; ++i) {
                const uint32_t page = base_ +
                    static_cast<int32_t>(chunk_.taps.first + tap_) * pages_.tap +
                    static_cast<int32_t>(chunk_.channels.first + channel_) * along();
                noc_async_read_one_packet(
                    page_noc(pages_.address, page, bytes_, 0), tile(), bytes_
                );
                advance();
            }
            return true;
        }

    private:
        int32_t along() const {
            return left_ ? pages_.column : pages_.row;
        }

        uint32_t tile() const {
            const uint32_t k = tap_ * chunk_.channels.count + channel_;
            return to_ + bytes_ *
                (left_ ? line_ * chunk_.taps.count * chunk_.channels.count + k
                       : k * chunk_.lines.count + line_);
        }

        void start_line() {
            const uint32_t line = chunk_.lines.first + line_;
            if (left_) {  // rows go on through the batches where b has none
                const uint32_t matrix = line / p_.matrix;
                base_ = batch_page(pages_, chunk_.run + matrix) +
                    static_cast<int32_t>(line - matrix * p_.matrix) * pages_.row;
            } else {
                base_ = batch_page(pages_, chunk_.run) +
                    static_cast<int32_t>(line) * pages_.column;
            }
        }

        void advance() {
            if (++channel_ < chunk_.channels.count) {
                return;
            }
            channel_ = 0;
            if (++tap_ < chunk_.taps.count) {
                return;
            }
            tap_ = 0;
            if (++line_ < chunk_.lines.count) {
                start_line();
                return;
            }
            reading_ = false;
        }

        // The last channel tile's elements past the channels' end.
        void clear() {
            if (chunk_.channels.first + chunk_.channels.count != p_.channels) {
                return;
            }
            channel_ = chunk_.channels.count - 1;
            for (tap_ = 0; tap_ < chunk_.taps.count; ++tap_) {
                for (line_ = 0; line_ < chunk_.lines.count; ++line_) {
                    clear_tile(
                        tile(), item_shift(pages_.type), p_.rest, left_ == pages_.turned
                    );
                }
            }
        }

        struct Part {
            Band channels, taps, lines;
            uint32_t run;
        };

        const Product& p_;
        const Pages& pages_;
        const bool left_;
        const uint32_t bytes_;
        Part chunk_{};
        uint32_t to_ = 0, line_ = 0, tap_ = 0, channel_ = 0;
        int32_t base_ = 0;
        bool reading_ = false;
    };

}  // namespace nn

#endif
