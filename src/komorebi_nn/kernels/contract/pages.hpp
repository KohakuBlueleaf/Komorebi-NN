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
    constexpr uint32_t kTagResults = 11;  // of writes
    constexpr uint32_t kTagPlus = 12;
    static_assert(kTagB + kMostSlots <= kTagGather && kTagPlus < 16);

    // The hardware counts at most 255 reads under way of a transaction id: at 256 the
    // count is 0 again, and says that all have landed. One that asks for more under an
    // id than that takes them from here, and waits where there is no room. The count is
    // looked at once for many reads; an id's reads all come from one of these. A load can
    // pass the store that sent the last read, which is then not counted yet: one less is
    // given out. `noc_async_read_set_trid` waits for that store, so after it the count is
    // whole.
    class ReadRoom {
    public:
        explicit ReadRoom(uint32_t tag) : tag_(tag) {
        }

        // `n` reads, no more than kLook, may be asked for.
        void take(uint32_t n) {
            while (left_ < n) {
                const uint32_t room = noc_available_transactions(noc_index, tag_);
                left_ = room < kLook ? 0 : room - 1;
            }
            left_ -= n;
        }

    private:
        static constexpr uint32_t kLook = 128;

        const uint32_t tag_;
        uint32_t left_ = 0;
    };

    // Reads chunks of whole pages, those at one place under a transaction id of their
    // own: a chunk's lines are rows of a, or columns of b.
    class Pager {
    public:
        Pager(const Product& p, const Pages& pages, bool left) :
            p_(p),
            pages_(pages),
            left_(left),
            bytes_(tile_bytes(pages.type)),
            tag_(left ? kTagA : kTagB) {
        }

        // Begins to read tiles `some` of the chunk's, counted line by line, to `to`.
        uint32_t begin(const Chunk& chunk, Band some, uint32_t to, uint32_t place) {
            const Band& lines = left_ ? chunk.block.rows : chunk.block.columns;
            const uint32_t inner = chunk.inner(), line = some.first / inner;
            const uint32_t k = some.first - line * inner;
            const uint32_t tap = k / chunk.channels.count;
            place_ = place;
            at_ = {
                chunk.channels,
                chunk.taps,
                lines.first + line,
                tap,
                k - tap * chunk.channels.count,
                chunk.block.run,
                to,
                some.count
            };
            parts_[place] = at_;
            start_line();
            return some.count * bytes_;
        }

        bool issue() {
            constexpr uint32_t kSome = 8;
            if (noc_available_transactions(noc_index, tag_ + place_) < kSome) {
                return true;  // its counter holds no more (ReadRoom)
            }
            noc_async_read_set_trid(tag_ + place_);
            bool more = true;
            for (uint32_t i = 0; i < kSome && more; ++i) {
                const uint32_t page = (
                    base_ +
                    static_cast<int32_t>(at_.taps.first + at_.tap) * pages_.tap +
                    static_cast<int32_t>(at_.channels.first + at_.channel) * along()
                );
                noc_async_read_one_packet(
                    page_noc(address_, page, bytes_, 0), at_.to, bytes_
                );
                const uint32_t line = at_.line;
                more = advance(at_);
                if (line != at_.line) {
                    start_line();
                }
            }
            noc_async_read_set_trid(0);
            return more;
        }

        bool landed(uint32_t place) const {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, tag_ + place);
        }

        // Zeroes the elements past the channels' end, of each matrix.
        void finish(uint32_t place) {
            if (!pages_.clear) {
                return;
            }
            Part part = parts_[place];
            const uint32_t first = part.channels.first % p_.each;
            do {
                if ((first + part.channel) % p_.each == p_.each - 1) {
                    clear_tile(
                        part.to,
                        item_shift(pages_.type),
                        p_.rest,
                        left_ == pages_.turned
                    );
                }
            } while (advance(part));
        }

    private:
        struct Part {  // and the tile it is at
            Band channels, taps;
            uint32_t line, tap, channel, run, to, left;
        };

        int32_t along() const {
            return left_ ? pages_.column : pages_.row;
        }

        void start_line() {
            const uint32_t line = at_.line;
            address_ = pages_.address;
            if (left_) {  // rows go on through the batches where b has none
                const uint32_t matrix = line / p_.matrix;
                base_ = (
                    batch_page(pages_, at_.run + matrix) +
                    static_cast<int32_t>(line - matrix * p_.matrix) * pages_.row
                );
            } else {
                const Column column = column_of(p_, pages_, p_.gate, at_.run, line);
                address_ = column.address;
                base_ = column.page;
            }
        }

        // To the next tile; false: there is none.
        bool advance(Part& at) const {
            if (--at.left == 0) {
                return false;
            }
            at.to += bytes_;
            if (++at.channel == at.channels.count) {
                at.channel = 0;
                if (++at.tap == at.taps.count) {
                    at.tap = 0;
                    ++at.line;
                }
            }
            return true;
        }

        const Product& p_;
        const Pages& pages_;
        const bool left_;
        const uint32_t bytes_, tag_;
        Part parts_[kMostSlots] = {}, at_ = {};
        uint32_t place_ = 0;
        uint32_t address_ = 0;
        int32_t base_ = 0;
    };

}  // namespace nn

#endif
