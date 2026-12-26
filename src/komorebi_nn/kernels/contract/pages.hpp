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

#if !defined(NN_HOST_CARD)
    // A read of a page from any bank. `told`: the one before it by this command buffer
    // was of the same length.
    inline void read_page(uint64_t from, uint32_t to, uint32_t bytes, bool told) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            ;
        }
        if (!told) {
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, bytes);
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, to);
        NOC_CMD_BUF_WRITE_REG(
            noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, static_cast<uint32_t>(from)
        );
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            read_cmd_buf,
            NOC_TARG_ADDR_COORDINATE,
            static_cast<uint32_t>(from >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK
        );
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        noc_reads_num_issued[noc_index] += 1;
    }
#endif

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

        // Asks for some pages; false: for the last of them.
        bool issue() {
            uint32_t some = 16;
            if (noc_available_transactions(noc_index, tag_ + place_) < some) {
                return true;  // its counter holds no more (ReadRoom)
            }
            noc_async_read_set_trid(tag_ + place_);
            bool more = true, told = false;
            while (some != 0 && more) {  // a run of channels: pages evenly apart
                uint32_t run = at_.channels.count - at_.channel;
                run = run < at_.left ? run : at_.left;
                run = run < some ? run : some;
                some -= run;
                int32_t page = (
                    base_ +
                    static_cast<int32_t>(at_.taps.first + at_.tap) * pages_.tap +
                    static_cast<int32_t>(at_.channels.first + at_.channel) * along()
                );
                for (uint32_t i = 0; i < run; ++i, page += along(), told = true) {
                    read_page(
                        page_noc(address_, page, bytes_, 0),
                        at_.to + i * bytes_,
                        bytes_,
                        told
                    );
                }
                const uint32_t line = at_.line;
                more = advance(at_, run);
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
            } while (advance(part, 1));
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

        // `n` tiles on, no more than to the next tap's; false: there are none.
        bool advance(Part& at, uint32_t n) const {
            at.left -= n;
            if (at.left == 0) {
                return false;
            }
            at.to += n * bytes_;
            at.channel += n;
            if (at.channel == at.channels.count) {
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
