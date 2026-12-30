// What the movers of an attention and of its gradients share: the tiles that hide keys,
// and a mask's tiles.
#pragma once

#include <stdint.h>

#include "../common/parts.hpp"
#include "../contract/pages.hpp"
#include "attention.h"
#include "lengths.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // A transaction id counts 255 reads under way at most, and a step asks for 8: a
    // turn of wide heads or a block of long keys has more, so each step waits for room.
    inline bool has_room(uint32_t tag) {
        return noc_available_transactions(noc_index, tag) >= 8;
    }

    // Asks, under transaction id `tag`, for zeros in a bf16 tile's rows from `first`
    // on: a face's are one piece, read from the zeros that the runtime keeps in each
    // L1.
    inline void ask_zero_rows(uint32_t at, uint32_t first, uint32_t tag) {
        static_assert(MEM_ZEROS_SIZE >= 512);  // a face
        noc_async_read_set_trid(tag);
        for (uint32_t face = (first >> 4) * 2; face < 4; ++face) {
            const uint32_t begin = (face >> 1) * 16;
            const uint32_t before = first <= begin ? 0 : (first - begin) * 32;  // bytes
            while (noc_available_transactions(noc_index, tag) == 0) {
                ;
            }
            noc_async_read_one_packet(
                get_noc_addr(MEM_ZEROS_BASE), at + face * 512 + before, 512 - before
            );
        }
        noc_async_read_set_trid(0);
    }

    // A tile whose elements in columns from `rest` on are `word`'s halves, others 0.
    inline void fill_tile(uint32_t at, uint32_t word, uint32_t rest) {
        for (uint32_t i = 0; i < 512; ++i) {
            *l1_words(at + 4 * i) = word;
        }
        for (uint32_t face = 0; rest != 0 && face < 4; ++face) {
            const uint32_t begin = (face & 1) * 16;
            const uint32_t end = (
                rest <= begin           ? 0 : rest - begin < 16 ? rest - begin : 16
            );
            for (uint32_t i = 0; i < 16 * end; ++i) {
                const uint32_t element = face * 256 + i / end * 16 + i % end;
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(at)[element] = 0;
            }
        }
    }

    // Makes the tiles that hide a row's last keys, by LastKeys.
    inline void fill_last_keys(uint32_t at, uint32_t rest, bool causal) {
        fill_tile(at, rest == 0 ? 0 : 0xF149F149, rest);
        if (!causal) {
            return;
        }
        fill_tile(at + kLaterKeys * kBf16Tile, 0, 0);
        fill_tile(at + kRestAndLater * kBf16Tile, rest == 0 ? 0 : 0xF149F149, rest);
        for (const uint32_t which : {kLaterKeys, kRestAndLater}) {
            const auto tile = (
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(at + which * kBf16Tile)
            );
            for (uint32_t row = 0; row < 32; ++row) {
                for (uint32_t key = row + 1; key < 32; ++key) {
                    const uint32_t face = (row >> 4) * 2 + (key >> 4);
                    tile[face * 256 + (row & 15) * 16 + (key & 15)] = 0xF149;
                }
            }
        }
    }

    // -1e30 in a mask tile's columns from `rest` on, 0 in its rows from `rows` on.
    inline void finish_mask(uint32_t at, uint8_t type, uint32_t rest, uint32_t rows) {
        for (uint32_t i = 0; rest != 0 && i < 32; ++i) {
            for (uint32_t key = rest; key < 32; ++key) {
                const uint32_t element = (
                    ((i >> 4) * 2 + (key >> 4)) * 256 + (i & 15) * 16 + (key & 15)
                );
                if (type == kFp32) {
                    l1_words(at)[element] = 0xF149F2CA;
                } else {
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                        at
                    )[element] = 0xF149;
                }
            }
        }
        if (rows != 0) {
            clear_tile(at, item_shift(type), rows, true);
        }
    }

    // Reads the mask's tiles of the pairs of rows and keys that `Meets` goes through,
    // for an attention or its gradients.
    template <typename Core, typename Shape, typename Meets>
    class MaskBlocks {
    public:
        MaskBlocks(
            Core& core,
            const Shape& p,
            const Meets& meets,
            uint32_t rest_keys,
            uint32_t rest_rows,
            uint32_t arena,
            uint32_t ready
        ) :
            p_(p),
            mask_(p.weights.mask),
            meets_(meets),
            rest_keys_(rest_keys),
            rest_rows_(rest_rows),
            arena_(arena),
            ready_(ready) {
            core.produce(ready);
            more_ = p.weights.masked && meets_.next();
        }

        bool done() const {
            return !more_;
        }

        void clear() {
        }

        bool step() {
            if (!more_) {
                return false;
            }
            if (!reading_) {
                if (unread(ready_) == kMaskSlots) {
                    return false;
                }
                reading_ = true;
                at_ = 0;
                rows_ = p_.weights.mask_rows(meets_.rows.count);
            }
            const uint32_t pages = rows_ * meets_.keys.count;
            if (at_ < pages) {
                if (!has_room(kTagGather)) {
                    return true;
                }
                noc_async_read_set_trid(kTagGather);
                for (uint32_t i = 0; i < 8 && at_ < pages; ++i, ++at_) {
                    read_tile(at_);
                }
                noc_async_read_set_trid(0);
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagGather)) {
                return false;
            }
            finish();
            cb_push_back(ready_, 1);
            ++given_;
            reading_ = false;
            more_ = meets_.next();
            return true;
        }

    private:
        uint32_t tile(uint32_t at) const {
            return arena_ + mask_slot(p_, given_) + at * tile_bytes(mask_.type);
        }

        void read_tile(uint32_t at) {
            const HeadLines& keys = meets_.keys;
            const uint32_t row = at / keys.count, key = at - row * keys.count;
            const uint32_t page = (
                batch_page(mask_, meets_.run) +
                static_cast<int32_t>(meets_.rows.at(row)) * mask_.row +
                static_cast<int32_t>(keys.at(key)) * mask_.column
            );
            const uint32_t bytes = tile_bytes(mask_.type);
            noc_async_read_one_packet(
                page_noc(mask_.address, page, bytes, 0), tile(at), bytes
            );
        }

        void finish() {
            const HeadLines& keys = meets_.keys;
            const bool ends = keys.count != 0 && keys.at(keys.count - 1) + 1 == p_.keys;
            const uint32_t rest = ends ? rest_keys_ : 0;
            for (uint32_t row = 0; row < rows_; ++row) {
                const bool last = mask_.row != 0 && meets_.rows.at(row) + 1 == p_.rows;
                const uint32_t rows = last ? rest_rows_ : 0;
                for (uint32_t key = 0; key < keys.count; ++key) {
                    const uint32_t past = key + 1 == keys.count ? rest : 0;
                    if (past != 0 || rows != 0) {
                        finish_mask(
                            tile(row * keys.count + key), mask_.type, past, rows
                        );
                    }
                }
            }
        }

        const Shape& p_;
        const HeadPages& mask_;
        Meets meets_;
        const uint32_t rest_keys_, rest_rows_, arena_, ready_;
        uint32_t rows_ = 0, given_ = 0, at_ = 0;
        bool more_ = false, reading_ = false;
    };

}  // namespace nn

#endif
