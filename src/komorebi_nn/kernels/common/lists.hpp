// The blocks mover A leaves for pack to copy, and the two generations of L1 they and
// the lines they read lie in: one is read while the other is copied.
#pragma once

#include <stdint.h>

#include "nn_abi.h"
#include "tokens.hpp"

namespace nn {

    // Neighbouring pages of a target, side by side in L1, and where they go.
    struct Slot {
        uint32_t data;     // their bytes in L1
        uint32_t page;     // the first one's number in the target
        uint32_t count;    // pages
        uint32_t address;  // the target's bank address
        uint32_t bytes;    // of a page
        uint32_t offset;   // where in the page `part` bytes go; part 0: a whole page
        uint32_t part;
        // not 0: the first rows of `count` tiles, side by side from element `page` of a
        // dense target on; half a row's bytes, which are a face's own row
        uint32_t half;
        // write_slots' `asked`: the transaction id of the reads for the slots of one
        // token, and whether no token follows it
        uint32_t tag, last;
        uint32_t pad[6];
    };

    static_assert(sizeof(Slot) == 64);

    // A block of t rows of n elements, from a line to a page in L1; strides in
    // elements.
    struct Piece {
        uint32_t from, to;
        uint16_t n, t;
        int16_t from_along, to_along;
        int16_t from_across, to_across;
    };

    static_assert(sizeof(Piece) == 20);

    // Pieces side by side after this head.
    struct List {
        uint32_t count;
        uint32_t slot;    // of a move: the Slot whose pages they lie in
        uint8_t last;     // the slot's pages are whole after these
        uint8_t drained;  // the generation's last list
        uint8_t item;     // log2 of an element's bytes
        uint8_t pad;
    };

    constexpr uint32_t kGenerations = 2;

    // Where a handler's generations lie in its arena, in bytes from its start.
    struct Room {
        uint32_t runs;   // kRunBytes for the runs of a page's halves
        uint32_t table;  // 2 bytes a place, 1 << table_shift of them
        uint32_t table_shift;
        uint32_t keys;  // 8 bytes a line
        uint32_t most_lines;
        uint32_t generation;  // two of list_bytes and line_bytes
        uint32_t list_bytes, line_bytes;

        constexpr uint32_t end() const {
            return generation + kGenerations * (list_bytes + line_bytes);
        }
    };

}  // namespace nn

#if !defined(COMPILE_FOR_TRISC)

namespace nn {

    // The lists of the generation at hand.
    template <typename Core>
    class Lists {
    public:
        static constexpr uint32_t kMost = 40;  // of a generation

        Lists(
            Core& core,
            uint32_t arena,
            const Room& room,
            uint32_t work,
            uint32_t drained
        ) :
            core_(core), arena_(arena), room_(room), work_(work), drained_(drained) {
            begin();
        }

        // Pieces that still fit.
        uint32_t left() const {
            return left_;
        }

        // Where the generation's free line space begins, and its bytes.
        uint32_t space() const {
            return space_;
        }

        uint32_t space_left() const {
            return space_left_;
        }

        void use_space(uint32_t bytes) {
            space_ += bytes;
            space_left_ -= bytes;
        }

        void open() {
            head_ = reinterpret_cast<List*>(next_);
            next_ = reinterpret_cast<Piece*>(head_ + 1);
            --left_;
        }

        Piece& add() {
            --left_;
            return *next_++;
        }

        void close(uint32_t slot, bool last, uint8_t item) {
            const uint32_t count = next_ - reinterpret_cast<Piece*>(head_ + 1);
            *head_ = {count, slot, last, 0, item, 0};
            heads_[lists_++] = head_;
        }

        // Whether another list with a piece of its own fits.
        bool fits_list() const {
            return left_ >= 2 && lists_ < kMost;
        }

        // The generation's reads awaited, its lists given to pack, the next one begun
        // once pack has read the one that used its space.
        bool flush() {
            if (lists_ == 0) {
                return true;
            }
            heads_[lists_ - 1]->drained = 1;
            if (!NN_TIMED(kReads, core_.flushed(km::kFlushReads, km::kStReader))) {
                return false;
            }
            for (uint32_t i = 0; i < lists_; ++i) {
                if (!give(core_, work_, reinterpret_cast<uint32_t>(heads_[i]))) {
                    return false;
                }
            }
            ++filled_;
            if (filled_ >= kGenerations && !drain()) {
                return false;
            }
            begin();
            return true;
        }

        // After the last flush: pack has read every list.
        bool finish() {
            return filled_ == 0 || drain();
        }

    private:
        void begin() {
            const uint32_t bytes = room_.list_bytes + room_.line_bytes;
            const uint32_t at = (
                arena_ + room_.generation + filled_ % kGenerations * bytes
            );
            next_ = reinterpret_cast<Piece*>(at);
            left_ = room_.list_bytes / sizeof(Piece);
            lists_ = 0;
            space_ = at + room_.list_bytes;
            space_left_ = room_.line_bytes;
        }

        bool drain() {
            uint32_t word = 0;
            return take(core_, drained_, word);
        }

        Core& core_;
        const uint32_t arena_;
        const Room& room_;
        const uint32_t work_, drained_;
        List* head_ = nullptr;
        List* heads_[kMost];
        Piece* next_ = nullptr;
        uint32_t left_ = 0, lists_ = 0, filled_ = 0;
        uint32_t space_ = 0, space_left_ = 0;
    };

}  // namespace nn

#endif
