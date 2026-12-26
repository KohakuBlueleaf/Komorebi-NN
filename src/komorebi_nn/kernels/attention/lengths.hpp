// A mask alike for all queries of a head, read by the movers from its raw row: the keys
// seen where it is padding, else the tiles that are added to the scores.
#pragma once

#include <stdint.h>

#include "../contract/movers.hpp"
#include "attention.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    constexpr uint32_t kTagRow = 12;      // the reads of a row
    constexpr uint32_t kHidden = 0xF149;  // -1e30, bf16

    // One head's row: where it lies, and what it says.
    struct RowSeen {
        uint32_t run = ~0u;
        uint32_t at = 0;              // its elements in L1
        uint32_t first = 0, end = 0;  // the keys seen, where it is padding
        bool general = false;         // a row added as it is
        uint32_t most = 0;            // its largest value's bits, fp32
    };

    inline uint32_t row_keys(const Attention& p) {
        return (p.keys - 1) * 32 + (p.rest != 0 ? p.rest : 32);
    }

    // Element k of the row at `at`, in its own type.
    inline uint32_t row_bits(uint32_t at, uint32_t type, uint32_t k) {
        const uint32_t from = at + (k << item_shift(type));
        if (type == kFp32) {
            return *l1_words(from);
        }
        if (type == kBf16) {
            return *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(from);
        }
        return *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(from);
    }

    // Element k as fp32 bits; a bool's 0 or 1.
    inline uint32_t row_float(uint32_t at, uint32_t type, uint32_t k) {
        const uint32_t bits = row_bits(at, type, k);
        return type == kBf16 ? bits << 16 : type == kFp32 ? bits : bits != 0;
    }

    // fp32 bits in an order of integers; -0 and 0 alike.
    inline int32_t ordered(uint32_t bits) {
        const int32_t magnitude = bits & 0x7FFFFFFF;
        return bits >> 31 != 0 ? -magnitude : magnitude;
    }

    // Asks for the row of head `run` into the buffer at `to`: its elements' address.
    inline uint32_t ask_row(const Attention& p, uint32_t run, uint32_t to) {
        const HeadPages& mask = p.weights.mask;
        const uint32_t item = item_shift(mask.type), keys = row_keys(p);
        const uint32_t first = static_cast<uint32_t>(batch_page(mask, run));
        const uint32_t at = to + ((first << item) & 63);  // as the pages lie
        noc_async_read_set_trid(kTagRow);
        for (uint32_t k = 0; k < keys;) {
            const uint32_t e = first + k, page = e / kPageItems, in = e % kPageItems;
            const uint32_t here = kPageItems - in, left = keys - k;
            const uint32_t n = here < left ? here : left;
            // four rows of very long keys pass the 255 an id counts; the last read may
            // not be counted yet (ReadRoom)
            while (noc_available_transactions(noc_index, kTagRow) <= 1) {
                ;
            }
            noc_async_read(
                page_noc(mask.address, page, kPageItems << item, in << item),
                at + (k << item),
                n << item
            );
            k += n;
        }
        noc_async_read_set_trid(0);
        return at;
    }

    inline void rows_landed() {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagRow)) {
            ;
        }
        invalidate_l1_cache();
    }

    // Padding: each value the largest or hidden (bool 0; -inf, or <= -5000 from a
    // largest of 0), the largest in one run; a row of one value sees every key.
    inline void scan_row(const Attention& p, RowSeen& seen) {
        const uint32_t type = p.weights.mask.type, keys = row_keys(p);
        const bool flags = type == kU8;
        const int32_t inf = 0x7F800000, far = 0x459C4000;  // +inf, 5000
        int32_t most = -inf;
        bool strange = false;
        for (uint32_t k = 0; k < keys; ++k) {
            const uint32_t bits = row_float(seen.at, type, k);
            strange |= !flags && (bits & 0x7FFFFFFF) > 0x7F800000u;  // a NaN
            const int32_t value = flags ? bits : ordered(bits);
            most = value > most ? value : most;
        }
        uint32_t first = keys, end = 0, many = 0;
        const bool none = flags ? most <= 0 : most == -inf;
        for (uint32_t k = 0; !strange && !none && k < keys; ++k) {
            const uint32_t bits = row_float(seen.at, type, k);
            const int32_t value = flags ? bits : ordered(bits);
            if (value == most) {
                first = first < k ? first : k;
                end = k + 1;
                ++many;
            } else if (!flags && value != -inf && (most != 0 || value > -far)) {
                strange = true;
            }
        }
        seen.general = strange || (many != 0 && many != end - first);
        seen.first = none ? 0 : first;
        seen.end = none ? 0 : end;
        const int32_t top = most;
        seen.most = flags ? 1 : top < 0 ? 0x80000000u | uint32_t(-top) : uint32_t(top);
    }

    // The row of head `run` into `seen`, unless it holds it (heads and batch items may
    // share one), read into the buffer at `to`.
    inline void see_row(const Attention& p, uint32_t run, uint32_t to, RowSeen& seen) {
        if (seen.run == run) {
            return;
        }
        const HeadPages& mask = p.weights.mask;
        const bool same = (
            seen.run != ~0u && batch_page(mask, run) == batch_page(mask, seen.run)
        );
        seen.run = run;
        if (!same) {
            seen.at = ask_row(p, run, to);
            rows_landed();
            scan_row(p, seen);
        }
    }

    // The keys of a turn whose head's row is `seen`.
    inline Range range_of_row(const Attention& p, const RowSeen& seen) {
        if (seen.general) {
            return {0, p.keys, false, false, true};
        }
        const uint32_t first = seen.first / 32, end = (seen.end + 31) / 32;
        return {
            first,
            seen.end > seen.first ? end - first : 0,
            (seen.first & 31) != 0,
            (seen.end & 31) != 0,
            false
        };
    }

    // A bf16 tile hiding columns before `head`, from `tail` on (0: none), and with
    // `later` those past a row's own.
    inline void hide_tile(uint32_t at, uint32_t head, uint32_t tail, bool later) {
        const uint32_t end = tail != 0 ? tail : 32;
        uint32_t words[2][8];
        for (uint32_t row = 0; row < 32; ++row) {
            const uint32_t last = later && row + 1 < end ? row + 1 : end;
            if (row == 0 || later) {
                for (uint32_t key = 0; key < 32; key += 2) {
                    const uint32_t low = key < head || key >= last ? kHidden : 0;
                    const uint32_t high = (
                        key + 1 < head || key + 1 >= last ? kHidden : 0
                    );
                    words[key >> 4][(key & 15) / 2] = low | high << 16;
                }
            }
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t face = (row >> 4) * 2 + half;
                const uint32_t to = at + (face * 256 + (row & 15) * 16) * 2;
                for (uint32_t i = 0; i < 8; ++i) {
                    *l1_words(to + i * 4) = words[half][i];
                }
            }
        }
    }

    // The tiles a turn's steps may add, by what they hide (TurnKeys).
    inline void fill_turn_tiles(
        uint32_t at, uint32_t head, uint32_t tail, bool causal
    ) {
        for (uint32_t bits = 1; bits < 8; ++bits) {
            if (
                ((bits & kHideTail) != 0 && tail == 0) ||
                ((bits & kHideLater) != 0 && !causal) ||
                ((bits & kHideHead) != 0 && head == 0)
            ) {
                continue;
            }
            hide_tile(
                at + bits * kBf16Tile,
                (bits & kHideHead) != 0 ? head : 0,
                (bits & kHideTail) != 0 ? tail : 0,
                (bits & kHideLater) != 0
            );
        }
    }

    // A mover's table of the core's heads, a row each; the first rows are asked at
    // once, ahead of the turn's reads. Mover A's (`which` 0) is compute's too.
    class Table {
    public:
        static constexpr uint32_t kAsked = 4;  // rows at once

        Table(
            const Attention& p,
            const AttentionSeat& here,
            uint32_t arena,
            uint32_t which
        ) :
            p_(p), here_(here), arena_(arena), which_(which) {
        }

        // Head `run`'s entry.
        uint32_t entry(uint32_t run) const {
            const uint32_t i = run - here_.rows.first / p_.rows;
            return RowTable::entry(arena_ + p_.at_table[which_], i);
        }

        void ask() {
            const HeadPages& mask = p_.weights.mask;
            for (uint32_t run = first(); run < end() && asked_ < kAsked; ++run) {
                const int32_t page = batch_page(mask, run);
                if (slot_of(page) != asked_) {
                    continue;
                }
                page_[asked_] = page;
                const uint32_t to = buffer() + asked_ * stride();
                at_[asked_++] = ask_row(p_, run, to);
            }
        }

        void make() {
            rows_landed();
            RowSeen seen;
            for (uint32_t run = first(); run < end(); ++run) {
                const uint32_t slot = slot_of(batch_page(p_.weights.mask, run));
                if (slot < asked_) {
                    if (seen.run == ~0u || seen.at != at_[slot]) {
                        seen.at = at_[slot];
                        scan_row(p_, seen);
                    }
                    seen.run = run;
                } else {
                    see_row(p_, run, buffer(), seen);  // over the first's place
                }
                const Range range = range_of_row(p_, seen);
                const uint32_t head = range.head ? seen.first & 31 : 0;
                const uint32_t tail = range.tail ? seen.end & 31 : 0;
                *l1_words(entry(run)) = range.word();
                *l1_words(entry(run) + 4) = head | tail << 8;
            }
            static_cast<void>(*l1_words(entry(first())));  // it is in L1
        }

    private:
        uint32_t first() const {
            return here_.rows.first / p_.rows;
        }

        uint32_t end() const {
            const uint32_t rows = here_.rows.count;
            return rows == 0 ? first() : (here_.rows.first + rows - 1) / p_.rows + 1;
        }

        uint32_t buffer() const {
            return arena_ + p_.at_row[which_];
        }

        uint32_t stride() const {
            return (row_keys(p_) << item_shift(p_.weights.mask.type)) + 127 & ~63u;
        }

        // Which asked row `page` is; asked_ where none.
        uint32_t slot_of(int32_t page) const {
            uint32_t slot = 0;
            while (slot < asked_ && page_[slot] != page) {
                ++slot;
            }
            return slot;
        }

        const Attention& p_;
        const AttentionSeat& here_;
        const uint32_t arena_, which_;
        uint32_t asked_ = 0;
        int32_t page_[kAsked] = {};
        uint32_t at_[kAsked] = {};
    };

    // An fp32 tile of rows alike: keys [from, from + 32) less the largest and over the
    // scale; -1e30 where hidden, past the keys, or with `later` past a query's own.
    inline void general_tile(
        const Attention& p, const RowSeen& seen, uint32_t from, uint32_t at, bool later
    ) {
        const uint32_t type = p.weights.mask.type, keys = row_keys(p);
        float most, per;
        const uint32_t times = p.per_scale;
        __builtin_memcpy(&most, &seen.most, 4);
        __builtin_memcpy(&per, &times, 4);
        uint32_t line[32];
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t word = 0xF149F2CA;  // -1e30
            if (from + i < keys) {
                const uint32_t bits = row_float(seen.at, type, from + i);
                if (type == kU8) {
                    word = bits != 0 ? 0 : word;
                } else {
                    float value;
                    __builtin_memcpy(&value, &bits, 4);
                    const float less = value - most;
                    if (less >= -1e28f) {  // else hidden, a NaN too
                        const float over = less * per;
                        __builtin_memcpy(&word, &over, 4);
                    }
                }
            }
            line[i] = word;
        }
        for (uint32_t row = 0; row < 32; ++row) {
            for (uint32_t key = 0; key < 32; ++key) {
                const uint32_t face = (row >> 4) * 2 + (key >> 4);
                const uint32_t element = face * 256 + (row & 15) * 16 + (key & 15);
                const bool past = later && key > row;
                l1_words(at)[element] = past ? 0xF149F2CA : line[key];
            }
        }
    }

    // A token a block of keys for compute, as MaskBlocks gives them; where the turn's
    // row is general, its tiles first: a line of them, and with causal a second of
    // those on a query's diagonal.
    template <typename Core>
    class RowMasks {
    public:
        RowMasks(
            Core& core,
            const Attention& p,
            const AttentionSeat& here,
            uint32_t arena,
            uint32_t ready,
            RowSeen& seen
        ) :
            p_(p), seen_(seen), arena_(arena), ready_(ready), turns_(p, here) {
            more_ = p.weights.lengths && turns_.next();
            if (more_) {
                core.produce(ready);
            }
        }

        bool done() const {
            return !more_;
        }

        void clear() {
        }

        bool step() {
            if (!more_ || unread(ready_) == kMaskSlots) {
                return false;
            }
            see_row(p_, turns_.run, arena_ + p_.at_row[0], seen_);
            if (seen_.general) {
                const Band keys = key_block(p_, block_);
                const uint32_t slot = arena_ + mask_slot(p_, given_);
                const uint32_t lines = p_.weights.causal ? 2 : 1;
                for (uint32_t line = 0; line < lines; ++line) {
                    for (uint32_t t = 0; t < keys.count; ++t) {
                        general_tile(
                            p_,
                            seen_,
                            (keys.first + t) * 32,
                            slot + (line * keys.count + t) * 4096,
                            line == 1
                        );
                    }
                }
            }
            cb_push_back(ready_, 1);
            ++given_;
            if (++block_ == p_.blocks) {
                block_ = 0;
                more_ = turns_.next();
            }
            return true;
        }

    private:
        const Attention& p_;
        RowSeen& seen_;
        const uint32_t arena_, ready_;
        Turns turns_;
        uint32_t block_ = 0, given_ = 0;
        bool more_ = false;
    };

}  // namespace nn

#endif
