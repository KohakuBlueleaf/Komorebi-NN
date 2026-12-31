// A mask alike for all queries of a head, read by the movers from its raw row: the keys
// seen where it is padding, else the tiles that are added to the scores.
#pragma once

#include <stdint.h>

#include "../contract/pages.hpp"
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

    // A command's raw rows: the mask's elements, how many a head has, and 1 over the
    // scale (fp32).
    struct RawRows {
        const HeadPages& mask;
        uint32_t keys, per_scale;

        uint32_t tiles() const {
            return (keys + 31) / 32;
        }
    };

    inline RawRows rows_of(const Weights& w) {
        return {w.mask, row_elements(w), static_cast<uint32_t>(w.mask.column)};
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
    inline uint32_t ask_row(const RawRows& p, uint32_t run, uint32_t to) {
        const HeadPages& mask = p.mask;
        const uint32_t item = item_shift(mask.type), keys = p.keys;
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
    inline void scan_row(const RawRows& p, RowSeen& seen) {
        const uint32_t type = p.mask.type, keys = p.keys;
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
    inline void see_row(const RawRows& p, uint32_t run, uint32_t to, RowSeen& seen) {
        if (seen.run == run) {
            return;
        }
        const HeadPages& mask = p.mask;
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
    inline Range range_of_row(const RawRows& p, const RowSeen& seen) {
        if (seen.general) {
            return {0, p.tiles(), false, false, true};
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

    // A mover's table of its heads, a row each: entry i is of head `heads(i)`. The
    // first rows are asked at once, ahead of the turn's reads.
    template <typename Heads>
    class Table {
    public:
        static constexpr uint32_t kAsked = 4;  // rows at once

        // `count` entries: rows into `buffer`, the table at `table`.
        Table(
            const RawRows& p,
            uint32_t count,
            const Heads& heads,
            uint32_t buffer,
            uint32_t table
        ) :
            p_(p), count_(count), heads_(heads), buffer_(buffer), table_(table) {
        }

        void ask() {
            const HeadPages& mask = p_.mask;
            for (uint32_t i = 0; i < count_ && asked_ < kAsked; ++i) {
                const uint32_t run = heads_(i);
                const int32_t page = batch_page(mask, run);
                if (slot_of(page) != asked_) {
                    continue;
                }
                page_[asked_] = page;
                const uint32_t to = buffer_ + asked_ * stride();
                at_[asked_++] = ask_row(p_, run, to);
            }
        }

        void make() {
            rows_landed();
            RowSeen seen;
            for (uint32_t i = 0; i < count_; ++i) {
                const uint32_t run = heads_(i);
                const uint32_t slot = slot_of(batch_page(p_.mask, run));
                if (slot < asked_) {
                    if (seen.run == ~0u || seen.at != at_[slot]) {
                        seen.at = at_[slot];
                        scan_row(p_, seen);
                    }
                    seen.run = run;
                } else {
                    see_row(p_, run, buffer_, seen);  // over the first's place
                }
                const Range range = range_of_row(p_, seen);
                const uint32_t head = range.head ? seen.first & 31 : 0;
                const uint32_t tail = range.tail ? seen.end & 31 : 0;
                *l1_words(RowTable::entry(table_, i)) = range.word();
                *l1_words(RowTable::entry(table_, i) + 4) = head | tail << 8;
            }
            static_cast<void>(*l1_words(table_));  // it is in L1
        }

    private:
        uint32_t stride() const {
            return (p_.keys << item_shift(p_.mask.type)) + 127 & ~63u;
        }

        // Which asked row `page` is; asked_ where none.
        uint32_t slot_of(int32_t page) const {
            uint32_t slot = 0;
            while (slot < asked_ && page_[slot] != page) {
                ++slot;
            }
            return slot;
        }

        const RawRows p_;
        const uint32_t count_;
        const Heads heads_;
        const uint32_t buffer_, table_;
        uint32_t asked_ = 0;
        int32_t page_[kAsked] = {};
        uint32_t at_[kAsked] = {};
    };

    // An fp32 tile of rows alike: keys [from, from + 32) less the largest and over the
    // scale; -1e30 where hidden, past the keys, or with `later` past a query's own.
    inline void general_tile(
        const RawRows& p, const RowSeen& seen, uint32_t from, uint32_t at, bool later
    ) {
        const uint32_t type = p.mask.type, keys = p.keys;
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

    // A token a block of pairs for compute, as MaskBlocks gives them; where the head's
    // row is general, its tiles first: a line of them, and with causal a second of
    // those on a query's diagonal. Else, where `turns` is given, the tiles that a pair
    // may add (TurnKeys), each slot's at `turns`.
    constexpr uint32_t kNoTiles = ~0u;

    template <typename Core, typename Shape, typename Meets>
    class RowMasks {
    public:
        // `buffer`: where the arena has room for a row.
        RowMasks(
            Core& core,
            const Shape& p,
            const Meets& meets,
            uint32_t arena,
            uint32_t buffer,
            uint32_t turns,
            uint32_t ready,
            RowSeen& seen
        ) :
            p_(p),
            seen_(seen),
            arena_(arena),
            buffer_(buffer),
            turns_(turns),
            ready_(ready),
            meets_(meets) {
            more_ = p.weights.lengths && meets_.next();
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
            see_row(rows_of(p_.weights), meets_.run, arena_ + buffer_, seen_);
            if (seen_.general) {
                add_tiles();
            } else if (turns_ != kNoTiles) {
                hide_ends();
            }
            cb_push_back(ready_, 1);
            ++given_;
            more_ = meets_.next();
            return true;
        }

    private:
        void add_tiles() {
            const HeadLines& keys = meets_.keys;
            const uint32_t slot = arena_ + mask_slot(p_, given_);
            const uint32_t lines = p_.weights.causal ? 2 : 1;
            for (uint32_t line = 0; line < lines; ++line) {
                for (uint32_t t = 0; t < keys.count; ++t) {
                    general_tile(
                        rows_of(p_.weights),
                        seen_,
                        keys.at(t) * 32,
                        slot + (line * keys.count + t) * 4096,
                        line == 1
                    );
                }
            }
        }

        // The slot's tiles, unless it holds them.
        void hide_ends() {
            const uint32_t slot = given_ % kMaskSlots;
            const Range range = range_of_row(rows_of(p_.weights), seen_);
            const uint32_t head = range.head ? seen_.first & 31 : 0;
            const uint32_t tail = range.tail ? seen_.end & 31 : 0;
            const uint32_t hides = head | tail << 8;
            if (hides != filled_[slot]) {
                filled_[slot] = hides;
                fill_turn_tiles(
                    arena_ + turns_ + slot * kTurnBytes, head, tail, p_.weights.causal
                );
            }
        }

        const Shape& p_;
        RowSeen& seen_;
        const uint32_t arena_, buffer_, turns_, ready_;
        Meets meets_;
        uint32_t given_ = 0;
        uint32_t filled_[kMaskSlots] = {~0u, ~0u};  // what each slot's tiles hide
        bool more_ = false;
    };

}  // namespace nn

#endif
