// Attention: out[i] = sum over j of softmax(scale q[i] k[j]) v[j], for the query tile
// rows of many heads, dealt to the cores as flow.h says.
#pragma once

#include <stdint.h>

#include "../contract/product.h"
#include "flow.h"

namespace nn {

    constexpr uint32_t kBf16Tile = 2048;
    constexpr uint32_t kLineBytes = 128;           // a tile row's logarithms, fp32
    constexpr uint32_t kBlockSteps = 4;            // of a block of keys, at most
    constexpr uint32_t kStates = kBlockSteps + 1;  // a row's that are kept
    constexpr uint32_t kTurnRows = 13;             // of a turn

    // Pages of ready_a, ready_b and stepped (kernels.py). Compute waits for several
    // tokens at once, which must be able to lie there: of keys, a block's steps; of
    // pack's items, those between two waits, the steps of two units.
    constexpr uint32_t kReady = 16;
    static_assert(2 * kBlockSteps <= kReady);

    constexpr uint32_t kBands = 8;  // a tile's rows in fours

    // The fours that hold a tile's first `rest` rows; 0: all of them.
    inline uint32_t bands_of(uint32_t rest) {
        return rest == 0 ? kBands : (rest + 3) / 4;
    }

    // Pages of a batch of heads: two loops at most, so that a command's words stay few.
    struct HeadPages {
        uint32_t address;
        int32_t first, row, column;
        uint32_t sizes[2];
        int32_t steps[2];
        uint8_t type, loops;
    };

    // What a head's weights are besides softmax(scale q k^T).
    struct Weights {
        // Added to the scores, already over the scale: a head's [rows][keys], bf16 or
        // fp32 tiles; -1e30 where a query does not see a key.
        HeadPages mask;
        uint8_t masked, causal;  // causal: query r sees keys 0 .. r
        // Or a mask alike for all queries of a head, its raw rows (`mask`: elements),
        // which the movers read: padding says what keys are seen, else it is added.
        uint8_t lengths;

        // Dropout: a weight's number is its batch, head, query and key times the steps
        // (even; a key's 1), and it is kept where that draw is below `below`, of 2^16.
        uint8_t drops;
        uint32_t heads;  // of a batch
        uint32_t batch_step, head_step, row_step;
        uint32_t counter[2], key[2];
        uint32_t below;
        uint32_t times;  // fp32: of the weights kept

        // Or the mask as the call has it, where `per` is not 0: compute adds to a row
        // what `rise` says, its largest value's negative (tiles like the mask's, one a
        // tile row, whose columns are alike), and takes it times per, 1 / scale.
        uint32_t per;  // fp32
        HeadPages rise;

        uint32_t head_number(uint32_t run) const {
            return run / heads * batch_step + run % heads * head_step;
        }

        // The number of a tile's first weight.
        uint32_t number(uint32_t head_first, uint32_t row, uint32_t key) const {
            return head_first + 32 * (row * row_step + key);
        }

        // Key tiles that a tile row of queries sees any of.
        uint32_t seen(uint32_t row, uint32_t keys) const {
            return causal && row < keys ? row + 1 : keys;
        }

        // Tile rows of the mask for `rows` of queries: one where they are all alike;
        // of a raw row, with causal, a second for the diagonal.
        uint32_t mask_rows(uint32_t rows) const {
            return lengths ? 1 + causal : mask.row == 0 ? 1 : rows;
        }
    };

    // The tiles at at_mask that are added to the scores of a row's last keys: keys past
    // the end, those after the query, both.
    enum LastKeys : uint8_t { kRestKeys, kLaterKeys, kRestAndLater, kLastKeys };

    // Which of them key tile `key` of tile row `row` needs; kLastKeys: none.
    inline uint32_t last_keys(
        const Weights& w, uint32_t row, uint32_t key, uint32_t keys, uint32_t rest
    ) {
        const bool later = w.causal && key == row;
        const bool past = rest != 0 && key + 1 == keys && !w.masked;
        return (
            later
                ? (past ? kRestAndLater : kLaterKeys)
                : past
                    ? kRestKeys
                    : kLastKeys
        );
    }

    // What a turn with a raw mask sees: key tiles [first, first + tiles) of its head,
    // what to hide in the first and last, or all of them with the row's tiles added.
    struct Range {
        uint32_t first, tiles;
        bool head, tail, general;

        uint32_t word() const {
            return (
                first | tiles << 12 | uint32_t(head) << 24 | uint32_t(tail) << 25 |
                uint32_t(general) << 26
            );
        }

        static Range of(uint32_t word) {
            return {
                word & 0xFFF,
                word >> 12 & 0xFFF,
                (word >> 24 & 1) != 0,
                (word >> 25 & 1) != 0,
                (word >> 26 & 1) != 0
            };
        }
    };

    // What the heads of a core's runs see, a range each and the columns hidden in its
    // ends.
    struct RowTable {
        static constexpr uint32_t kEach = 8;  // bytes

        static uint32_t entry(uint32_t at, uint32_t i) {
            return at + i * kEach;
        }
    };

    // What a tile of a turn's steps hides, a bit each: its index among them.
    enum TurnKeys : uint8_t { kHideTail = 1, kHideLater = 2, kHideHead = 4 };

    // `heads` heads of queries on the cores as the flow deals them.
    struct Attention : Flow {
        HeadPages q, k, v, out;  // their batches
        uint32_t rest;           // keys of the last key tile; 0: all 32
        uint32_t rest_head;      // columns of q's last tile; 0: all 32
        uint32_t rest_rows;      // queries of the last query tile row; 0: all 32
        uint32_t lse;  // bank address of the rows' logarithms, a line a tile row; or 0
        uint32_t scale;  // fp32: of a score, times log2(e)
        Weights weights;
        uint8_t head, value;  // tiles across: of q and k, of v
        uint8_t fidelity;
        uint8_t slots_q;      // runs whose queries are held
        uint8_t hands_norms;  // a step's keys go along a chain with their norm

        // L1, in bytes from the arena's start.
        uint32_t at_q, at_k, at_p, at_state, at_sum, at_out;
        uint32_t at_ones;   // the column of ones beside v
        uint32_t at_plain;  // the state of rows whose powers the short form made
        uint32_t at_come;   // states of other cores, by round and row
        uint32_t at_lse, at_line;
        uint32_t at_kept, at_masks;  // P after dropout; two slots of mask tiles
        uint32_t at_table, at_row;   // with a raw mask: its heads' RowTable; its rows
        uint32_t at_norm;            // a tile the largest norm of rows is read from
        uint32_t at_norms;           // NormPlaces
        // The short form takes a block of keys while the bits of the largest |q row|^2
        // and |k row|^2, fp32 shifted right by 8, add to at most this; -1: never.
        int32_t short_limit;
    };

    static_assert(sizeof(Attention) <= kBlockBytes);

    // The largest |row|^2 of a step of keys, by slot and step.
    struct NormPlace {
        uint32_t bits;     // fp32, or kNotMade
        uint32_t block;    // the core made it: of its block of that number, and 1
        uint32_t none[2];  // a write to another core needs 16 bytes' alignment
    };

    constexpr uint32_t kNormPlaces = kKeySlots * kBlockSteps;
    constexpr uint32_t kNotMade = 0x7FFFFFFF;  // who needs it makes it

    // What mover A tells compute of a step of keys that the core has read itself.
    struct OwnStep {
        uint32_t keys, step;  // of its block; which of its steps
        bool last;            // it has the head's last key
        uint32_t next;        // the block of the next such step, by its number

        uint32_t word() const {
            return keys | step << 4 | uint32_t(last) << 8 | next << 16;
        }

        static OwnStep of(uint32_t word) {
            return {word & 15, word >> 4 & 15, (word >> 8 & 1) != 0, word >> 16};
        }
    };

    constexpr uint32_t kNoBlock = 0xFFFF;
    static_assert(kStep * kBlockSteps < 16);

    // Place `place`: slot kBlockSteps + step.
    inline uint32_t norm_place(const Attention& p, uint32_t place) {
        return p.at_norms + place * sizeof(NormPlace);
    }

    constexpr uint32_t kTurnBytes = 8 * kBf16Tile;  // a slot's turn tiles

    // A place of the arena: a multiple of 64, as the DRAM's reads need their targets.
    template <typename T>
    constexpr T aligned(T bytes) {
        return (bytes + 63) / 64 * 64;
    }

    inline uint32_t table_entries(const Attention& p) {
        return nn_runs(&p, 0);
    }

    template <typename Shape>
    inline uint32_t table_bytes(const Shape& p) {
        return aligned(table_entries(p) * RowTable::kEach);
    }

    // The raw rows' elements: kept in the mask's row, and 1 over the scale (fp32) in
    // its column.
    inline uint32_t row_elements(const Weights& w) {
        return static_cast<uint32_t>(w.mask.row);
    }

    inline uint32_t row_bytes(const Weights& w) {
        return aligned(4 * (row_elements(w) * 4 + 128));  // four rows at once
    }

    // The bytes of a slot of keys: its steps one behind the other, that one write hands
    // each on: k's [head][keys], then v's [keys][value], of up to kStep keys.
    inline uint32_t slot_bytes(const Attention& p) {
        return p.block_keys * (uint32_t(p.head) + p.value) * kBf16Tile;
    }

    // In a slot of `keys` keys, those in the step of key `key`; and the tile where k's
    // first of `key` lies, the next of its tiles so many behind; and v's first.
    inline uint32_t step_keys(uint32_t keys, uint32_t key) {
        return nn_least(keys - key / kStep * kStep, kStep);
    }

    inline uint32_t key_tile(const Attention& p, uint32_t key) {
        const uint32_t step = key / kStep;
        return step * kStep * (uint32_t(p.head) + p.value) + (key - step * kStep);
    }

    inline uint32_t value_tile(const Attention& p, uint32_t keys, uint32_t key) {
        const uint32_t step = key / kStep;
        return (
            step * kStep * (uint32_t(p.head) + p.value) +
            step_keys(keys, key) * p.head + (key - step * kStep) * p.value
        );
    }

    // Where a step of keys lies in the arena.
    inline uint32_t step_place(const Attention& p, uint32_t slot, uint32_t step) {
        return p.at_k + slot * slot_bytes(p) + key_tile(p, step * kStep) * kBf16Tile;
    }

    // Tiles of a row's state as it goes from core to core: v, then its sums.
    inline uint32_t state_tiles(const Attention& p) {
        return p.value + 2u;
    }

    // Where the state of row `row` of a run comes in round `round`.
    inline uint32_t come_at(const Attention& p, uint32_t round, uint32_t row) {
        return (p.at_come + (round * p.block_rows + row) * state_tiles(p) * kSumBytes);
    }

    // Where the mask's tiles of block `number` of a core's lie, [rows][keys].
    constexpr uint32_t kMaskSlots = 2;

    template <typename Shape>
    inline uint32_t mask_bytes(const Shape& p) {
        const Weights& w = p.weights;
        // behind the mask's tiles those of `rise`
        const uint32_t across = p.block_keys + (w.per != 0);
        const uint32_t tiles = w.mask_rows(p.block_rows) * across;
        return (
            w.masked || w.lengths
                ? kMaskSlots * tiles * tile_bytes(w.lengths ? kFp32 : w.mask.type)
                : 0
        );
    }

    template <typename Shape>
    inline uint32_t mask_slot(const Shape& p, uint32_t number) {
        return p.at_masks + number % kMaskSlots * (mask_bytes(p) / kMaskSlots);
    }

    // Some tile rows of a head, `step` apart.
    struct HeadLines {
        uint32_t first, count, step;

        uint32_t at(uint32_t i) const {
            return first + i * step;
        }

        // How many of them lie before tile row `end`.
        uint32_t before(uint32_t end) const {
            const uint32_t n = end > first ? (end - first + step - 1) / step : 0;
            return n < count ? n : count;
        }
    };

    // What an attention deals to its cores: tile rows of so many heads, so many of one
    // at once.
    struct Dealing {
        uint32_t heads, rows, most;
    };

    // What core `core` of the grid does.
    struct AttentionSeat {
        bool in;
        uint32_t x;
        Strip strip;
        Band rows;  // of its strip, counted through all heads

        template <typename Shape>
        AttentionSeat(const Shape& p, uint32_t core) {
            x = core % p.grid_x;
            const uint32_t y = core / p.grid_x, down = y / p.strip;
            const uint32_t number = down * p.grid_x + x;
            strip = {down * p.strip, p.strip, y - down * p.strip};
            in = number < p.strips;
            const Dealing all = dealing(p);
            rows = in ? band(all.heads * all.rows, p.strips, number) : Band{0, 0};
        }
    };

    // The turns of a core, one after the other; its strip's cores have as many.
    class Turns {
    public:
        uint32_t run = 0;               // the head
        uint32_t first = 0, count = 0;  // this core's rows of it, `strip` apart

        template <typename Shape>
        Turns(const Shape& p, const AttentionSeat& here) :
            all_(dealing(p)),
            cores_(p.strip),
            rank_(here.strip.rank),
            begin_(here.rows.first),
            end_(here.rows.first + here.rows.count),
            next_(begin_) {
        }

        bool next() {
            if (next_ == end_) {
                return false;
            }
            run = next_ / all_.rows;
            const uint32_t row = next_ - run * all_.rows;
            uint32_t some = all_.most * cores_;
            some = some < all_.rows - row ? some : all_.rows - row;
            some = some < end_ - next_ ? some : end_ - next_;
            const uint32_t dealt = (next_ - begin_) % cores_;
            const uint32_t skip = (rank_ + cores_ - dealt) % cores_;
            first = row + skip;
            count = some > skip ? (some - skip + cores_ - 1) / cores_ : 0;
            next_ += some;
            return true;
        }

        HeadLines lines() const {
            return {first, count, cores_};
        }

    private:
        const Dealing all_;
        const uint32_t cores_, rank_, begin_, end_;
        uint32_t next_;
    };

    template <typename Shape>
    inline uint32_t turns_of(const Shape& p, const AttentionSeat& here) {
        uint32_t n = 0;
        for (Turns turns(p, here); turns.next(); ++n) {
            ;
        }
        return n;
    }

    // The blocks of a core's runs that any of its rows sees.
    class FlowBlocks {
    public:
        uint32_t run = 0;  // the head
        HeadLines rows{}, keys{};

        FlowBlocks(const Flow& p, const FlowSeat& here) :
            all_{p, here}, runs_(p, here) {
        }

        bool next() {
            while (at_ == count_) {
                if (!runs_.next()) {
                    return false;
                }
                const FlowRun& now = runs_.run;
                at_ = 0;
                count_ = nn_blocks(&all_.p, all_.seen(now.first + now.count));
                run = now.head;
                rows = {now.first, now.count, 1};
            }
            const Band some = all_.block(at_++);
            keys = {some.first, some.count, 1};
            return true;
        }

    private:
        const FlowKeys all_;
        FlowRuns runs_;
        uint32_t at_ = 0, count_ = 0;
    };

}  // namespace nn
