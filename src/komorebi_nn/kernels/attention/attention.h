// Attention: out[i] = sum over j of softmax(scale q[i] k[j]) v[j], for the query tile
// rows of many heads. A row stays on one core; keys and values are cast to all that
// need them.
#pragma once

#include <stdint.h>

#include "../contract/product.h"

namespace nn {

    constexpr uint32_t kBf16Tile = 2048;
    constexpr uint32_t kLineBytes = 128;  // a tile row's logarithms, fp32
    constexpr uint32_t kStep = 3;  // key tiles at once in Dst, the row's state a fourth
    constexpr uint32_t kBlockSteps = 4;            // of a block of keys, at most
    constexpr uint32_t kStates = kBlockSteps + 1;  // a row's that are kept
    constexpr uint32_t kTurnRows = 13;             // of a turn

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

    // What the heads of a core's turns see, from its first head on: each a range and
    // the columns hidden in its ends.
    struct RowTable {
        static constexpr uint32_t kEach = 8;  // bytes

        static uint32_t entry(uint32_t at, uint32_t i) {
            return at + i * kEach;
        }
    };

    // What a tile of a turn's steps hides, a bit each: its index among them.
    enum TurnKeys : uint8_t { kHideTail = 1, kHideLater = 2, kHideHead = 4 };

    struct Attention {
        HeadPages q, k, v, out;     // their batches: the heads, `runs` of them
        uint32_t runs, rows, keys;  // tile rows of one head's queries and keys
        uint32_t share;             // heads of q that a head of k and v has
        uint32_t rest;              // keys of the last key tile; 0: all 32
        uint32_t rest_head;         // columns of q's last tile; 0: all 32
        uint32_t rest_rows;         // queries of the last query tile row; 0: all 32
        uint32_t lse;  // bank address of the rows' logarithms, a line a tile row; or 0
        uint32_t scale;  // fp32: of a score, times log2(e)
        Weights weights;
        uint8_t head, value;  // tiles across: of q and k, of v
        uint8_t fidelity;

        // `strips` parts of `strip` cores of a grid column, each with a band of the
        // rows of all heads, dealt out to its cores one by one.
        uint8_t grid_x, strip;
        uint16_t strips;

        // A turn: at most block_rows rows a core, all of one head, against its keys in
        // blocks of block_keys tiles, the first of first_keys.
        uint8_t block_rows, block_keys, first_keys;
        uint16_t blocks;
        uint8_t slots_q, slots_k, stages, lanes;

        // L1, in bytes from the arena's start.
        uint32_t at_q, at_k, at_stage, at_ones, at_mask, at_p, at_state, at_sum, at_out;
        uint32_t at_lse, at_line;
        uint32_t at_kept, at_masks;  // P after dropout; two slots of mask tiles
        uint32_t at_norm;            // a tile the largest norm of rows is read from
        // The short form takes a block of keys while the bits of the largest |q row|^2
        // and |k row|^2, fp32 shifted right by 8, add to at most this; -1: never.
        int32_t short_limit;
    };

    static_assert(sizeof(Attention) <= kBlockBytes);

    constexpr uint32_t kTurnBytes = 8 * kBf16Tile;  // a slot's turn tiles

    // A place of the arena: a multiple of 64, as the DRAM's reads need their targets.
    template <typename T>
    constexpr T aligned(T bytes) {
        return (bytes + 63) / 64 * 64;
    }

    // The most heads a core's table holds.
    inline uint32_t table_entries(const Attention& p) {
        return (p.runs * p.rows + p.strips - 1) / p.strips / p.rows + 2;
    }

    // With a raw mask at_mask holds, in place of its tiles: each q slot's 8 turn
    // tiles, then each mover's table (RowTable), then each mover's row buffer.
    inline uint32_t turns_at(const Attention& p) {
        return p.at_mask;
    }

    template <typename Shape>
    inline uint32_t table_bytes(const Shape& p) {
        return aligned(table_entries(p) * RowTable::kEach);
    }

    inline uint32_t table_at(const Attention& p, uint32_t mover) {
        return p.at_mask + p.slots_q * kTurnBytes + mover * table_bytes(p);
    }

    // The raw rows' elements: kept in the mask's row, and 1 over the scale (fp32) in
    // its column.
    inline uint32_t row_elements(const Weights& w) {
        return static_cast<uint32_t>(w.mask.row);
    }

    inline uint32_t row_bytes(const Weights& w) {
        return aligned(4 * (row_elements(w) * 4 + 128));  // four rows at once
    }

    // The tiles of a block of `keys` key tiles: k's [head][keys], then v's
    // [keys][value].
    inline uint32_t block_tiles(const Attention& p, uint32_t keys) {
        return keys * (uint32_t(p.head) + p.value);
    }

    // Of an attention, or of its gradients.
    template <typename Shape>
    inline Band key_block(const Shape& p, uint32_t block) {
        return ProductBlock::cut(
            {0, p.keys}, false, block * p.block_keys, p.block_keys
        );
    }

    // An attention's first block is small: compute starts on it while the rest lands.
    // Of `keys` key tiles, counted from the first of them.
    inline Band key_block(const Attention& p, uint32_t block, uint32_t keys) {
        const uint32_t at = block == 0 ? 0 : p.first_keys + (block - 1) * p.block_keys;
        return ProductBlock::cut(
            {0, keys}, false, at, block == 0 ? p.first_keys : p.block_keys
        );
    }

    inline Band key_block(const Attention& p, uint32_t block) {
        return key_block(p, block, p.keys);
    }

    // Blocks of keys of a turn.
    template <typename Shape>
    inline uint32_t key_blocks_of(const Shape& p) {
        return (p.keys + p.block_keys - 1) / p.block_keys;
    }

    inline uint32_t key_blocks_of(const Attention& p) {
        return p.blocks;
    }

    // Where the mask's tiles of block `number` of a core's lie, [rows][keys].
    constexpr uint32_t kMaskSlots = 2;

    template <typename Shape>
    inline uint32_t mask_bytes(const Shape& p) {
        const uint32_t tiles = p.weights.mask_rows(p.block_rows) * p.block_keys;
        const Weights& w = p.weights;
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

    // What core `core` of the grid does.
    struct AttentionSeat {
        bool in;
        uint32_t x;
        Strip strip;
        Band rows;  // of its strip, counted through all heads

        AttentionSeat(const Attention& p, uint32_t core) {
            x = core % p.grid_x;
            const uint32_t y = core / p.grid_x, down = y / p.strip;
            const uint32_t number = down * p.grid_x + x;
            strip = {down * p.strip, p.strip, y - down * p.strip};
            in = number < p.strips;
            rows = in ? band(p.runs * p.rows, p.strips, number) : Band{0, 0};
        }
    };

    // The turns of a core, one after the other; its strip's cores have as many.
    class Turns {
    public:
        uint32_t run = 0;               // the head
        uint32_t first = 0, count = 0;  // this core's rows of it, `strip` apart

        Turns(const Attention& p, const AttentionSeat& here) :
            p_(p), here_(here), end_(here.rows.first + here.rows.count) {
            next_ = here.rows.first;
        }

        bool next() {
            if (next_ == end_) {
                return false;
            }
            run = next_ / p_.rows;
            const uint32_t row = next_ - run * p_.rows, cores = p_.strip;
            uint32_t some = uint32_t(p_.block_rows) * cores;
            some = some < p_.rows - row ? some : p_.rows - row;
            some = some < end_ - next_ ? some : end_ - next_;
            const uint32_t dealt = (next_ - here_.rows.first) % cores;
            const uint32_t skip = (here_.strip.rank + cores - dealt) % cores;
            first = row + skip;
            count = some > skip ? (some - skip + cores - 1) / cores : 0;
            next_ += some;
            return true;
        }

    private:
        const Attention& p_;
        const AttentionSeat& here_;
        uint32_t next_;
        const uint32_t end_;
    };

    inline uint32_t turns_of(const Attention& p, const AttentionSeat& here) {
        uint32_t n = 0;
        for (Turns turns(p, here); turns.next(); ++n) {
            ;
        }
        return n;
    }

}  // namespace nn
