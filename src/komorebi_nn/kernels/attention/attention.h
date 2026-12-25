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

    struct Attention {
        Pages q, k, v, out;         // their batches: the heads, `runs` of them
        uint32_t runs, rows, keys;  // tile rows of one head's queries and keys
        uint32_t rest;              // keys of the last key tile; 0: all 32
        uint32_t rest_head;         // columns of q's last tile; 0: all 32
        uint32_t lse;  // bank address of the rows' logarithms, a line a tile row; or 0
        uint32_t scale;       // fp32: of a score, times log2(e)
        uint8_t head, value;  // tiles across: of q and k, of v
        uint8_t fidelity;

        // `strips` parts of `strip` cores of a grid column, each with a band of the
        // rows of all heads, dealt out to its cores one by one.
        uint8_t grid_x, strip;
        uint16_t strips;

        // A turn: at most block_rows rows a core, all of one head, against its keys in
        // blocks of block_keys tiles.
        uint8_t block_rows, block_keys;
        uint16_t blocks;
        uint8_t slots_q, slots_k, stages, lanes;

        // L1, in bytes from the arena's start.
        uint32_t at_q, at_k, at_stage, at_ones, at_mask, at_p, at_state, at_sum, at_out;
        uint32_t at_lse, at_line;
    };

    static_assert(sizeof(Attention) <= kBlockBytes);

    // The tiles of a block of `keys` key tiles: k's [head][keys], then v's
    // [keys][value].
    inline uint32_t block_tiles(const Attention& p, uint32_t keys) {
        return keys * (uint32_t(p.head) + p.value);
    }

    inline Band key_block(const Attention& p, uint32_t block) {
        return ProductBlock::cut(
            {0, p.keys}, false, block * p.block_keys, p.block_keys
        );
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
