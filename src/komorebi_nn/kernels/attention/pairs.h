// What an attention's gradients are made of, in either way (backward.h, long.h): pairs
// of a tile of query rows and a tile of keys. Of each, with P = softmax(scale q k^T)
// and m = g . out of a row, P's tile and that of D = scale P (g v^T - m).
#pragma once

#include <stdint.h>

#include "attention.h"

namespace nn {

    // What compute knows of a command.
    struct PairWork {
        uint32_t rows, keys;           // tile rows of a head's queries and keys
        uint32_t share;                // heads of q that a head of k and v has
        uint32_t factor, scale;        // fp32: scale times log2(e), and D's scale
        uint8_t rest_rows, rest_keys;  // of the last tile; 0: all 32
        uint8_t rest_head, rest_value;
        uint8_t head, value;  // tiles across: of q and k, of v
        uint8_t fidelity;
        uint8_t block_rows, block_keys;  // pairs of a block, at most
        uint8_t grid_x, strip;
        uint8_t learns;  // D goes to PairPages' scores: a mask's gradient is asked for
        uint16_t strips;
        // Slots of what stays with a core for a turn, and of what is cast to it.
        uint8_t slots_held, slots_cast, stages, lanes;
        Weights weights;

        // L1, in bytes from the arena's start.
        uint32_t at_mask, at_table, at_row, at_masks, at_blank, at_lines, at_lse;
        uint32_t at_held, at_cast, at_stage, at_turned, at_state, at_p, at_d;
        uint32_t at_sums, at_out;
    };

    // The operands, which the movers read: g's, q's and out's batches are the heads of
    // q; k's and v's those over `share`.
    struct PairPages {
        HeadPages g, q, k, v, out;
        HeadPages scores;  // D's tiles, [rows][keys] of each head of q
        // Dense fp32, a value a row: element lse_first + head lse_step + row.
        uint32_t lse, lse_first, lse_step;
    };

    // With a raw mask at_mask holds the tiles a pair may add (TurnKeys), 8 a mask
    // slot; else those of a row's last keys (LastKeys).
    inline uint32_t hiding_bytes(const PairWork& p) {
        const uint32_t last = p.weights.causal ? kLastKeys : 1;
        return p.weights.lengths ? kMaskSlots * kTurnBytes : last * kBf16Tile;
    }

    inline uint32_t key_tiles(const PairWork& p) {
        return uint32_t(p.head) + p.value;
    }

}  // namespace nn
