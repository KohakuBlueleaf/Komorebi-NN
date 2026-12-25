// An attention's gradients: with P = softmax(scale q k^T), m = g . out of each row and
// D = scale P (g v^T - m), dq = D k, dk = D^T q and dv = P^T g.
#pragma once

#include <stdint.h>

#include "attention.h"

namespace nn {

    struct AttentionBackward {
        Pages g, q, k, v, out, dq, dk, dv;  // their batches: `runs` heads; dk and dv:
                                            // `parts` times as many
        uint32_t lse;                       // bank address: a line a tile row
        uint32_t runs, rows, keys;          // tile rows of a head's queries and keys
        uint32_t parts;                     // cores that share a head's rows
        uint32_t cores;
        uint32_t factor, scale;        // fp32: scale times log2(e), scale
        uint8_t rest_rows, rest_keys;  // of the last tile; 0: all 32
        uint8_t rest_head, rest_value;
        uint8_t head, value;  // tiles across: of q and k, of v
        uint8_t fidelity;
        uint8_t block_rows, block_keys;  // at once
        uint8_t slots_rows, slots_keys;
        uint8_t results;  // tiles of dk and dv written at once

        // L1, in bytes from the arena's start.
        uint32_t at_mask, at_blank, at_lines, at_lse, at_rows, at_turned, at_state;
        uint32_t at_p, at_d, at_dq, at_sums, at_keys, at_out;
    };

    static_assert(sizeof(AttentionBackward) <= kBlockBytes);

    // Tiles of a turn's row: q's, g's, out's.
    inline uint32_t row_tiles(const AttentionBackward& p) {
        return uint32_t(p.head) + 2 * uint32_t(p.value);
    }

    inline uint32_t key_tiles(const AttentionBackward& p) {
        return uint32_t(p.head) + p.value;
    }

    // Blocks of keys; one stays in L1 for all turns of a head.
    inline uint32_t key_blocks(const AttentionBackward& p) {
        return (p.keys + p.block_keys - 1) / p.block_keys;
    }

    inline Band keys_of(const AttentionBackward& p, uint32_t block) {
        return ProductBlock::cut(
            {0, p.keys}, false, block * p.block_keys, p.block_keys
        );
    }

    // A core's turns, some rows of a head each.
    class BackwardTurns {
    public:
        uint32_t run = 0, part = 0;
        uint32_t first = 0, count = 0;      // rows of the head
        bool begins = false, ends = false;  // the first, the last of its head's part

        BackwardTurns(const AttentionBackward& p, uint32_t core) :
            p_(p), units_(band(p.runs * p.parts, p.cores, core)) {
        }

        bool next() {
            if (left_ == 0) {
                if (unit_ == units_.count) {
                    return false;
                }
                const uint32_t unit = units_.first + unit_++;
                run = unit / p_.parts;
                part = unit - run * p_.parts;
                const Band rows = band(p_.rows, p_.parts, part);
                first = rows.first;
                count = 0;
                left_ = rows.count;
                begins = true;
            } else {
                begins = false;
            }
            first += count;
            count = left_ < p_.block_rows ? left_ : p_.block_rows;
            left_ -= count;
            ends = left_ == 0;
            return true;
        }

    private:
        const AttentionBackward& p_;
        const Band units_;
        uint32_t unit_ = 0, left_ = 0;
    };

}  // namespace nn
