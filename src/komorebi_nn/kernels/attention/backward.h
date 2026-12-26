// An attention's gradients: with P = softmax(scale q k^T), m = g . out of each row and
// D = scale P (g v^T - m), dq = D k, dk = D^T q and dv = P^T g.
// Where one block holds all the keys, D's rows are first made to sum to 0 (center).
#pragma once

#include <stdint.h>

#include "attention.h"

namespace nn {

    struct AttentionBackward {
        // Their batches: g's, q's, out's and dq's the `runs` heads of q; k's, v's,
        // dk's and dv's those over `share`.
        HeadPages g, q, k, v, out, dq, dk, dv;
        uint32_t lse;               // bank address: a line a tile row
        uint32_t runs, rows, keys;  // tile rows of a head's queries and keys
        uint32_t share;             // heads of q that a head of k and v has
        uint32_t key_first;         // the keys are tile rows key_first on of the head's
        uint32_t factor, scale;     // fp32: scale times log2(e), scale
        uint8_t rest_rows, rest_keys;  // of the last tile; 0: all 32
        uint8_t rest_head, rest_value;
        uint8_t head, value;  // tiles across: of q and k, of v
        uint8_t fidelity;
        // Where the keys take several blocks or commands, D's rows cannot be centred
        // over the keys at hand: a pass before, kMeansPass, makes each row's mean m of
        // g v^T under P over all keys, a line a tile row, and the gradients' commands,
        // kGivenMeans, take it in place of g . out. Both kNoPass otherwise.
        uint8_t pass;
        Weights weights;

        // The heads of k are dealt to `strips` strips of `strip` cores of a grid
        // column. A core of a strip takes a band of the rows of each of its heads; the
        // keys are cast to all of them, and their sums of dk and dv are added at the
        // strip: each core holds its share of the tiles when all have sent theirs.
        uint8_t grid_x, strip;
        uint16_t strips;

        uint8_t block_rows, block_keys;  // at once
        uint16_t blocks;
        uint8_t slots_rows, slots_keys, stages, lanes;
        uint8_t chunk;    // tiles of sums a core sends another at once
        uint8_t results;  // tiles of dk and dv written at once
        uint8_t places;   // for a result in L1: compute fills one while one is written

        // L1, in bytes from the arena's start.
        uint32_t at_mask, at_blank, at_lines, at_lse, at_rows, at_turned, at_state;
        uint32_t at_p, at_d, at_dq, at_sums, at_keys, at_stage, at_out, at_masks;
        uint32_t at_came;  // the others' sums, a place for each core of the strip
    };

    static_assert(sizeof(AttentionBackward) <= kBlockBytes);

    enum BackwardPass : uint8_t { kNoPass, kMeansPass, kGivenMeans };

    // A place for a result: a turn's dq, or `results` tiles of dk and dv; of the pass,
    // a turn's means, a tile a row.
    inline uint32_t result_bytes(const AttentionBackward& p) {
        if (p.pass == kMeansPass) {
            return uint32_t(p.block_rows) * kSumBytes;
        }
        const uint32_t dq = uint32_t(p.block_rows) * p.head * tile_bytes(p.dq.type);
        const uint32_t dk = p.results * tile_bytes(p.dk.type);
        return dq > dk ? dq : dk;
    }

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

    // Turns of a head's queries: as many on every core of a strip.
    inline uint32_t head_turns(const AttentionBackward& p) {
        const uint32_t longest = (p.rows + p.strip - 1) / p.strip;
        return (longest + p.block_rows - 1) / p.block_rows;
    }

    // What core `core` of the grid does.
    struct BackwardSeat {
        bool in;
        uint32_t x;
        Strip strip;
        Band heads;  // of k

        BackwardSeat(const AttentionBackward& p, uint32_t core) {
            x = core % p.grid_x;
            const uint32_t y = core / p.grid_x, down = y / p.strip;
            const uint32_t number = down * p.grid_x + x;
            strip = {down * p.strip, p.strip, y - down * p.strip};
            in = number < p.strips;
            heads = in ? band(p.runs / p.share, p.strips, number) : Band{0, 0};
        }

        // The grid's core of the strip's rank `rank`.
        uint32_t core_of(const AttentionBackward& p, uint32_t rank) const {
            return (strip.first + rank) * p.grid_x + x;
        }
    };

    inline uint32_t table_entries(const AttentionBackward& p) {
        const uint32_t heads = p.runs / p.share;
        return (heads + p.strips - 1) / p.strips * p.share;
    }

    // With a raw mask at_mask holds: each slot's 8 turn tiles, then mover A's table
    // (RowTable), then its row buffer.
    inline uint32_t turns_at(const AttentionBackward& p) {
        return p.at_mask;
    }

    inline uint32_t table_at(const AttentionBackward& p, uint32_t) {
        return p.at_mask + p.slots_rows * kTurnBytes;
    }

    // The turns of a core, one after the other: for each head of k, for each head of q
    // that shares it, this core's rows of it, block_rows at a time. The cores of a
    // strip have as many turns, some without a row.
    class BackwardTurns {
    public:
        uint32_t head = 0, run = 0;  // the head of k and of q
        uint32_t first = 0, count = 0;
        bool begins = false, ends = false;  // the first, the last turn of its head of k

        BackwardTurns(const AttentionBackward& p, const BackwardSeat& here) :
            p_(p),
            heads_(here.heads),
            rows_(band(p.rows, p.strip, here.strip.rank)),
            each_(head_turns(p)) {
        }

        bool next() {
            const uint32_t turns = p_.share * each_;
            if (number_ == heads_.count * turns) {
                return false;
            }
            const uint32_t at = number_ / turns, within = number_ - at * turns;
            const uint32_t shared = within / each_, turn = within - shared * each_;
            head = heads_.first + at;
            run = head * p_.share + shared;
            const uint32_t past = turn * p_.block_rows;
            const uint32_t left = past < rows_.count ? rows_.count - past : 0;
            first = rows_.first + past;
            count = left < p_.block_rows ? left : p_.block_rows;
            begins = within == 0;
            ends = within + 1 == turns;
            ++number_;
            return true;
        }

    private:
        const AttentionBackward& p_;
        const Band heads_, rows_;
        const uint32_t each_;
        uint32_t number_ = 0;
    };

    // Blocks of keys a core takes: every block of every turn, or where there is one, it
    // once a head of k.
    inline uint32_t key_chunks(const AttentionBackward& p, const BackwardSeat& here) {
        const uint32_t blocks = key_blocks(p);
        const uint32_t each = blocks == 1 ? 1 : p.share * head_turns(p) * blocks;
        return here.heads.count * each;
    }

    // The exchange of a head's sums: each core of the strip owns a part of all the
    // tiles and is sent the others' `chunk` tiles of it in each round.
    inline uint32_t sum_tiles(const AttentionBackward& p) {
        return p.keys * key_tiles(p);
    }

    inline uint32_t sum_rounds(const AttentionBackward& p) {
        const uint32_t most = (sum_tiles(p) + p.strip - 1) / p.strip;
        return p.strip > 1 ? (most + p.chunk - 1) / p.chunk : 0;
    }

    // The tiles of round `round` of the part `rank` owns.
    inline Band sum_round(const AttentionBackward& p, uint32_t rank, uint32_t round) {
        const Band own = band(sum_tiles(p), p.strip, rank);
        const uint32_t past = round * p.chunk;
        const uint32_t left = past < own.count ? own.count - past : 0;
        return {own.first + past, left < p.chunk ? left : p.chunk};
    }

}  // namespace nn
