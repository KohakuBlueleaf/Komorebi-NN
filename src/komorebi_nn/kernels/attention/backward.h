// An attention's gradients in one command: dq = D k, dk = D^T q and dv = P^T g, D's
// rows first made to sum to 0 (center). All keys of a head, and the sums of their dk
// and dv, lie in each core that has rows of it; long.h's are for more keys.
#pragma once

#include <stdint.h>

#include "pairs.h"

namespace nn {

    // The heads of k are dealt to `strips` strips of `strip` cores of a grid column. A
    // core of a strip takes a band of the rows of each of its heads, block_rows at
    // once; the keys are cast to all of them, and their sums of dk and dv are added at
    // the strip: each core holds its share of the tiles when all have sent theirs.
    struct BackwardWork : PairWork {
        uint32_t runs;     // heads of q
        uint8_t chunk;     // tiles of sums a core sends another at once
        uint8_t results;   // tiles of dk and dv written at once
        uint8_t places;    // for a result in L1: compute fills one while one is written
        uint32_t at_dq;    // dq's sums, then r a row
        uint32_t at_came;  // the others' sums, a place for each core of the strip
    };

    struct AttentionBackward : BackwardWork, PairPages {
        HeadPages dq, dk, dv;
    };

    static_assert(sizeof(AttentionBackward) <= kBlockBytes);

    // A place for a result: a turn's dq, or `results` tiles of dk and dv.
    inline uint32_t result_bytes(const BackwardWork& p) {
        const uint32_t dq = uint32_t(p.block_rows) * p.head;
        return (dq > p.results ? dq : p.results) * kBf16Tile;
    }

    // Tiles of a turn's row: q's, g's, out's.
    inline uint32_t held_tiles(const BackwardWork& p) {
        return key_tiles(p) + p.value;
    }

    // Turns of a head's queries: as many on every core of a strip.
    inline uint32_t head_turns(const BackwardWork& p) {
        const uint32_t longest = (p.rows + p.strip - 1) / p.strip;
        return (longest + p.block_rows - 1) / p.block_rows;
    }

    // What core `core` of the grid does.
    struct BackwardSeat {
        bool in;
        uint32_t x;
        Strip strip;
        Band heads;  // of k

        BackwardSeat(const BackwardWork& p, uint32_t core) {
            x = core % p.grid_x;
            const uint32_t y = core / p.grid_x, down = y / p.strip;
            const uint32_t number = down * p.grid_x + x;
            strip = {down * p.strip, p.strip, y - down * p.strip};
            in = number < p.strips;
            heads = in ? band(p.runs / p.share, p.strips, number) : Band{0, 0};
        }

        // The grid's core of the strip's rank `rank`.
        uint32_t core_of(const BackwardWork& p, uint32_t rank) const {
            return (strip.first + rank) * p.grid_x + x;
        }
    };

    inline uint32_t table_entries(const BackwardWork& p) {
        const uint32_t heads = p.runs / p.share;
        return (heads + p.strips - 1) / p.strips * p.share;
    }

    // The turns of a core, one after the other: for each head of k, for each head of q
    // that shares it, this core's rows of it, block_rows at a time, with all keys. The
    // cores of a strip have as many turns, some without a row.
    class BackwardTurns {
    public:
        uint32_t head = 0, run = 0;  // the head of k and of q
        HeadLines rows{}, keys{};
        bool begins = false, ends = false;  // the first, the last turn of its head of k

        BackwardTurns(const BackwardWork& p, const BackwardSeat& here) :
            keys{0, p.keys, 1},
            heads_(here.heads),
            rows_(band(p.rows, p.strip, here.strip.rank)),
            each_(head_turns(p)),
            share_(p.share),
            most_(p.block_rows) {
        }

        bool next() {
            const uint32_t turns = share_ * each_;
            if (number_ == heads_.count * turns) {
                return false;
            }
            const uint32_t at = number_ / turns, within = number_ - at * turns;
            const uint32_t shared = within / each_, turn = within - shared * each_;
            head = heads_.first + at;
            run = head * share_ + shared;
            const uint32_t past = turn * most_;
            const uint32_t left = past < rows_.count ? rows_.count - past : 0;
            rows = {rows_.first + past, left < most_ ? left : most_, 1};
            begins = within == 0;
            ends = within + 1 == turns;
            ++number_;
            return true;
        }

        HeadLines lines() const {
            return rows;
        }

    private:
        const Band heads_, rows_;
        const uint32_t each_, share_, most_;
        uint32_t number_ = 0;
    };

    // The exchange of a head's sums: each core of the strip owns a part of all the
    // tiles and is sent the others' `chunk` tiles of it in each round.
    inline uint32_t sum_tiles(const BackwardWork& p) {
        return p.keys * key_tiles(p);
    }

    inline uint32_t sum_rounds(const BackwardWork& p) {
        const uint32_t most = (sum_tiles(p) + p.strip - 1) / p.strip;
        return p.strip > 1 ? (most + p.chunk - 1) / p.chunk : 0;
    }

    // The tiles of round `round` of the part `rank` owns.
    inline Band sum_round(const BackwardWork& p, uint32_t rank, uint32_t round) {
        const Band own = band(sum_tiles(p), p.strip, rank);
        const uint32_t past = round * p.chunk;
        const uint32_t left = past < own.count ? own.count - past : 0;
        return {own.first + past, left < p.chunk ? left : p.chunk};
    }

}  // namespace nn
