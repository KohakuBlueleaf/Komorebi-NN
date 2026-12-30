// An attention's gradients for long keys, in two commands that each deal tile rows to
// all cores and cast the other side's to them in blocks, so that no core holds sums of
// more than its own rows and none are exchanged.
//
// By queries: a core's rows meet all keys. D, of scale 1, is summed along each row to
// r, D k and P k over the blocks; at the end dq = scale (D k - r P k), as if D's rows
// had been made to sum to 0. Each row's state goes to scratch, its m made m + r: the
// mean of g v^T under this P, where g . out is of a rounded `out`.
// By keys: a core's keys meet all rows, which bring their states: dk = D^T q and
// dv = P^T g.
#pragma once

#include <stdint.h>

#include "pairs.h"

namespace nn {

    struct LongWork : PairWork {
        uint32_t runs;      // heads of q
        uint32_t by_scale;  // fp32: of dq, whose D is of scale 1 in PairWork
        uint8_t by_keys;
    };

    struct LongBackward : LongWork, PairPages {
        // fp32: a tile for each tile row of queries, its v and m as vector.hpp's state
        // has them; written by queries, read by keys.
        HeadPages states;
        HeadPages grads[2];  // dq; or dk and dv
    };

    static_assert(sizeof(LongBackward) <= kBlockBytes);

    // The tile rows that stay with a core: the queries', or the keys'.
    inline Dealing dealing(const LongWork& p) {
        return p.by_keys ? Dealing{p.runs / p.share, p.keys, p.block_keys}
                         : Dealing{p.runs, p.rows, p.block_rows};
    }

    // Blocks of keys that a turn meets; or of the queries of a head, then of the next
    // that shares the turn's keys.
    inline uint32_t blocks_of(const LongWork& p) {
        const uint32_t cast = p.by_keys ? p.rows : p.keys;
        const uint32_t most = p.by_keys ? p.block_rows : p.block_keys;
        return (cast + most - 1) / most;
    }

    inline uint32_t turn_blocks(const LongWork& p) {
        return blocks_of(p) * (p.by_keys ? p.share : 1);
    }

    // Bytes of a tile row that is cast: k and v; or q, g and the state.
    inline uint32_t cast_bytes(const LongWork& p) {
        return key_tiles(p) * kBf16Tile + (p.by_keys ? kSumBytes : 0);
    }

    // Tiles of a tile row that stays: q's, g's and out's; or k's and v's.
    inline uint32_t held_tiles(const LongWork& p) {
        return key_tiles(p) + (p.by_keys ? 0 : p.value);
    }

    // A turn's results: dq and the states; or dk and dv.
    inline uint32_t result_bytes(const LongWork& p) {
        return (
            p.by_keys
                ? uint32_t(p.block_keys) * key_tiles(p) * kBf16Tile
                : uint32_t(p.block_rows) * (p.head * kBf16Tile + kSumBytes)
        );
    }

    // The first of the heads of q that a core has to do with, and how many at most.
    inline uint32_t first_run(const LongWork& p, const AttentionSeat& here) {
        return here.rows.first / dealing(p).rows * (p.by_keys ? p.share : 1);
    }

    inline uint32_t table_entries(const LongWork& p) {
        const Dealing all = dealing(p);
        const uint32_t most = (all.heads * all.rows + p.strips - 1) / p.strips;
        return (most / all.rows + 2) * (p.by_keys ? p.share : 1);
    }

    // The pairs of a core, a block of them after the other: each turn's rows, or keys,
    // with each block of the other side.
    class LongBlocks {
    public:
        uint32_t run = 0;  // the head of q
        HeadLines rows{}, keys{};
        bool begins = false, ends = false;  // the first, the last block of its turn

        LongBlocks(const LongWork& p, const AttentionSeat& here) :
            p_(p), turns_(p, here), blocks_(blocks_of(p)), each_(turn_blocks(p)) {
        }

        bool next() {
            begins = number_ == 0;
            if (begins && !turns_.next()) {
                return false;
            }
            const uint32_t shared = number_ / blocks_, at = number_ - shared * blocks_;
            const uint32_t cast = p_.by_keys ? p_.rows : p_.keys;
            const uint32_t most = p_.by_keys ? p_.block_rows : p_.block_keys;
            const uint32_t left = cast - at * most;
            const HeadLines block{at * most, left < most ? left : most, 1};
            const HeadLines held = turns_.lines();
            rows = p_.by_keys ? block : held;
            keys = p_.by_keys ? held : block;
            run = p_.by_keys ? turns_.run * p_.share + shared : turns_.run;
            number_ = number_ + 1 == each_ ? 0 : number_ + 1;
            ends = number_ == 0;
            return true;
        }

    private:
        const LongWork& p_;
        Turns turns_;
        const uint32_t blocks_, each_;
        uint32_t number_ = 0;
    };

}  // namespace nn
