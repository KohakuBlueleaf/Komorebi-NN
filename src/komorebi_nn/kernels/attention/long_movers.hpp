// The movers of an attention's gradients for long keys: mover A brings the rows that
// stay with a core for a turn, and the masks; mover B casts the blocks of the other
// side to the strip and writes each turn's results.
#pragma once

#include <stdint.h>

#include "long.h"
#include "pairs_movers.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Reads the keys and values of each turn into the next free slot.
    template <typename Core>
    class KeyRows {
    public:
        KeyRows(
            Core& core,
            const LongBackward& p,
            const AttentionSeat& here,
            uint32_t arena,
            uint32_t ready
        ) :
            p_(p), arena_(arena), ready_(ready), turns_(p, here) {
            core.produce(ready);
            rows_.add(p.k, p.head, p.rest_head);
            rows_.add(p.v, p.value, p.rest_value);
            more_ = turns_.next();
        }

        bool done() const {
            return !more_;
        }

        void clear() {
        }

        bool step() {
            if (!more_) {
                return false;
            }
            if (!reading_) {
                if (unread(ready_) == p_.slots_held) {
                    return false;
                }
                rows_.begin(turns_.run, turns_.lines(), place());
                reading_ = asks_ = true;
            }
            if (asks_) {
                asks_ = rows_.issue(kTagA);
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagA)) {
                return false;
            }
            rows_.finish(turns_.lines(), place(), p_.keys - 1, p_.rest_keys);
            cb_push_back(ready_, 1);
            ++given_;
            reading_ = false;
            more_ = turns_.next();
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : reading_ ? watch::kDram : watch::kCompute;
        }
#endif

    private:
        uint32_t place() const {
            const uint32_t slot = given_ % p_.slots_held * p_.block_keys;
            return arena_ + p_.at_held + rows_.bytes(slot);
        }

        const LongBackward& p_;
        const uint32_t arena_, ready_;
        Turns turns_;
        HeadRows rows_;
        uint32_t given_ = 0;
        bool more_ = false, reading_ = false, asks_ = false;
    };

    // Reads the blocks that are cast, k and v or q, g and the states: a Maker's fill.
    class CastRows {
    public:
        static constexpr bool several() {
            return true;
        }

        CastRows(const LongBackward& p, const AttentionSeat& here) :
            p_(p), blocks_(blocks_of(p)), each_(turn_blocks(p)), turns_(p, here) {
            rows_.add(p.by_keys ? p.q : p.k, p.head, p.rest_head);
            rows_.add(p.by_keys ? p.g : p.v, p.value, p.rest_value);
            if (p.by_keys) {
                rows_.add(p.states, 1, 0);
            }
        }

        uint32_t bytes(uint32_t number) const {
            return rows_.bytes(lines(number).count);
        }

        // A chunk is one part.
        uint32_t offset(uint32_t, uint32_t) const {
            return 0;
        }

        uint32_t begin(uint32_t number, uint32_t to, uint32_t place) {
            const uint32_t turn = number / each_;
            for (; turned_ <= turn; ++turned_) {
                turns_.next();
            }
            const uint32_t shared = (number - turn * each_) / blocks_;
            const uint32_t run = (
                p_.by_keys ? turns_.run * p_.share + shared : turns_.run / p_.share
            );
            place_ = place;
            to_[place] = to;
            lines_[place] = lines(number);
            rows_.begin(run, lines_[place], to);
            return bytes(number);
        }

        bool issue() {
            return rows_.issue(kTagB + place_);
        }

        bool landed(uint32_t place) const {
            return (
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagB + place)
            );
        }

        void finish(uint32_t place) {
            rows_.finish(
                lines_[place],
                to_[place],
                (p_.by_keys ? p_.rows : p_.keys) - 1,
                p_.by_keys ? p_.rest_rows : p_.rest_keys
            );
        }

    private:
        HeadLines lines(uint32_t number) const {
            const uint32_t all = p_.by_keys ? p_.rows : p_.keys;
            const uint32_t most = p_.by_keys ? p_.block_rows : p_.block_keys;
            const uint32_t first = number % blocks_ * most, left = all - first;
            return {first, left < most ? left : most, 1};
        }

        const LongBackward& p_;
        const uint32_t blocks_, each_;
        Turns turns_;
        uint32_t turned_ = 0;  // turns gone to: a maker's parts come in order
        HeadRows rows_;
        HeadLines lines_[kMostSlots] = {};
        uint32_t to_[kMostSlots] = {};
        uint32_t place_ = 0;
    };

    // Writes each turn's results: dq and the rows' states, or dk and dv, which compute
    // has made [column][key]; and where it is asked for each block's D before.
    template <typename Core>
    class LongResults {
    public:
        LongResults(
            Core& core,
            const LongBackward& p,
            const AttentionSeat& here,
            uint32_t arena,
            uint32_t made
        ) :
            p_(p), arena_(arena), made_(made), blocks_(p, here) {
            core.consume(made);
            next();
        }

        bool done() const {
            return !more_;
        }

        void clear() {
        }

        bool step() {
            if (!more_) {
                return false;
            }
            if (!written_) {
                if (unread(made_) == 0) {
                    return false;
                }
                if (scores_) {
                    written_ = (
                        !write_scores(
                            p_, arena_, blocks_.run, blocks_.rows, blocks_.keys, at_
                        )
                    );
                    return true;
                }
                p_.by_keys ? write_keys() : write_rows();
                written_ = true;
                return true;
            }
            if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                return false;
            }
            cb_pop_front(made_, 1);
            written_ = false;
            if (scores_ && blocks_.ends) {
                scores_ = false;  // the turn's own are next
            } else {
                next();
            }
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : written_ ? watch::kSends : watch::kCompute;
        }
#endif

    private:
        // The next block of pairs of this core of which something is written.
        void next() {
            do {
                more_ = blocks_.next();
            } while (
                more_ &&
                (
                    blocks_.rows.count == 0 || blocks_.keys.count == 0 ||
                    !(p_.learns || blocks_.ends)
                )
            );
            scores_ = p_.learns;
            at_ = 0;
        }

        void write_rows() {
            const HeadLines& rows = blocks_.rows;
            uint32_t from = arena_ + p_.at_out;
            for (uint32_t i = 0; i < rows.count; ++i) {
                for (uint32_t j = 0; j < p_.head; ++j, from += kBf16Tile) {
                    write_head_tile(p_.grads[0], blocks_.run, rows.at(i), j, from);
                }
            }
            for (uint32_t i = 0; i < rows.count; ++i, from += kSumBytes) {
                write_head_tile(p_.states, blocks_.run, rows.at(i), 0, from);
            }
        }

        void write_keys() {
            const HeadLines& keys = blocks_.keys;
            const uint32_t head = blocks_.run / p_.share;
            uint32_t from = arena_ + p_.at_out;
            for (uint32_t j = 0; j < key_tiles(p_); ++j) {
                const bool value = j >= p_.head;
                const uint32_t column = value ? j - p_.head : j;
                for (uint32_t i = 0; i < keys.count; ++i, from += kBf16Tile) {
                    write_head_tile(p_.grads[value], head, keys.at(i), column, from);
                }
            }
        }

        const LongBackward& p_;
        const uint32_t arena_, made_;
        LongBlocks blocks_;
        uint32_t at_ = 0;      // tiles of D on their way
        bool scores_ = false;  // D is next
        bool more_ = false, written_ = false;
    };

    // Mover A's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_long_rows(
        Core& core,
        const LongBackward& p,
        uint32_t at,
        uint32_t arena,
        uint32_t words,
        uint32_t ready
    ) {
        NN_PART();
        const AttentionSeat here(p, core.args().me);
        const uint32_t share = p.by_keys ? p.share : 1, rows = dealing(p).rows;
        const uint32_t end = (here.rows.first + here.rows.count + rows - 1) / rows;
        const uint32_t first = first_run(p, here);
        const bool holds = here.in && !p.by_keys;
        if (!begin_pairs(
            core,
            p,
            first,
            here.rows.count != 0 ? end * share - first : 0,
            holds ? uint32_t(p.slots_held) * p.block_rows : 0,
            at,
            arena,
            words
        )) {
            return false;
        }
        if (!here.in) {
            return true;
        }
        const LongBlocks blocks(p, here);
        MaskBlocks<Core, LongBackward, LongBlocks> masks(
            core, p, blocks, p.rest_keys, p.rest_rows, arena, words
        );
        RowSeen row;
        RowMasks<Core, LongBackward, LongBlocks> lengths(
            core, p, blocks, arena, p.at_row, p.at_mask, words, row
        );
        if (p.by_keys) {
            KeyRows<Core> held(core, p, here, arena, ready);
            return run_all(core, held, masks, lengths);
        }
        QueryRows<Core, LongBackward, Turns> held(
            core, p, Turns(p, here), arena, ready
        );
        return run_all(core, held, masks, lengths);
    }

    // Mover B's part.
    template <typename Core>
    __attribute__((noinline)) bool cast_long_blocks(
        Core& core,
        const LongBackward& p,
        uint32_t arena,
        uint32_t cells,
        uint32_t ready,
        uint32_t made
    ) {
        NN_PART();
        const AttentionSeat here(p, core.args().me);
        if (!here.in) {
            return true;
        }
        const uint32_t total = turns_of(p, here) * turn_blocks(p);
        const uint32_t most = p.by_keys ? p.block_rows : p.block_keys;
        const Route route = route_cast(p, here, most * cast_bytes(p), arena, cells);
        CastRows blocks(p, here);
        Receiver<Core> cast(core, route, total, ready);
        Maker<Core, CastRows> maker(core, route, blocks, 0, total);
        LongResults<Core> results(core, p, here, arena, made);
        return (
            run_all(core, cast, results, maker) &&
            core.flushed(km::kFlushWrites, km::kStWriter) &&  // the results are there
            core.flushed(km::kFlushAtomics, km::kStWriter)
        );
    }

}  // namespace nn

#endif
