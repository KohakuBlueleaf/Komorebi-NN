// The movers of an attention's gradients in one command: mover A brings the rows' q, g,
// out and logarithms, mover B the keys and values of each head, and writes the results.
#pragma once

#include <stdint.h>

#include "backward.h"
#include "pairs_movers.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Reads all keys and values of a head of k, k's tiles [key][head], then v's: a
    // Maker's fill.
    class HeadKeys {
    public:
        // Whether a maker may have several parts under way.
        static constexpr bool several() {
            return true;
        }

        HeadKeys(const AttentionBackward& p, const BackwardSeat& here) :
            p_(p), first_(here.heads.first) {
            rows_.add(p.k, p.head, p.rest_head);
            rows_.add(p.v, p.value, p.rest_value);
        }

        uint32_t bytes(uint32_t) const {
            return rows_.bytes(p_.keys);
        }

        // A chunk is one part.
        uint32_t offset(uint32_t, uint32_t) const {
            return 0;
        }

        uint32_t begin(uint32_t number, uint32_t to, uint32_t place) {
            place_ = place;
            to_[place] = to;
            rows_.begin(first_ + number, {0, p_.keys, 1}, to);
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
            rows_.finish({0, p_.keys, 1}, to_[place], p_.keys - 1, p_.rest_keys);
        }

    private:
        const AttentionBackward& p_;
        const uint32_t first_;
        HeadRows rows_;
        uint32_t to_[kMostSlots] = {};
        uint32_t place_ = 0;
    };

    // Writes each turn's dq, D before it where it is asked for, and after a head of k's
    // last turn its dk and dv, which the strip's cores sum by sending each other their
    // parts.
    template <typename Core>
    class BackwardResults {
    public:
        BackwardResults(
            Core& core,
            const AttentionBackward& p,
            const BackwardSeat& here,
            uint32_t arena,
            uint32_t cells,
            uint32_t made,
            uint32_t summed,
            uint32_t came
        ) :
            core_(core),
            p_(p),
            here_(here),
            arena_(arena),
            cells_(cells),
            made_(made),
            summed_(summed),
            came_(came),
            own_(band(sum_tiles(p), p.strip, here.strip.rank)),
            rounds_(sum_rounds(p)),
            turns_(p, here) {
            core.consume(made);
            if (p.strip > 1) {
                core.consume(summed);
                core.produce(came);
            }
            next_turn();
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
            invalidate_l1_cache();
            switch (state_) {
                case kScores:
                    if (unread(made_) == 0) {
                        return false;
                    }
                    if (write_scores(
                        p_, arena_, turns_.run, turns_.rows, turns_.keys, at_
                    )) {
                        return true;
                    }
                    state_ = kScoresSent;
                    return true;
                case kScoresSent:
                    if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                        return false;
                    }
                    cb_pop_front(made_, 1);
                    state_ = kRows;
                    return true;
                case kRows:
                    if (turns_.rows.count != 0) {
                        if (unread(made_) == 0) {
                            return false;
                        }
                        write_rows();
                        state_ = kRowsSent;
                        return true;
                    }
                    turned();
                    return true;
                case kRowsSent:  // out of L1: the place is free
                    if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                        return false;
                    }
                    cb_pop_front(made_, 1);
                    turned();
                    return true;
                case kWhole:  // this core's sums are whole
                    if (unread(summed_) == 0) {
                        return false;
                    }
                    cb_pop_front(summed_, 1);
                    round_ = 0;
                    state_ = kSend;
                    return true;
                case kSend:
                    send();
                    state_ = kSent;
                    return true;
                case kSent:
                    if (!wake_once_sent([&] {
                        count_others(kArrived);
                    })) {
                        return false;
                    }
                    state_ = kArrive;
                    return true;
                case kArrive:
                    if (cell(cells_, kArrived) != p_.strip - 1u) {
                        return false;
                    }
                    set_cell(cells_, kArrived, 0);
                    cb_push_back(came_, 1);
                    state_ = kAdded;
                    return true;
                case kAdded:
                    if (unread(summed_) == 0) {
                        return false;
                    }
                    cb_pop_front(summed_, 1);
                    count_others(kEmptied);  // their tiles here are added
                    state_ = kEmpty;
                    return true;
                case kEmpty:
                    if (cell(cells_, kEmptied) != p_.strip - 1u) {
                        return false;
                    }
                    set_cell(cells_, kEmptied, 0);
                    state_ = ++round_ < rounds_ ? kSend : kKeys;
                    at_ = own_.first;
                    return true;
                case kKeys:
                    if (at_ == own_.first + own_.count) {
                        next_turn();
                        return true;
                    }
                    if (unread(made_) == 0) {
                        return false;
                    }
                    write_keys();
                    state_ = kKeysSent;
                    return true;
                default:
                    if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                        return false;
                    }
                    cb_pop_front(made_, 1);
                    at_ += p_.results;
                    at_ = at_ < own_.first + own_.count ? at_ : own_.first + own_.count;
                    state_ = kKeys;
                    return true;
            }
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            if (done()) {
                return watch::kDone;
            }
            return (
                state_ == kScoresSent || state_ == kRowsSent || state_ == kSent ||
                    state_ == kKeysSent
                    ? watch::kSends
                    : state_ == kArrive
                        ? watch::kArrival
                        : state_ == kEmpty
                            ? watch::kPlace
                            : watch::kCompute
            );
        }
#endif

    private:
        enum State : uint32_t {
            kScores,
            kScoresSent,
            kRows,
            kRowsSent,
            kWhole,
            kSend,
            kSent,
            kArrive,
            kAdded,
            kEmpty,
            kKeys,
            kKeysSent
        };

        // After a turn's rows: the head's keys, or the next turn.
        void turned() {
            if (!turns_.ends) {
                next_turn();
                return;
            }
            at_ = own_.first;
            state_ = p_.strip > 1 ? kWhole : kKeys;
        }

        void next_turn() {
            more_ = turns_.next();
            state_ = p_.learns && turns_.rows.count != 0 ? kScores : kRows;
            at_ = 0;
        }

        // The other cores' tiles of this round, to their places at them.
        void send() {
            for (uint32_t r = 0; r < p_.strip; ++r) {
                if (r == here_.strip.rank) {
                    continue;
                }
                const uint32_t to = here_.core_of(p_, r);
                const Band theirs = sum_round(p_, r, round_);
                if (theirs.count != 0) {
                    const uint32_t place = (
                        p_.at_came + here_.strip.rank * p_.chunk * kSumBytes
                    );
                    noc_async_write(
                        arena_ + p_.at_sums + theirs.first * kSumBytes,
                        core_.core_noc(to, arena_ + place),
                        theirs.count * kSumBytes
                    );
                }
            }
        }

        // One more in a word of each other core of the strip.
        __attribute__((noinline)) void count_others(Cell word) {
            for (uint32_t r = 0; r < p_.strip; ++r) {
                if (r != here_.strip.rank) {
                    count(core_, here_.core_of(p_, r), cells_, word);
                }
            }
        }

        void write(const HeadPages& to, uint32_t run, uint32_t row, uint32_t column) {
            write_head_tile(to, run, row, column, from_);
            from_ += tile_bytes(to.type);
        }

        void write_rows() {
            from_ = next_result();
            for (uint32_t i = 0; i < turns_.rows.count; ++i) {
                for (uint32_t j = 0; j < p_.head; ++j) {
                    write(p_.dq, turns_.run, turns_.rows.at(i), j);
                }
            }
        }

        // Where the next result lies, in the order compute makes them.
        uint32_t next_result() {
            const uint32_t place = written_++ % p_.places;
            return arena_ + p_.at_out + place * result_bytes(p_);
        }

        // Tiles at_ on of dk's [head][keys] and dv's [value][keys].
        void write_keys() {
            from_ = next_result();
            const uint32_t end = own_.first + own_.count;
            for (uint32_t i = 0; i < p_.results && at_ + i < end; ++i) {
                const uint32_t column = (at_ + i) / p_.keys;
                const uint32_t key = at_ + i - column * p_.keys;
                const bool value = column >= p_.head;
                write(
                    value ? p_.dv : p_.dk,
                    turns_.head,
                    key,
                    value ? column - p_.head : column
                );
            }
        }

        Core& core_;
        const AttentionBackward& p_;
        const BackwardSeat& here_;
        const uint32_t arena_, cells_, made_, summed_, came_;
        const Band own_;  // the tiles of a head's sums this core writes
        const uint32_t rounds_;
        BackwardTurns turns_;
        uint32_t at_ = 0, round_ = 0, from_ = 0, written_ = 0;
        State state_ = kRows;
        bool more_ = false;
    };

    // Mover A's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_backward_rows(
        Core& core,
        const AttentionBackward& p,
        uint32_t at,
        uint32_t arena,
        uint32_t words,
        uint32_t ready
    ) {
        NN_PART();
        const BackwardSeat here(p, core.args().me);
        const uint32_t lines = here.in ? uint32_t(p.slots_held) * p.block_rows : 0;
        if (!begin_pairs(
            core,
            p,
            here.heads.first * p.share,
            here.heads.count * p.share,
            lines,
            at,
            arena,
            words
        )) {
            return false;
        }
        if (!here.in) {
            return true;
        }
        const BackwardTurns turns(p, here);
        QueryRows<Core, AttentionBackward, BackwardTurns> rows(
            core, p, turns, arena, ready
        );
        MaskBlocks<Core, AttentionBackward, BackwardTurns> masks(
            core, p, turns, p.rest_keys, p.rest_rows, arena, words
        );
        RowSeen row;
        RowMasks<Core, AttentionBackward, BackwardTurns> lengths(
            core, p, turns, arena, p.at_row, p.at_mask, words, row
        );
        return run_all(core, rows, masks, lengths);
    }

    // Mover B's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_backward_keys(
        Core& core,
        const AttentionBackward& p,
        uint32_t arena,
        uint32_t cells,
        uint32_t ready,
        uint32_t made,
        uint32_t given,
        uint32_t summed,
        uint32_t came
    ) {
        NN_PART();
        const BackwardSeat here(p, core.args().me);
        if (!here.in) {
            return true;
        }
        const uint32_t total = here.heads.count;
        HeadKeys blocks(p, here);
        const Route route = route_cast(p, here, blocks.bytes(0), arena, cells);
        Receiver<Core> keys(core, route, total, ready);
        Maker<Core, HeadKeys> maker(core, route, blocks, 0, total);
        BackwardResults<Core> results(
            core, p, here, arena, cells, p.places == 2 ? given : made, summed, came
        );
        return (
            run_all(core, keys, results, maker) &&
            core.flushed(km::kFlushWrites, km::kStWriter) &&  // the results are there
            core.flushed(km::kFlushAtomics, km::kStWriter)
        );
    }

}  // namespace nn

#endif
