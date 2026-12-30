// The two movers of an attention. Mover A reads the queries and the core's own keys,
// mover B their values; what the core before in the ring hands on comes by itself.
// Mover B hands the blocks on, and the states up the trees, and writes the results.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "movers.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    constexpr uint32_t kTagStep = 1;    // the reads of a step of keys: 4 a slot of keys
    constexpr uint32_t kTagQuery = 10;  // of a run's queries; 9 and 12 are the masks'
    static_assert(kTagStep + kKeySlots * kBlockSteps <= kTagGather);
    // mover B's, of writes: results, blocks of keys, states
    constexpr uint32_t kTagOut = 11, kTagPass = 12, kTagState = 13;

    // Asks, under transaction id `tag`, for zeros in a bf16 tile's rows from `first`
    // on: a face's are one piece, read from the zeros that the runtime keeps in each
    // L1.
    inline void ask_zero_rows(uint32_t at, uint32_t first, uint32_t tag) {
        static_assert(MEM_ZEROS_SIZE >= 512);  // a face
        noc_async_read_set_trid(tag);
        for (uint32_t face = (first >> 4) * 2; face < 4; ++face) {
            const uint32_t begin = (face >> 1) * 16;
            const uint32_t before = first <= begin ? 0 : (first - begin) * 32;  // bytes
            while (noc_available_transactions(noc_index, tag) == 0) {
                ;
            }
            noc_async_read_one_packet(
                get_noc_addr(MEM_ZEROS_BASE), at + face * 512 + before, 512 - before
            );
        }
        noc_async_read_set_trid(0);
    }

    // The words cores wake one another with, those of this command.
    template <typename Core>
    class FlowWords {
    public:
        FlowWords(Core& core, uint32_t at) : core_(core), at_(at) {
        }

        uint32_t told(uint32_t word) const {
            invalidate_l1_cache();
            return l1_words(at_)[word];
        }

        // For the core's other mover: only one of them writes a word.
        void set(uint32_t word, uint32_t count) {
            l1_words(at_)[word] = count;
        }

        // Tells core `rank` of room here: of nothing that this mover wrote.
        void tell_room(uint32_t rank, uint32_t word) {
            wake(noc_of(rank, at_ + 4 * word), 1);
        }

        // Tells it of data, once that has left; false: not yet.
        bool tell_data(uint32_t rank, uint32_t word) {
            return wake_once_sent([&] {
                wake(noc_of(rank, at_ + 4 * word), 1);
            });
        }

        uint64_t noc_of(uint32_t rank, uint32_t address) const {
            return core_.core_noc(core_.core_of(rank), address);
        }

    private:
        Core& core_;
        const uint32_t at_;
    };

    // The blocks of keys of a core one after the other: those it reads itself, and
    // those that come.
    class BlockWalk {
    public:
        FlowRun run{};
        Band keys{};
        uint32_t step = 0;           // of the run
        uint32_t number = 0;         // of all blocks
        uint32_t own = 0, came = 0;  // of its kind, this one counted
        uint32_t needs = 0;          // blocks to be freed before its place is
        bool mine = false, first = false;

        BlockWalk(const Attention& p, const FlowSeat& here) :
            here_(here), runs_(p, here) {
        }

        __attribute__((noinline)) bool next() {
            if (started_) {
                ++number;
                ++step;
            }
            first = !started_ || step == run.ring * run.sweeps;
            started_ = true;
            if (first) {
                if (!runs_.next()) {
                    return false;
                }
                run = runs_.run;
                step = 0;
            }
            if (number != 0 && !run.kept) {
                ++place_;
                needs = begun_;
                begun_ = number;
            }
            mine = step % run.ring == 0;
            ++(mine ? own : came);
            keys = flow_block(here_, run, step);
            return true;
        }

        // Whether the core after has the block next.
        bool goes_on() const {
            return (step + 1) % run.ring != 0;
        }

        uint32_t tokens() const {
            return nn_up(keys.count, kStep);
        }

        uint32_t slot() const {
            return place_ % kKeySlots;
        }

    private:
        const FlowSeat& here_;
        FlowRuns runs_;
        bool started_ = false;
        uint32_t place_ = 0, begun_ = 0;  // where it lies; the first block there
    };

    // Brings the runs' queries and keys (`kValues` false), or their values, and tells
    // compute of each step of keys as it is there.
    template <typename Core, bool kValues>
    class Bringer {
    public:
        Bringer(
            Core& core,
            const Attention& p,
            const FlowSeat& here,
            FlowWords<Core>& words,
            uint32_t arena,
            uint32_t ready
        ) :
            p_(p),
            words_(words),
            arena_(arena),
            ready_(ready),
            asked_(p, here),
            told_(p, here),
            asks_(asked_.next()),
            tells_(told_.next()) {
            core.produce(ready);
        }

        bool done() const {
            return !tells_;
        }

        void clear() {
        }

        // Asks for all there is a place for, before compute is told of any.
        void begin() {
            while (asks_ && ask()) {
                ;
            }
        }

        // The tokens given to compute.
        uint32_t given() const {
            return given_;
        }

        __attribute__((noinline)) bool step() {
            const bool asks = asks_ && ask();
            const bool tells = tells_ && tell();
            return asks || tells;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : watch::kDram;
        }
#endif

    private:
        // Whether compute has used all tokens up to number `count`.
        bool used(uint32_t count) const {
            return static_cast<int32_t>(given_ - unread(ready_) - count) >= 0;
        }

        uint32_t keys_at(uint32_t slot) const {
            return arena_ + p_.at_k + slot * slot_bytes(p_);
        }

        uint32_t query_at(uint32_t turn) const {
            const uint32_t each = uint32_t(p_.block_rows) * p_.head * kBf16Tile;
            return arena_ + p_.at_q + turn % p_.slots_q * each;
        }

        // Asks for some more tiles; the block's place must be free.
        __attribute__((noinline)) bool ask() {
            BlockWalk& at = asked_;
            if (!kValues && at.first && !queries_asked_) {
                if (at_ == 0 && turn_ >= p_.slots_q) {
                    const uint32_t there = turn_ - p_.slots_q;  // the run in its place
                    if (ended_ <= there || !used(ends_[there % kMostHeld])) {
                        return false;
                    }
                }
                return ask_queries();
            }
            if (!at.mine || at.run.kept) {
                next_block();
                return true;
            }
            if (at_ == 0 && words_.told(kFlowFreed) < at.needs) {
                return false;
            }
            const uint32_t wide = kValues ? p_.value : p_.head;
            const uint32_t tiles = at.keys.count * wide;
            const HeadPages& from = kValues ? p_.v : p_.k;
            // key by key, that the first steps are there first
            const uint32_t step = at_ / wide / kStep, tag = tag_of(at.slot(), step);
            const uint32_t end = nn_least(tiles, (step + 1) * kStep * wide);
            if (at_ < tiles) {
                if (!has_room(tag)) {
                    return false;
                }
                const int32_t first = batch_page(from, at.run.head / p_.share);
                noc_async_read_set_trid(tag);
                for (uint32_t n = 0; n < 8 && at_ < end; ++n, ++at_) {
                    const uint32_t key = at_ / wide, i = at_ - key * wide;
                    const uint32_t tile = (
                        kValues
                            ? at.keys.count * p_.head + key * wide + i
                            : i * at.keys.count + key
                    );
                    noc_async_read_one_packet(
                        page_noc(
                            from.address,
                            first +
                                static_cast<int32_t>(at.keys.first + key) * from.row +
                                static_cast<int32_t>(i) * from.column,
                            kBf16Tile,
                            0
                        ),
                        keys_at(at.slot()) + tile * kBf16Tile,
                        kBf16Tile
                    );
                }
                noc_async_read_set_trid(0);
            }
            if (at_ >= tiles) {
                next_block();
            }
            return true;
        }

        void next_block() {
            asks_ = asked_.next();
            ++blocks_;
            at_ = 0;
            queries_asked_ = false;
        }

        bool ask_queries() {
            const FlowRun& run = asked_.run;
            const uint32_t tiles = run.count * p_.head, tag = kTagQuery;
            if (at_ == 0 && turn_ != queries_told_) {
                return false;  // one tag for the runs' queries
            }
            if (!has_room(tag)) {
                return false;
            }
            noc_async_read_set_trid(tag);
            for (uint32_t i = 0; i < 8 && at_ < tiles; ++i, ++at_) {
                const uint32_t row = at_ / p_.head, column = at_ - row * p_.head;
                const uint32_t page = (
                    batch_page(p_.q, run.head) +
                    static_cast<int32_t>(run.first + row) * p_.q.row +
                    static_cast<int32_t>(column) * p_.q.column
                );
                noc_async_read_one_packet(
                    page_noc(p_.q.address, page, kBf16Tile, 0),
                    query_at(turn_) + at_ * kBf16Tile,
                    kBf16Tile
                );
            }
            noc_async_read_set_trid(0);
            if (at_ >= tiles) {
                queries_asked_ = true;
                at_ = 0;
                ++turn_;
            }
            return true;
        }

        // Tells compute of what is there, in the order it takes it.
        __attribute__((noinline)) bool tell() {
            BlockWalk& at = told_;
            if (!kValues && at.first && step_ == 0 && !queries_said_) {
                if (turn_ == queries_told_ || !landed(kTagQuery)) {
                    return false;
                }
                if (!finished_) {
                    finish_queries();
                    finished_ = true;
                }
                if (!landed(kTagQuery)) {
                    return false;
                }
                finished_ = false;
                push();
                NN_EVENT(kBegun, queries_told_);  // a run's queries are here
                ++queries_told_;
                queries_said_ = true;
                return true;
            }
            const uint32_t steps = at.tokens();
            if (at.mine) {
                // asked for: whole, or as far as this step
                const bool whole = blocks_ > at.number;
                const uint32_t wide = kValues ? p_.value : p_.head;
                if (
                    step_ < steps &&
                    (
                        (
                            !whole &&
                            (
                                blocks_ < at.number || !asks_ ||
                                at_ < (step_ + 1) * kStep * wide
                            )
                        ) ||
                        !landed(tag_of(at.slot(), step_))
                    )
                ) {
                    return false;
                }
            } else if (words_.told(kFlowCame) < at.came) {
                return false;
            }
            if (step_ < steps) {
                if (unread(ready_) >= kReady) {
                    return false;
                }
                if (at.mine && !at.run.kept) {
                    if (!finished_) {
                        finish_step(step_, step_ + 1 == steps);
                        finished_ = true;
                    }
                    if (!landed(tag_of(at.slot(), step_))) {
                        return false;
                    }
                    finished_ = false;
                }
                push();
                ++step_;
                return true;
            }
            if (at.mine && !kValues) {
                words_.set(kFlowOwn, at.own);  // mover B may hand it on
            }
            NN_EVENT(kLanded, at.number);
            if (at.step + 1 == at.run.ring * at.run.sweeps) {
                ends_[ended_++ % kMostHeld] = given_;
            }
            tells_ = told_.next();
            step_ = 0;
            queries_said_ = false;
            return true;
        }

        void push() {
            invalidate_l1_cache();
            cb_push_back(ready_, 1);
            ++given_;
        }

        static uint32_t tag_of(uint32_t slot, uint32_t step) {
            return kTagStep + slot * kBlockSteps + step;
        }

        bool landed(uint32_t tag) const {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, tag);
        }

        // Zeroes q's columns past the head's; its rows past the last query too where
        // the gradients read those rows' logarithms, which are then of finite numbers.
        void finish_queries() {
            const FlowRun& run = told_.run;
            const uint32_t at = query_at(queries_told_);
            for (uint32_t row = 0; row < run.count; ++row) {
                const uint32_t line = at + row * p_.head * kBf16Tile;
                if (p_.rest_head != 0) {
                    clear_tile(
                        line + (p_.head - 1) * kBf16Tile, 1, p_.rest_head, false
                    );
                }
                const bool last = run.first + row + 1 == p_.rows;
                const bool zeros = p_.lse != 0 && p_.rest_rows != 0 && last;
                for (uint32_t i = 0; zeros && i < p_.head; ++i) {
                    ask_zero_rows(line + i * kBf16Tile, p_.rest_rows, kTagQuery);
                }
            }
        }

        // Zeroes k's columns past the head's in the keys of a step, and the values'
        // rows past the last key: their weights are 0, but they may be no numbers.
        void finish_step(uint32_t step, bool last) {
            const Band& keys = told_.keys;
            const uint32_t at = keys_at(told_.slot());
            if (kValues) {
                const bool ends = (
                    last && p_.rest != 0 && keys.first + keys.count == p_.keys
                );
                const uint32_t from = (
                    keys.count * p_.head + (keys.count - 1) * p_.value
                );
                const uint32_t tag = tag_of(told_.slot(), step);
                for (uint32_t i = 0; ends && i < p_.value; ++i) {
                    ask_zero_rows(at + (from + i) * kBf16Tile, p_.rest, tag);
                }
                return;
            }
            const uint32_t end = nn_least(keys.count, (step + 1) * kStep);
            for (uint32_t i = step * kStep; p_.rest_head != 0 && i < end; ++i) {
                const uint32_t tile = (p_.head - 1) * keys.count + i;
                clear_tile(at + tile * kBf16Tile, 1, p_.rest_head, false);
            }
        }

        static constexpr uint32_t kMostHeld = 2;

        const Attention& p_;
        FlowWords<Core>& words_;
        const uint32_t arena_, ready_;
        BlockWalk asked_, told_;
        bool asks_, tells_;
        uint32_t blocks_ = 0;  // asked for whole
        uint32_t at_ = 0;      // tiles asked for of the next, or of its run's queries
        uint32_t turn_ = 0, queries_told_ = 0;  // runs whose queries are asked, there
        bool queries_asked_ = false, queries_said_ = false;
        uint32_t step_ = 0;              // of the block told
        bool finished_ = false;          // the zeros of what is told next are asked for
        uint32_t given_ = 0;             // tokens
        uint32_t ends_[kMostHeld] = {};  // of a run, the tokens to its end
        uint32_t ended_ = 0;
    };

    // Mover B's part that hands on blocks and states.
    template <typename Core, typename Values>
    class Passer {
    public:
        Passer(
            Core& core,
            const Attention& p,
            const FlowSeat& here,
            FlowWords<Core>& words,
            const Values& values,
            uint32_t arena,
            uint32_t ready
        ) :
            p_(p),
            words_(words),
            values_(values),
            arena_(arena),
            ready_(ready),
            at_(p, here),
            going_(at_.next()) {
            if (going_ && at_.run.ring > 1) {  // this core is here: a slot is free
                words_.tell_room(at_.run.before, kFlowRoom);
            }
        }

        bool done() const {
            return !going_;
        }

        void clear() {
        }

        __attribute__((noinline)) bool step() {
            if (!going_) {
                return false;
            }
            const FlowRun& run = at_.run;
            if (!sent_) {
                const uint32_t need = at_.mine ? at_.own : at_.came;
                if (words_.told(at_.mine ? kFlowOwn : kFlowCame) < need) {
                    return false;
                }
                if (at_.goes_on()) {
                    // of its own block it has the values too, once it told of them
                    if (
                        (at_.mine && values_.given() < before_ + at_.tokens()) ||
                        words_.told(kFlowRoom) < passed_ + 1
                    ) {
                        return false;
                    }
                    pass();
                }
                sent_ = true;
                told_ = !at_.goes_on();
                return true;
            }
            if (!told_) {
                told_ = words_.tell_data(run.after, kFlowCame);
                return told_;
            }
            const uint32_t used = values_.given() - unread(ready_);
            if (static_cast<int32_t>(used - before_ - at_.tokens()) < 0) {
                return false;
            }
            before_ += at_.tokens();
            words_.set(kFlowFreed, at_.number + 1);
            const uint32_t after = at_.step + kKeySlots;
            if (after < run.ring * run.sweeps && after % run.ring != 0) {
                words_.tell_room(run.before, kFlowRoom);
            }
            sent_ = false;
            going_ = at_.next();
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : watch::kCompute;
        }
#endif

    private:
        void pass() {
            const uint32_t from = arena_ + p_.at_k, each = slot_bytes(p_);
            const uint32_t to = from + (at_.slot() + 1) % kKeySlots * each;
            const uint32_t bytes = (
                at_.keys.count * (uint32_t(p_.head) + p_.value) * kBf16Tile
            );
            NN_EVENT(kCast, at_.number);
            noc_async_write_set_trid(kTagPass);
            noc_async_write(
                from + at_.slot() * each, words_.noc_of(at_.run.after, to), bytes
            );
            noc_async_write_set_trid(0);
            ++passed_;
        }

        const Attention& p_;
        FlowWords<Core>& words_;
        const Values& values_;
        const uint32_t arena_, ready_;
        BlockWalk at_;
        bool going_;
        bool sent_ = false, told_ = false;  // the block, and the core after of it
        uint32_t passed_ = 0;
        uint32_t before_ = 0;  // tokens of the blocks before this one
    };

    // Whether core `at` of a line hands on states of `run` in round `round`.
    __attribute__((noinline)) inline bool gives_any(
        const Attention& p, const FlowRun& run, uint32_t round, uint32_t at
    ) {
        const FlowTree tree{p.across, at};
        for (uint32_t row = 0; row < run.count; ++row) {
            if (tree.gives(row, round)) {
                return true;
            }
        }
        return false;
    }

    // Tells compute of the states that have come, in the order it joins them.
    template <typename Core>
    class Arrivals {
    public:
        Arrivals(
            Core& core,
            const Attention& p,
            const FlowSeat& here,
            FlowWords<Core>& words,
            uint32_t came
        ) :
            p_(p),
            words_(words),
            tree_{p.across, here.at},
            came_(came),
            runs_(p, here),
            going_(p.across > 1 && runs_.next()) {
            core.produce(came);
        }

        bool done() const {
            return !going_;
        }

        void clear() {
        }

        __attribute__((noinline)) bool step() {
            if (!going_) {
                return false;
            }
            if (round_ == tree_.rounds()) {
                round_ = 0;
                going_ = runs_.next();
                return true;
            }
            if (gives_any(p_, runs_.run, round_, tree_.from(round_))) {
                if (
                    unread(came_) != 0 ||
                    words_.told(kFlowStates + round_) < seen_[round_] + 1
                ) {
                    return false;
                }
                ++seen_[round_];
                cb_push_back(came_, 1);
            }
            ++round_;
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : watch::kCompute;
        }
#endif

    private:
        const Attention& p_;
        FlowWords<Core>& words_;
        const FlowTree tree_;
        const uint32_t came_;
        FlowRuns runs_;
        bool going_;
        uint32_t round_ = 0, seen_[kFlowRounds] = {};
    };

    // Hands a run's states on, as compute gives them: a token a row, where its v lies.
    template <typename Core>
    class Sender {
    public:
        Sender(
            Core& core,
            const Attention& p,
            const FlowSeat& here,
            FlowWords<Core>& words,
            uint32_t arena,
            uint32_t given
        ) :
            p_(p),
            words_(words),
            tree_{p.across, here.at},
            line_(here.line * p.across),
            arena_(arena),
            given_(given),
            runs_(p, here),
            going_(p.across > 1 && runs_.next()) {
            core.consume(given);
        }

        bool done() const {
            return !going_;
        }

        void clear() {
        }

        __attribute__((noinline)) bool step() {
            if (!going_) {
                return false;
            }
            if (sent_) {
                if (!ncrisc_noc_nonposted_write_with_transaction_id_sent(
                    noc_index, kTagState
                )) {
                    return false;
                }
                cb_pop_front(given_, 1);
                sent_ = false;
                ++row_;
                return true;
            }
            const uint32_t to = line_ + tree_.to(round_);
            while (row_ < runs_.run.count && !tree_.gives(row_, round_)) {
                ++row_;
            }
            if (row_ == runs_.run.count) {
                if (any_) {
                    if (!words_.tell_data(to, kFlowStates + round_)) {
                        return false;
                    }
                    ++given_to_[round_];
                }
                any_ = false;
                row_ = 0;
                if (++round_ == tree_.rounds()) {
                    round_ = 0;
                    going_ = runs_.next();
                }
                return true;
            }
            if (
                unread(given_) == 0 ||
                words_.told(kFlowReady + round_) < given_to_[round_] + 1
            ) {
                return false;
            }
            const uint32_t v = *l1_words(get_read_ptr(given_));
            const uint32_t sums = (
                arena_ + p_.at_sum + row_ * (p_.value + 1u) * kSumBytes
            );
            const uint32_t at = arena_ + come_at(p_, round_, row_);
            noc_async_write_set_trid(kTagState);
            noc_async_write(v, words_.noc_of(to, at), kSumBytes);
            noc_async_write(
                sums, words_.noc_of(to, at + kSumBytes), (p_.value + 1u) * kSumBytes
            );
            noc_async_write_set_trid(0);
            sent_ = any_ = true;
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : watch::kCompute;
        }
#endif

    private:
        const Attention& p_;
        FlowWords<Core>& words_;
        const FlowTree tree_;
        const uint32_t line_, arena_, given_;
        FlowRuns runs_;
        bool going_;
        bool sent_ = false, any_ = false;
        uint32_t round_ = 0, row_ = 0, given_to_[kFlowRounds] = {};
    };

    // Writes the rows of each run that end here, when compute has made them; it has
    // then joined all that came, and the cores after have room for the next run's.
    template <typename Core>
    class FlowResults {
    public:
        FlowResults(
            Core& core,
            const Attention& p,
            const FlowSeat& here,
            FlowWords<Core>& words,
            uint32_t arena,
            uint32_t made
        ) :
            p_(p),
            words_(words),
            tree_{p.across, here.at},
            line_(here.line * p.across),
            arena_(arena),
            made_(made),
            runs_(p, here),
            going_(runs_.next()) {
            core.consume(made);
            make_room();
        }

        bool done() const {
            return !going_;
        }

        void clear() {
        }

        __attribute__((noinline)) bool step() {
            if (!going_) {
                return false;
            }
            if (!written_) {
                if (unread(made_) == 0 || !write()) {
                    return false;
                }
                return true;
            }
            if (!ncrisc_noc_nonposted_write_with_transaction_id_sent(
                noc_index, kTagOut
            )) {
                return false;
            }
            cb_pop_front(made_, 1);
            NN_EVENT(kWritten, runs_.run.head);
            written_ = false;
            row_ = column_ = ends_ = 0;
            going_ = runs_.next();
            make_room();
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return done() ? watch::kDone : written_ ? watch::kSends : watch::kCompute;
        }
#endif

    private:
        // The cores that hand this one states of the run may.
        void make_room() {
            for (uint32_t t = 0; going_ && t < tree_.rounds(); ++t) {
                if (gives_any(p_, runs_.run, t, tree_.from(t))) {
                    words_.tell_room(line_ + tree_.from(t), kFlowReady + t);
                }
            }
        }

        // Some more tiles of the run; whether any went.
        bool write() {
            const FlowRun& run = runs_.run;
            while (row_ < run.count && !tree_.ends(row_)) {
                ++row_;
            }
            if (row_ == run.count) {
                written_ = true;
                return true;
            }
            if (!has_room(kTagOut)) {
                return false;
            }
            invalidate_l1_cache();
            const int32_t first = (
                batch_page(p_.out, run.head) +
                static_cast<int32_t>(run.first + row_) * p_.out.row
            );
            for (uint32_t i = 0; i < 8 && column_ < p_.value; ++i, ++column_) {
                const uint32_t page = (
                    first + static_cast<int32_t>(column_) * p_.out.column
                );
                noc_async_write_one_packet_with_trid(
                    arena_ + p_.at_out + (ends_ * p_.value + column_) * kBf16Tile,
                    page_noc(p_.out.address, page, kBf16Tile, 0),
                    kBf16Tile,
                    kTagOut
                );
            }
            if (column_ == p_.value) {
                if (p_.lse != 0) {
                    write_line();
                }
                column_ = 0;
                ++row_;
                ++ends_;
            }
            noc_async_write_set_trid(0);
            return true;
        }

        // The first column of a tile of logarithms, a line of 32.
        void write_line() {
            const uint32_t from = arena_ + p_.at_lse + ends_ * kSumBytes;
            const uint32_t line = arena_ + p_.at_line + ends_ * kLineBytes;
            for (uint32_t row = 0; row < 32; ++row) {
                l1_words(line)[row] = l1_words(from)[(row & 16) * 32 + (row & 15) * 16];
            }
            static_cast<void>(*l1_words(line + kLineBytes - 4));  // it is in L1
            const uint32_t at = runs_.run.head * p_.rows + runs_.run.first + row_;
            const uint32_t each = kPageItems / 32;
            noc_async_write_one_packet_with_trid(
                line,
                page_noc(p_.lse, at / each, 4096, at % each * kLineBytes),
                kLineBytes,
                kTagOut
            );
        }

        const Attention& p_;
        FlowWords<Core>& words_;
        const FlowTree tree_;
        const uint32_t line_, arena_, made_;
        FlowRuns runs_;
        bool going_;
        bool written_ = false;
        uint32_t row_ = 0, column_ = 0;
        uint32_t ends_ = 0;  // rows before this one that end here
    };

    constexpr uint32_t kSeatWords = sizeof(FlowSeat) / 4;
    constexpr uint32_t kSeatMade = (kFlowSeat + offsetof(nn_line, made)) / 4;

    // Writes the core's line, that it is there last. All of it volatile: the compiler
    // may put other stores behind a volatile one.
    inline void put_seat(uint32_t flow, const FlowSeat& here) {
        const uint32_t* const from = reinterpret_cast<const uint32_t*>(&here);
        for (uint32_t i = 0; i < kSeatWords; ++i) {
            l1_words(flow + kFlowSeat)[i] = from[i];
        }
        l1_words(flow)[kSeatMade] = 1;
    }

    // The core's part of the command, once its line is there; false: gave up.
    template <typename Core>
    bool take_seat(Core& core, uint32_t flow, FlowSeat& here) {
        if (!core.wait([&] {
            invalidate_l1_cache();
            return l1_words(flow)[kSeatMade] != 0;
        })) {
            return false;
        }
        uint32_t* const to = reinterpret_cast<uint32_t*>(&here);
        for (uint32_t i = 0; i < kSeatWords; ++i) {
            to[i] = l1_words(flow + kFlowSeat)[i];
        }
        return true;
    }

    // A command's words, for the next that has them.
    inline void clear_flow(uint32_t at) {
        for (uint32_t i = 0; i < kFlowWords; ++i) {
            l1_words(at)[i] = 0;
        }
        l1_words(at)[kSeatMade] = 0;
        static_cast<void>(l1_words(at)[kSeatMade]);
    }

    // Mover A's part. `flow`: the L1 of the words of this command.
    template <typename Core>
    __attribute__((noinline)) bool bring_keys(
        Core& core,
        const Attention& p,
        uint32_t at,
        uint32_t arena,
        uint32_t flow,
        uint32_t words,
        uint32_t ready
    ) {
        NN_PART();
        NN_EVENT(kCame, 0);
        const FlowSeat here = nn_seat_of(&p, core.args().me);
        put_seat(flow, here);
        NN_EVENT(kCame, 1);
        if (here.rows.count == 0) {
            return give(core, words, at, flow + kFlowSeat) && core.wait([&] {
                return unread(words) == 0;
            });
        }
        // before any read: compute's copy of the words and its settings take longer
        if (!give(core, words, at, flow + kFlowSeat)) {
            return false;
        }
        FlowWords<Core> told(core, flow);
        Bringer<Core, false> keys(core, p, here, told, arena, ready);
        const uint32_t first = here.rows.first / p.rows;
        const uint32_t end = (here.rows.first + here.rows.count - 1) / p.rows + 1;
        Table table(
            rows_of(p.weights), first, end, arena + p.at_row, arena + p.at_table
        );
        if (p.weights.lengths) {
            table.ask();
        }
        keys.begin();
        if (p.weights.lengths) {
            table.make();
        }
        if (!core.wait([&] {
            return unread(words) == 0;
        })) {
            return false;
        }
        MaskBlocks<Core, Attention, FlowBlocks> masks(
            core, p, FlowBlocks(p, here), 0, 0, arena, words
        );
        RowSeen row;
        RowMasks<Core, Attention, FlowBlocks> rows(
            core, p, FlowBlocks(p, here), arena, p.at_row, kNoTiles, words, row
        );
        return run_all(core, keys, masks, rows);
    }

    // Mover B's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_values(
        Core& core,
        const Attention& p,
        uint32_t arena,
        uint32_t flow,
        uint32_t ready,
        uint32_t came,
        uint32_t given,
        uint32_t made
    ) {
        NN_PART();
        FlowSeat here;
        if (!take_seat(core, flow, here)) {
            return false;
        }
        if (here.rows.count == 0) {
            return true;
        }
        FlowWords<Core> told(core, flow);
        using Values = Bringer<Core, true>;
        Values values(core, p, here, told, arena, ready);
        values.begin();
        Passer<Core, Values> passer(core, p, here, told, values, arena, ready);
        Arrivals<Core> arrivals(core, p, here, told, came);
        Sender<Core> sender(core, p, here, told, arena, given);
        FlowResults<Core> results(core, p, here, told, arena, made);
        return run_all(core, values, passer, arrivals, sender, results);
    }

}  // namespace nn

#endif
