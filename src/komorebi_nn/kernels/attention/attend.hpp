// Compute's part of an attention: for three key tiles and a query row the scores in
// Dst, their exponentials in place, and P V and the rows' sums of P added in fp32 in
// L1; then the rows' states joined with those of other cores, and divided.
#pragma once

#include "compute.hpp"

namespace nn {

    class Attender : AttentionUnit {
    public:
        Attender(
            km::Compute& compute,
            const Attention& p,
            const FlowSeat& here,
            uint32_t arena,
            const Formats& formats,
            const Ready& ready
        ) :
            AttentionUnit(compute, arena, p.fidelity, formats, ready),
            p_(p),
            here_(here) {
        }

        bool run() {
            begin(p_.scale);
            uint32_t block = 0, turn = 0;
            bool ok = make_constants();
            for (FlowRuns runs(p_, here_); ok && runs.next(); ++turn) {
                ok = take_run(runs.run, turn);
                const uint32_t steps = run_.ring * run_.sweeps;
                for (uint32_t i = 0; ok && i < steps; ++i, ++block) {
                    next_ = i + 1 < steps ? flow_block(here_, run_, i + 1) : Band{0, 0};
                    ok = attend(flow_block(here_, run_, i), block);
                }
                NN_EVENT(kLanded, turn);  // the run's keys are all met
                ok = ok && join_states();
                NN_EVENT(kCast, turn);  // its states are one
                ok = ok && divide();
                NN_EVENT(kEnds, turn);
            }
            ok = ok && arrived(issued_);
            end();
            return ok;
        }

    private:
        // A state of a row in a block of keys: the steps that are its own.
        struct Unit {
            uint8_t unit;   // row * states + which
            uint8_t begin;  // its first key tile of the block; the next `stride` on
            uint8_t end;    // the key tiles of the block that the row sees
            uint8_t at;     // where its powers lie in at_p
            uint32_t done;  // its steps before this block
            uint32_t item;  // of its last step
        };

        // ---- places ----

        // The tile row, of its head, of a row of the run.
        uint32_t place(uint32_t row) const {
            return run_.first + row;
        }

        // A unit's state after its step `step`; kStates of them are kept.
        uint32_t state(uint32_t unit, uint32_t step) const {
            const uint32_t at = kStates * unit + step % kStates;
            return arena_ + p_.at_state + at * kSumBytes;
        }

        uint32_t last_state(uint32_t unit) const {
            return state(unit, steps_[unit] - 1);
        }

        uint32_t sum(uint32_t unit, uint32_t column) const {
            const uint32_t at = unit * (p_.value + 1u) + column;
            return arena_ + p_.at_sum + at * kSumBytes;
        }

        uint32_t powers(uint32_t at, uint32_t key) const {
            return arena_ + p_.at_p + (at * p_.block_keys + key) * kBf16Tile;
        }

        // The weights the values meet.
        uint32_t kept(uint32_t at, uint32_t key) const {
            return (
                w_.drops
                    ? arena_ + p_.at_kept + (at * p_.block_keys + key) * kBf16Tile
                    : powers(at, key)
            );
        }

        // ---- waits ----

        // Until `count` tokens from the front of `buffer` are there, of which `have`
        // are known to be. One wait for all: unpack tells math and pack of each, and
        // its mailbox holds four, past which it stands still until they come to it.
        __attribute__((noinline, noclone)) bool need(
            uint32_t buffer, uint32_t& have, uint32_t count
        ) {
            if (have < count) {
                if (!NN_TIMED(kChunkB, compute_.wait_front<false>(buffer, count))) {
                    return false;
                }
                have = count;
            }
            return true;
        }

        void use(uint32_t buffer, uint32_t& have, uint32_t count) {
            for (uint32_t i = 0; i < count; ++i) {
                cb_pop_front(buffer, 1);
            }
            have -= count;
        }

        // Waits until pack has made the powers and state of item `item`, the items
        // numbered as they are issued.
        bool arrived(uint32_t item) {
            if (landed_ >= item) {
                return true;
            }
            uint32_t there = 0;
            if (!need(ready_.stepped, there, item - landed_)) {
                return false;
            }
            use(ready_.stepped, there, there);
            landed_ = item;
            return true;
        }

        // The tiles that every run uses.
        __attribute__((noinline, noclone)) bool make_constants() {
            tile_regs_acquire_math_clear();
            tile_regs_commit();
            tile_regs_wait();
            pack_begin();
            PACK((vec::constants(p_.rest)));
            pack_end();
            write_at(left_, arena_ + p_.at_ones);
            pack_tile<true>(0, left_, 0);
            pack_tile<true>(1, left_, 1);
            if (p_.across > 1) {
                pack_wide(true);
                write_at(wide_, arena_ + p_.at_plain);
                pack_tile<true>(2, wide_, 0);
            }
            tile_regs_release_math_clear();
            return settled();
        }

        // ---- a run ----

        // The run's queries are there, and the states of the run before have left.
        __attribute__((noinline, noclone)) bool take_run(
            const FlowRun& run, uint32_t turn
        ) {
            if (!need(ready_.a, keys_there_, 1)) {
                return false;
            }
            use(ready_.a, keys_there_, 1);
            if (p_.across > 1 && !compute_.reserve_back(ready_.summed, 1)) {
                return false;
            }
            run_ = run;
            q_ = (
                arena_ + p_.at_q +
                turn % p_.slots_q * p_.block_rows * p_.head * kBf16Tile
            );
            head_ = w_.head_number(run.head);
            range_ = {0, p_.keys, false, false, w_.masked != 0};
            hidden_head_ = tail_ = 0;
            if (w_.lengths) {
                take_range(run.head);
            }
            const uint32_t units = run.count * p_.states;
            for (uint32_t i = 0; i < units; ++i) {
                steps_[i] = 0;
            }
            turns_ = 0;
            // the short form while the rows' and each block's norms allow it
            short_ = p_.short_limit >= 0;
            short_units_ = 0;
            rows_known_ = false;
            ahead_ = false;
            return !short_ || look(q_, run.count, p_.head, 1, 0, rows_item_);
        }

        // What the run's head sees, from mover A's table of the core's heads.
        void take_range(uint32_t head) {
            uint32_t word = 0, hides = 0;
            const uint32_t at = (
                RowTable::entry(arena_ + p_.at_table, head - here_.rows.first / p_.rows)
            );
            UNPACK((invalidate_l1_cache()));
            UNPACK((word = l1_words(at)[0], hides = l1_words(at)[1]));
            for (uint32_t* const each : {&word, &hides}) {
                UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, *each)));
                UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, *each)));
                MATH((*each = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
                PACK((*each = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            }
            range_ = Range::of(word);
            hidden_head_ = hides & 0xFF;
            tail_ = hides >> 8 & 0xFF;
        }

        // The norm that a step of keys, or the run's rows (`place` 0), is known by: the
        // largest |row|^2 of `items` rows of tiles, item i's row of `head` tiles at
        // from + (i each + h stride) tiles, h < head. An item of its own, `item`: known
        // once it has arrived. A row tile times itself turned has its largest element
        // on the diagonal. At HiFi2 whatever the call's: the plan counts on its cut.
        __attribute__((noinline, noclone)) bool look(
            uint32_t from,
            uint32_t items,
            uint32_t each,
            uint32_t stride,
            uint32_t place,
            uint32_t& item
        ) {
            for (uint32_t first = 0; first < items; first += kStep) {
                const uint32_t n = items - first < kStep ? items - first : kStep;
                tile_regs_acquire_math_clear();
                read_at(left_, from);
                read_at(right_, from);
                begin_at<MathFidelity::HiFi2>(true, 1, p_.head);
                for (uint32_t i = 0; i < n; ++i) {
                    for (uint32_t h = 0; h < p_.head; ++h) {
                        const uint32_t tile = (first + i) * each + h * stride;
                        product_at<MathFidelity::HiFi2>(
                            tile, tile, i, true, 1, p_.head
                        );
                    }
                }
                tile_regs_commit();
                const bool last = first + n == items;
                if (last && !compute_.reserve_back(ready_.stepped, 1)) {
                    return false;
                }
                tile_regs_wait();
                pack_begin();
                if (first == 0) {
                    PACK((vec::clear_largest()));
                }
                PACK(
                    (
                        n == 3
                            ? vec::largest<3>()
                            : n == 2
                                ? vec::largest<2>()
                                : vec::largest<1>()
                    )
                );
                if (last) {
                    PACK((vec::keep_largest()));
                }
                pack_end();
                if (last) {
                    pack_wide(false);
                    pack_adds(false);
                    write_at(left_, norm_at(place));
                    pack_tile<true>(0, left_, 0);
                }
                tile_regs_release_math_clear();
                if (last) {
                    cb_push_back(ready_.stepped, 1);
                }
            }
            item = ++issued_;
            return true;
        }

        uint32_t norm_at(uint32_t place) const {
            return arena_ + p_.at_norm + place * kBf16Tile;
        }

        // The norm at `place`, as fp32 bits shifted right by 8; kNoBound where it is
        // not finite.
        __attribute__((noinline, noclone)) bool norm_of(
            uint32_t place, uint32_t item, int32_t& bits
        ) {
            if (!arrived(item)) {
                return false;
            }
            uint32_t word = 0;
            UNPACK((invalidate_l1_cache()));
            UNPACK(({
                const auto at = (
                    reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(norm_at(place))
                );
                for (uint32_t row = 0; row < 4; ++row) {
                    const uint32_t x = at[16 * row] & 0x7FFF;
                    word = x > word ? x : word;
                }
            }));
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, word)));
            UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, word)));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            // exponent 255, inf or NaN, asked by itself
            bits = word >> 7 == 0xFF ? kNoBound : static_cast<int32_t>(word << 8);
            return true;
        }

        // Looks at the step of keys at `at` of a block at `keys`, `tiles` wide, once it
        // is there; `before`: the tokens of blocks before it.
        bool look_at_step(
            uint32_t keys, uint32_t tiles, uint32_t at, uint32_t end, uint32_t before
        ) {
            const uint32_t n = end - at < kStep ? end - at : kStep;
            const uint32_t number = looks_++ % kLooks;
            return (
                need(ready_.a, keys_there_, before + nn_up(at + n, kStep)) &&
                look(keys + at * kBf16Tile, n, 1, tiles, 1 + number, items_[number])
            );
        }

        // Whether the short form takes the block's step at `at`; looks at the one after
        // it first, whose norm is there when its turn comes.
        bool takes_step(uint32_t at, uint32_t high, bool& takes) {
            while (looked_ < high && looked_ < at + 2 * kStep) {
                if (!look_at_step(k_, tiles_, looked_, high, 0)) {
                    return false;
                }
                looked_ += kStep;
            }
            if (!rows_known_ && !norm_of(0, rows_item_, rows_norm_)) {
                return false;
            }
            rows_known_ = true;
            const uint32_t number = (looks_ - nn_up(looked_ - at, kStep)) % kLooks;
            int32_t norm = 0;
            if (!norm_of(1 + number, items_[number], norm)) {
                return false;
            }
            takes = rows_norm_ + norm <= p_.short_limit;
            return true;
        }

        // ---- a block of keys ----

        // Math makes a step's scores while pack does the vector unit's work on the one
        // before; two units take turns, and their values meet between the next two's.
        bool attend(const Band& keys, uint32_t block) {
            NN_EVENT(kStarts, block);
            const uint32_t tokens = nn_up(keys.count, kStep);
            const Band part = seen_of(keys);
            low_ = part.first;
            high_ = part.first + part.count;
            first_ = keys.first;
            tiles_ = keys.count;
            if (!run_.kept) {
                k_ = arena_ + p_.at_k + places_++ % kKeySlots * slot_bytes(p_);
            }
            masks_ = range_.general ? arena_ + mask_slot(p_, block) : 0;
            if (
                (words_ && !compute_.wait_front(ready_.words, 1)) ||
                (low_ < high_ && !attend_seen()) ||
                !need(ready_.a, keys_there_, tokens) ||
                !need(ready_.b, values_there_, tokens)
            ) {
                return false;
            }
            use(ready_.a, keys_there_, tokens);
            use(ready_.b, values_there_, tokens);
            if (words_) {
                cb_pop_front(ready_.words, 1);
            }
            return true;
        }

        // What of a block the head's keys seen have, from its first tile on.
        Band seen_of(const Band& keys) const {
            const uint32_t seen = range_.first + range_.tiles;
            const uint32_t low = (
                range_.first > keys.first ? range_.first - keys.first : 0
            );
            const uint32_t end = seen > keys.first ? seen - keys.first : 0;
            const uint32_t high = end < keys.count ? end : keys.count;
            return {low, high > low ? high - low : 0};
        }

        // The block's keys seen; from the first step that is too large for the short
        // form on in the full one.
        bool attend_seen() {
            looked_ = ahead_ ? low_ + kStep : low_;
            ahead_ = false;
            for (uint32_t low = low_; low < high_;) {
                uint32_t high = high_;
                if (!attend_part(low, high)) {
                    return false;
                }
                if (high != high_) {
                    short_ = false;
                    if (!take_up()) {
                        return false;
                    }
                }
                low = high;
            }
            return true;
        }

        // The rows against the block's key tiles [low, high); `high` is brought down to
        // the first step that the short form does not take.
        bool attend_part(uint32_t low, uint32_t& high) {
            const uint32_t units = run_.count * p_.states;
            const uint32_t stride = p_.states * kStep;
            Unit done[2], pair[2];
            uint32_t waiting = 0, next = 0;  // units of `done` whose values are to come
            for (uint32_t first = 0; first < units; first += 2) {
                uint32_t count = 0;
                for (uint32_t i = first; i < units && i < first + 2; ++i) {
                    const uint32_t row = i / p_.states, which = i - row * p_.states;
                    const uint32_t turn = (which + p_.states - turns_) % p_.states;
                    const uint32_t sees = nn_seen(&p_, place(row));
                    uint32_t end = sees > first_ ? sees - first_ : 0;
                    end = end < high ? end : high;
                    const uint32_t begin = low + turn * kStep;
                    if (begin < end) {
                        const uint32_t at = (first & 2) + count;
                        pair[count++] = {
                            uint8_t(i),
                            uint8_t(begin),
                            uint8_t(end),
                            uint8_t(at),
                            steps_[i],
                            0  // the blocks before have waited for all their steps
                        };
                    }
                }
                pack_wide(true);  // two items then end in fp32, as the sums are
                for (uint32_t at = low; at < high; at += kStep) {
                    if (short_ && first == 0) {
                        bool takes = true;
                        if (!takes_step(at, high, takes)) {
                            return false;
                        }
                        if (!takes) {
                            high = at;
                            break;
                        }
                    }
                    for (uint32_t i = 0; i < count; ++i) {
                        Unit& unit = pair[i];
                        if (
                            at >= unit.begin && at < unit.end &&
                            (at - unit.begin) % stride == 0 && !step_of(unit, at)
                        ) {
                            return false;
                        }
                    }
                    if (next < waiting && !add(done[next++])) {
                        return false;
                    }
                }
                while (next < waiting) {
                    if (!add(done[next++])) {
                        return false;
                    }
                }
                waiting = next = 0;
                for (uint32_t i = 0; i < count; ++i) {
                    pair[i].end = pair[i].end < high ? pair[i].end : uint8_t(high);
                    if (pair[i].begin < pair[i].end) {
                        done[waiting++] = pair[i];
                    }
                }
            }
            const Band after = seen_of(next_);
            if (short_ && high == high_ && after.count != 0) {
                const uint32_t to = after.first + after.count;
                const uint32_t slot = places_ % kKeySlots;
                if (!look_at_step(
                    arena_ + p_.at_k + slot * slot_bytes(p_),
                    next_.count,
                    after.first,
                    to,
                    nn_up(tiles_, kStep)
                )) {
                    return false;
                }
                ahead_ = true;
            }
            while (next < waiting) {
                if (!add(done[next++])) {
                    return false;
                }
            }
            turns_ = (turns_ + nn_up(high - low, kStep)) % p_.states;
            return true;
        }

        // Makes the states of the units the short form summed: the blocks from here on
        // go on in the full form.
        bool take_up() {
            if (short_units_ == 0) {
                return true;
            }
            if (!arrived(issued_) || !settled()) {
                return false;  // the sums of the blocks before are in L1
            }
            for (uint32_t i = 0; i < run_.count * p_.states; ++i) {
                if ((short_units_ >> i & 1) != 0) {
                    make_state(i);
                }
            }
            short_units_ = 0;
            return settled();
        }

        // A unit's state from its sums, as the full form takes it up: v at no shift, or
        // unseen where nothing was added.
        __attribute__((noinline, noclone)) void make_state(uint32_t unit) {
            tile_regs_acquire_math_clear();
            begin_wide();
            load_wide(sum(unit, p_.value), 0);
            end_wide();
            tile_regs_commit();
            tile_regs_wait();
            pack_begin();
            PACK((vec::state_of_sum()));
            pack_end();
            pack_wide(true);
            pack_adds(false);
            write_at(wide_, last_state(unit));
            pack_tile<true>(1, wide_, 0);
            tile_regs_release_math_clear();
        }

        // The item of a unit's step at the block's key tile `at`.
        bool step_of(Unit& unit, uint32_t at) {
            const uint32_t left = unit.end - at;
            const uint32_t n = left < kStep ? left : kStep;
            if (!need(ready_.a, keys_there_, nn_up(at + n, kStep)) ||
                // the short form has no state to wait for
                (!short_ && steps_[unit.unit] != 0 && !arrived(unit.item)) ||
                !score(unit, at, n)) {
                return false;
            }
            if (short_) {
                short_units_ |= 1u << unit.unit;
            }
            unit.item = ++issued_;
            ++steps_[unit.unit];
            return true;
        }

        // The state from Dst's tile 3 to L1.
        void pack_state(uint32_t unit) {
            pack_wide(true);
            write_at(wide_, state(unit, steps_[unit]));
            pack_tile<true>(3, wide_, 0);
        }

        // What pack packs from here on is what the vector unit has made until here.
        void after_vector() {
            PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
        }

        template <bool bounded, bool fixed = false>
        void make_power(uint32_t tile, uint32_t count) {
            PACK((vec::power<bounded, fixed>(tile, count)));
        }

        template <bool bounded, bool fixed = false>
        void make_powers(uint32_t tiles) {
            PACK(
                (
                    tiles == 3
                        ? vec::powers<3, bounded, fixed>()
                        : tiles == 2
                            ? vec::powers<2, bounded, fixed>()
                            : vec::powers<1, bounded, fixed>()
                )
            );
        }

        void pack_powers(uint32_t to, uint32_t count) {
            write_at(left_, to);
            for (uint32_t i = 0; i < count; ++i) {
                pack_tile<true>(i, left_, i);
            }
        }

        // -1e30 in the scores of the step's keys that a row does not see.
        void hide(uint32_t row, uint32_t at, uint32_t count) {
            const uint32_t first = first_ + at, last = first + count - 1;
            const uint32_t end = range_.first + range_.tiles;
            const uint32_t before = first == range_.first ? hidden_head_ : 0;
            const uint32_t past = last + 1 == end ? tail_ : 0;
            const bool later = w_.causal && last == place(row);
            if (before != 0 && count > 1) {
                PACK((vec::hide(0, before, 0, false)));
            }
            const uint32_t both = count > 1 ? 0 : before;
            if (both != 0 || past != 0 || later) {
                PACK((vec::hide(count - 1, both, past, later)));
            }
        }

        // The unit's scores for `count` key tiles from the block's `at`, its state, and
        // the powers in L1. Math's part is the scores; the vector unit is pack's.
        __attribute__((noinline, noclone)) bool score(
            const Unit& unit, uint32_t at, uint32_t count
        ) {
            const uint32_t step = steps_[unit.unit], row = unit.unit / p_.states;
            // rows of the tile may see none of its keys: v is then too large to be
            // exact
            const bool bounded = (
                range_.general ||
                (w_.causal && hidden_head_ != 0 && place(row) == range_.first)
            );
            tile_regs_acquire_math_clear();
            if (!short_ && step != 0) {  // the first step makes its own state
                begin_wide();
                load_wide(state(unit.unit, step + kStates - 1), 3);
                end_wide();
            }
            if (range_.general) {
                const uint8_t type = w_.lengths ? uint8_t(kFp32) : w_.mask.type;
                const uint32_t line = w_.lengths ? 0 : w_.mask_rows(row + 1) - 1;
                load_masks(
                    type, masks_ + (line * tiles_ + at) * tile_bytes(type), count
                );
            }
            read_at(left_, q_ + row * p_.head * kBf16Tile);
            read_at(right_, k_ + at * kBf16Tile);
            product_begin(true, count, p_.head);
            for (uint32_t i = 0; i < p_.head; ++i) {
                product(i, i * tiles_, 0, true, count, p_.head);
            }
            tile_regs_commit();

            if (!NN_TIMED(kRoom, compute_.reserve_back(ready_.stepped, 1))) {
                return false;
            }
            NN_TIMED(kWrites, tile_regs_wait());
            pack_begin();
            hide(row, at, count);
            if (!short_) {
                PACK(
                    (
                        count == 3
                            ? vec::lane_maxima<3>()
                            : count == 2
                                ? vec::lane_maxima<2>()
                                : vec::lane_maxima<1>()
                    )
                );
                PACK((step == 0 ? vec::move_state<true>() : vec::move_state<false>()));
            }
            pack_adds(false);
            if (w_.drops) {
                if (short_) {
                    make_powers<false, true>(count);
                } else {
                    bounded ? make_powers<true>(count) : make_powers<false>(count);
                }
                pack_end();
                pack_wide(false);
                pack_powers(powers(unit.at, at), count);
                pack_begin_again();
                for (uint32_t i = 0; i < count; ++i) {
                    PACK((
                        vec::drop(i, w_.number(head_, place(row), first_ + at + i), w_)
                    ));
                }
                pack_end();
                pack_powers(kept(unit.at, at), count);
                if (!short_) {
                    pack_state(unit.unit);
                }
            } else {
                // Each tile of powers is packed while the vector unit makes the next;
                // the state first or last, as the packer is at fp32 or not.
                const bool first = packs_wide_;
                after_vector();
                if (first && !short_) {
                    pack_state(unit.unit);
                }
                write_at(left_, powers(unit.at, at));
                for (uint32_t i = 0; i < count; ++i) {
                    if (short_) {
                        make_power<false, true>(i, count);
                    } else {
                        bounded ? make_power<true>(i, count)
                                : make_power<false>(i, count);
                    }
                    after_vector();
                    pack_wide(false);
                    pack_tile<true>(i, left_, i);
                }
                if (!first && !short_) {
                    pack_state(unit.unit);
                }
                pack_end();
            }
            tile_regs_release_math_clear();
            cb_push_back(ready_.stepped, 1);
            return true;
        }

        // What row 0, column 17 of a state tile in L1 holds, on all three CPUs: 0 or
        // 1, whether its step moved v; kPlain in at_plain's.
        __attribute__((noinline, noclone)) uint32_t flag_of(uint32_t tile) {
            uint32_t word = 0;
            UNPACK((invalidate_l1_cache()));
            UNPACK((word = l1_words(tile)[257]));
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, word)));
            UNPACK((compute_.hand(ckernel::ThreadId::PackThreadId, word)));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            return word;
        }

        bool moved(uint32_t unit, uint32_t step) {
            return flag_of(state(unit, step)) != 0;
        }

        // P of key tiles [at, at + keys) of the block times columns [first, first +
        // count) of v and the ones behind them.
        void multiply(
            const Unit& unit, uint32_t at, uint32_t keys, uint32_t first, uint32_t count
        ) {
            const uint32_t left = first >= p_.value ? 0 : p_.value - first;
            const uint32_t values = count < left ? count : left;
            if (values != 0) {
                read_at(left_, kept(unit.at, at));
                const uint32_t tile = tiles_ * p_.head + at * p_.value + first;
                read_at(right_, k_ + tile * kBf16Tile);
                product_begin(false, values, keys);
                for (uint32_t i = 0; i < keys; ++i) {
                    product(i, i * p_.value, 0, false, values, keys);
                }
            }
            if (values != count) {
                read_at(left_, powers(unit.at, at));
                read_at(right_, arena_ + p_.at_ones);
                product_begin(false, 1, keys);
                for (uint32_t i = 0; i < keys; ++i) {
                    const bool last = first_ + at + i + 1 == p_.keys;
                    product(i, last && p_.rest != 0, values, false, 1, keys);
                }
            }
        }

        // The unit's sums += P [v, 1] of key tiles [at, end) of the block, whose values
        // are there; `more`: they hold some already.
        __attribute__((noinline, noclone)) void sum_keys(
            const Unit& unit, uint32_t at, uint32_t end, bool more
        ) {
            const uint32_t columns = p_.value + 1u;
            for (uint32_t j = 0; j < columns; j += kDstTiles) {
                const uint32_t n = columns - j < kDstTiles ? columns - j : kDstTiles;
                tile_regs_acquire_math_clear();
                multiply(unit, at, end - at, j, n);
                tile_regs_commit();
                tile_regs_wait();
                pack_wide(true);
                pack_adds(more);
                write_at(wide_, sum(unit.unit, j));
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, wide_, i);
                }
                tile_regs_release_math_clear();
            }
        }

        // The unit's sums times 2^(v - v before), which step `step` moved.
        __attribute__((noinline, noclone)) void rescale(uint32_t unit, uint32_t step) {
            for (uint32_t j = 0; j <= p_.value; ++j) {
                tile_regs_acquire_math_clear();
                begin_wide();
                load_wide(state(unit, step), 2);
                load_wide(state(unit, step + kStates - 1), 3);
                load_wide(sum(unit, j), 1);
                end_wide();
                tile_regs_commit();
                tile_regs_wait();
                pack_begin();
                PACK((vec::rescale()));
                pack_end();
                pack_wide(true);
                pack_adds(false);
                write_at(wide_, sum(unit, j));
                pack_tile<true>(0, wide_, 0);
                tile_regs_release_math_clear();
            }
        }

        // The block's powers of a unit against their values, in parts where its steps
        // do not follow one another or one moved v.
        bool add(const Unit& unit) {
            if (!arrived(unit.item)) {
                return false;
            }
            const uint32_t stride = p_.states * kStep;
            uint32_t from = unit.begin, to = unit.begin;  // to be summed
            uint32_t step = unit.done;
            bool more = step != 0;
            bool packed = false;  // this call's sums, not yet seen to be in L1
            for (uint32_t at = unit.begin; at < unit.end; at += stride, ++step) {
                const bool moves = !short_ && step != 0 && moved(unit.unit, step);
                if (from != to && (moves || at != to)) {
                    if (!need(ready_.b, values_there_, nn_up(to, kStep))) {
                        return false;
                    }
                    sum_keys(unit, from, to, more);
                    more = packed = true;
                    from = at;
                }
                if (moves && more) {
                    // the sums of earlier blocks lie in L1 once unit.item has
                    if (packed && !settled()) {
                        return false;
                    }
                    rescale(unit.unit, step);
                    packed = true;
                }
                from = from == to ? at : from;
                to = at + kStep < unit.end ? at + kStep : unit.end;
            }
            if (!need(ready_.b, values_there_, nn_up(to, kStep))) {
                return false;
            }
            sum_keys(unit, from, to, more);
            return true;
        }

        // ---- the end of a run ----

        // Unit `to`'s state += the one whose v and sums lie at `v` and `sums`.
        __attribute__((noinline, noclone)) void join(
            uint32_t to, uint32_t v, uint32_t sums
        ) {
            const uint32_t before = last_state(to);
            ++steps_[to];
            for (uint32_t j = 0; j <= p_.value; ++j) {
                tile_regs_acquire_math_clear();
                begin_wide();
                load_wide(sum(to, j), 0);
                load_wide(sums + j * kSumBytes, 1);
                load_wide(before, 2);
                load_wide(v, 3);
                end_wide();
                tile_regs_commit();
                tile_regs_wait();
                pack_begin();
                PACK((vec::join()));
                pack_end();
                pack_wide(true);
                pack_adds(false);
                write_at(wide_, sum(to, j));
                pack_tile<true>(0, wide_, 0);
                if (j == p_.value) {
                    write_at(wide_, last_state(to));
                    pack_tile<true>(2, wide_, 0);
                }
                tile_regs_release_math_clear();
            }
        }

        // The same where neither has moved v: the sums alone.
        __attribute__((noinline, noclone)) void join_plain(uint32_t to, uint32_t sums) {
            const uint32_t columns = p_.value + 1u;
            begin_wide();
            for (uint32_t j = 0; j < columns; j += kDstTiles) {
                const uint32_t n = columns - j < kDstTiles ? columns - j : kDstTiles;
                tile_regs_acquire_math_clear();
                for (uint32_t i = 0; i < n; ++i) {
                    load_wide(sums + (j + i) * kSumBytes, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_wide(true);
                pack_adds(true);
                write_at(wide_, sum(to, j));
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, wide_, i);
                }
                tile_regs_release_math_clear();
            }
            end_wide();
        }

        // A unit that met no key: sums of 0, and no v.
        __attribute__((noinline, noclone)) void blank(uint32_t unit) {
            tile_regs_acquire_math_clear();
            tile_regs_commit();
            tile_regs_wait();
            pack_wide(true);
            pack_adds(false);
            for (uint32_t j = 0; j <= p_.value; ++j) {
                write_at(wide_, sum(unit, j));
                pack_tile<true>(0, wide_, 0);
            }
            tile_regs_release_math_clear();
            ++steps_[unit];
            short_units_ |= 1u << unit;
        }

        // Each row's states made one: its own, then up the trees those of the line's
        // other cores. In a round a core gives all it has to before it takes any.
        __attribute__((noinline, noclone)) bool join_states() {
            const uint32_t units = run_.count * p_.states;
            const bool reads = range_.general || w_.lengths || p_.lse != 0;
            bool plain = short_ && !reads;  // no row has a v of its own
            for (uint32_t i = 0; i < units; ++i) {
                if (steps_[i] == 0) {
                    blank(i);
                    plain = false;
                }
            }
            if (!settled()) {
                return false;
            }
            const bool joins = p_.states > 1 || p_.across > 1;
            if (((joins && !plain) || reads) && !take_up()) {
                return false;
            }
            if (!joins) {
                return true;
            }
            for (uint32_t which = 1; which < p_.states; ++which) {
                for (uint32_t row = 0; row < run_.count; ++row) {
                    const uint32_t to = row * p_.states, from = to + which;
                    if (plain) {
                        join_plain(to, sum(from, 0));
                    } else {
                        join(to, last_state(from), sum(from, 0));
                    }
                }
            }
            const FlowTree tree{p_.across, here_.at};
            for (uint32_t t = 0; t < tree.rounds(); ++t) {
                if (!settled()) {
                    return false;
                }
                for (uint32_t row = 0; row < run_.count; ++row) {
                    if (tree.gives(row, t)) {
                        const uint32_t at = (
                            plain ? arena_ + p_.at_plain : last_state(row * p_.states)
                        );
                        PACK((give(compute_, ready_.summed, at)));
                    }
                }
                bool come = false;
                for (uint32_t row = 0; row < run_.count; ++row) {
                    if (!tree.takes(row, t)) {
                        continue;
                    }
                    if (!come && !compute_.wait_front(ready_.came, 1)) {
                        return false;
                    }
                    const uint32_t from = arena_ + come_at(p_, t, row);
                    // all of a core's rows are, or none
                    if (!come && plain && flag_of(from) != kPlain) {
                        plain = false;
                        if (!take_up()) {
                            return false;
                        }
                    }
                    come = true;
                    if (plain) {
                        join_plain(row * p_.states, from + kSumBytes);
                    } else {
                        join(row * p_.states, from, from + kSumBytes);
                    }
                }
                if (come) {
                    cb_pop_front(ready_.came, 1);
                }
            }
            return settled();
        }

        // The run's results that end here: each row's sums of P V over that of P.
        __attribute__((noinline, noclone)) bool divide() {
            const FlowTree tree{p_.across, here_.at};
            if (!compute_.reserve_back(ready_.made, 1)) {
                return false;  // the last run's result is written
            }
            pack_wide(false);
            pack_adds(false);
            write_at(left_, arena_ + p_.at_out);
            begin_wide();
            const bool blanks = range_.general || w_.lengths;
            const uint32_t most = blanks ? kStep - 1 : kStep;  // v's place in Dst
            uint32_t made = 0;
            for (uint32_t row = 0; row < run_.count; ++row) {
                const uint32_t unit = row * p_.states;
                for (uint32_t j = 0; tree.ends(row) && j < p_.value; j += most) {
                    const uint32_t n = p_.value - j < most ? p_.value - j : most;
                    tile_regs_acquire_math_clear();
                    for (uint32_t i = 0; i < n; ++i) {
                        load_wide(sum(unit, j + i), i);
                    }
                    if (blanks) {
                        load_wide(last_state(unit), 2);
                    }
                    load_wide(sum(unit, p_.value), 3);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_begin();
                    PACK((vec::divide(n, w_.times, blanks)));
                    pack_end();
                    for (uint32_t i = 0; i < n; ++i) {
                        pack_tile<true>(i, left_, made++);
                    }
                    tile_regs_release_math_clear();
                }
            }
            made = 0;
            for (uint32_t row = 0; p_.lse != 0 && row < run_.count; ++row) {
                if (!tree.ends(row)) {
                    continue;
                }
                const uint32_t unit = row * p_.states;
                tile_regs_acquire_math_clear();
                load_wide(sum(unit, p_.value), 0);
                load_wide(last_state(unit), 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_begin();
                PACK((vec::logarithms()));
                pack_end();
                pack_wide(true);
                write_at(wide_, arena_ + p_.at_lse);
                pack_tile<true>(0, wide_, made++);
                tile_regs_release_math_clear();
            }
            end_wide();
            cb_push_back(ready_.made, 1);
            return true;
        }

        const Attention& p_;
        const Weights& w_ = p_.weights;
        const FlowSeat& here_;
        const bool words_ = w_.masked || w_.lengths;  // a token a block of mask tiles
        FlowRun run_{};
        uint32_t q_ = 0, head_ = 0;  // the run's queries, its head's first number
        Range range_{};              // the keys its head sees, and what of
        uint32_t hidden_head_ = 0, tail_ = 0;  // the first and last tile is hidden
        uint32_t turns_ = 0;                   // the state whose turn it is
        uint32_t k_ = 0, masks_ = 0;           // the block's keys
        uint32_t places_ = 0;                  // that blocks have lain in
        uint32_t first_ = 0, tiles_ = 0;       // which they are
        uint32_t low_ = 0, high_ = 0;          // those of them that are seen
        uint32_t keys_there_ = 0, values_there_ = 0;  // tokens seen and not used up
        static constexpr uint32_t kPlain = __builtin_bit_cast(uint32_t, 639.0f);
        static constexpr int32_t kNoBound = 1 << 28;  // above every short_limit
        bool short_ = false;                          // the block's form, no v
        uint32_t short_units_ = 0;  // units that have no state yet, only sums
        // What the short form looks at: norms, each at a place and there with an item.
        static constexpr uint32_t kLooks = kNorms - 1;
        int32_t rows_norm_ = 0;  // the bits of the run's largest |q row|^2,
        uint32_t rows_item_ = 0;
        bool rows_known_ = false;
        uint32_t items_[kLooks] = {};         // of steps of keys
        uint32_t looks_ = 0;                  // steps looked at, of all blocks
        uint32_t looked_ = 0;                 // key tiles of the block looked at
        Band next_{0, 0};                     // the run's block after this one
        bool ahead_ = false;                  // its first step is looked at
        uint32_t issued_ = 0, landed_ = 0;    // the steps given to pack, and done
        uint16_t steps_[2 * kTurnRows] = {};  // of each unit of the run
    };

    __attribute__((noinline, noclone)) inline bool make_attention(
        km::Compute& compute, uint32_t arena, const Formats& formats, const Ready& ready
    ) {
        NN_PART();
        Attention p;
        if (!copy_words(compute, ready.words, p)) {
            return false;
        }
        FlowSeat here;
        if (!copy_words(compute, ready.words, here)) {
            return false;
        }
        return (
            here.rows.count == 0 ||
            Attender(compute, p, here, arena, formats, ready).run()
        );
    }

}  // namespace nn
