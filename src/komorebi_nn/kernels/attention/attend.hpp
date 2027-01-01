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
            const FlowKeys keys{p_, here_};
            bool ok = make_constants();
            if (p_.hands_norms) {
                uint32_t word = 0;
                ok = ok && take(compute_, ready_.owned, word);
                owned_next_ = OwnStep::of(word).next;
            }
            for (FlowRuns runs(p_, here_); ok && runs.next(); ++turn) {
                ok = take_run(runs.run, turn);
                const uint32_t seen = keys.seen(run_.first + run_.count);
                const uint32_t blocks = nn_blocks(&p_, seen);
                for (uint32_t i = 0; ok && i < blocks; ++i, ++block) {
                    const Band some = keys.block(i);
                    const uint32_t there = (
                        nn_least(seen - nn_block_from(&p_, i), some.count)
                    );
                    ok = attend(some, there, block, i + 1 < blocks);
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
        // A row in a block of keys.
        struct RowPart {
            uint8_t row;    // of the run
            uint8_t end;    // the key tiles of the block that it sees
            uint8_t at;     // where its powers lie in at_p
            uint32_t done;  // its steps before this block
            uint32_t item;  // of its last step
        };

        // ---- places ----

        // The tile row, of its head, of a row of the run.
        uint32_t place(uint32_t row) const {
            return run_.first + row;
        }

        // The queries of a row's tiles; 0: all 32.
        uint32_t queries(uint32_t row) const {
            return place(row) + 1 == p_.rows ? p_.rest_rows : 0;
        }

        // The fours of its tiles' rows that the vector row works on. The gradients
        // read the logarithms of all rows, whose queries are then zeroed (Bringer).
        uint32_t bands(uint32_t row) const {
            return p_.lse != 0 ? kBands : bands_of(queries(row));
        }

        // A row's state after its step `step`; kStates of them are kept.
        uint32_t state(uint32_t row, uint32_t step) const {
            const uint32_t at = kStates * row + step % kStates;
            return arena_ + p_.at_state + at * kSumBytes;
        }

        uint32_t last_state(uint32_t row) const {
            return state(row, steps_[row] - 1);
        }

        uint32_t sum(uint32_t row, uint32_t column) const {
            const uint32_t at = row * (p_.value + 1u) + column;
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
                if (!NN_TIMED(kChunkB, has_tokens<true>(compute_, buffer, count))) {
                    return false;
                }
                have = count;
            }
            return true;
        }

        __attribute__((noinline, noclone)) void use(
            uint32_t buffer, uint32_t& have, uint32_t count
        ) {
            for (uint32_t i = 0; i < count; ++i) {
                cb_pop_front(buffer, 1);
            }
            have -= count;
        }

        // Waits until pack has made the powers and state of item `item`, the items
        // numbered as they are issued.
        bool arrived(uint32_t item) {
            return landed_ >= item || arrive(item);
        }

        __attribute__((noinline, noclone)) bool arrive(uint32_t item) {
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
            PACK((vec::constants()));
            pack_end();
            write_at(left_, arena_ + p_.at_ones);
            pack_tile<true>(0, left_, 0);
            if (p_.across > 1) {
                pack_wide(true);
                write_at(wide_, arena_ + p_.at_plain);
                pack_tile<true>(1, wide_, 0);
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
            if (p_.across > 1 && !has_room(compute_, ready_.summed)) {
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
                take_range(run.number);
            }
            if (tail_ == 0 && range_.first + range_.tiles == p_.keys) {
                tail_ = p_.rest;  // the tile's columns past the last key
            }
            for (uint32_t i = 0; i < run.count; ++i) {
                steps_[i] = 0;
            }
            // the short form while the rows' and each block's norms allow it
            short_ = p_.short_limit >= 0;
            short_rows_ = 0;
            if (short_) {
                const uint32_t rest = queries(run.count - 1);
                bool made = true;
                if (
                    !make_norm(0, 0, 0, run.count, rest, 0) ||
                    !largest_norm(0, 0, rows_norm_, made)
                ) {
                    return false;
                }
            }
            use(ready_.a, keys_there_, 1);  // the run after next's may take their place
            return true;
        }

        // What the head of run `number` sees, from mover A's table of them.
        __attribute__((noinline, noclone)) void take_range(uint32_t number) {
            uint32_t word = 0, hides = 0;
            const uint32_t at = RowTable::entry(arena_ + p_.at_table, number);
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

        // Makes a norm: at_norm's tile holds the largest |row|^2 of `items` rows of
        // tiles, the run's queries or with `keys` the keys from `at` on of the slot of
        // place `place`, which holds `keys` of them. The last has `rest` rows; 0:
        // all 32. It is an item of pack's. With `stamp` the place has it too, kNotMade
        // of no items, for mover B, which knows it by that. The products run at HiFi2
        // whatever the call's: the plan counts on its cut.
        __attribute__((noinline, noclone)) bool make_norm(
            uint32_t place,
            uint32_t keys,
            uint32_t at,
            uint32_t items,
            uint32_t rest,
            uint32_t stamp
        ) {
            const uint32_t from = (
                keys != 0 ? arena_ + p_.at_k + place / kBlockSteps * slot_bytes(p_) : q_
            );
            const uint32_t head = p_.head;
            for (uint32_t i = 0; i < items; ++i) {
                // The row tile times itself turned: its largest element is a
                // diagonal one, the largest |row|^2.
                const uint32_t stride = keys != 0 ? step_keys(keys, at + i) : 1;
                const uint32_t tile = keys != 0 ? key_tile(p_, at + i) : i * head;
                tile_regs_acquire_math_clear();
                read_at(left_, from + tile * kBf16Tile);
                read_at(right_, from + tile * kBf16Tile);
                product_begin(true, 1, head);
                for (uint32_t h = 0; h < head; ++h) {
                    product_exact(h * stride, h * stride, 0, true, 1, head);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_begin();
                if (i == 0) {
                    PACK((vec::clear_largest()));
                }
                PACK((vec::largest(i + 1 == items ? rest : 0)));
                if (i + 1 == items) {
                    PACK((vec::keep_largest()));
                }
                pack_end();
                if (i + 1 == items) {
                    pack_wide(true);
                    pack_adds(false);
                    write_at(wide_, arena_ + p_.at_norm);
                    pack_tile<true>(0, wide_, 0);
                }
                tile_regs_release_math_clear();
            }
            if (!has_room(compute_, ready_.stepped)) {
                return false;
            }
            PACK(({
                if (stamp != 0) {
                    uint32_t word = kNotMade;
                    if (items != 0) {
                        tensix_sync();  // the release waits for the packer
                        word = largest_word(arena_ + p_.at_norm, 4, 16);
                    }
                    const uint32_t to = arena_ + norm_place(p_, place);
                    l1_words(to)[0] = word;
                    l1_words(to)[1] = stamp;
                    invalidate_l1_cache();
                }
            }));
            cb_push_back(ready_.stepped, 1);
            norm_item_ = ++issued_;
            return true;
        }

        // The largest of `count` words from `at` on, `apart` words apart, signs off.
        static uint32_t largest_word(uint32_t at, uint32_t count, uint32_t apart) {
            uint32_t most = 0;
            invalidate_l1_cache();
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t x = l1_words(at)[i * apart] & 0x7FFFFFFF;
                most = x > most ? x : most;
            }
            return most;
        }

        // On all three CPUs the largest of the norms in `count` places from `place` on;
        // 0: the one made last. Its fp32 bits, shifted right by 8; an exponent of 255,
        // of inf or a NaN, adds bit 28, which is past every bound.
        __attribute__((noinline, noclone)) bool largest_norm(
            uint32_t place, uint32_t count, uint32_t& bits, bool& made
        ) {
            if (!arrived(norm_item_)) {
                return false;
            }
            uint32_t word = 0;
            UNPACK(({
                word = (
                    count != 0
                        ? largest_word(
                            arena_ + norm_place(p_, place), count, sizeof(NormPlace) / 4
                        )
                        : largest_word(arena_ + p_.at_norm, 4, 16)
                );
                compute_.hand(ckernel::ThreadId::MathThreadId, word);
                compute_.hand(ckernel::ThreadId::PackThreadId, word);
            }));
            MATH((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((word = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            made = word != kNotMade;
            bits = (word >> 8) + ((word + 0x00800000) >> 31 << 28);
            return true;
        }

        // Makes the norms of those steps of block `block` that this core has read: for
        // the chain's other cores too, so also where it needs none itself.
        __attribute__((noinline, noclone)) bool make_norms(uint32_t block) {
            while (owned_next_ == block) {
                uint32_t word = 0;
                if (!arrived(norm_item_) ||  // of blocks that the run does not see too
                    !take(compute_, ready_.owned, word)) {
                    return false;
                }
                const OwnStep own = OwnStep::of(word);
                const uint32_t at = own.step * kStep;
                if (!make_norm(
                    block % kKeySlots * kBlockSteps + own.step,
                    own.keys,
                    at,
                    short_ ? step_keys(own.keys, at) : 0,
                    own.last ? p_.rest : 0,
                    block + 1
                )) {
                    return false;
                }
                owned_next_ = own.next;
            }
            return true;
        }

        // Whether the short form holds for the block, whose keys are there: by the
        // norms that came with its steps, or, where a core made none, by its own.
        __attribute__((noinline, noclone)) bool fits_short(uint32_t block, bool& fits) {
            const uint32_t place = block % kKeySlots * kBlockSteps;
            uint32_t bits = 0;
            bool made = false;
            if (
                p_.hands_norms && !largest_norm(place, nn_up(tiles_, kStep), bits, made)
            ) {
                return false;
            }
            if (!made) {
                const uint32_t rest = first_ + there_ == p_.keys ? p_.rest : 0;
                if (
                    !make_norm(place, tiles_, 0, there_, rest, 0) ||
                    !largest_norm(0, 0, bits, made)
                ) {
                    return false;
                }
            }
            fits = rows_norm_ + bits <= uint32_t(p_.short_limit);
            return true;
        }

        // ---- a block of keys ----

        // Math makes a step's scores while pack does the vector row's work on the one
        // before; two rows take turns, and their values meet between the next two's.
        // `there`: the keys that rows of the run see, whose steps have come;
        // `block`: its number among those the core works at; `more`: the run has
        // another.
        bool attend(const Band& keys, uint32_t there, uint32_t block, bool more) {
            NN_EVENT(kStarts, block);
            const uint32_t tokens = nn_up(there, kStep);
            // what of the block the head's keys seen have
            const uint32_t seen = range_.first + range_.tiles;
            low_ = range_.first > keys.first ? range_.first - keys.first : 0;
            high_ = seen > keys.first ? seen - keys.first : 0;
            high_ = nn_least(high_, there);
            first_ = keys.first;
            tiles_ = keys.count;
            there_ = there;
            k_ = arena_ + p_.at_k + block % kKeySlots * slot_bytes(p_);
            masks_ = range_.general ? arena_ + mask_slot(p_, block) : 0;
            if (
                !make_norms(block) || (words_ && !has_tokens(compute_, ready_.words)) ||
                (low_ < high_ && !attend_seen(tokens, block, more)) ||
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

        bool attend_seen(uint32_t tokens, uint32_t block, bool more) {
            if (short_) {
                if (
                    !need(ready_.a, keys_there_, tokens) || !fits_short(block, short_)
                ) {
                    return false;
                }
                if (!short_ && !take_up()) {
                    return false;
                }
            }
            RowPart done[2], pair[2];
            uint32_t waiting = 0, next = 0;  // rows of `done` whose values are to come
            for (uint32_t first = 0; first < run_.count; first += 2) {
                uint32_t count = 0;
                for (uint32_t i = first; i < run_.count && i < first + 2; ++i) {
                    const uint32_t sees = nn_seen(&p_, place(i));
                    uint32_t end = sees > first_ ? sees - first_ : 0;
                    end = end < high_ ? end : high_;
                    if (low_ < end) {
                        const uint32_t at = (first & 2) + count;
                        pair[count++] = {
                            uint8_t(i),
                            uint8_t(end),
                            uint8_t(at),
                            steps_[i],
                            0  // the blocks before have waited for all their steps
                        };
                    }
                }
                pack_wide(true);  // two items then end in fp32, as the sums are
                for (uint32_t at = low_; at < high_; at = next_step(at)) {
                    for (uint32_t i = 0; i < count; ++i) {
                        if (at < pair[i].end && !step_of(pair[i], at)) {
                            return false;
                        }
                    }
                    if (next < waiting && !add(done, next++, waiting)) {
                        return false;
                    }
                }
                while (next < waiting) {
                    if (!add(done, next++, waiting)) {
                        return false;
                    }
                }
                done[0] = pair[0];
                done[1] = pair[1];
                waiting = count;
                next = 0;
                // the next block's early: its steps go on to the cores beside after
                // them
                if (first == 0 && more && !make_norms(block + 1)) {
                    return false;
                }
            }
            while (next < waiting) {
                if (!add(done, next++, waiting)) {
                    return false;
                }
            }
            return true;
        }

        // Makes the states of the rows the short form summed: the blocks from here on
        // go on in the full form.
        __attribute__((noinline, noclone)) bool take_up() {
            if (short_rows_ == 0) {
                return true;
            }
            if (!arrived(issued_) || !settled()) {
                return false;  // the sums of the blocks before are in L1
            }
            for (uint32_t i = 0; i < run_.count; ++i) {
                if ((short_rows_ >> i & 1) != 0) {
                    make_state(i);
                }
            }
            short_rows_ = 0;
            return settled();
        }

        // A row's state from its sums, as the full form takes it up: v at no shift, or
        // unseen where nothing was added.
        __attribute__((noinline, noclone)) void make_state(uint32_t row) {
            tile_regs_acquire_math_clear();
            begin_wide();
            load_wide(sum(row, p_.value), 0);
            end_wide();
            tile_regs_commit();
            tile_regs_wait();
            pack_begin();
            PACK((vec::state_of_sum()));
            pack_end();
            pack_wide(true);
            pack_adds(false);
            write_at(wide_, last_state(row));
            pack_tile<true>(1, wide_, 0);
            tile_regs_release_math_clear();
        }

        // Where the step after that of the block's key tile `at` begins.
        static uint32_t next_step(uint32_t at) {
            return (at / kStep + 1) * kStep;
        }

        // The item of a row's step at the block's key tile `at`.
        bool step_of(RowPart& part, uint32_t at) {
            const uint32_t n = nn_least(next_step(at), part.end) - at;
            if (!need(ready_.a, keys_there_, nn_up(at + n, kStep)) ||
                // the short form has no state to wait for
                (!short_ && steps_[part.row] != 0 && !arrived(part.item)) ||
                !score(part, at, n)) {
                return false;
            }
            if (short_) {
                short_rows_ |= 1u << part.row;
            }
            if (tells(part, at)) {
                part.item = ++issued_;
            }
            ++steps_[part.row];
            return true;
        }

        // Whether pack tells of the step at `at`: in the short form nothing waits for a
        // row's before its last in the block.
        bool tells(const RowPart& part, uint32_t at) const {
            return !short_ || next_step(at) >= part.end;
        }

        // The state from Dst's tile 3 to L1.
        void pack_state(uint32_t row) {
            pack_wide(true);
            write_at(wide_, state(row, steps_[row]));
            pack_tile<true>(3, wide_, 0);
        }

        // What pack packs from here on is what the vector row has made until here.
        void after_vector() {
            PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
        }

        template <bool bounded, bool fixed = false>
        void make_power(uint32_t tile, uint32_t count, uint32_t fours) {
            PACK((vec::power<bounded, fixed>(tile, count, fours)));
        }

        template <bool bounded, bool fixed = false>
        void make_powers(uint32_t tiles, uint32_t fours) {
            PACK((vec::powers<bounded, fixed>(tiles, fours)));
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
            if (past != 0 && both == 0 && !later) {
                PACK((vec::fill_tail(count - 1, past, kHidden, bands(row))));
            } else if (both != 0 || past != 0 || later) {
                PACK((vec::hide(count - 1, both, past, later)));
            }
        }

        // A mask as the call has it, its tiles for the step at `at`, made what the
        // scores take.
        __attribute__((noinline, noclone)) void load_given(
            uint32_t row, uint32_t at, uint32_t count
        ) {
            const uint32_t type = w_.mask.type, each = tile_bytes(type);
            begin_masks(type);
            load_tiles(type, masks_ + (run_.count * tiles_ + row) * each, 1, 3);
            load_tiles(type, masks_ + (row * tiles_ + at) * each, count, 0);
            end_masks(type);
            lay_masks(count, 3, w_.per);
        }

        // The row's scores for `count` key tiles from the block's `at`, its state, and
        // the powers in L1. Math's part is the scores; the vector row is pack's.
        bool score(const RowPart& part, uint32_t at, uint32_t count) {
            const uint32_t row = part.row, step = steps_[row];
            const uint32_t fours = bands(row);
            // rows of the tile may see none of its keys: v is then too large to be
            // exact
            const bool bounded = (
                range_.general ||
                (w_.causal && hidden_head_ != 0 && place(row) == range_.first)
            );
            tile_regs_acquire_math_clear();
            const bool lays = range_.general && w_.per != 0;
            if (lays) {  // before the state, whose tile it takes
                load_given(row, at, count);
            }
            if (!short_ && step != 0) {  // the first step makes its own state
                begin_wide();
                load_wide(state(part.row, step + kStates - 1), 3);
                end_wide();
            }
            if (range_.general && !lays) {
                const uint8_t type = w_.lengths ? uint8_t(kFp32) : w_.mask.type;
                const uint32_t line = w_.lengths ? 0 : w_.mask_rows(row + 1) - 1;
                load_masks(
                    type, masks_ + (line * tiles_ + at) * tile_bytes(type), count
                );
            }
            read_at(left_, q_ + row * p_.head * kBf16Tile);
            read_at(right_, k_ + key_tile(p_, at) * kBf16Tile);
            product_begin(true, count, p_.head);
            const uint32_t stride = step_keys(tiles_, at);
            for (uint32_t i = 0; i < p_.head; ++i) {
                product(i, i * stride, 0, true, count, p_.head);
            }
            tile_regs_commit();

            const bool told = tells(part, at);
            if (told && !NN_TIMED(kRoom, has_room(compute_, ready_.stepped))) {
                return false;
            }
            NN_TIMED(kWrites, tile_regs_wait());
            pack_begin();
            hide(row, at, count);
            if (!short_) {
                PACK(
                    (
                        count == 3
                            ? vec::lane_maxima<3>(fours)
                            : count == 2
                                ? vec::lane_maxima<2>(fours)
                                : vec::lane_maxima<1>(fours)
                    )
                );
                PACK(
                    (
                        step == 0
                            ? vec::move_state<true>(fours)
                            : vec::move_state<false>(fours)
                    )
                );
            }
            pack_adds(false);
            if (w_.drops) {
                if (short_) {
                    make_powers<false, true>(count, fours);
                } else {
                    bounded ? make_powers<true>(count, fours)
                            : make_powers<false>(count, fours);
                }
                pack_end();
                pack_wide(false);
                pack_powers(powers(part.at, at), count);
                pack_begin_again();
                for (uint32_t i = 0; i < count; ++i) {
                    PACK((
                        vec::drop(i, w_.number(head_, place(row), first_ + at + i), w_)
                    ));
                }
                pack_end();
                pack_powers(kept(part.at, at), count);
                if (!short_) {
                    pack_state(part.row);
                }
            } else {
                // Each tile of powers is packed while the vector row makes the next;
                // the state first or last, as the packer is at fp32 or not.
                const bool first = packs_wide_;
                after_vector();
                if (first && !short_) {
                    pack_state(part.row);
                }
                write_at(left_, powers(part.at, at));
                for (uint32_t i = 0; i < count; ++i) {
                    if (short_) {
                        make_power<false, true>(i, count, fours);
                    } else {
                        bounded ? make_power<true>(i, count, fours)
                                : make_power<false>(i, count, fours);
                    }
                    after_vector();
                    pack_wide(false);
                    pack_tile<true>(i, left_, i);
                }
                if (!first && !short_) {
                    pack_state(part.row);
                }
                pack_end();
            }
            tile_regs_release_math_clear();
            if (told) {
                cb_push_back(ready_.stepped, 1);
            }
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

        bool moved(uint32_t row, uint32_t step) {
            return flag_of(state(row, step)) != 0;
        }

        // P of key tiles [at, at + keys) of the block times columns [first, first +
        // count) of v and the ones behind them: those for `rows` rows, whose powers lie
        // one behind the other's. A sum of P is exact at HiFi2.
        void multiply(
            const RowPart& part,
            uint32_t at,
            uint32_t keys,
            uint32_t first,
            uint32_t count,
            uint32_t rows
        ) {
            const uint32_t left = first >= p_.value ? 0 : p_.value - first;
            const uint32_t values = count < left ? count : left;
            if (values != 0) {
                read_at(left_, kept(part.at, at));
                read_at(right_, k_ + first * kBf16Tile);
                product_begin(false, values, keys);
                for (uint32_t i = 0; i < keys; ++i) {
                    const uint32_t v = value_tile(p_, tiles_, at + i);
                    product(i, v, 0, false, values, keys);
                }
            }
            if (values != count) {
                read_at(left_, powers(part.at, at));
                read_at(right_, arena_ + p_.at_ones);
                product_begin(false, 1, p_.block_keys, rows);
                for (uint32_t i = 0; i < keys; ++i) {
                    product_exact(i, 0, values, false, 1, p_.block_keys, rows);
                }
            }
        }

        // The row's sums [first, last) += P [v, 1] of key tiles [at, end) of the block,
        // whose values are there; `more`: they hold some already. The sum of P alone
        // may be that of `rows` rows from this one on.
        __attribute__((noinline, noclone)) void sum_keys(
            const RowPart& part,
            uint32_t at,
            uint32_t end,
            bool more,
            uint32_t first,
            uint32_t last,
            uint32_t rows
        ) {
            for (uint32_t j = first; j < last; j += kDstTiles) {
                const uint32_t n = last - j < kDstTiles ? last - j : kDstTiles;
                tile_regs_acquire_math_clear();
                multiply(part, at, end - at, j, n, rows);
                tile_regs_commit();
                tile_regs_wait();
                pack_wide(true);
                pack_adds(more);
                write_at(wide_, sum(part.row, j));
                const uint32_t apart = rows == 1 ? 1 : p_.value + 1u;
                for (uint32_t i = 0; i < n * rows; ++i) {
                    pack_tile<true>(i, wide_, i * apart);
                }
                tile_regs_release_math_clear();
            }
        }

        // The row's sums times 2^(v - v before), which step `step` moved.
        __attribute__((noinline, noclone)) void rescale(uint32_t row, uint32_t step) {
            for (uint32_t j = 0; j <= p_.value; ++j) {
                tile_regs_acquire_math_clear();
                begin_wide();
                load_wide(state(row, step), 2);
                load_wide(state(row, step + kStates - 1), 3);
                load_wide(sum(row, j), 1);
                end_wide();
                tile_regs_commit();
                tile_regs_wait();
                pack_begin();
                PACK((vec::rescale(bands(row))));
                pack_end();
                pack_wide(true);
                pack_adds(false);
                write_at(wide_, sum(row, j));
                pack_tile<true>(0, wide_, 0);
                tile_regs_release_math_clear();
            }
        }

        // The block's powers of row `at` of the `count` in `parts` against their
        // values, in parts where a step moved v. Where P's sum has a section of Dst for
        // itself, two rows of the short form that see the same keys share it: the
        // second's.
        bool add(const RowPart* parts, uint32_t nth, uint32_t count) {
            const RowPart& part = parts[nth];
            const bool share = (
                p_.value % kDstTiles == 0 && short_ && count == 2 &&
                parts[0].end == parts[1].end
            );
            if (!arrived(part.item)) {
                return false;
            }
            uint32_t from = low_, to = low_;  // to be summed
            uint32_t step = part.done;
            bool more = step != 0;
            bool packed = false;  // this call's sums, not yet seen to be in L1
            for (uint32_t at = low_; at < part.end; at = next_step(at), ++step) {
                const bool moves = !short_ && step != 0 && moved(part.row, step);
                if (from != to && moves) {
                    if (!need(ready_.b, values_there_, nn_up(to, kStep))) {
                        return false;
                    }
                    sum_keys(part, from, to, more, 0, p_.value + 1u, 1);
                    more = packed = true;
                    from = at;
                }
                if (moves && more) {
                    // the sums of earlier blocks lie in L1 once part.item has
                    if (packed && !settled()) {
                        return false;
                    }
                    rescale(part.row, step);
                    packed = true;
                }
                to = nn_least(next_step(at), part.end);
            }
            if (!need(ready_.b, values_there_, nn_up(to, kStep))) {
                return false;
            }
            sum_keys(part, from, to, more, 0, share ? p_.value : p_.value + 1u, 1);
            if (share && nth == 1) {
                sum_keys(parts[0], from, to, more, p_.value, p_.value + 1u, 2);
            }
            return true;
        }

        // ---- the end of a run ----

        // Row `to`'s state += the one whose v and sums lie at `v` and `sums`.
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
                PACK((vec::join(bands(to))));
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

        // A row that met no key: sums of 0, and no v.
        __attribute__((noinline, noclone)) void blank(uint32_t row) {
            tile_regs_acquire_math_clear();
            tile_regs_commit();
            tile_regs_wait();
            pack_wide(true);
            pack_adds(false);
            for (uint32_t j = 0; j <= p_.value; ++j) {
                write_at(wide_, sum(row, j));
                pack_tile<true>(0, wide_, 0);
            }
            tile_regs_release_math_clear();
            ++steps_[row];
            short_rows_ |= 1u << row;
        }

        // Each row's states made one, up the trees of the line's cores. In a round a
        // core gives all it has to before it takes any.
        __attribute__((noinline, noclone)) bool join_states() {
            const bool reads = range_.general || w_.lengths || p_.lse != 0;
            bool plain = short_ && !reads;  // no row has a v of its own
            for (uint32_t i = 0; i < run_.count; ++i) {
                if (steps_[i] == 0) {
                    blank(i);
                    plain = false;
                }
            }
            if (!settled()) {
                return false;
            }
            const bool joins = p_.across > 1;
            if (((joins && !plain) || reads) && !take_up()) {
                return false;
            }
            if (!joins) {
                return true;
            }
            const FlowTree tree{p_.across, here_.at};
            for (uint32_t t = 0; t < tree.rounds(); ++t) {
                if (!settled()) {
                    return false;
                }
                for (uint32_t row = 0; row < run_.count; ++row) {
                    if (tree.gives(row, t)) {
                        const uint32_t at = (
                            plain ? arena_ + p_.at_plain : last_state(row)
                        );
                        PACK((give(compute_, ready_.summed, at)));
                    }
                }
                bool come = false;
                for (uint32_t row = 0; row < run_.count; ++row) {
                    if (!tree.takes(row, t)) {
                        continue;
                    }
                    if (!come && !has_tokens(compute_, ready_.came)) {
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
                        join_plain(row, from + kSumBytes);
                    } else {
                        join(row, from, from + kSumBytes);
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
            if (!has_room(compute_, ready_.made)) {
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
                for (uint32_t j = 0; tree.ends(row) && j < p_.value; j += most) {
                    const uint32_t n = p_.value - j < most ? p_.value - j : most;
                    tile_regs_acquire_math_clear();
                    for (uint32_t i = 0; i < n; ++i) {
                        load_wide(sum(row, j + i), i);
                    }
                    if (blanks) {
                        load_wide(last_state(row), 2);
                    }
                    load_wide(sum(row, p_.value), 3);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_begin();
                    PACK((vec::divide(n, w_.times, blanks, bands(row))));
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
                tile_regs_acquire_math_clear();
                load_wide(sum(row, p_.value), 0);
                load_wide(last_state(row), 1);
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
        uint32_t k_ = 0, masks_ = 0;           // the block's keys
        uint32_t first_ = 0, tiles_ = 0;       // which they are
        uint32_t there_ = 0;                   // the first so many have come
        uint32_t low_ = 0, high_ = 0;          // those of them that are seen
        uint32_t keys_there_ = 0, values_there_ = 0;  // tokens seen and not used up
        static constexpr uint32_t kHidden = __builtin_bit_cast(uint32_t, -1e30f);
        static constexpr uint32_t kPlain = __builtin_bit_cast(uint32_t, 639.0f);
        bool short_ = false;              // the block's form, no v
        uint32_t short_rows_ = 0;         // rows that have no state yet, only sums
        uint32_t rows_norm_ = 0;          // the bits of the run's largest |q row|^2
        uint32_t norm_item_ = 0;          // of the last norm made
        uint32_t owned_next_ = kNoBlock;  // that of the next step the core reads itself
        uint32_t issued_ = 0, landed_ = 0;  // the steps given to pack, and done
        uint16_t steps_[kTurnRows] = {};    // of each row of the run
    };

    __attribute__((noinline, noclone)) inline bool make_attention(
        km::Compute& compute,
        uint32_t rank,
        uint32_t arena,
        const Formats& formats,
        const Ready& ready
    ) {
        NN_PART();
        Attention p;
        if (!copy_words(compute, ready.words, p)) {
            return false;
        }
        const FlowSeat here = nn_seat_of(&p, rank);
        return (
            here.keys.count == 0 ||
            Attender(compute, p, here, arena, formats, ready).run()
        );
    }

}  // namespace nn
