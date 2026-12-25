// Mover A's part of a move: composes this core's pages of the target (compose.hpp) and
// tells mover B of them through pack.
#pragma once

#include <stdint.h>

#include "../common/compose.hpp"
#include "../common/nn_abi.h"
#include "../common/tokens.hpp"
#include "arena.hpp"

namespace nn {

    // The buffers of a move's tokens.
    struct MoveTokens {
        uint32_t work, done, freed, drained;
    };

    // The index of a gather, held by lines read as they are met.
    template <typename Core>
    class Picks {
    public:
        Picks(Core& core, const Move& move, uint32_t arena, uint64_t outside) :
            core_(core),
            source_(move.pick),
            side_(move.pick),
            most_(move.gather),
            arena_(arena),
            lines_(arena + kPicksAt),
            outside_(outside) {
            for (uint32_t i = 0; i < kPickLines; ++i) {
                held_[i] = 0xFFFFFFFFu;
            }
        }

        // The index's element number `item`, 0 for one outside the range, which is
        // told; false: gave up.
        bool value(int32_t item, int32_t& value) {
            constexpr uint32_t kItems = kPickLineBytes / 4;
            const Spot spot = source_.spot({0, 0, item});
            const uint32_t line = (
                spot.page * (kPageItems / kItems) + spot.item / kItems
            );
            const uint32_t slot = line * 0x9E3779B1u >> 27;
            const uint32_t at = lines_ + slot * kPickLineBytes;
            if (held_[slot] != line) {
                noc_async_read(
                    page_noc(
                        side_.address,
                        spot.page,
                        kPageItems * 4,
                        spot.item / kItems * kPickLineBytes
                    ),
                    at,
                    kPickLineBytes
                );
                if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                    return false;
                }
                held_[slot] = line;
            }
            value = l1_words(at)[spot.item % kItems];
            if (static_cast<uint32_t>(value) >= most_) {
                if (outside_ != 0) {
                    tell_outside(outside_, arena_, value, most_);
                    outside_ = 0;  // one is enough
                }
                value = 0;
            }
            return true;
        }

    private:
        static_assert(kPickLines == 32);
        Core& core_;
        Source source_;
        const Side& side_;
        uint32_t most_, arena_, lines_;
        uint64_t outside_;  // 0: told
        uint32_t held_[kPickLines];
    };

    template <typename Core>
    class Mover : public Composer<Core, Mover<Core>> {
        using Base = Composer<Core, Mover<Core>>;
        using typename Base::Rect;
        friend Base;

    public:
        Mover(
            Core& core,
            const Move& move,
            uint32_t arena,
            const MoveTokens& tokens,
            Lists<Core>& lists,
            uint64_t outside
        ) :
            Base(move, arena, kMoveRoom, lists),
            core_(core),
            arena_(arena),
            work_(tokens.work),
            freed_(tokens.freed),
            bytes_(kPageItems << move.to.item),
            picks_(core, move, arena, outside) {
        }

        // The pages [first, end) of the target's, in the order m, tile row, column.
        bool run(uint32_t first, uint32_t end) {
            const Move& move = this->move_;
            const uint32_t plane = move.count_tr * move.count_tc;
            while (first < end) {
                uint32_t count = 1;
                bool fine;
                if (move.to.tiles) {
                    const uint32_t m = first / plane, rest = first - m * plane;
                    const uint32_t tr = rest / move.count_tc;
                    const uint32_t tc = rest - tr * move.count_tc;
                    fine = (
                        this->tile(
                            move.first_m + m, move.first_tr + tr, move.first_tc + tc
                        )
                    );
                } else {
                    const uint32_t page = move.first_tc + first;
                    if (!move.keep) {  // every page is reached: a region of many
                        count = least(end - first, kHalfPages - page % kHalfPages);
                    }
                    fine = this->dense(page, count);
                }
                if (!fine) {
                    return false;
                }
                first += count;
            }
            shut();
            return (
                this->flush() && give(core_, work_, kEnd) && settle(0) &&
                this->lists_.finish()
            );
        }

    private:
        // The block; a gather's at the places its index gives: whole where one element
        // of the index serves it, else cut.
        bool picked(Rect& rect) {
            if (this->move_.gather == 0) {
                this->turn(rect);
                return this->cover(rect.at, rect, rect.to, rect.n, rect.t);
            }
            rect.pick += this->move_.pick.at.c;
            const int32_t rows = rect.pick_across != 0 ? rect.t : 1;
            const int32_t columns = rect.pick_along != 0 ? rect.n : 1;
            const int32_t t = rows == 1 ? rect.t : 1, n = columns == 1 ? rect.n : 1;
            for (int32_t i = 0; i < rows; ++i) {
                for (int32_t j = 0; j < columns; ++j) {
                    int32_t value = 0;
                    const int32_t pick = (
                        rect.pick + i * rect.pick_across + j * rect.pick_along
                    );
                    if (!picks_.value(pick, value)) {
                        return false;
                    }
                    Place at = plus(rect.at, this->move_.pick_step, value);
                    at = plus(plus(at, rect.across, i), rect.along, j);
                    const uint32_t to = (
                        rect.to +
                        (
                            (i * rect.to_across + j * rect.to_along)
                            << this->move_.to.item
                        )
                    );
                    if (!this->cover(at, rect, to, n, t)) {
                        return false;
                    }
                }
            }
            return true;
        }

        // Room for `count` pages of the target from `page` on, their old bytes read
        // where they stay: in the open slot when they follow its pages.
        bool open(uint32_t page, uint32_t count) {
            if (
                open_ == nullptr || page != open_->page + open_->count ||
                used_ + count > kHalfPages
            ) {
                shut();
                if (used_ + count > kHalfPages && !turn_half()) {
                    return false;
                }
                open_ = reinterpret_cast<Slot*>(arena_ + kSlotsAt) + opened_ % kSlots;
                this->slot_ = reinterpret_cast<uint32_t>(open_);
                ++opened_;
                ++out_;
                ++mine_;
                *open_ = {
                    arena_ + kPagesAt + (half_ * kHalfPages + used_) * bytes_,
                    page,
                    0,
                    this->move_.to.address,
                    bytes_,
                    {}
                };
                if (!this->lists_.fits_list() && !this->flush()) {
                    return false;
                }
                this->lists_.open();
            }
            this->data_ = open_->data + open_->count * bytes_;
            open_->count += count;
            used_ += count;
            for (uint32_t i = 0; i < count && this->move_.keep; ++i) {
                noc_async_read(
                    page_noc(this->move_.to.address, page + i, bytes_, 0),
                    this->data_ + i * bytes_,
                    bytes_
                );
            }
            return true;
        }

        // The open slot's pages are whole.
        void shut() {
            if (open_ != nullptr) {
                this->close(true);
                open_ = nullptr;
            }
        }

        // The other half of the pages, once mover B has written them.
        bool turn_half() {
            if (!this->flush() || !settle(mine_)) {
                return false;
            }
            half_ ^= 1;
            used_ = 0;
            mine_ = 0;
            return true;
        }

        // Waits until at most `most` slots are on their way.
        bool settle(uint32_t most) {
            uint32_t word = 0;
            for (; out_ > most; --out_) {
                if (!take(core_, freed_, word)) {
                    return false;
                }
            }
            return true;
        }

        Core& core_;
        const uint32_t arena_, work_, freed_;
        const uint32_t bytes_;  // of a page of the target
        Picks<Core> picks_;
        Slot* open_ = nullptr;
        uint32_t half_ = 0, used_ = 0;              // the half in use, its pages taken
        uint32_t opened_ = 0, out_ = 0, mine_ = 0;  // slots: all, on their way, its own
    };

    // A move whose every target page is one whole page of the source: each is read
    // straight into its slot, [first, end) in the order m, tile row, column.
    template <typename Core>
    __attribute__((noinline)) bool read_pages(
        Core& core,
        const Move& move,
        uint32_t arena,
        uint32_t ready,
        uint32_t freed,
        uint32_t first,
        uint32_t end
    ) {
        constexpr uint32_t kBatch = 16;
        const Side &from = move.from, &to = move.to;
        const Source source(from);
        const Loop *r_loops = move.loops + move.loops_m,
                   *c_loops = r_loops + move.loops_r;
        Axis m(move.loops, move.loops_m, to.at.m, from.at);
        Axis r(r_loops, move.loops_r, to.at.r, {0, 0, 0});
        Axis c(c_loops, move.loops_c, to.at.c, {0, 0, 0});
        const int32_t side = to.tiles ? 32 : kPageItems;
        const uint32_t bytes = kPageItems << to.item;
        const uint32_t plane = move.count_tr * move.count_tc;
        uint32_t left = 0, page = 0, out = 0, opened = 0, batch = 0, word = 0;
        Slot* slots = reinterpret_cast<Slot*>(arena + kSlotsAt);
        const auto send = [&] {
            if (batch != 0 && !core.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            for (; batch != 0; --batch) {
                const uint32_t index = (opened - batch) % kSlots;
                if (!give(core, ready, reinterpret_cast<uint32_t>(slots + index))) {
                    return false;
                }
            }
            return true;
        };
        for (uint32_t i = first; i < end; ++i) {
            const uint32_t matrix = i / plane, rest = i - matrix * plane;
            const uint32_t tr = rest / move.count_tc, tc = rest - tr * move.count_tc;
            if (left == 0 || tc == 0) {
                Run rm, rr, rc;
                const int32_t at_m = move.first_m + matrix;
                const int32_t at_r = (move.first_tr + tr) * side;
                const int32_t at_c = (move.first_tc + tc) * side;
                left = 0;
                if (
                    !m.seek(at_m, at_m + 1) || !r.seek(at_r, at_r + side) ||
                    !c.seek(at_c, (move.first_tc + move.count_tc) * side) ||
                    !m.peek(rm) || !r.peek(rr) || !c.peek(rc) || rc.to >= at_c + side
                ) {
                    continue;
                }
                const Place at = plus(plus(rm.from, rr.from, 1), rc.from, 1);
                page = source.spot(at).page;
                left = rc.to_step == 1 ? (rc.n + side - 1) / side : 1;
            }
            if (batch == kBatch && !send()) {
                return false;
            }
            while (out == kSlots || (out != 0 && unread(freed) != 0)) {
                if (!take(core, freed, word)) {
                    return false;
                }
                --out;
            }
            const uint32_t index = opened++ % kSlots;
            const uint32_t data = arena + kPagesAt + index * 4096;
            const uint32_t target = (
                to.tiles
                    ? (move.first_m + matrix) * to.matrix +
                        (move.first_tr + tr) * to.wide + move.first_tc + tc
                    : move.first_tc + tc
            );
            slots[index] = {data, target, 1, to.address, bytes, {}};
            noc_async_read(page_noc(from.address, page, bytes, 0), data, bytes);
            ++batch;
            ++out;
            ++page;
            --left;
        }
        if (!send() || !give(core, ready, kEnd)) {
            return false;
        }
        for (; out != 0; --out) {
            if (!take(core, freed, word)) {
                return false;
            }
        }
        return true;
    }

    // Mover A's part of `copy`. Each handler's part is a function of its own: inlined
    // into one, their frames add up past the CPU's stack.
    template <typename Core>
    __attribute__((noinline)) bool read_move(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        const MoveTokens& tokens,
        uint32_t rank,
        uint32_t size,
        uint64_t outside
    ) {
        if (block.bytes != sizeof(Move)) {
            return false;
        }
        const Move move = (
            *reinterpret_cast<const Move*>(reinterpret_cast<uint32_t>(block.words))
        );
        const uint32_t pages = move.count_m * move.count_tr * move.count_tc;
        Lists<Core> lists(core, arena, kMoveRoom, tokens.work, tokens.drained);
        Mover<Core> mover(core, move, arena, tokens, lists, outside);
        return mover.run(pages * rank / size, pages * (rank + 1) / size);
    }

}  // namespace nn
