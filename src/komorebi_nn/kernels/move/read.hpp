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
                if (!NN_TIMED(kReads, core_.flushed(km::kFlushReads, km::kStReader))) {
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

        // The pages [first, end) of the target's, in the order m, tile row, column; of
        // dense ones in parts, those parts.
        bool run(uint32_t first, uint32_t end) {
            const Move& move = this->move_;
            if (move.cut != 0) {
                return cut_pages(first, end) && close_all();
            }
            const uint32_t plane = move.count_tr * move.count_tc;
            while (first < end) {
                uint32_t count = 1;
                bool fine;
                if (move.pick_way != kPickPieces) {
                    count = (
                        least(
                            least(end - first, most_picked()),
                            move.count_tc - first % move.count_tc
                        )
                    );
                    fine = pick(first, count);
                } else if (move.to.tiles) {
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
            return close_all();
        }

    private:
        bool close_all() {
            return (
                this->flush() && give(core_, work_, kEnd) && settle(0) &&
                this->lists_.finish()
            );
        }

        // Parts of dense pages: those of one page side by side are one piece of it.
        bool cut_pages(uint32_t first, uint32_t end) {
            const Move& move = this->move_;
            const uint32_t parts = 1 << move.cut, items = kPageItems >> move.cut;
            while (first < end) {
                const uint32_t in = first % parts;
                const uint32_t count = least(end - first, parts - in);
                const uint32_t page = move.first_tc + first / parts;
                const int32_t low = page * kPageItems + in * items;
                if (this->c_.seek(low, low + count * items)) {
                    if (!open(page, 1)) {
                        return false;
                    }
                    open_->offset = in * items << move.to.item;
                    open_->part = count * items << move.to.item;
                    if (!this->runs(low)) {
                        return false;
                    }
                    shut();
                }
                first += count;
            }
            return true;
        }

        // Pages side by side picked together: their rows find room in a list's space.
        uint32_t most_picked() const {
            return least(8, kMoveRoom.line_bytes / (32 * row_bytes(1)));
        }

        // `count` pages side by side in one tile row, page `first` of the target's on:
        // their rows, or they themselves, lie side by side in the source too.
        bool pick(uint32_t first, uint32_t count) {
            const Move& move = this->move_;
            const uint32_t row = first / move.count_tc, m = row / move.count_tr;
            const uint32_t tr = move.first_tr + row - m * move.count_tr;
            const uint32_t tc = move.first_tc + first - row * move.count_tc;
            const bool rows = move.pick_way == kPickRows;
            shut();
            if (
                rows &&
                (
                    this->lists_.space_left() < 32 * row_bytes(count) ||
                    this->lists_.left() < 32 * 4 + 1
                ) &&
                !this->flush()
            ) {
                return false;
            }
            if (!open(
                (move.first_m + m) * move.to.matrix + tr * move.to.wide + tc, count
            )) {
                return false;
            }
            Run plane, run;
            Axis &over = this->m_, &down = this->r_;
            over.seek(move.first_m + m, move.first_m + m + 1);
            down.seek(tr * 32, tr * 32 + 32);
            if (!over.next(plane)) {
                return true;
            }
            const int32_t column = tc * 32 - move.to.at.c;
            while (down.next(run)) {
                for (int32_t i = 0; i < run.n; ++i) {
                    int32_t value = 0;
                    if (!picks_.value(
                        move.pick.at.c + plane.pick + run.pick + i * run.pick_step,
                        value
                    )) {
                        return false;
                    }
                    Place at = plus(plane.from, run.from, 1);
                    at = plus(plus(at, run.from_step, i), move.pick_step, value);
                    at.c += column;
                    if (!rows) {
                        const uint32_t page = this->source_.spot(at).page;
                        for (uint32_t k = 0; k < count; ++k) {
                            bring(page + k, 0, this->data_ + k * bytes_, bytes_);
                        }
                        return true;
                    }
                    pick_row(at, (run.to + i * run.to_step) & 31, tc, count);
                }
            }
            return true;
        }

        // L1 for a row of so many pages: its elements; of a tile, from its first ones
        // to its last, a face apart, for one read of all takes the memory no longer.
        uint32_t row_bytes(uint32_t count) const {
            const Side& from = this->move_.from;
            return from.tiles ? count * ((256 << from.item) + 64) : count * 128 + 64;
        }

        // Row `row` of the pages at hand, from the source's elements at `at` on.
        void pick_row(const Place& at, uint32_t row, uint32_t tc, uint32_t count) {
            const Side& from = this->move_.from;
            const uint32_t item = from.item, face = 256 << item;
            const uint32_t space = this->lists_.space();
            const uint32_t to = (
                this->data_ + (((row & 16) << 5 | (row & 15) << 4) << item)
            );
            const Spot spot = this->source_.spot(at);
            const uint32_t in = spot.item << item, low = in & ~63u;
            this->lists_.use_space(row_bytes(count));
            if (from.tiles) {
                const uint32_t each = row_bytes(1);
                for (uint32_t k = 0; k < count; ++k) {
                    bring(spot.page + k, low, space + k * each, each);
                }
                add_rows(space + in - low, to, 16, count, each >> item);
                add_rows(space + in - low + face, to + face, 16, count, each >> item);
                return;
            }
            const uint32_t columns = least(count * 32, this->move_.to.width - tc * 32);
            const uint32_t end = in + (columns << item);
            for (uint32_t done = low, page = spot.page; done < end; ++page) {
                const uint32_t part = least(bytes_ - done % bytes_, end - done);
                bring(page, done % bytes_, space + done - low, part);
                done += part;
            }
            const uint32_t whole = columns / 32, rest = columns % 32;
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t a = space + in - low + (half << (4 + item));
                const uint32_t b = to + half * face;
                if (whole != 0) {
                    add_rows(a, b, 16, whole, 32);
                }
                if (rest > half * 16) {
                    add_rows(
                        a + (whole << (5 + item)),
                        b + whole * bytes_,
                        least(16, rest - half * 16),
                        1,
                        0
                    );
                }
            }
        }

        // t runs of n neighbours, `across` elements apart, each to a page of its own.
        void add_rows(
            uint32_t from, uint32_t to, uint32_t n, uint32_t t, int32_t across
        ) {
            this->lists_.add() = {
                from,
                to,
                static_cast<uint16_t>(n),
                static_cast<uint16_t>(t),
                1,
                1,
                static_cast<int16_t>(across),
                kPageItems
            };
        }

        // `bytes` of a page of the source, from byte `in` on.
        void bring(uint32_t page, uint32_t in, uint32_t to, uint32_t bytes) {
            noc_async_read_one_packet(
                page_noc(this->move_.from.address, page, bytes_, in), to, bytes
            );
        }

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

    // The move of a command's block, which has the loops in use alone.
    __attribute__((noinline)) inline Move move_of(const km::Block& block) {
        Move move{};
        for (uint32_t i = 0; i < block.bytes / 4; ++i) {
            reinterpret_cast<volatile uint32_t*>(&move)[i] = block.words[i];
        }
        return move;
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
        NN_PART();
        if (block.bytes < offsetof(Move, loops) || block.bytes > sizeof(Move)) {
            return false;
        }
        const Move move = move_of(block);  // const: its loops keep it in registers
        if (block.bytes != used_bytes(move)) {
            return false;
        }
        const uint32_t pages = move.count_m * move.count_tr * move.count_tc << move.cut;
        Lists<Core> lists(core, arena, kMoveRoom, tokens.work, tokens.drained);
        Mover<Core> mover(core, move, arena, tokens, lists, outside);
        return mover.run(pages * rank / size, pages * (rank + 1) / size);
    }

}  // namespace nn
