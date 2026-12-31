// Mover A's part of a map: brings each input's elements to the outputs' places in L1, a
// batch of pages after the other, and tells compute of them.
#pragma once

#include <stdint.h>

#include <type_traits>

#include "../common/compose.hpp"
#include "../common/nn_abi.h"
#include "../common/tokens.hpp"
#include "arena.hpp"

namespace nn {

    // Composes one input's pages of a batch.
    template <typename Core>
    class Filler : public Composer<Core, Filler<Core>> {
        using Base = Composer<Core, Filler<Core>>;
        using typename Base::Rect;
        friend Base;

    public:
        Filler(const Move& move, uint32_t arena, Lists<Core>& lists) :
            Base(move, arena, kMapRoom, lists), bytes_(kPageItems << move.to.item) {
        }

        // The outputs' pages [first, first + count) into the pages at `data`; finish()
        // comes after the last ones.
        bool run(uint32_t first, uint32_t count, uint32_t data) {
            const Side& to = this->move_.to;
            first_ = first;
            pages_ = data;
            bool fine = true;
            if (!to.tiles) {
                fine = this->dense(first, count);
            } else {
                uint32_t m = first / to.matrix;
                uint32_t rest = first - m * to.matrix;
                uint32_t tr = rest / to.wide, tc = rest - tr * to.wide;
                for (uint32_t i = 0; i < count && fine; ++i) {
                    fine = this->tile(m, tr, tc);
                    if (++tc == to.wide) {
                        tc = 0;
                        if (++tr * to.wide == to.matrix) {
                            tr = 0;
                            ++m;
                        }
                    }
                }
            }
            return fine;
        }

        void finish() {
            if (listed_) {
                this->close(false);
            }
            this->lists_.use_space(this->lines_.bytes());
        }

    private:
        bool open(uint32_t page, uint32_t) {
            if (!listed_) {
                if (!this->lists_.fits_list() && !this->flush()) {
                    return false;
                }
                this->lists_.open();
                listed_ = true;
            }
            this->data_ = pages_ + (page - first_) * bytes_;
            return true;
        }

        bool picked(Rect& rect) {
            this->turn(rect);
            return this->cover(rect.at, rect, rect.to, rect.n, rect.t);
        }

        const uint32_t bytes_;
        uint32_t first_ = 0, pages_ = 0;
        bool listed_ = false;
    };

    // Of a kernel that begins with every token its own and ends when all are taken.
    struct NoWay {};

    // A core's batches going round in its arena: each one's room, and what mover B
    // still owes of them.
    template <typename Core, typename Way>
    class Rounds {
    public:
        static constexpr bool kGoesAhead = !std::is_same_v<Way, NoWay>;

        Rounds(Core& core, uint32_t arena, const MapTokens& tokens, Way way) :
            core_(core), way_(way), arena_(arena), tokens_(tokens) {
        }

        // Leaves the command with its last batches still to be made and written: its
        // room is `need` bytes at `place` of the arena.
        void leave(uint32_t place, uint32_t need) {
            // two commands' always fit
            static_assert(2 * (kBatches * kMapOutputs + 1) <= 66);
            way_.leave(place, need, out_ * outputs_ + 1, 0);
        }

    protected:
        // Each batch has `bytes` of pages, and mover B frees each of its `outputs`.
        void begin(uint32_t bytes, uint32_t outputs) {
            bytes_ = bytes;
            outputs_ = outputs;
        }

        // The next batch's room, once its last outputs are written; null: gave up.
        __attribute__((noinline)) Batch* next() {
            if (out_ == kBatches) {
                if (!written()) {
                    return nullptr;
                }
                --out_;
            }
            Batch& batch = reinterpret_cast<Batch*>(arena_ + kBatchesAt)[turn_];
            batch.data = arena_ + kDataAt + turn_ * bytes_;
            turn_ = turn_ + 1 == kBatches ? 0 : turn_ + 1;
            ++number_;
            return &batch;
        }

        // Asks for `count` pages of a storage from `page` on, side by side at `to`.
        static __attribute__((noinline)) void ask(
            uint32_t address, uint32_t page, uint32_t count, uint32_t bytes, uint32_t to
        ) {
            for (; count != 0; --count, ++page, to += bytes) {
                noc_async_read_one_packet(page_noc(address, page, bytes, 0), to, bytes);
            }
        }

        // Every read asked for so far is there.
        __attribute__((noinline)) bool arrived() {
            return NN_TIMED(kReads, core_.flushed(km::kFlushReads, km::kStReader));
        }

        // Waits until the oldest batch's outputs are written.
        bool written() {
            uint32_t word = 0;
            if constexpr (kGoesAhead) {
                if (!way_.settled() && !way_.told(false)) {
                    return false;
                }
            }
            for (uint32_t i = 0; i < outputs_; ++i) {
                if (!take(core_, tokens_.freed, word)) {
                    return false;
                }
            }
            return true;
        }

        Core& core_;
        Way way_;
        const uint32_t arena_;
        const MapTokens tokens_;
        uint32_t bytes_ = 0, outputs_ = 0;
        uint32_t turn_ = 0, out_ = 0;  // the next batch, and those handed out
        uint32_t number_ = 0;          // batches begun
    };

    // Whole pages that go as they are (PagePart), from this mover to the other, which
    // waits for the reads: this one goes on. odd: of two commands in a row, one is.
    template <typename Core, typename Way>
    class PageMover : public Rounds<Core, Way> {
    public:
        using Rounds<Core, Way>::Rounds;

        // The part of core `rank` of `size`, its first read after before(); false: it
        // gave up.
        template <typename Before>
        bool run(
            const MapHead& head, bool odd, uint32_t rank, uint32_t size, Before before
        ) {
            const PagePart* part = reinterpret_cast<const PagePart*>(&head + 1);
            const MapShare share = share_of(head, rank, size);
            const uint32_t bytes = head.made;
            this->begin(head.batch * bytes, 1);
            uint32_t at = share.first;
            for (; at >= part->pages; ++part) {
                at -= part->pages;
            }
            PageWalk from, to;
            const auto begin = [&](uint32_t page) __attribute__((noinline)) {
                from.begin(part->source, part->first_from, page);
                to.begin(part->target, part->first_to, page);
            };
            begin(at);
            if (!before()) {
                return false;
            }
            uint32_t rest = part->pages - at;
            for (uint32_t left = share.count; left != 0;) {
                const uint32_t turn = this->turn_;
                Batch* const batch = this->next();
                if (batch == nullptr) {
                    return false;
                }
                Slot* const slots = (
                    reinterpret_cast<Slot*>(
                        arena_ + kPageSlotsAt + turn * kPageSlotBytes
                    )
                );
                const uint32_t tag = 1 + turn + (odd ? kBatches : 0);
                noc_async_read_set_trid(tag);
                Slot* slot = slots - 1;
                uint32_t data = batch->data;     // where the next page read goes
                uint32_t held = kNone, in = 0;   // the last one read, and its place
                uint32_t page = kNone, out = 0;  // what would go on the slot at hand
                for (uint32_t n = least(left, head.batch); n != 0; --n, --left) {
                    if (rest == 0) {
                        ++part;
                        begin(0);
                        rest = part->pages;
                        held = page = kNone;
                    }
                    if (from.page != held) {  // one that is repeated comes in a row
                        held = from.page;
                        in = data;
                        if (held == kValuePage) {
                            fill(in, bytes, part->from);
                        } else {
                            this->ask(part->from, held, 1, bytes, in);
                        }
                        data += bytes;
                    }
                    if (to.page != page || in != out) {
                        ++slot;
                        slot->data = in;
                        slot->page = to.page;
                        slot->count = 0;
                        slot->address = part->to;
                        slot->bytes = bytes;
                        slot->offset = slot->part = slot->half = 0;
                    }
                    ++slot->count;
                    page = to.page + 1;
                    out = in + bytes;
                    from.go(1);
                    to.go(1);
                    --rest;
                }
                slots->tag = tag;
                slots->last = left == 0;
                ++out_;
                noc_async_read_set_trid(0);  // the last read is counted from here on
                const uint32_t first = reinterpret_cast<uint32_t>(slots);
                if (!give(core_, tokens_.ready, first + (slot - slots))) {
                    return false;
                }
            }
            return true;
        }

    private:
        static constexpr uint32_t kNone = ~0u;  // no page's number

        // `value` in every word of a page at `to`.
        static __attribute__((noinline)) void fill(
            uint32_t to, uint32_t bytes, uint32_t value
        ) {
            for (const uint32_t end = to + bytes; to != end; to += 32) {
                volatile uint32_t* const at = l1_words(to);
                at[0] = at[1] = at[2] = at[3] = value;
                at[4] = at[5] = at[6] = at[7] = value;
            }
        }

        using Rounds<Core, Way>::core_;
        using Rounds<Core, Way>::arena_;
        using Rounds<Core, Way>::tokens_;
        using Rounds<Core, Way>::out_;
    };

    template <typename Core, typename Way = NoWay>
    class MapReader : public Rounds<Core, Way> {
        using Base = Rounds<Core, Way>;

    public:
        using Base::kGoesAhead;

        // The block's words lie at `arena` + kBlockAt.
        MapReader(Core& core, uint32_t arena, const MapTokens& tokens, Way way = {}) :
            Base(core, arena, tokens, way),
            block_(arena + kBlockAt),
            areas_(block_),
            lists_(core, arena, kMapRoom, tokens.work, tokens.drained) {
            this->begin(areas_.end, block_.head->outputs);
        }

        // The outputs' pages that core `rank` of `size` makes. load(n) brings the n-th
        // overlay of rare steps; compute waits for it once it has the block. before()
        // lets the first read be asked for. False: it gave up.
        template <typename Load, typename Before>
        bool run(uint32_t rank, uint32_t size, Load load, Before before) {
            const MapHead& head = *block_.head;
            prepare();
            if (!give(core_, tokens_.work, arena_ + kBlockAt | kWorkBlock)) {
                return false;
            }
            if ((head.asks & kRareCode) && !load(rare_overlay(head.asks))) {
                return false;
            }
            const MapShare share = share_of(head, rank, size);
            if (!before()) {
                return false;
            }
            if (holds_) {
                ask_held();
            }
            for (uint32_t i = 0; i < share.runs; ++i) {
                const uint32_t first = share.first + i * share.step;
                if (!make(first, first + share.count)) {
                    return false;
                }
            }
            return finish();
        }

    protected:
        using Base::arena_;
        using Base::core_;
        using Base::next;
        using Base::number_;
        using Base::out_;
        using Base::tokens_;
        using Base::written;

        // The outputs' pages [first, end).
        bool make(uint32_t first, uint32_t end) {
            const MapHead& head = *block_.head;
            while (first < end) {
                Batch* const batch = next();
                if (batch == nullptr) {
                    return false;
                }
                batch->first = first;
                batch->count = least(end - first, head.batch);
                if (!bring(*batch, 0, first, batch->count) || !hand(*batch)) {
                    return false;
                }
                first += batch->count;
            }
            return true;
        }

        // A filled batch, to compute once its reads have landed.
        bool hand(Batch& batch) {
            ++out_;
            return (
                landed() && lists_.flush() &&
                give(
                    core_, tokens_.work, reinterpret_cast<uint32_t>(&batch) | kWorkBatch
                )
            );
        }

        // After the last batch.
        bool finish() {
            if (!give(core_, tokens_.work, kEnd)) {
                return false;
            }
            if constexpr (kGoesAhead) {
                return lists_.finish();
            }
            for (; out_ != 0; --out_) {
                if (!written()) {
                    return false;
                }
            }
            return lists_.finish();
        }

        // Every read asked for so far is there; the first time, the elements that serve
        // all pages go into the block, where math takes them once it has a batch.
        bool landed() {
            if (!this->arrived()) {
                return false;
            }
            if (holds_) {
                holds_ = false;
                numbers();
            }
            return true;
        }

        __attribute__((noinline)) void numbers() {
            for (uint32_t i = 0; i < block_.head->inputs; ++i) {
                const MapInput& input = block_.inputs[i];
                if (input.reading != kHeld) {
                    continue;
                }
                const uint32_t shift = item_shift(input.type);
                const uint32_t inside = (input.item << shift) & 63;
                const uint32_t word = l1_words(held_at(i) + (inside & ~3u))[0];
                uint32_t bits = word >> (inside & 3) * 8;
                if (shift == 1) {
                    bits <<= 16;  // a bf16 is an fp32's upper half
                } else if (shift == 0) {
                    bits &= 0xFF;
                }
                const_cast<volatile uint32_t&>(input.address) = bits;
            }
        }

        uint32_t held_at(uint32_t input) const {
            return arena_ + kHeldAt + input * 64;
        }

        Move& move(uint32_t input) const {
            return reinterpret_cast<Move*>(arena_ + kMovesAt)[input];
        }

        // The elements that serve all pages.
        __attribute__((noinline)) void ask_held() {
            for (uint32_t i = 0; i < block_.head->inputs; ++i) {
                const MapInput& input = block_.inputs[i];
                if (input.reading == kHeld) {
                    const uint32_t shift = item_shift(input.type);
                    const uint32_t inside = (input.item << shift) & ~63u;
                    noc_async_read(
                        page_noc(
                            input.address, input.first, kPageItems << shift, inside
                        ),
                        held_at(i),
                        64
                    );
                }
            }
        }

        // The composed inputs' moves written out.
        void prepare() {
            const MapHead& head = *block_.head;
            const uint8_t* at = block_.sources;
            // the kept pages lie behind the batches, their numbers before them
            kept_ = reinterpret_cast<Kept*>(arena_ + kDataAt + kBatches * areas_.end);
            uint32_t room = reinterpret_cast<uint32_t>(kept_ + kMostKept);
            uint32_t slots = 0;
            for (uint32_t i = 0; i < head.inputs; ++i) {
                const MapInput& input = block_.inputs[i];
                holds_ |= input.reading == kHeld;
                if (!walked(input.reading)) {
                    continue;
                }
                Move& move = this->move(i);
                const Side& from = *reinterpret_cast<const Side*>(at);
                const MapLoops& loops = *reinterpret_cast<const MapLoops*>(&from + 1);
                const Loop* loop = reinterpret_cast<const Loop*>(&loops + 1);
                move.from = from;
                move.to = {};
                move.to.tiles = head.tiles;
                move.to.item = item_shift(input.type);
                move.to.wide = head.wide;
                move.to.matrix = head.wide * head.high;
                move.loops_m = loops.m;
                move.loops_r = loops.r;
                move.loops_c = loops.c;
                move.keep = 0;
                move.gather = 0;
                const uint32_t count = loops.m + loops.r + loops.c;
                for (uint32_t j = 0; j < count; ++j) {
                    move.loops[j] = loop[j];
                }
                at = reinterpret_cast<const uint8_t*>(loop + count);
                Again& again = again_[i];
                again = {};
                if (loops.repeats) {
                    again.repeat = *reinterpret_cast<const Repeat*>(at);
                    at += sizeof(Repeat);
                    room = (room + 4095) & ~4095u;
                    again.first = slots;
                    again.at = room;
                    slots += again.repeat.slots;
                    room += again.repeat.slots * (kPageItems << move.to.item);
                }
            }
            for (uint32_t i = 0; i < slots; ++i) {
                kept_[i] = {~0u, 0};
            }
        }

        // Pages [first, first + count) of every input, from page `at` of the batch on.
        bool bring(Batch& batch, uint32_t at, uint32_t first, uint32_t count) {
            const MapHead& head = *block_.head;
            for (uint32_t i = 0; i < head.inputs; ++i) {
                const MapInput& input = block_.inputs[i];
                const uint32_t data = (
                    batch.data + areas_.inputs[i] +
                    at * (kPageItems << item_shift(input.type))
                );
                if (input.reading <= kPaged) {
                    pages(input, first, count, data);
                } else if (input.reading == kComposed) {
                    if (!composed(batch, i, at, first, count, data)) {
                        return false;
                    }
                } else if (input.reading != kHeld) {
                    lines(batch, i, at, first, count, data);
                }
            }
            return true;
        }

        // Pages of composed input i, each where it is kept already, or composed there,
        // or composed at `data` where its place is still read.
        bool composed(
            Batch& batch,
            uint32_t i,
            uint32_t at,
            uint32_t first,
            uint32_t count,
            uint32_t data
        ) {
            Filler<Core> filler(move(i), arena_, lists_);
            const uint32_t bytes = kPageItems << move(i).to.item;
            const Again& again = again_[i];
            if (again.repeat.slots == 0) {
                for (uint32_t k = 0; k < count; ++k) {
                    batch.composed[i][at + k] = data + k * bytes;
                }
                if (!filler.run(first, count, data)) {
                    return false;
                }
                filler.finish();
                return true;
            }
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t page = again.number(first + k);
                const uint32_t slot = page % again.repeat.slots;
                Kept& kept = kept_[again.first + slot];
                uint32_t to = again.at + slot * bytes;
                if (kept.page == page) {
                    kept.batch = number_;
                } else {
                    if (kept.page == ~0u || kept.batch + out_ < number_) {
                        kept = {page, number_};
                    } else {
                        to = data + k * bytes;
                    }
                    if (!filler.run(first + k, 1, to)) {
                        return false;
                    }
                }
                batch.composed[i][at + k] = to;
            }
            filler.finish();
            return true;
        }

        // For each page the place of its 32 elements in a page of the source, that one
        // kept in L1, or read to `data` where its place is still used.
        void lines(
            Batch& batch,
            uint32_t i,
            uint32_t at,
            uint32_t first,
            uint32_t count,
            uint32_t data
        ) {
            const Move& move = this->move(i);
            const Side& from = move.from;
            const Again& again = again_[i];
            const uint32_t slots = again.repeat.slots, shift = move.to.item;
            const uint32_t bytes = kPageItems << shift;
            const uint32_t matrix = move.to.matrix, wide = move.to.wide;
            uint32_t m = first / matrix, rest = first - m * matrix;
            uint32_t column = rest % wide;
            Place line = line_of(move, m);
            for (uint32_t k = 0; k < count; ++k) {
                uint32_t page, inside;  // of the source, and the element in it
                if (from.tiles) {
                    const uint32_t row = line.r & 31;
                    page = (
                        line.m * from.matrix + (line.r >> 5) * from.wide +
                        (line.c >> 5) + column
                    );
                    inside = (row >> 4) * 512 + (row & 15) * 16;
                } else {
                    const uint32_t element = line.c + column * 32;
                    page = element >> kPageShift;
                    inside = element & (kPageItems - 1);
                }
                uint32_t to = data + k * bytes;
                bool here = false;
                if (slots != 0) {
                    const uint32_t slot = page % slots;
                    Kept& kept = kept_[again.first + slot];
                    here = kept.page == page;
                    if (here || kept.page == ~0u || kept.batch + out_ < number_) {
                        kept = {page, number_};
                        to = again.at + slot * bytes;
                    }
                }
                if (!here) {
                    noc_async_read(page_noc(from.address, page, bytes, 0), to, bytes);
                }
                batch.composed[i][at + k] = to + (inside << shift);
                if (++column == wide) {
                    column = 0;
                }
                if (++rest == matrix) {
                    rest = 0;
                    line = line_of(move, ++m);
                }
            }
        }

        // Where matrix m's line begins in the source.
        static Place line_of(const Move& move, uint32_t m) {
            Place line = move.from.at;
            for (uint32_t i = 0; i < move.loops_m; ++i) {
                const Loop& loop = move.loops[i];
                const uint32_t turn = m / loop.to;
                m -= turn * loop.to;
                line.m += turn * loop.from.m;
                line.r += turn * loop.from.r;
                line.c += turn * loop.from.c;
            }
            return line;
        }

        // Whole pages for the outputs' [first, first + count), a run of neighbours in
        // the storage at a time.
        void pages(
            const MapInput& input, uint32_t first, uint32_t count, uint32_t data
        ) {
            const uint32_t bytes = kPageItems << item_shift(input.type);
            if (input.reading == kDirect) {
                this->ask(input.address, input.first + first, count, bytes, data);
                return;
            }
            PageWalk walk;
            walk.begin(
                *reinterpret_cast<const Jumps*>(block_.scalars + input.item),
                input.first,
                first
            );
            while (count != 0) {
                const uint32_t n = least(count, walk.side_by_side);
                this->ask(input.address, walk.page, n, bytes, data);
                walk.go(n);
                data += n * bytes;
                count -= n;
            }
        }

        // Where a repeating input's kept pages are, and which of them page p is.
        struct Again {
            Repeat repeat;
            uint32_t first, at;

            uint32_t number(uint32_t p) const {
                const uint32_t units = repeat.units, from = p * units;
                const uint32_t turn = from / repeat.turn;
                const uint32_t inside = from - turn * repeat.turn;
                // one that runs into the next turn is a page of its own
                const uint32_t place = (
                    inside + units > repeat.turn
                        ? repeat.period
                        : inside % repeat.period
                );
                return turn * (repeat.period + repeat.wraps) + place;
            }
        };

        const Block block_;
        const Areas areas_;
        Lists<Core> lists_;
        bool holds_ = false;  // held elements are asked for, not yet in the block
        Kept* kept_ = nullptr;
        Again again_[kMapInputs];
    };

    // Copies a command's block to its place in the arena; false: it has none.
    inline bool keep_block(const km::Block& block, uint32_t arena) {
        for (uint32_t i = 0; i < (block.bytes + 3) / 4 && i < kBlockBytes / 4; ++i) {
            l1_words(arena + kBlockAt)[i] = block.words[i];
        }
        return block.bytes != 0 && block.bytes <= kBlockBytes;
    }

    // Mover A's part of `map`. batches: its bytes of the arena's `all`, 0: it needs
    // all; as_they_are: the block is of PageParts; odd: PageMover's. before(): waits
    // for the commands whose pages this one reads or writes over (common/leave.hpp).
    template <typename Core, typename Way, typename Load, typename Before>
    __attribute__((noinline)) bool read_map(
        Core& core,
        const km::Block& block,
        uint32_t base,
        uint32_t batches,
        uint32_t all,
        Way way,
        const MapTokens& tokens,
        bool as_they_are,
        bool odd,
        uint32_t rank,
        uint32_t size,
        Load load,
        Before before
    ) {
        NN_PART();
        const uint32_t need = batches == 0 ? all : kDataAt + batches;
        uint32_t place = 0;
        if (!way.claim(need, all, place)) {
            return false;
        }
        if (as_they_are) {
            PageMover<Core, Way> mover(core, base + place, tokens, way);
            const auto& head = (
                *reinterpret_cast<const MapHead*>(
                    const_cast<const uint32_t*>(block.words)
                )
            );
            if (!mover.run(head, odd, rank, size, before)) {
                return false;
            }
            mover.leave(place, need);
            return true;
        }
        if (!keep_block(block, base + place)) {
            return false;
        }
        MapReader<Core, Way> reader(core, base + place, tokens, way);
        if (!reader.run(rank, size, load, before)) {
            return false;
        }
        reader.leave(place, need);
        return true;
    }

}  // namespace nn
