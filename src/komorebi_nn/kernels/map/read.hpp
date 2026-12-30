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

    template <typename Core, typename Way = NoWay>
    class MapReader {
    public:
        static constexpr bool kGoesAhead = !std::is_same_v<Way, NoWay>;

        // The block's words lie at `arena` + kBlockAt.
        MapReader(Core& core, uint32_t arena, const MapTokens& tokens, Way way = {}) :
            core_(core),
            way_(way),
            arena_(arena),
            tokens_(tokens),
            block_(arena + kBlockAt),
            areas_(block_),
            lists_(core, arena, kMapRoom, tokens.work, tokens.drained) {
        }

        // The outputs' pages that core `rank` of `size` makes. `load` brings the code
        // of rare steps; compute waits for it once it has the block. False: it gave up.
        template <typename Load>
        bool run(uint32_t rank, uint32_t size, Load load) {
            const MapHead& head = *block_.head;
            if (
                !prepare() || !give(core_, tokens_.work, arena_ + kBlockAt | kWorkBlock)
            ) {
                return false;
            }
            if ((head.asks & kRareCode) && !load()) {
                return false;
            }
            const MapShare share = share_of(head, rank, size);
            for (uint32_t i = 0; i < share.runs; ++i) {
                const uint32_t first = share.first + i * share.step;
                if (!make(first, first + share.count)) {
                    return false;
                }
            }
            return finish();
        }

        // Leaves the command with its last batches still to be made and written: its
        // room is `need` bytes at `place` of the arena.
        void leave(uint32_t place, uint32_t need) {
            // two commands' always fit
            static_assert(2 * (kBatches * kMapOutputs + 1) <= 66);
            way_.leave(place, need, out_ * block_.head->outputs + 1, 0);
        }

    protected:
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

        // The next batch's room, once its last outputs are written; null: gave up.
        Batch* next() {
            if (out_ == kBatches) {
                if (!written()) {
                    return nullptr;
                }
                --out_;
            }
            Batch& batch = reinterpret_cast<Batch*>(arena_ + kBatchesAt)[turn_];
            batch.data = arena_ + kDataAt + turn_ * areas_.end;
            turn_ = turn_ + 1 == kBatches ? 0 : turn_ + 1;
            ++number_;
            return &batch;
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
            if (!NN_TIMED(kReads, core_.flushed(km::kFlushReads, km::kStReader))) {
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

        // The composed inputs' moves written out, the held elements asked for.
        bool prepare() {
            const MapHead& head = *block_.head;
            const uint8_t* at = block_.sources;
            // the kept pages lie behind the batches, their numbers before them
            kept_ = reinterpret_cast<Kept*>(arena_ + kDataAt + kBatches * areas_.end);
            uint32_t room = reinterpret_cast<uint32_t>(kept_ + kMostKept);
            uint32_t slots = 0;
            for (uint32_t i = 0; i < head.inputs; ++i) {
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
                    holds_ = true;
                }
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
            return true;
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
            while (count != 0) {
                uint32_t page = first, n = count;
                if (input.reading == kPaged) {
                    const Jumps& jumps = (
                        *reinterpret_cast<const Jumps*>(block_.scalars + input.item)
                    );
                    uint32_t turn = first / jumps.run;
                    page = first - turn * jumps.run;
                    n = least(count, jumps.run - page);
                    for (const Jumps::Level& level : jumps.levels) {
                        const uint32_t next = turn / level.count;
                        page += (turn - next * level.count) * level.step;
                        turn = next;
                    }
                }
                first += n;
                count -= n;
                for (page += input.first; n != 0; --n, ++page, data += bytes) {
                    noc_async_read(
                        page_noc(input.address, page, bytes, 0), data, bytes
                    );
                }
            }
        }

        // Waits until the oldest batch's outputs are written.
        bool written() {
            uint32_t word = 0;
            if constexpr (kGoesAhead) {
                if (!way_.settled() && !way_.told(false)) {
                    return false;
                }
            }
            for (uint32_t i = 0; i < block_.head->outputs; ++i) {
                if (!take(core_, tokens_.freed, word)) {
                    return false;
                }
            }
            return true;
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

        Core& core_;
        Way way_;
        const uint32_t arena_;
        const MapTokens tokens_;
        const Block block_;
        const Areas areas_;
        Lists<Core> lists_;
        uint32_t turn_ = 0, out_ = 0;  // the next batch, and those handed out
        uint32_t number_ = 0;          // batches begun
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

    // Mover A's part of `map`; `load`: MapReader::run's. batches: the bytes of its
    // batches, behind which it needs nothing of the arena's `all`; 0: it needs all.
    template <typename Core, typename Way, typename Load>
    __attribute__((noinline)) bool read_map(
        Core& core,
        const km::Block& block,
        uint32_t base,
        uint32_t batches,
        uint32_t all,
        Way way,
        const MapTokens& tokens,
        uint32_t rank,
        uint32_t size,
        Load load
    ) {
        NN_PART();
        const uint32_t need = batches == 0 ? all : kDataAt + batches;
        uint32_t place = 0;
        if (!way.claim(need, all, place) || !keep_block(block, base + place)) {
            return false;
        }
        MapReader<Core, Way> reader(core, base + place, tokens, way);
        if (!reader.run(rank, size, load)) {
            return false;
        }
        reader.leave(place, need);
        return true;
    }

}  // namespace nn
