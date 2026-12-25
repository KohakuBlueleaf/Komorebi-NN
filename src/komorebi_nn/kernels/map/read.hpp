// Mover A's part of a map: brings each input's elements to the outputs' places in L1, a
// batch of pages after the other, and tells compute of them.
#pragma once

#include <stdint.h>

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

    template <typename Core>
    class MapReader {
    public:
        // The block's words lie at `arena` + kBlockAt.
        MapReader(Core& core, uint32_t arena, const MapTokens& tokens) :
            core_(core),
            arena_(arena),
            tokens_(tokens),
            block_(arena + kBlockAt),
            areas_(block_),
            lists_(core, arena, kMapRoom, tokens.work, tokens.drained) {
        }

        // The outputs' pages that core `rank` of `size` makes.
        bool run(uint32_t rank, uint32_t size) {
            const MapHead& head = *block_.head;
            if (
                !prepare() || !give(core_, tokens_.work, arena_ + kBlockAt | kWorkBlock)
            ) {
                return false;
            }
            if (head.band == 0) {
                const uint32_t pages = head.pages;
                return make(pages * rank / size, pages * (rank + 1) / size) && finish();
            }
            // the cores of one band share its tile rows
            const uint32_t bands = (head.wide + head.band - 1) / head.band;
            const uint32_t part = rank / bands, parts = size / bands;
            const uint32_t from = (rank - part * bands) * head.band;
            const uint32_t to = least(from + head.band, head.wide);
            const uint32_t rows = head.pages / head.wide;
            const uint32_t last = rows * (part + 1) / parts;
            for (uint32_t row = rows * part / parts; row < last; ++row) {
                if (!make(row * head.wide + from, row * head.wide + to)) {
                    return false;
                }
            }
            return finish();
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
                NN_TIMED(kReads, core_.flushed(km::kFlushReads, km::kStReader)) &&
                lists_.flush() &&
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
            for (; out_ != 0; --out_) {
                if (!written()) {
                    return false;
                }
            }
            return lists_.finish();
        }

        Move& move(uint32_t input) const {
            return reinterpret_cast<Move*>(arena_ + kMovesAt)[input];
        }

        // The composed inputs' moves written out, the held elements' pages begun.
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
                    hold(input, arena_ + kHeldAt + i * 4096);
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
                move.to.item = l1_shift(input.type);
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
            return lists_.flush();
        }

        // A page of one element, copied from the 64 bytes that hold it.
        void hold(const MapInput& input, uint32_t to) {
            const uint32_t shift = item_shift(input.type);
            const uint32_t inside = input.item << shift, line = lists_.space();
            lists_.use_space(64);
            noc_async_read(
                page_noc(
                    input.address, input.first, kPageItems << shift, inside & ~63u
                ),
                line,
                64
            );
            lists_.open();
            lists_.add() = {line + (inside & 63), to, kPageItems, 1, 0, 1, 0, 0};
            lists_.close(0, false, input.type == kU8 ? kWiden : shift);
        }

        // Pages [first, first + count) of every input, from page `at` of the batch on.
        bool bring(Batch& batch, uint32_t at, uint32_t first, uint32_t count) {
            const MapHead& head = *block_.head;
            for (uint32_t i = 0; i < head.inputs; ++i) {
                const MapInput& input = block_.inputs[i];
                const uint32_t data = (
                    batch.data + areas_.inputs[i] +
                    at * (kPageItems << l1_shift(input.type))
                );
                if (input.reading <= kPaged) {
                    if (!pages(input, first, count, data)) {
                        return false;
                    }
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
        bool pages(
            const MapInput& input, uint32_t first, uint32_t count, uint32_t data
        ) {
            while (count != 0) {
                uint32_t page = first, n = count;
                if (input.reading == kPaged) {
                    const Jumps& jumps = (
                        *reinterpret_cast<const Jumps*>(block_.scalars + input.item)
                    );
                    const uint32_t turn = first / jumps.run;
                    const uint32_t in = first - turn * jumps.run;
                    const uint32_t far = turn / jumps.count;
                    page = (
                        in + (turn - far * jumps.count) * jumps.step + far * jumps.far
                    );
                    n = least(count, jumps.run - in);
                }
                if (!neighbours(input, input.first + page, n, data)) {
                    return false;
                }
                first += n;
                count -= n;
                data += n * (kPageItems << l1_shift(input.type));
            }
            return true;
        }

        // Pages [first, first + count) of the storage; those of a u8 go to the end of
        // their place, from where pack widens them.
        bool neighbours(
            const MapInput& input, uint32_t first, uint32_t count, uint32_t data
        ) {
            const bool widen = input.type == kU8;
            const uint32_t bytes = kPageItems << item_shift(input.type);
            if (widen) {
                if (lists_.left() < count + 1 || !lists_.fits_list()) {
                    if (!lists_.flush()) {
                        return false;
                    }
                }
                lists_.open();
            }
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t to = data + i * bytes;
                if (widen) {
                    const uint32_t place = data + i * 4096;
                    to = place + 3072;
                    lists_.add() = {to, place, kPageItems, 1, 1, 1, 0, 0};
                }
                noc_async_read(page_noc(input.address, first + i, bytes, 0), to, bytes);
            }
            if (widen) {
                lists_.close(0, false, kWiden);
            }
            return true;
        }

        // Waits until the oldest batch's outputs are written.
        bool written() {
            uint32_t word = 0;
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
        const uint32_t arena_;
        const MapTokens tokens_;
        const Block block_;
        const Areas areas_;
        Lists<Core> lists_;
        uint32_t turn_ = 0, out_ = 0;  // the next batch, and those handed out
        uint32_t number_ = 0;          // batches begun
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

    // Mover A's part of `map`.
    template <typename Core>
    __attribute__((noinline)) bool read_map(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        const MapTokens& tokens,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        if (!keep_block(block, arena)) {
            return false;
        }
        MapReader<Core> reader(core, arena, tokens);
        return reader.run(rank, size);
    }

}  // namespace nn
