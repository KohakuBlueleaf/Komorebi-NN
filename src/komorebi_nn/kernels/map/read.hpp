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

        // The outputs' pages [first, first + count) into the pages at `data`.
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
            if (listed_) {
                this->close(false);
            }
            this->lists_.use_space(this->lines_.bytes());
            return fine;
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
        MapReader(
            Core& core,
            uint32_t arena,
            const MapTokens& tokens,
            uint32_t batch_bytes = kBatchBytes
        ) :
            batch_bytes_(batch_bytes),
            core_(core),
            arena_(arena),
            tokens_(tokens),
            block_(arena + kBlockAt),
            areas_(block_),
            lists_(core, arena, kMapRoom, tokens.work, tokens.drained) {
        }

        // The outputs' pages [first, end).
        bool run(uint32_t first, uint32_t end) {
            const MapHead& head = *block_.head;
            if (
                !prepare() || !give(core_, tokens_.work, arena_ + kBlockAt | kWorkBlock)
            ) {
                return false;
            }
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
            return finish();
        }

    protected:
        // The next batch's room, once its last outputs are written; null: gave up.
        Batch* next() {
            if (out_ == kBatches) {
                if (!written()) {
                    return nullptr;
                }
                --out_;
            }
            Batch& batch = reinterpret_cast<Batch*>(arena_ + kBatchesAt)[turn_];
            batch.data = arena_ + kDataAt + turn_ * batch_bytes_;
            turn_ = turn_ + 1 == kBatches ? 0 : turn_ + 1;
            return &batch;
        }

        // A filled batch, to compute once its reads have landed.
        bool hand(Batch& batch) {
            ++out_;
            return (
                core_.flushed(km::kFlushReads, km::kStReader) && lists_.flush() &&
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
            for (uint32_t i = 0; i < head.inputs; ++i) {
                const MapInput& input = block_.inputs[i];
                if (input.reading == kHeld) {
                    hold(input, arena_ + kHeldAt + i * 4096);
                }
                if (input.reading != kComposed) {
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
        bool bring(const Batch& batch, uint32_t at, uint32_t first, uint32_t count) {
            const MapHead& head = *block_.head;
            for (uint32_t i = 0; i < head.inputs; ++i) {
                const MapInput& input = block_.inputs[i];
                const uint32_t data = (
                    batch.data + areas_.inputs[i] +
                    at * (kPageItems << l1_shift(input.type))
                );
                if (input.reading == kDirect) {
                    if (!pages(input, first, count, data)) {
                        return false;
                    }
                } else if (input.reading == kComposed) {
                    Filler<Core> filler(move(i), arena_, lists_);
                    if (!filler.run(first, count, data)) {
                        return false;
                    }
                }
            }
            return true;
        }

        // Whole pages as they lie; those of a u8 go to the end of their place, from
        // where pack widens them.
        bool pages(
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
                noc_async_read(
                    page_noc(input.address, first + input.first + i, bytes, 0),
                    to,
                    bytes
                );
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

        const uint32_t batch_bytes_;
        Core& core_;
        const uint32_t arena_;
        const MapTokens tokens_;
        const Block block_;
        const Areas areas_;
        Lists<Core> lists_;
        uint32_t turn_ = 0, out_ = 0;  // the next batch, and those handed out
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
        if (!keep_block(block, arena)) {
            return false;
        }
        const uint32_t pages = (
            reinterpret_cast<const MapHead*>(arena + kBlockAt)->pages
        );
        MapReader<Core> reader(core, arena, tokens);
        return reader.run(pages * rank / size, pages * (rank + 1) / size);
    }

}  // namespace nn
