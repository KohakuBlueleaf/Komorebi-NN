// Mover A's part of a reduction: which pages go into which group, in what order.
#pragma once

#include <stdint.h>

#include "../map/read.hpp"
#include "fold_abi.h"

namespace nn {

    template <typename Core>
    class FoldReader : public MapReader<Core> {
        using Base = MapReader<Core>;

    public:
        FoldReader(Core& core, uint32_t arena, const MapTokens& tokens) :
            Base(core, arena, tokens, kFoldBatchBytes),
            fold_(this->block_.fold()),
            zones_(reinterpret_cast<const FoldZone*>(&fold_ + 1)),
            kept_(reinterpret_cast<const FoldLoop*>(zones_ + fold_.zones)),
            reduced_(kept_ + fold_.kept) {
        }

        // The part of core `rank` of `size`.
        bool run(uint32_t rank, uint32_t size) {
            if (
                !this->prepare() ||
                !give(
                    this->core_,
                    this->tokens_.work,
                    this->arena_ + kBlockAt | kWorkBlock
                )
            ) {
                return false;
            }
            const uint32_t pages = fold_.pages;
            const uint32_t shares = fold_.mode == kFoldPart ? fold_.shares : 1;
            if (shares > 1) {
                const uint32_t share = share_ = rank % shares;
                if (!group(
                    rank / shares,
                    pages * share / shares,
                    pages * (share + 1) / shares
                )) {
                    return false;
                }
            } else {
                const uint32_t end = fold_.groups * (rank + 1) / size;
                for (uint32_t i = fold_.groups * rank / size; i < end; ++i) {
                    if (!group(i, 0, pages)) {
                        return false;
                    }
                }
            }
            return (batch_ == nullptr || send()) && this->finish();
        }

    private:
        // Pages [first, end) of a group.
        bool group(uint32_t number, uint32_t first, uint32_t end) {
            // dense results of a batch are of one page
            if (single(fold_.shape) && number % kPageItems == 0 && filled() != 0) {
                if (!send()) {
                    return false;
                }
            }
            group_ = number;
            uint32_t base = 0;
            for (uint32_t i = fold_.kept; i-- > 0;) {
                const FoldLoop& loop = kept_[i];
                const uint32_t next = number / loop.size;
                base += (number - next * loop.size) * loop.stride;
                number = next;
            }
            for (uint32_t i = 0; i < fold_.zones && first < end; ++i) {
                const FoldZone& zone = zones_[i];
                if (first < zone.pages) {
                    const uint32_t last = least(end, zone.pages);
                    if (!pages(zone, base, first, last, last == end)) {
                        return false;
                    }
                    first = zone.pages;
                }
                first -= zone.pages;
                end -= least(end, zone.pages);
            }
            return true;
        }

        // Pages [at, end) of a zone; `last`: the group ends with them.
        bool pages(
            const FoldZone& zone, uint32_t base, uint32_t at, uint32_t end, bool last
        ) {
            const uint32_t wide = this->block_.head->wide;
            uint32_t rest = at / zone.columns, column = at - rest * zone.columns;
            uint32_t chunk = 0;
            while (at < end) {
                // the pages of one tile row of one matrix
                uint32_t number = rest / zone.rows;
                const uint32_t row = rest - number * zone.rows;
                uint32_t page = base + zone.first + row * wide;
                uint32_t place = zone.place + row * fold_.row_place;
                for (uint32_t i = fold_.reduced; i-- > 0;) {
                    const FoldLoop& loop = reduced_[i];
                    const uint32_t next = number / loop.size;
                    const uint32_t index = number - next * loop.size;
                    page += index * loop.stride;
                    place += index * loop.place;
                    number = next;
                }
                for (; column < zone.columns && at < end; ++column, ++at) {
                    // pack ends a chunk with its batch, whose L1 it hands back then
                    const uint32_t room = this->block_.head->batch - filled();
                    const bool ends = room == 1 || at + 1 == end;
                    const uint8_t flags = (
                        (chunk == 0 ? kChunkBegins : 0) | (ends ? kChunkEnds : 0) |
                        (last && at + 1 == end ? kGroupEnds : 0)
                    );
                    chunk = ends ? 0 : chunk + 1;
                    if (!add({
                        page + column,
                        place + column * fold_.column_place,
                        flags,
                        zone.top,
                        zone.lines,
                        zone.lanes
                    })) {
                        return false;
                    }
                }
                column = 0;
                ++rest;
            }
            return true;
        }

        // Pages in the batch at hand.
        uint32_t filled() const {
            return batch_ == nullptr ? 0 : batch_->count;
        }

        bool add(const FoldPage& page) {
            if (batch_ == nullptr) {
                batch_ = this->next();
                if (batch_ == nullptr) {
                    return false;
                }
                batch_->first = group_;
                batch_->count = 0;
                batch_->share = share_;
            }
            batch_->pages[batch_->count++] = page;
            return batch_->count < this->block_.head->batch || send();
        }

        // The batch's pages brought, neighbouring ones together.
        bool send() {
            Batch& batch = *batch_;
            batch_ = nullptr;
            for (uint32_t i = 0; i < batch.count;) {
                const uint32_t first = batch.pages[i].page;
                uint32_t n = 1;
                while (i + n < batch.count && batch.pages[i + n].page == first + n) {
                    ++n;
                }
                if (!this->bring(batch, i, first, n)) {
                    return false;
                }
                i += n;
            }
            return this->hand(batch);
        }

        const FoldHead& fold_;
        const FoldZone* const zones_;
        const FoldLoop* const kept_;
        const FoldLoop* const reduced_;
        Batch* batch_ = nullptr;
        uint32_t group_ = 0, share_ = 0;
    };

    // Mover A's part of `reduce`.
    template <typename Core>
    __attribute__((noinline)) bool read_fold(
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
        FoldReader<Core> reader(core, arena, tokens);
        return reader.run(rank, size);
    }

}  // namespace nn
