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
            Base(core, arena, tokens),
            fold_(this->block_.fold()),
            zones_(reinterpret_cast<const FoldZone*>(&fold_ + 1)),
            kept_(reinterpret_cast<const FoldLoop*>(zones_ + fold_.zones)),
            reduced_(kept_ + fold_.kept),
            period_(fold_.period()) {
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
            const uint32_t shares = fold_.mode == kFoldPart ? fold_.shares : 1;
            if (shares > 1) {
                share_ = rank % shares;
                if (!part(rank / shares, share_, shares)) {
                    return false;
                }
            } else {
                const uint32_t end = fold_.groups * (rank + 1) / size;
                for (uint32_t i = fold_.groups * rank / size; i < end; ++i) {
                    if (!part(i, 0, 1)) {
                        return false;
                    }
                }
            }
            return (batch_ == nullptr || send()) && this->finish();
        }

    private:
        // One of `shares` equal parts of a group's pages.
        bool part(uint32_t number, uint32_t share, uint32_t shares) {
            // dense results of a batch are of one page
            const bool period = periodic(fold_.shape);
            const uint32_t values = (
                period ? period_.values : single(fold_.shape) ? 1 : 0
            );
            if (
                values != 0 && number * values % kPageItems == 0 && filled() != 0 &&
                !send()
            ) {
                return false;
            }
            group_ = number;
            if (period && !from_parts(fold_.mode)) {
                return (
                    fold_.shape == kColumns
                        ? columns(share, shares)
                        : turn(share, shares)
                );
            }
            const uint32_t pages = fold_.pages;
            return group(number, pages * share / shares, pages * (share + 1) / shares);
        }

        // A turn's tiles, those of one tile column together.
        bool columns(uint32_t share, uint32_t shares) {
            const MapHead& head = *this->block_.head;
            const FoldZone& zone = zones_[0];  // the last tile's lines and lanes
            const uint32_t pages = fold_.pages, down = pages / head.wide;
            const uint32_t first = group_ * pages, last = pages * (share + 1) / shares;
            uint32_t at = pages * share / shares, chunk = 0;
            uint32_t column = at / down, row = at - column * down;
            while (at < last) {
                ++at;
                const auto edge = [&](uint32_t r) {
                    return zone.lines != 32 && (r + 1) % head.high == 0;
                };
                const bool ends = (
                    row + 1 == down || at == last || edge(row) || edge(row + 1)
                );
                const bool full = head.batch - filled() == 1;
                const uint8_t flags = (
                    (chunk == 0 ? kChunkBegins : 0) | (ends || full ? kChunkEnds : 0) |
                    (ends ? kPhaseEnds : 0) | (at == last ? kGroupEnds : 0)
                );
                chunk = ends || full ? 0 : chunk + 1;
                const uint8_t lines = edge(row) ? zone.lines : 32;
                const uint8_t lanes = column + 1 == head.wide ? zone.lanes : 32;
                if (!add({
                    first + row * head.wide + column,
                    column * 32,
                    flags,
                    0,
                    lines,
                    lanes,
                    0,
                    lanes
                })) {
                    return false;
                }
                if (++row == down) {
                    row = 0;
                    ++column;
                }
            }
            return true;
        }

        // The pages of a turn, those that begin at one place of the step together.
        bool turn(uint32_t share, uint32_t shares) {
            const uint32_t step = period_.step, phases = period_.phases;
            const uint32_t begin = group_ * period_.turn, end = begin + period_.turn;
            const uint32_t first = begin >> kPageShift;
            const uint32_t pages = ((end - 1) >> kPageShift) + 1 - first;
            const auto whole = [&](uint32_t page) {
                const uint32_t start = page * kPageItems;
                return start >= begin && end - start >= kPageItems;
            };
            uint32_t at = pages * share / shares, skip = at, chunk = 0;
            const uint32_t last = pages * (share + 1) / shares;
            for (uint32_t phase = 0; phase < phases && at < last; ++phase) {
                const uint32_t count = (
                    phase < pages ? (pages - phase + phases - 1) / phases : 0
                );
                if (skip >= count) {
                    skip -= count;
                    continue;
                }
                const uint32_t place = (
                    ((first + phase) * kPageItems + step - begin % step) % step
                );
                uint32_t page = first + phase + skip * phases;
                for (; skip < count && at < last; ++skip, page += phases) {
                    ++at;
                    const bool ends = (
                        skip + 1 == count || at == last || !whole(page) ||
                        !whole(page + phases)
                    );
                    const bool full = this->block_.head->batch - filled() == 1;
                    const uint8_t flags = (
                        (chunk == 0 ? kChunkBegins : 0) |
                        (ends || full ? kChunkEnds : 0) | (ends ? kPhaseEnds : 0) |
                        (at == last ? kGroupEnds : 0)
                    );
                    chunk = ends || full ? 0 : chunk + 1;
                    const uint32_t start = page * kPageItems;
                    const uint32_t from = start < begin ? begin - start : 0;
                    const uint32_t to = least(end - start, kPageItems);
                    if (!add({
                        page,
                        place,
                        flags,
                        0,
                        0,
                        0,
                        static_cast<uint16_t>(from),
                        static_cast<uint16_t>(to)
                    })) {
                        return false;
                    }
                }
                skip = 0;
            }
            return true;
        }

        // Pages [first, end) of a group.
        bool group(uint32_t number, uint32_t first, uint32_t end) {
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
                        zone.lanes,
                        0,
                        0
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
        const FoldPeriod& period_;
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
