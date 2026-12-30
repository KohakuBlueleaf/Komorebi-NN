// Mover A's part of a reduction: which pages go into which group, in what order.
#pragma once

#include <stdint.h>

#include "../contract/cells.hpp"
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

        // The part of core `rank` of `size`; `cells`: the words other cores write.
        bool run(uint32_t cells, uint32_t rank, uint32_t size) {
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
            const FoldShares shares(fold_, size);
            const uint32_t begin = shares.first(rank), end = shares.first(rank + 1);
            const FoldTensor* const tensors = shares.tensors;
            const uint32_t pages = fold_.pages;
            group_ = tensors ? shares.tensor_of(begin) : begin / pages;
            for (uint32_t at = begin; at < end; ++group_) {
                const uint32_t start = tensors ? tensors[group_].start : group_ * pages;
                const uint32_t stop = (
                    tensors ? tensors[group_ + 1].start : start + pages
                );
                const uint32_t last = least(stop, end);
                const uint32_t bundle = group_ / fold_.bundle;
                const uint32_t whole = shares.start_of(bundle + 1);
                tail_ = last == end || last == whole ? kBundleEnds : 0;
                if (shares.start_of(bundle) < begin || whole > end) {
                    tail_ |= kBundleParted;
                }
                if (tensors != nullptr) {
                    if (!tensor(
                        tensors[group_], at - start, last - start, stop - start
                    )) {
                        return false;
                    }
                    at = last;
                    continue;
                }
                if (!part(at - start, last - start)) {
                    return false;
                }
                at = last;
            }
            return (
                (batch_ == nullptr || send()) && settle() &&
                join(shares, cells, rank) &&
                give(this->core_, this->tokens_.work, kEnd) && this->lists_.finish()
            );
        }

    private:
        // Every batch's outputs are written, and no read is under way: a core without a
        // page of its own has asked for the held elements alone.
        bool settle() {
            if (this->holds_ && !this->landed()) {
                return false;
            }
            for (; this->out_ != 0; --this->out_) {
                if (!this->written()) {
                    return false;
                }
            }
            return true;
        }

        // Once every core's part of the lines this one joins is here, pack joins them.
        bool join(const FoldShares& shares, uint32_t cells, uint32_t rank) {
            const uint32_t first = shares.bundle_of(shares.first(rank));
            const uint32_t last = shares.bundle_of(shares.first(rank + 1) - 1);
            uint32_t parts = 0;
            for (uint32_t i = first; i <= last; i += last - first + (first == last)) {
                uint32_t from = 0, count = 0;
                shares.holders(i, from, count);
                const uint32_t me = rank - from;
                if (count > 1 && shares.line(me, count) != shares.line(me + 1, count)) {
                    parts += count;
                }
            }
            if (parts == 0) {
                return true;
            }
            NN_SPAN(kIdle);
            if (!this->core_.wait([&] {
                invalidate_l1_cache();
                return cell(cells, kParts) == parts;
            })) {
                return false;
            }
            set_cell(cells, kParts, 0);
            return (
                give(
                    this->core_,
                    this->tokens_.work,
                    kWorkJoin | rank << 2 | shares.size << 16
                )
            );
        }

        // Pages [at, last) of a tensor of `count`: neighbours of which the same lines
        // and lanes count are gathered together.
        bool tensor(const FoldTensor& of, uint32_t at, uint32_t last, uint32_t count) {
            const bool dense = of.wide == 0;
            const uint32_t wide = dense ? 1 : of.wide;
            uint32_t down = at / wide, column = at - down * wide, chunk = 0;
            const auto shape = [&](uint32_t row, uint32_t tile) -> uint32_t {
                if (dense) {  // a last page that is not full has two parts, below
                    return at + 1 == count && of.high != 1023 ? 0 : 64 << 8 | 16;
                }
                const uint32_t lines = (row + 1) % of.high == 0 ? of.lines + 1 : 32;
                return lines << 8 | (tile + 1 == wide ? of.lanes + 1 : 32);
            };
            uint32_t now = shape(down, column);
            while (at < last) {
                const uint32_t page = at++;
                if (now == 0) {
                    return tail(page, of.high + 1);
                }
                if (++column == wide) {
                    column = 0;
                    ++down;
                }
                const uint32_t next = at < last ? shape(down, column) : 0;
                const bool full = this->block_.head->batch - filled() == 1;
                const bool ends = next != now || full;
                const uint8_t flags = (
                    (chunk == 0 ? kChunkBegins : 0) | (ends ? kChunkEnds : 0) |
                    (at == last ? kGroupEnds : 0) | (dense ? kPageRuns : 0)
                );
                chunk = ends ? 0 : chunk + 1;
                const uint8_t lines = now >> 8, lanes = now & 0xFF;
                if (!add({page, 0, flags, 0, lines, lanes, 0, 0, 0})) {
                    return false;
                }
                now = next;
            }
            return true;
        }

        // A tensor's last page, dense, of which `n` elements count: whole lines of 16,
        // then the rest.
        bool tail(uint32_t page, uint32_t n) {
            const uint8_t lines = n / 16, rest = n % 16;
            const uint8_t each = kChunkBegins | kChunkEnds | kPageRuns;
            const uint8_t last = each | kGroupEnds;
            if (lines != 0 &&
                !add({page, 0, rest ? each : last, 0, lines, 16, 0, 0, 0})) {
                return false;
            }
            return rest == 0 || add({page, 0, last, lines, 1, rest, 0, 0, 0});
        }

        // Pages [first, last) of the group at hand.
        bool part(uint32_t first, uint32_t last) {
            if (fold_.shape == kColumns) {
                return columns(first, last);
            }
            if (fold_.shape == kPeriod) {
                return turn(first, last);
            }
            return group(group_, first, last);
        }

        // A turn's tiles, those of one tile column together.
        bool columns(uint32_t at, uint32_t last) {
            const MapHead& head = *this->block_.head;
            const FoldZone& zone = zones_[0];  // the last tile's lines and lanes
            const uint32_t pages = fold_.pages, down = pages / head.wide;
            const uint32_t first = group_ * pages;
            uint32_t chunk = 0;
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
                    lanes,
                    0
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
        bool turn(uint32_t at, uint32_t last) {
            const uint32_t step = period_.step, phases = period_.phases;
            const uint32_t begin = group_ * period_.turn, end = begin + period_.turn;
            const uint32_t first = begin >> kPageShift;
            const uint32_t pages = ((end - 1) >> kPageShift) + 1 - first;
            const auto whole = [&](uint32_t page) {
                const uint32_t start = page * kPageItems;
                return start >= begin && end - start >= kPageItems;
            };
            // a turn may begin on fewer pages than the most: a part of none has a page
            // of which nothing counts
            last = least(last, pages);
            if (at >= last) {
                const uint8_t all = kChunkBegins | kChunkEnds | kPhaseEnds | kGroupEnds;
                return add({first, 0, all, 0, 0, 0, 0, 0, 0});
            }
            uint32_t skip = at, chunk = 0;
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
                        static_cast<uint16_t>(to),
                        0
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

        __attribute__((noinline)) bool add(const FoldPage& page) {
            if (batch_ == nullptr) {
                batch_ = this->next();
                if (batch_ == nullptr) {
                    return false;
                }
                batch_->first = 0;
                batch_->count = 0;
            }
            FoldPage& at = batch_->pages[batch_->count++];
            at = page;
            at.group = group_;
            at.flags |= page.flags & kGroupEnds ? tail_ : 0;
            return batch_->count < this->block_.head->batch || send();
        }

        // The batch's pages brought, neighbouring ones together.
        __attribute__((noinline)) bool send() {
            Batch& batch = *batch_;
            batch_ = nullptr;
            if (fold_.shape == kTensors) {
                const auto* tensors = reinterpret_cast<const FoldTensor*>(&fold_ + 1);
                const uint32_t bytes = (
                    kPageItems << item_shift(this->block_.inputs[0].type)
                );
                for (uint32_t i = 0; i < batch.count; ++i) {
                    const FoldPage& page = batch.pages[i];
                    noc_async_read(
                        page_noc(tensors[page.group].address, page.page, bytes, 0),
                        batch.data + this->areas_.inputs[0] + i * bytes,
                        bytes
                    );
                }
                return this->hand(batch);
            }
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
        uint32_t group_ = 0;
        uint8_t tail_ = 0;  // what the end of the group at hand ends beside it
    };

    // Mover A's part of `reduce`.
    template <typename Core>
    __attribute__((noinline)) bool read_fold(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t cells,
        const MapTokens& tokens,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        if (!keep_block(block, arena)) {
            return false;
        }
        FoldReader<Core> reader(core, arena, tokens);
        return reader.run(cells, rank, size);
    }

}  // namespace nn
