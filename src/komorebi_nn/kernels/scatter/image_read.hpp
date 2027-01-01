// Mover A's part of a scatter into images: the index and the source of its share of the
// updates, in lists pack adds.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "image.h"
#include "read.hpp"

#if !defined(COMPILE_FOR_TRISC)

namespace nn {

    template <typename Core>
    class ImageReader {
    public:
        ImageReader(
            Core& core,
            const ScatterImage& call,
            uint32_t arena,
            uint32_t work,
            uint32_t drained,
            uint32_t rank,
            uint32_t cores,
            uint64_t outside
        ) :
            core_(core),
            call_(call),
            arena_(arena),
            work_(work),
            drained_(drained),
            rank_(rank),
            cores_(cores),
            item_(item_shift(call.type)),
            outside_(outside),
            index_(
                core,
                call.index,
                arena + call.at_window,
                call.window,
                2,
                call.index_first + (call.shared ? call.per : call.updates)
            ),
            source_(
                core,
                call.source,
                arena + call.at_window + call.window * 4096,
                call.window,
                item_shift(call.type),
                call.source_first + (call.constant ? 1 : call.updates)
            ) {
        }

        bool run() {
            // pack reads the descriptor from the arena
            for (uint32_t i = 0; i < sizeof(ScatterImage) / 4; ++i) {
                l1_words(arena_)[i] = reinterpret_cast<const uint32_t*>(&call_)[i];
            }
            invalidate_l1_cache();
            if (!give(core_, work_, arena_) || !begin()) {
                return false;
            }
            // even shares, without a division of 64 bits, which an overlay cannot call
            const uint32_t each = call_.updates / cores_;
            const uint32_t over = call_.updates - each * cores_;
            const uint32_t first = rank_ * each + least(rank_, over);
            const uint32_t end = first + each + (rank_ < over);
            const bool rows = call_.place == kAtRow || call_.place == kAtRun;
            const uint32_t row_bytes = ((call_.run << item_) + 127) & ~63u;
            const uint32_t most = (
                rows ? least(kImageItems, kImageStage / row_bytes) : kImageItems
            );
            uint32_t l = first / call_.per, i = first - l * call_.per;
            uint32_t list = 1;  // the first job was begin's
            for (uint32_t u = first; u < end; ++list) {
                const uint32_t half = list & 1;
                // the job two before has read this half
                uint32_t word = 0;
                if (list >= 2 && !take(core_, drained_, word)) {
                    return false;
                }
                ImageItem* items = (
                    reinterpret_cast<ImageItem*>(
                        uintptr_t(arena_ + kImageLists + half * kImageItems * 8)
                    )
                );
                const uint32_t stage = (
                    arena_ + kImageLists + 2 * kImageItems * 8 + half * kImageStage
                );
                uint32_t count = 0;
                for (; u < end && count < most; ++u) {
                    uint32_t at = 0;
                    if (!index_.at(call_.index_first + (call_.shared ? i : u), at)) {
                        return false;
                    }
                    const uint32_t x = *l1_words(at);
                    if (x >= call_.size) {
                        if (outside_ != 0) {
                            tell_outside(outside_, arena_, x, call_.size);
                            outside_ = 0;
                        }
                    } else if (rows) {
                        const uint32_t to = stage + count * row_bytes;
                        items[count] = {place_of(l, i, x), read_row(u, to)};
                        ++count;
                    } else {
                        uint32_t value = 0;
                        if (!value_of(u, value)) {
                            return false;
                        }
                        items[count++] = {place_of(l, i, x), value};
                    }
                    if (++i == call_.per) {
                        i = 0;
                        ++l;
                    }
                }
                if (rows && !core_.flushed(km::kFlushReads, km::kStReader)) {
                    return false;
                }
                if (!job(half, kImageAdd, count, items)) {
                    return false;
                }
            }
            // every job read, then pack sums the images
            for (uint32_t left = list >= 2 ? 2 : 1; left != 0; --left) {
                uint32_t word = 0;
                if (!take(core_, drained_, word)) {
                    return false;
                }
            }
            return give(core_, work_, kEnd);
        }

    private:
        // The image's first content: the target's pages on the first core, which the
        // sum of the images then holds once, else nothing.
        bool begin() {
            if (rank_ != 0) {
                return job(0, kImageFill, 0, nullptr);
            }
            const uint32_t bytes = kPageItems << item_;
            for (uint32_t p = 0; p < call_.pages; ++p) {
                noc_async_read(
                    page_noc(call_.target, p, bytes, 0),
                    arena_ + call_.sums.at_own + p * 4096 + 4096 - bytes,
                    bytes
                );
            }
            return (
                core_.flushed(km::kFlushReads, km::kStReader) &&
                job(0, kImageLoad, 0, nullptr)
            );
        }

        bool job(uint32_t half, uint32_t kind, uint32_t count, const ImageItem* list) {
            const uint32_t at = arena_ + kImageJobs + half * sizeof(ImageJob);
            *reinterpret_cast<ImageJob*>(uintptr_t(at)) = {
                kind, count, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(list)), 0
            };
            invalidate_l1_cache();
            return give(core_, work_, at);
        }

        uint32_t place_of(uint32_t l, uint32_t i, uint32_t x) const {
            if (call_.place == kAtPlace) {
                const PlaceSteps& steps = call_.steps;
                return steps.first(l, i, call_.wide, call_.height) + steps.along(x);
            }
            if (call_.place == kAtElement) {
                return l * call_.size + x;
            }
            if (call_.place == kAtRun) {
                return (l * call_.size + x) * call_.run;
            }
            const uint32_t tile_rows = (call_.height + 31) / 32;
            if (call_.place == kAtRow) {  // row x of matrix l
                return (l * tile_rows + (x >> 5)) * call_.wide << kPageShift | (x & 31);
            }
            // column x of row l of all matrices
            const uint32_t matrix = l / call_.height, row = l - matrix * call_.height;
            const uint32_t page = (
                (matrix * tile_rows + (row >> 5)) * call_.wide + (x >> 5)
            );
            return (
                page * kPageItems + ((row & 16) << 5 | (row & 15) << 4) +
                ((x & 16) << 4) + (x & 15)
            );
        }

        // The reads of update u's row of the source to `to`; where it will lie.
        uint32_t read_row(uint32_t u, uint32_t to) {
            uint32_t from = call_.source_first + u * call_.run;
            const uint32_t skew = (from << item_) & 63, bytes = kPageItems << item_;
            uint32_t at = to + skew;
            for (uint32_t left = call_.run; left != 0;) {
                const uint32_t in = from & (kPageItems - 1);
                const uint32_t part = least(left, kPageItems - in);
                noc_async_read(
                    page_noc(call_.source, from >> kPageShift, bytes, in << item_),
                    at,
                    part << item_
                );
                at += part << item_;
                from += part;
                left -= part;
            }
            return to + skew;
        }

        bool value_of(uint32_t u, uint32_t& value) {
            uint32_t at = 0;
            if (!source_.at(call_.source_first + (call_.constant ? 0 : u), at)) {
                return false;
            }
            value = (
                item_ == 2
                    ? *l1_words(at)
                    : uint32_t(*reinterpret_cast<volatile uint16_t*>(at)) << 16
            );
            return true;
        }

        Core& core_;
        const ScatterImage& call_;
        const uint32_t arena_, work_, drained_, rank_, cores_, item_;
        uint64_t outside_;
        Stream<Core> index_, source_;
    };

    template <typename Core>
    __attribute__((noinline)) bool read_image(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t rank,
        uint32_t cores,
        uint64_t outside
    ) {
        if (block.bytes != sizeof(ScatterImage)) {
            return false;
        }
        invalidate_l1_cache();
        const ScatterImage& call = (
            *reinterpret_cast<const ScatterImage*>(
                reinterpret_cast<uintptr_t>(block.words)
            )
        );
        ImageReader<Core> reader(
            core, call, arena, work, drained, rank, cores, outside
        );
        return reader.run();
    }

}  // namespace nn

#endif
