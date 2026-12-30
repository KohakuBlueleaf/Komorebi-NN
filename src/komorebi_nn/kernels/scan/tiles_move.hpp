// The movers' parts of a running sum over tiles: A reads a core's tiles in order, B
// writes them back.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "tiles.h"

namespace nn {

    // One batch is under way from DRAM at a time: more of them were no faster.
    template <typename Core>
    class TileScanReader {
    public:
        TileScanReader(
            Core& core,
            const TileScan& scan,
            uint32_t arena,
            uint32_t work,
            uint32_t freed,
            uint32_t rank,
            uint32_t size
        ) :
            core_(core),
            scan_(scan),
            arena_(arena),
            work_(work),
            freed_(freed),
            line_(scan.first(rank, size)),
            last_(scan.first(rank + 1, size)) {
        }

        bool run() {
            uint32_t word = 0, begun = 0;
            for (; line_ != last_; ++begun) {
                if (begun >= kScanPlaces && !take(core_, freed_, word)) {
                    return false;
                }
                const uint32_t batch = read(begun % kScanPlaces);
                if (
                    !NN_TIMED(kReads, core_.flushed(km::kFlushReads, km::kStReader)) ||
                    !give(core_, work_, batch)
                ) {
                    return false;
                }
            }
            // the last batches' places
            for (uint32_t i = begun < kScanPlaces ? begun : kScanPlaces; i != 0; --i) {
                if (!take(core_, freed_, word)) {
                    return false;
                }
            }
            return give(core_, work_, kEnd);
        }

    private:
        // The core's next tiles into place `place`; their batch's words.
        uint32_t read(uint32_t place) {
            const uint32_t at = arena_ + kScanBatchesAt + place * sizeof(TileScanBatch);
            const uint32_t bytes = kPageItems << item_shift(scan_.from);
            TileScanBatch& batch = *reinterpret_cast<TileScanBatch*>(at);
            batch.from = arena_ + kScanDataAt + 2 * place * kScanDataBytes;
            batch.to = batch.from + kScanDataBytes;
            uint32_t count = 0, begins = 0;
            for (; count < kScanTogether && line_ != last_; ++count) {
                const uint32_t page = scan_.page(line_, at_);
                begins |= (at_ == 0) << count;
                batch.page[count] = page;
                noc_async_read(
                    page_noc(scan_.x, page, bytes, 0), batch.from + count * bytes, bytes
                );
                if (++at_ == scan_.length) {
                    at_ = 0;
                    ++line_;
                }
            }
            batch.count = count;
            batch.begins = begins;
            return at;
        }

        Core& core_;
        const TileScan scan_;  // where this CPU reads it at once
        const uint32_t arena_, work_, freed_;
        uint32_t line_, at_ = 0;  // the next tile
        const uint32_t last_;
    };

    template <typename Core>
    __attribute__((noinline)) bool read_scan_tiles(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        if (block.bytes != sizeof(TileScan)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(TileScan) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        const TileScan& scan = *reinterpret_cast<const TileScan*>(arena);
        return (
            give(core, work, arena) &&
            TileScanReader<Core>(core, scan, arena, work, freed, rank, size).run()
        );
    }

    template <typename Core>
    __attribute__((noinline)) bool write_scan_tiles(
        Core& core, uint32_t arena, uint32_t done, uint32_t freed
    ) {
        NN_PART();
        const TileScan& scan = *reinterpret_cast<const TileScan*>(arena);
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return true;
            }
            const TileScanBatch& batch = *reinterpret_cast<const TileScanBatch*>(at);
            const uint32_t bytes = kPageItems << item_shift(scan.to);
            for (uint32_t i = 0; i < batch.count; ++i) {
                noc_async_write(
                    batch.to + i * bytes,
                    page_noc(scan.y, batch.page[i], bytes, 0),
                    bytes
                );
            }
            if (
                !NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter)) ||
                !give(core, freed, 1)
            ) {
                return false;
            }
        }
    }

}  // namespace nn
