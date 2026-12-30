// A running sum or product over tiles as they lie, the block of `scan_tiles`: a core
// has whole lines of tiles, down a matrix or across it.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    struct TileScan {
        uint32_t x, y;           // bank addresses
        uint32_t lines, length;  // lines of tiles, and the tiles of each
        uint32_t step;           // pages from a tile of a line to the next
        // line i begins at page i / inner * matrix + i % inner * inner_step
        uint32_t inner, inner_step, matrix;
        uint8_t from, to;  // types: bf16 or fp32
        uint8_t across;    // 1: along the rows
        uint8_t product;

        // The first line of core `rank` of `size`.
        uint32_t first(uint32_t rank, uint32_t size) const {
            return lines / size * rank + lines % size * rank / size;
        }

        uint32_t page(uint32_t line, uint32_t at) const {
            return line / inner * matrix + line % inner * inner_step + at * step;
        }
    };

    constexpr uint32_t kScanTogether = 4;  // tiles of a batch: half of the registers

    // The next tiles of a core, read, summed and written together.
    struct TileScanBatch {
        uint32_t from, to;  // L1
        uint32_t page[kScanTogether];
        uint8_t count;
        uint8_t begins;  // a bit for each tile that is the first of a line
        uint8_t pad[6];
    };

    static_assert(sizeof(TileScanBatch) == 32);

    // The arena: the block, the batches' words, and for each what it reads and makes.
    constexpr uint32_t kScanPlaces = 8;
    constexpr uint32_t kScanBatchesAt = 256;
    constexpr uint32_t kScanDataAt = 1024;
    constexpr uint32_t kScanDataBytes = kScanTogether * 4096;

    static_assert(sizeof(TileScan) <= kScanBatchesAt);
    static_assert(kScanBatchesAt + kScanPlaces * sizeof(TileScanBatch) <= kScanDataAt);
    static_assert(kScanDataAt + 2 * kScanPlaces * kScanDataBytes <= kArenaLeast);

}  // namespace nn
