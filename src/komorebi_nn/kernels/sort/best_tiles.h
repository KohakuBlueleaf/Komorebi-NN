// The best k of each row of bf16 tiles as they lie, the block of `topk_tiles`: a core
// has whole lines of tiles, and the vector unit sorts 32 rows at once.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    // A value and its place are one two's complement word, the best the least: above
    // the value, negated for the largest, below 16 x the place and a little.
    constexpr uint32_t kBestMost = 64;    // two tiles of them stay in the registers
    constexpr uint32_t kBestWide = 4064;  // elements of a row: a place has 12 bits
    // Added to a word, so that a NaN of either sign comes first, or last.
    constexpr uint32_t kLargestShift = 0x007F0000;
    constexpr uint32_t kLeastShift = 0xFF800000;

    struct TileBests {
        uint32_t x, values, places;  // bank addresses; the places are dense rows
        uint32_t lines, length;      // lines of tiles, and the tiles of each
        uint32_t rows;               // of all lines; the last may have fewer than 32
        uint16_t n, k;               // elements of a row, and how many are wanted
        uint8_t largest;
        uint8_t tiled;  // 1: the values are tiles, else dense rows
        uint8_t held;   // lines of tiles in L1 at once

        // The first line of core `rank` of `size`.
        uint32_t first(uint32_t rank, uint32_t size) const {
            return lines / size * rank + lines % size * rank / size;
        }

        // Tiles of a line's values, and of its places.
        uint32_t made_wide() const {
            return (k + 31) / 32;
        }

        uint32_t shift() const {
            return largest ? kLargestShift : kLeastShift;
        }
    };

    constexpr uint32_t kBestTogether = 4;  // tiles read before compute goes on

    // A line of tiles in L1, and what is made of it.
    struct BestLine {
        uint32_t from, values, places;
        uint32_t line, rows;
    };

    // The arena: the block, the lines' words, the packed tiles, and for each line held
    // its results and its tiles.
    constexpr uint32_t kBestHeld = 8;
    constexpr uint32_t kBestLinesAt = 128;
    constexpr uint32_t kBestPackedAt = 320;
    constexpr uint32_t kBestDataAt = kBestPackedAt + 2 * 2048 + 2 * 4096;
    constexpr uint32_t kBestMadeBytes = 32 * kBestMost * 6;

    constexpr uint32_t best_line_bytes(uint32_t length) {
        return kBestMadeBytes + length * 2048;
    }

    static_assert(sizeof(TileBests) <= kBestLinesAt);
    static_assert(kBestLinesAt + kBestHeld * sizeof(BestLine) <= kBestPackedAt);
    static_assert(kBestDataAt + 2 * best_line_bytes(kBestWide / 32) <= kArenaLeast);

}  // namespace nn
