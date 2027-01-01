// The descriptor of a lookup along one of the last two dims into tiles, out of tiles or
// rows. A unit is a line of the output, or a part of one, that a core makes.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    enum LookupWay : uint8_t {
        kRowsByTile,  // whole rows: a source tile, read once, gives all asked of it
        kPickAcross,  // elements along the last dim, out of a tile row of the source
        kPickDown,    // elements along the dim before it, out of a tile column
        kPickDeep,    // elements along a dim further out, each out of a tile of its own
        kRowsOfRows   // whole rows of a source that lies in rows, read one by one
    };

    struct Lookup {
        uint32_t from, to, index;  // bank addresses
        // the source's first page, its pages a tile row and a matrix of the output; of
        // one in rows its first element, its elements a row and a matrix
        uint32_t from_first, from_wide, from_matrix;
        uint32_t to_wide, to_matrix;     // the output's pages
        uint32_t index_deep, index_mid;  // kPickDeep: a step of the dim, and of the
                                         // matrices between it and the rows
        uint32_t index_first, index_row, index_matrix;  // the index's elements
        uint32_t length;                                // of the dim looked up
        uint32_t high, wide;                            // of a matrix of the output
        uint32_t
            lines;  // of a matrix: tile rows (kPickAcross) or columns, or their halves
        uint32_t pages;   // of a line
        uint32_t chunks;  // units of a line
        uint32_t chunk;   // pages of a unit, the last of a line may have fewer
        uint32_t units;
        uint32_t tiles;       // of the source along the dim
        uint32_t part_tiles;  // of these in one part (kRowsByTile: at most, of a batch)
        uint32_t index_bytes;  // the most one unit's index takes in L1
        uint32_t at_index, at_heads, at_strips, strip_bytes, at_out;
        uint8_t way, item;  // item: log2 of an element's bytes
        uint8_t shared;     // kPickAcross: every row takes the columns of one index row
        uint8_t halves;  // kPickDown: 2: a line is a tile column's left or right faces
        uint8_t band;    // kPickAcross: rows of the source's tiles a part has
        uint8_t parts;   // the source comes in, one after the other, for each unit
        uint8_t strips;  // parts, or batches, in L1
        uint8_t slots;   // units in L1
    };

    static_assert(sizeof(Lookup) <= 128);

    // A unit in L1, for pack and mover B.
    struct LookupUnit {
        uint32_t page, step, pages;  // of the output: the first, the next one's step
        uint32_t rows, columns;      // elements, over all its pages
        uint32_t half;               // the number of its half of a page
        uint32_t index, stride;      // its index's first row in L1, and the next one's
        uint32_t start, more;  // the first index's place in 64 bytes, a row's step
        uint32_t data;         // its pages in L1
        uint32_t outside;      // an index outside the dim, if `is_outside`
        uint32_t is_outside;
        uint32_t more_page;  // kPickDeep: a page's step of the first index's place
        uint32_t pad[2];
    };

    static_assert(sizeof(LookupUnit) == 64);

    constexpr uint32_t kLookupSlots = 4, kLookupStrips = 4, kLookupBatch = 32;
    constexpr uint32_t kNoRow = 0xFFFF;  // the end of a tile's list of rows

    // A batch's tiles: the first row asked of each. A linked row's index is its entry:
    // the next row of that tile, and from bit 16 on the row in the tile.
    struct LookupBatch {
        uint32_t count;
        uint32_t first[kLookupBatch];
        uint32_t pad[15];
    };

    static_assert(sizeof(LookupBatch) == 192);

    // The arena: the descriptor, for compute; the units; the batches; what a plan lays.
    constexpr uint32_t kLookupUnitsAt = 128;
    constexpr uint32_t kLookupBatchesAt = (
        kLookupUnitsAt + kLookupSlots * sizeof(LookupUnit)
    );
    constexpr uint32_t kLookupHeadBytes = (
        kLookupBatchesAt + kLookupStrips * sizeof(LookupBatch)
    );

    // The heads of the tiles' lists, a tile's its first row; behind them the asked
    // tiles.
    inline uint32_t lookup_heads(uint32_t tiles) {
        return (tiles + 15) / 16 * 16;
    }

    // A token of the work: a unit's slot, the strip its part of the source lies in, the
    // part's number, whether it is the unit's last.
    struct LookupWork {
        uint32_t slot, strip, part, last;

        uint32_t word() const {
            return 1u << 31 | last << 16 | part << 8 | strip << 4 | slot;
        }

        static LookupWork of(uint32_t word) {
            return {word & 15, word >> 4 & 15, word >> 8 & 255, word >> 16 & 1};
        }
    };

    inline LookupUnit& unit_at(uint32_t arena, uint32_t slot) {
        return reinterpret_cast<LookupUnit*>(uintptr_t(arena + kLookupUnitsAt))[slot];
    }

    inline LookupBatch& batch_of(uint32_t arena, uint32_t strip) {
        return (
            reinterpret_cast<LookupBatch*>(uintptr_t(arena + kLookupBatchesAt))[strip]
        );
    }

}  // namespace nn
