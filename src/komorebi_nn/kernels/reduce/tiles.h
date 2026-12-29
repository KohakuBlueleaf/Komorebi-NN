// A reduction of tiles as they lie, the block of `reduce_tiles`: their sum, or the
// largest, stays in the registers over a group of tiles, and pack makes one line of
// results, or one page, of a group. Each core has whole units; those that are left are
// each dealt over neighbouring cores, whose last one adds up the others' parts.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
#include "../map/map_abi.h"
#include "fold_abi.h"

namespace nn {

    struct TileFold {
        uint32_t x, x_page;  // bank address, and the view's first page
        MapOutput y;
        FoldHome home;    // of lines
        uint32_t groups;  // what is reduced to a line, a page or, of kAll, a value
        uint32_t tiles;   // of a group
        uint32_t bundle;  // groups of a unit, which makes a line or a page: 1, or 32
        uint32_t inner;   // group g begins at page g % inner * inner_step +
        uint32_t inner_step, outer_step;  // g / inner * outer_step
        uint32_t across, wide;  // a group's tiles: `across` side by side, rows
        uint32_t down, matrix;  // of them `wide` pages apart, `down` rows, then the
                                // same `matrix` pages on
        uint32_t scale;         // of the results, an fp32's bits; for the least -1
        uint32_t parts;         // the most cores that share a unit
        uint32_t held, ahead;   // batches: places in L1, and under way from DRAM
        uint8_t shape;          // FoldShape: kEach, kDown, kAcross or kAll
        uint8_t most;           // 1: the largest of x, or of -x with a scale of -1
        uint8_t type;           // of x
        uint8_t paged;          // 1: a unit makes a whole page of y
        uint8_t lines, lanes;   // of a group's last tile row and column that count
        uint8_t pad[2];

        uint32_t units() const {
            return (groups + bundle - 1) / bundle;
        }

        uint32_t tiles_of(uint32_t unit) const {
            const uint32_t left = groups - unit * bundle;
            return (left < bundle ? left : bundle) * tiles;
        }
    };

    // Who has what: `whole` units side by side for each of `size` cores, and a part of
    // one of those behind them.
    struct TileShares {
        const TileFold& fold;
        uint32_t size, whole, rest;

        TileShares(const TileFold& fold, uint32_t size) :
            fold(fold),
            size(size),
            whole(fold.units() / size),
            rest(fold.units() - whole * size) {
        }

        // The cores `first` .. `first + count - 1` that share a unit; count 0: none.
        struct Team {
            uint32_t unit, first, count;
        };

        Team team(uint32_t rank) const {
            if (rest == 0) {
                return {0, 0, 0};
            }
            const uint32_t turn = ((rank + 1) * rest - 1) / size;
            const uint32_t first = size * turn / rest, unit = whole * size + turn;
            uint32_t count = size * (turn + 1) / rest - first;
            count = count < fold.parts ? count : fold.parts;
            count = count < fold.tiles_of(unit) ? count : fold.tiles_of(unit);
            return {unit, first, rank - first < count ? count : 0};
        }
    };

    enum TileFlag : uint8_t {
        kGroupBegins = 1,  // at this core
        kGroupStops = 2,
        kUnitBegins = 4,
        kUnitStops = 8,
        kInParts = 16,     // other cores have parts of the unit
        kJoinsParts = 32,  // and this one adds them up
        kOfParts = 64,     // the tiles are the parts, as the registers had them
    };

    // Tiles of one group side by side in L1.
    struct TileBatch {
        uint32_t data;
        uint32_t unit;
        uint8_t count, flags;
        uint8_t lane;                      // of kAll: which value of the unit's line
        uint8_t lines, lanes;              // that count of the tiles below
        uint8_t short_down, short_across;  // a bit for each tile that ends early
        uint8_t member;                    // of a part: which of the team's cores
    };

    static_assert(sizeof(TileBatch) == 16);

    // What pack tells mover B: a page, a line of 32 values, or a core's part.
    struct TileMade {
        uint32_t data, unit, part, pad;
    };

    constexpr uint32_t kTogether = 4;         // tiles of a batch: registers 0 to 3
    constexpr uint32_t kMostTilePlaces = 64;  // of batches
    constexpr uint32_t kMostMade = 8;         // results in L1 at once
    constexpr uint32_t kMostPageParts = 32;   // parts of a page each

    // The arena, in bytes from its start.
    constexpr uint32_t kTileBatchesAt = 256;
    constexpr uint32_t kTileMadeAt = (
        kTileBatchesAt + (kMostTilePlaces + kMostPageParts) * sizeof(TileBatch)
    );
    constexpr uint32_t kTileLineAt = 2048;  // a unit's line, what the results are made of
    constexpr uint32_t kTileHeadAt = kTileLineAt + 128;  // pack's own
    constexpr uint32_t kTileStateAt = 4096;              // the registers' page
    constexpr uint32_t kTileResultsAt = 2 * 4096;
    // lines in the rows of tiles, or pages
    constexpr uint32_t kTilePartsAt = kTileResultsAt + kMostMade * 4096;
    constexpr uint32_t kTilePlacesAt = kTilePartsAt + kMostPageParts * 4096;

    static_assert(sizeof(TileFold) <= kTileBatchesAt);
    static_assert(kTileMadeAt + kMostMade * sizeof(TileMade) <= kTileLineAt);

    // Where core `member` of a team has its line in the owner's tiles of parts.
    constexpr uint32_t part_line(uint32_t member) {
        return (member >> 4) * 2048 + (member & 15) * 64;
    }

}  // namespace nn
