// Mover B's part of a reduction of tiles: results to the output, and a core's part to
// the last core of its team.
#pragma once

#include <stdint.h>

#include "../contract/cells.hpp"
#include "send.hpp"
#include "tiles.h"

namespace nn {

    // The core it went to, which is to be told once it has left.
    template <typename Core>
    inline uint32_t send_tiles_part(
        Core& core,
        const TileFold& fold,
        const TileMade& made,
        uint32_t arena,
        uint32_t rank,
        uint32_t size
    ) {
        const TileShares::Team team = TileShares(fold, size).team(rank);
        const uint32_t member = rank - team.first, to = team.first + team.count - 1;
        const uint32_t parts = arena + kTilePartsAt;
        if (fold.shape == kEach) {
            noc_async_write(made.data, core.core_noc(to, parts + member * 4096), 4096);
        } else {  // a row of a tile: 16 values in each of two faces
            const uint32_t at = parts + part_line(member);
            noc_async_write(made.data, core.core_noc(to, at), 64);
            noc_async_write(made.data + 64, core.core_noc(to, at + 1024), 64);
        }
        return to;
    }

    template <typename Core>
    __attribute__((noinline)) bool write_tiles(
        Core& core,
        uint32_t arena,
        uint32_t cells,
        uint32_t done,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        const TileFold& fold = *reinterpret_cast<const TileFold*>(arena);
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return core.flushed(km::kFlushAtomics, km::kStWriter);
            }
            const TileMade& made = *reinterpret_cast<const TileMade*>(at);
            const bool part = made.part != 0;
            uint32_t to = 0;
            if (part) {
                to = send_tiles_part(core, fold, made, arena, rank, size);
            } else if (fold.paged) {
                put_items(made.data, fold.y, made.unit, 0, kPageItems);
            } else {
                write_lines(fold.y, fold.home, made.unit, 1, made.data);
            }
            NN_EVENT(kWritten, made.unit);
            if (!NN_TIMED(
                kWrites,
                wake_when_sent(
                    core,
                    km::kStWriter,
                    [&] {
                        if (part) {
                            count(core, to, cells, kParts);
                        }
                    }
                )
            ) ||
                !give(core, freed, 1)) {
                return false;
            }
        }
    }

}  // namespace nn
