// The two movers of a product: mover A brings a, mover B brings b and takes the result.
#pragma once

#include <stdint.h>

#include "gather.hpp"
#include "pages.hpp"
#include "results.hpp"
#include "stream.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Steps `parts` until all are done; false: one waited too long.
    template <typename Core, typename... Parts>
    inline bool run_all(Core& core, Parts&... parts) {
        while (!(parts.done() && ...)) {
            if (!core.wait([&] { return (static_cast<uint32_t>(parts.step()) | ...) != 0; })) {
                return false;
            }
        }
        (parts.clear(), ...);
        return true;
    }

    // Mover A's part: `words` tells compute where the product's words are.
    template <typename Core>
    inline bool bring_a(
        Core& core,
        const Product& p,
        uint32_t at,
        uint32_t arena,
        uint32_t cells,
        uint32_t words,
        uint32_t tokens
    ) {
        if (!give(core, words, at) || !core.wait([&] { return unread(words) == 0; })) {
            return false;
        }
        const Seat here(p, core.args().me);
        if (!here.in) {
            return true;
        }
        const uint32_t tile = tile_bytes(p.a.type);
        const Route route{
            here.a,
            here.y * p.grid_x + here.a.first,
            1,
            arena + p.at_a,
            p.slots_a,
            uint32_t(p.block_m) * p.block_t * p.block_c * tile,
            arena + p.stage_a,
            tile,
            cells,
            tokens
        };
        if (p.gather) {
            Gather rows(p, here, arena, core.core_noc(core.args().me, 0));
            Stream<Core, Gather> stream(core, p, here, route, rows);
            return run_all(core, stream) &&
                core.flushed(km::kFlushAtomics, km::kStReader);
        }
        Pager pages(p, p.a, true);
        Stream<Core, Pager> stream(core, p, here, route, pages);
        return run_all(core, stream) && core.flushed(km::kFlushAtomics, km::kStReader);
    }

    template <typename Core>
    inline bool bring_b(
        Core& core,
        const Product& p,
        uint32_t arena,
        uint32_t cells,
        uint32_t ready,
        const Tokens& tokens
    ) {
        const Seat here(p, core.args().me);
        if (!here.in) {
            return true;
        }
        const uint32_t tile = tile_bytes(p.b.type);
        const Route route{
            here.b,
            here.b.first * p.grid_x + here.x,
            p.grid_x,
            arena + p.at_b,
            p.slots_b,
            uint32_t(p.block_n) * p.block_t * p.block_c * tile,
            arena + p.stage_b,
            tile,
            cell_at(cells, kSide),
            ready
        };
        Pager pages(p, p.b, false);
        Stream<Core, Pager> stream(core, p, here, route, pages);
        Results<Core> results(core, p, here, arena, cells, tokens);
        return run_all(core, stream, results) &&
            core.flushed(km::kFlushAtomics, km::kStWriter);
    }

}  // namespace nn

#endif
