// The two movers of a product: mover A brings a, mover B brings b and takes the result.
#pragma once

#include <stdint.h>

#include "gather.hpp"
#include "pages.hpp"
#include "results.hpp"
#include "stream.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Steps `parts` until all are done; false: none could go on for too long.
    template <typename Core, typename... Parts>
    inline bool run_all(Core& core, Parts&... parts) {
        const auto step = [&] {
            return (static_cast<uint32_t>(parts.step()) | ...) != 0;
        };
        while (!(parts.done() && ...)) {
            if (!step() && !core.wait(step)) {
                return false;
            }
        }
        (parts.clear(), ...);
        return true;
    }

    // Waits until the core's other mover has set kEnded to `word`. The movers end
    // together: one that returns begins the next command, in memory still in use here.
    template <typename Core>
    inline bool ended(Core& core, uint32_t cells, uint32_t word) {
        return core.wait([&] {
            invalidate_l1_cache();
            return cell(cells, kEnded) == word;
        });
    }

    // A row's strip in parts: where a panel of the grid begins, a multicast ends.
    inline Parts row_parts(const Product& p, const Strip& strip) {
        Parts parts{0, {}};
        for (uint32_t i = 0; i < kPanels && p.panels[i] != 0xFF; ++i) {
            if (p.panels[i] > strip.first && p.panels[i] < strip.first + strip.count) {
                parts.ends[parts.count++] = p.panels[i] - strip.first;
            }
        }
        parts.ends[parts.count++] = strip.count;
        return parts;
    }

    inline Route route_a(
        const Product& p, const Seat& here, uint32_t arena, uint32_t cells
    ) {
        return {
            here.a,
            row_parts(p, here.a),
            here.y * p.grid_x + here.a.first,
            1,
            arena + p.at_a,
            p.slots_a,
            uint32_t(p.block_m) * p.block_t * p.block_c * tile_bytes(p.a.type),
            arena + p.stage_a,
            p.stages_a,
            p.lanes_a,
            cells
        };
    }

    inline Route route_b(
        const Product& p, const Seat& here, uint32_t arena, uint32_t cells
    ) {
        return {
            here.b,
            {1, {here.b.count}},
            here.b.first * p.grid_x + here.x,
            p.grid_x,
            arena + p.at_b,
            p.slots_b,
            uint32_t(p.block_n) * p.block_t * p.block_c * tile_bytes(p.b.type),
            arena + p.stage_b,
            p.stages_b,
            p.lanes_b,
            cell_at(cells, kSide)
        };
    }

    // A mover's makers, lane 0 of one operand and lane 1 of the other, beside `rest`.
    template <typename Core, typename... Rest>
    inline bool make_chunks(
        Core& core,
        const Product& p,
        const Seat& here,
        const Route& a,
        const Route& b,
        uint32_t lane_a,
        uint32_t arena,
        Rest&... rest
    ) {
        Pager pages_b(p, p.b, false);
        Maker<Core, Pager> maker_b(core, p, here, b, pages_b, 1 - lane_a);
        if (p.gather) {
            const uint64_t self = core.core_noc(core.args().me, 0);
            Gather rows(p, here, arena, self, lane_a);
            Maker<Core, Gather> maker_a(core, p, here, a, rows, lane_a);
            return run_all(core, rest..., maker_b, maker_a);
        }
        Pager pages_a(p, p.a, true);
        Maker<Core, Pager> maker_a(core, p, here, a, pages_a, lane_a);
        return run_all(core, rest..., maker_b, maker_a);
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
        uint32_t ready
    ) {
        if (!give(core, words, at) || !core.wait([&] {
            return unread(words) == 0;
        })) {
            return false;
        }
        const Seat here(p, core.args().me);
        if (!here.in) {
            return true;
        }
        const Route a = route_a(p, here, arena, cells);
        const Route b = route_b(p, here, arena, cells);
        Receiver<Core> chunks(core, a, chunks_of(p), ready);
        if (
            !make_chunks(core, p, here, a, b, 0, arena, chunks) ||
            !core.flushed(km::kFlushAtomics, km::kStReader) || !ended(core, cells, 1)
        ) {
            return false;
        }
        set_cell(cells, kEnded, 0);
        return true;
    }

    // Mover B's part.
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
        const Route a = route_a(p, here, arena, cells);
        const Route b = route_b(p, here, arena, cells);
        Receiver<Core> chunks(core, b, chunks_of(p), ready);
        Results<Core> results(core, p, here, arena, cells, tokens);
        if (
            !make_chunks(core, p, here, a, b, 1, arena, chunks, results) ||
            !core.flushed(km::kFlushAtomics, km::kStWriter)
        ) {
            return false;
        }
        set_cell(cells, kEnded, 1);
        return ended(core, cells, 0);
    }

}  // namespace nn

#endif
