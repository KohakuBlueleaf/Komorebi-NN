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
            if (step()) {
                continue;
            }
            NN_WAITING(parts);
            if (!core.wait(step)) {
                return false;
            }
        }
        (parts.clear(), ...);
        return true;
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

    // A Pager or a Gather as a Maker's fill: chunk `number` of this core's.
    template <typename Fill>
    class Chunks {
    public:
        static constexpr bool kPages = Fill::kPages;

        Chunks(const Product& p, const Seat& here, Fill& fill) :
            p_(p), here_(here), fill_(fill) {
        }

        uint32_t begin(uint32_t number, uint32_t to, uint32_t place) {
            const Chunk chunk(p_, here_, number);
            return holds(fill_, chunk) ? fill_.begin(chunk, to, place) : 0;
        }

        bool issue() {
            return fill_.issue();
        }

        bool landed(uint32_t place) const {
            return fill_.landed(place);
        }

        void finish(uint32_t place) {
            fill_.finish(place);
        }

    private:
        const Product& p_;
        const Seat& here_;
        Fill& fill_;
    };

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
        const uint32_t total = chunks_of(p);
        Pager pages_b(p, p.b, false);
        Chunks<Pager> chunks_b(p, here, pages_b);
        Maker<Core, Chunks<Pager>> maker_b(
            core, b, chunks_b, 1 - lane_a, total, p.ahead
        );
        if (p.gather) {
            const uint64_t self = core.core_noc(core.args().me, 0);
            Gather rows(p, here, arena, self, lane_a);
            Chunks<Gather> chunks_a(p, here, rows);
            Maker<Core, Chunks<Gather>> maker_a(
                core, a, chunks_a, lane_a, total, p.ahead
            );
            return run_all(core, rest..., maker_b, maker_a);
        }
        Pager pages_a(p, p.a, true);
        Chunks<Pager> chunks_a(p, here, pages_a);
        Maker<Core, Chunks<Pager>> maker_a(core, a, chunks_a, lane_a, total, p.ahead);
        return run_all(core, rest..., maker_b, maker_a);
    }

    // Mover A's part: `words` tells compute where the product's words are.
    template <typename Core>
    __attribute__((noinline)) bool bring_a(
        Core& core,
        const Product& p,
        uint32_t at,
        uint32_t arena,
        uint32_t cells,
        uint32_t words,
        uint32_t ready
    ) {
        NN_PART();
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
        return (
            make_chunks(core, p, here, a, b, 0, arena, chunks) &&
            core.flushed(km::kFlushAtomics, km::kStReader)
        );
    }

    // Mover B's part.
    template <typename Core>
    __attribute__((noinline)) bool bring_b(
        Core& core,
        const Product& p,
        uint32_t arena,
        uint32_t cells,
        uint32_t ready,
        const Tokens& tokens
    ) {
        NN_PART();
        const Seat here(p, core.args().me);
        if (!here.in) {
            return true;
        }
        const Route a = route_a(p, here, arena, cells);
        const Route b = route_b(p, here, arena, cells);
        Receiver<Core> chunks(core, b, chunks_of(p), ready);
        Results<Core> results(core, p, here, arena, cells, tokens);
        return (
            make_chunks(core, p, here, a, b, 1, arena, chunks, results) &&
            core.flushed(km::kFlushAtomics, km::kStWriter)
        );
    }

}  // namespace nn

#endif
