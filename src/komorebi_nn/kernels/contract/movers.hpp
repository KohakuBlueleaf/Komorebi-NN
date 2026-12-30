// The two movers of a product: mover A brings a, mover B brings b and takes the result.
#pragma once

#include <stdint.h>

#include "chunks.hpp"
#include "results.hpp"
#include "stream.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Steps `parts` until all are done; false: none could go on for too long.
    template <typename Core, typename... Parts>
    inline bool run_all(Core& core, Parts&... parts) {
        const auto step = [&] {
            uint32_t goes = 0;
            [[maybe_unused]] uint32_t number = 0;
            ((goes |= NN_STEP(parts, number++)), ...);
            // A part may end in a step that says nothing went on, and be the last to.
            return goes != 0 || (parts.done() && ...);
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

    // The way of a (`left`) or b; p outlives it.
    inline Route route_of(
        const Product& p, const Seat& here, uint32_t arena, uint32_t cells, bool left
    ) {
        const Pages& pages = left ? p.a : p.b;
        const uint32_t lines = left ? p.block_m : p.block_n;
        const uint32_t parts = left ? p.parts_a : p.parts_b;
        const uint32_t lanes = left ? p.lanes_a : p.lanes_b;
        return {
            left ? here.a : here.b,
            p.grid_x,
            p.panels,
            arena + (left ? p.at_a : p.at_b),
            left ? p.slots_a : p.slots_b,
            left ? p.chunk_a : p.chunk_b,
            parts,
            part_tiles(lines * p.block_t * p.block_c, parts) * tile_bytes(pages.type),
            arena + (left ? p.stage_a : p.stage_b),
            left ? p.stages_a : p.stages_b,
            lanes,
            p.gather == (left ? kOfA : kOfB) ? p.hands : lanes,
            uint32_t(left ? p.swapped : 1 ^ p.swapped),
            left ? cells : cell_at(cells, kSide)
        };
    }

    // Mover `mover`'s makers, lane 0 of one operand and lane 1 of the other, beside
    // `rest`.
    template <typename Core, typename... Rest>
    inline bool make_chunks(
        Core& core,
        const Product& p,
        const Seat& here,
        const Route& a,
        const Route& b,
        uint32_t mover,
        uint32_t arena,
        const SelectTokens& tokens,
        Rest&... rest
    ) {
        const uint32_t lane_a = mover ^ p.swapped;
        const uint32_t hand = p.gather == kOfB ? 1 - lane_a : lane_a;
        const uint64_t self = core.core_noc(core.args().me, 0);
        const uint64_t ones = self + arena + p.at_bias;
        if (has_totals(p, here.columns)) {
            make_ones(arena + p.at_bias, p.b);
        }
        Gather rows(p, here, arena, self, hand, tokens);
        Chunks chunks_a(p, here, p.gather == kOfA ? &rows : nullptr, true, ones);
        Chunks chunks_b(p, here, p.gather == kOfB ? &rows : nullptr, false, ones);
        Maker<Core, Chunks> maker_b(core, b, chunks_b, 1 - lane_a, parts_of(p, false));
        Maker<Core, Chunks> maker_a(core, a, chunks_a, lane_a, parts_of(p, true));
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
        uint32_t selected,
        uint32_t ready,
        uint32_t made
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
        const Route a = route_of(p, here, arena, cells, true);
        const Route b = route_of(p, here, arena, cells, false);
        Receiver<Core> chunks(core, a, parts_of(p, true), ready);
        Results<Core> results(core, p, here, arena, made, true);
        return make_chunks(
            core, p, here, a, b, 0, arena, {words, selected}, chunks, results
        ) &&
            core.flushed(km::kFlushAtomics, km::kStReader);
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
        const Route a = route_of(p, here, arena, cells, true);
        const Route b = route_of(p, here, arena, cells, false);
        Receiver<Core> chunks(core, b, parts_of(p, false), ready);
        Biases<Core> biases(core, p, here, arena, tokens.bias);
        Shares<Core> shares(core, p, here, arena, cells, tokens);
        Added<Core> added(core, p, here, arena, tokens.plus, chunks);
        Results<Core> results(core, p, here, arena, tokens.made, false);
        return make_chunks(
            core,
            p,
            here,
            a,
            b,
            1,
            arena,
            {},
            chunks,
            biases,
            shares,
            results,
            added
        ) &&
            core.flushed(km::kFlushAtomics, km::kStWriter);
    }

}  // namespace nn

#endif
