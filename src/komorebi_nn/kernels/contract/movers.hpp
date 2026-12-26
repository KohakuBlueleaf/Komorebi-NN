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
            uint32_t goes = 0;
            [[maybe_unused]] uint32_t number = 0;
            ((goes |= NN_STEP(parts, number++)), ...);
            return goes != 0;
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
        const uint32_t line = p.block_t * p.block_c * tile_bytes(pages.type);
        return {
            left ? here.a : here.b,
            p.grid_x,
            p.panels,
            arena + (left ? p.at_a : p.at_b),
            left ? p.slots_a : p.slots_b,
            lines * line,
            parts,
            part_tiles(lines * p.block_t * p.block_c, parts) * tile_bytes(pages.type),
            arena + (left ? p.stage_a : p.stage_b),
            left ? p.stages_a : p.stages_b,
            left ? p.lanes_a : p.lanes_b,
            left ? p.hands : p.lanes_b,
            uint32_t(left ? p.swapped : 1 ^ p.swapped),
            left ? cells : cell_at(cells, kSide)
        };
    }

    // A Pager or a Gather as a Maker's fill: part `number` of an operand's stream.
    template <typename Fill>
    class Chunks {
    public:
        static constexpr bool kPages = Fill::kPages;

        Chunks(const Product& p, const Seat& here, Fill& fill, bool left) :
            p_(p),
            here_(here),
            fill_(fill),
            parts_(left ? p.parts_a : p.parts_b),
            each_(part_tiles(
                (left ? p.block_m : p.block_n) * p.block_t * p.block_c, parts_
            )),
            served_(served(p, left ? p.held_a : p.held_b)),
            chunk_(p, here, 0) {
        }

        uint32_t begin(uint32_t number, uint32_t to, uint32_t place) {
            if (number / parts_ != at_) {
                at_ = number / parts_;
                chunk_ = Chunk(p_, here_, at_ * served_);
            }
            const Band tiles = tiles_of(fill_.lines(chunk_) * chunk_.inner(), number);
            return tiles.count == 0 ? 0 : fill_.begin(chunk_, tiles, to, place);
        }

        uint32_t bytes(uint32_t number) {
            if (number / parts_ != sized_) {
                sized_ = number / parts_;
                const Chunk chunk(p_, here_, sized_ * served_);
                size_ = fill_.lines(chunk) * chunk.inner();
            }
            return tiles_of(size_, number).count * fill_.tile();
        }

        // Bytes from a chunk's start to its part `part`.
        uint32_t offset(uint32_t part, uint32_t) const {
            return part * each_ * fill_.tile();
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
        // Of a chunk of `tiles`, those of part `number`.
        Band tiles_of(uint32_t tiles, uint32_t number) const {
            return ProductBlock::cut({0, tiles}, false, number % parts_ * each_, each_);
        }

        const Product& p_;
        const Seat& here_;
        Fill& fill_;
        const uint32_t parts_, each_, served_;
        Chunk chunk_;  // number at_, of the last part begun
        uint32_t at_ = 0;
        uint32_t sized_ = ~0u, size_ = 0;  // a chunk and its tiles, of the last cast
    };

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
        Rest&... rest
    ) {
        const uint32_t lane_a = mover ^ p.swapped;
        Pager pages_b(p, p.b, false);
        Chunks<Pager> chunks_b(p, here, pages_b, false);
        Maker<Core, Chunks<Pager>> maker_b(
            core, b, chunks_b, 1 - lane_a, parts_of(p, false)
        );
        const uint32_t total = parts_of(p, true);
        if (p.gather) {
            const uint64_t self = core.core_noc(core.args().me, 0);
            Gather rows(p, here, arena, self, lane_a);
            Chunks<Gather> chunks_a(p, here, rows, true);
            Maker<Core, Chunks<Gather>> maker_a(core, a, chunks_a, lane_a, total);
            return run_all(core, rest..., maker_b, maker_a);
        }
        Pager pages_a(p, p.a, true);
        Chunks<Pager> chunks_a(p, here, pages_a, true);
        Maker<Core, Chunks<Pager>> maker_a(core, a, chunks_a, lane_a, total);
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
        return (
            make_chunks(core, p, here, a, b, 0, arena, chunks, results) &&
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
        const Route a = route_of(p, here, arena, cells, true);
        const Route b = route_of(p, here, arena, cells, false);
        Receiver<Core> chunks(core, b, parts_of(p, false), ready);
        Biases<Core> biases(core, p, here, arena, tokens.bias);
        Shares<Core> shares(core, p, here, arena, cells, tokens);
        Results<Core> results(core, p, here, arena, tokens.made, false);
        return (
            make_chunks(
                core, p, here, a, b, 1, arena, chunks, biases, shares, results
            ) &&
            core.flushed(km::kFlushAtomics, km::kStWriter)
        );
    }

}  // namespace nn

#endif
