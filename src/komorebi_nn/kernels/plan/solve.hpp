// Plans a triangular system: a core for each part of a matrix of B or for several
// (solve/solve.h).
#pragma once

#include <utility>

#include "../solve/solve.h"
#include "move.hpp"
#include "plan.hpp"
#include "scan_tiles.hpp"

namespace nn::plan {

    // X of A X = B, over b's batch: a [.., n, n] upper or lower triangular, its batch
    // that of b or 1 in some dims, n at most kSolveMost; what lies on the other side of
    // its diagonal, and with `unit` on it, counts for nothing.
    inline void plan_solve(
        const View& a,
        const View& b,
        bool upper,
        bool unit,
        const View& out,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const size_t rank = b.sizes.size();
        if (out.store.count() == 0) {
            return;
        }
        // In fp32 tiles of its own where it is not those already.
        const auto tiles_for = [&](const std::vector<int64_t>& sizes) {
            Store store{0, kFp32, true, sizes};
            store.address = scratch_of(store, card);
            return View::whole(store);
        };
        const auto lies = [](const View& view) {
            return whole_tiles(view) && view.store.type == kFp32;
        };
        const auto in_tiles = [&](const View& view) {
            if (lies(view)) {
                return view.store.address;
            }
            const View to = tiles_for(view.sizes);
            plan_move(view.sizes, view, to, card, commands);
            return to.store.address;
        };
        View from = a;
        bool one = true, alike = true;
        for (size_t i = 0; i + 2 < rank; ++i) {
            one = one && a.sizes[i] == 1;
            alike = alike && a.sizes[i] == b.sizes[i];
        }
        if (!one && !alike) {
            for (size_t i = 0; i + 2 < rank; ++i) {
                from.strides[i] = a.sizes[i] == 1 ? 0 : a.strides[i];
                from.sizes[i] = b.sizes[i];
            }
        }
        View turned = from;
        std::swap(turned.sizes[rank - 2], turned.sizes[rank - 1]);
        std::swap(turned.strides[rank - 2], turned.strides[rank - 1]);

        TileSolve p{};
        p.turned = !lies(from) && lies(turned);
        p.a = in_tiles(p.turned ? turned : from);
        p.b = in_tiles(b);
        const View made = lies(out) ? out : tiles_for(out.sizes);
        p.y = made.store.address;
        p.rows = b.sizes[rank - 2];
        p.wide = (b.sizes[rank - 1] + 31) / 32;
        p.matrices = pages_of(made.store) / (p.tall() * p.wide);
        p.a_step = one ? 0 : p.tall() * p.tall();
        p.backwards = upper;
        p.unit = unit;

        // as few cores as the largest share allows
        const uint32_t parts = p.matrices * p.parts();
        const uint32_t each = (parts - 1) / card.cores + 1;
        Command command;
        command.kernel = Kernel::solve;
        command.cores = (parts - 1) / each + 1;
        command.reads = {p.a, p.b};
        command.writes = {p.y};
        command.block = bytes_of(p);
        commands.push_back(std::move(command));
        if (!lies(out)) {
            plan_move(out.sizes, made, out, card, commands);
        }
    }

}  // namespace nn::plan
