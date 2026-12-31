// Plans a sum, a mean or the largest or least of tiles as they lie: which tiles make
// one line or page of the result, and which cores share them (reduce/tiles.h).
#pragma once

#include "../reduce/tiles.h"
#include "space.hpp"

namespace nn::plan {

    // `loops`, the outer ones first, with neighbours that are one run joined.
    inline std::vector<FoldLoop> joined_loops(const std::vector<FoldLoop>& loops) {
        std::vector<FoldLoop> some;
        for (const FoldLoop& loop : loops) {
            if (loop.size == 1) {
                continue;
            }
            if (!some.empty() && some.back().stride == loop.size * loop.stride) {
                some.back() = {some.back().size * loop.size, loop.stride, 0};
            } else {
                some.push_back(loop);
            }
        }
        return some;
    }

    // How many cores share a unit at most; 1: each has whole ones. The time of a call
    // is estimated for each number, in us: fitted to calls in a row and alone, units of
    // 4 to 4,096 tiles, at most 0.5 us from the best of each.
    inline uint32_t team_of(const TileFold& p, const Card& card) {
        constexpr double kEach = 0.14;  // a tile in the registers
        // what parts add, and where the last of their tiles is not whole bands of them
        // (its rest is left out by a mask); each core of a team
        constexpr double kParts = 1.0, kUneven = 0.6, kCore = 0.008;
        // bytes from DRAM: all cores', and where each has its tiles from one bank
        constexpr double kRate = 389e3, kBank = 300e3;
        constexpr uint32_t kLeast = 2;  // tiles of a core that shares
        const uint32_t units = p.units(), tiles = p.tiles_of(0);
        const uint32_t whole = units / card.cores, rest = units - whole * card.cores;
        if (rest == 0) {
            return 1;
        }
        uint32_t teams = std::min((card.cores + rest - 1) / rest, tiles / kLeast);
        teams = p.shape == nn::kEach ? std::min(teams, kMostPageParts) : teams;
        const uint32_t step = p.across > 1 ? 1 : p.down > 1 ? p.wide : p.matrix;
        const double all = double(units) * tiles;
        const double page = kPageItems << item_shift(p.type);
        const double rate = (step % card.banks == 0 ? kBank : kRate) / page;
        const double most = double(whole + 1) * tiles;
        const double busy = most * std::min(units, card.cores);  // as the busiest core
        double least = std::max(kEach * most, (all + busy) / 2 / rate);
        uint32_t best = 1;
        for (uint32_t team = 2; team <= teams; ++team) {
            const double part = double(whole + 1.0 / team) * tiles;
            const double time = (
                kParts + (team % 4 != 0 ? kUneven : 0) + kCore * team +
                std::max(kEach * part, all / rate)
            );
            if (time < least) {
                least = time;
                best = team;
            }
        }
        return best;
    }

    // Whether `reduce_tiles` can do it, and then its command. The rest of plan_reduce's
    // calls have programs, places, integers, or pages that must be composed.
    inline bool plan_tiles(
        const Axes& axes,
        bool most,
        double scale,
        const View& input,
        const View& output,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const Space space = as_tiles(axes);
        const Store& to = space.place.store;
        const int64_t page = pages_from(input, space.place, false);
        const std::vector<FoldLoop> kept = joined_loops(space.kept);
        const std::vector<FoldLoop> reduced = joined_loops(space.reduced);
        if (
            !input.store.tiles || page < 0 || kept.size() > 2 || reduced.size() > 1 ||
            axes.in == 1 || axes.in > INT32_MAX
        ) {
            return false;
        }
        TileFold p{};
        const Side side = side_of(to);
        const bool down = space.shape == kDown || space.shape == kAll;
        const bool across = space.shape == kAcross || space.shape == kAll;
        p.x = input.store.address;
        p.x_page = page;
        p.type = input.store.type;
        p.shape = space.shape;
        p.most = most;
        const float scaled = static_cast<float>(scale);
        std::memcpy(&p.scale, &scaled, 4);

        p.groups = space.groups;
        p.bundle = space.shape == kAll && p.groups > 1 ? 32 : 1;
        p.inner = kept.empty() ? 1 : kept.back().size;
        p.inner_step = kept.empty() ? 0 : kept.back().stride;
        p.outer_step = kept.size() == 2 ? kept[0].stride : 0;
        p.across = across ? side.wide : 1;
        p.down = down ? side.matrix / side.wide : 1;
        p.wide = side.wide;
        p.matrix = reduced.empty() ? 0 : reduced[0].stride;
        p.tiles = p.across * p.down * (reduced.empty() ? 1 : reduced[0].size);
        p.lines = down ? (to.height() - 1) % 32 + 1 : 32;
        p.lanes = across ? (to.width() - 1) % 32 + 1 : 32;

        p.home = {kLines, 1, 1};
        View made = lines_of(axes, space);
        const int64_t first = home_of(output, space, made, p.home);
        made.store.type = output.store.type;
        made.store.address = output.store.address;
        if (first < 0) {  // made in whole lines, then moved where they belong
            p.home = {kLines, 1, 1};
            made.store.address = scratch_of(made.store, card);
        }
        p.y = {
            made.store.address, uint32_t(std::max<int64_t>(first, 0)), made.store.type
        };
        const bool one_row = p.home.to == kTileRows && p.home.rows == 1;
        p.paged = (
            space.shape == kEach || (space.shape == kDown && one_row) ||
            (space.shape == kAcross && p.home.to == kTileColumns)
        );

        p.parts = team_of(p, card);
        const uint32_t units = p.units(), rest = units % card.cores;
        const uint32_t cores = (
            units < card.cores ? std::min(card.cores, rest * p.parts) : card.cores
        );
        const uint32_t batch = kTogether * (kPageItems << item_shift(p.type));
        p.held = std::min((card.arena - kTilePlacesAt) / batch, kMostTilePlaces);
        p.ahead = 2;  // more only wait for one another at the banks

        Command command;
        command.kernel = Kernel::reduce_tiles;
        command.cores = cores;
        command.reads = {p.x};
        command.writes = {p.y.address};
        command.block = bytes_of(p);
        const TileShares shares(p, cores);
        for (uint32_t rank = 0; rank < cores; ++rank) {
            command.exclusive |= shares.team(rank).count > 1;
        }
        command.anywhere = !command.exclusive;
        commands.push_back(std::move(command));
        if (first < 0) {
            plan_move(output.sizes, made, output, card, commands);
        }
        return true;
    }

}  // namespace nn::plan
