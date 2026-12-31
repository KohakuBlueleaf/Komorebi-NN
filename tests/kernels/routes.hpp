// The way of the products' and attentions' broadcasts over the NoC, by the chip's
// documentation: along the caster's row, in the NoC's one sense and round the edge if
// need be, to the rectangle's first column; along that column to its last row; along
// each of its rows. Two broadcasts that pass one router can stop the NoC.
#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "../../src/komorebi_nn/kernels/contract/product.h"

namespace routes {

    constexpr int kWide = 17, kHigh = 12;  // routers of a Blackhole

    struct Cast {
        uint32_t noc, core;
        std::set<int> routers;
    };

    // A core's place among them: columns of DRAM lie before its panels, and two rows
    // above it.
    inline int column(uint32_t core, uint32_t grid_x) {
        const int x = core % grid_x;
        return x < 7 ? 1 + x : 3 + x;
    }

    inline int row(uint32_t core, uint32_t grid_x) {
        return 2 + core / grid_x;
    }

    inline Cast cast(
        uint32_t noc, uint32_t core, uint32_t first, uint32_t last, uint32_t grid_x
    ) {
        if (noc == 1) {
            std::swap(first, last);
        }
        const int step = noc == 0 ? 1 : -1;
        const int end_x = column(last, grid_x), end_y = row(last, grid_x);
        Cast cast{noc, core, {}};
        int x = column(core, grid_x), y = row(core, grid_x);
        const auto pass = [&](int& at, int end, int size) {
            cast.routers.insert(y * kWide + x);
            while (at != end) {
                at = (at + step + size) % size;
                cast.routers.insert(y * kWide + x);
            }
        };
        pass(x, column(first, grid_x), kWide);
        const int begin_x = x;
        pass(y, row(first, grid_x), kHigh);
        for (;;) {
            pass(x, end_x, kWide);
            x = begin_x;
            if (y == end_y) {
                return cast;
            }
            y = (y + step + kHigh) % kHigh;
        }
    }

    // The broadcasts of a group on `lanes` NoCs, the first on `noc`.
    inline void add(
        std::vector<Cast>& casts,
        const nn::Group& group,
        const uint8_t* panels,
        uint32_t grid_x,
        uint32_t noc,
        uint32_t lanes,
        bool relays
    ) {
        for (uint32_t lane = 0; lane < lanes && group.count() > 1; ++lane) {
            const uint32_t on = noc ^ lane;
            nn::each_cast(
                group,
                panels,
                grid_x,
                on,
                relays,
                [&](uint32_t core, uint32_t first, uint32_t wide, uint32_t high) {
                    if (wide * high == 1) {
                        return;
                    }
                    const uint32_t last = first + (high - 1) * grid_x + wide - 1;
                    casts.push_back(cast(on, core, first, last, grid_x));
                    if (core != group.caster(on, grid_x)) {
                        // The broadcast that brought it ends at the core that sends it
                        // on: that one leaves the router to the core, this one on.
                        casts.back().routers.erase(
                            row(core, grid_x) * kWide + column(core, grid_x)
                        );
                    }
                }
            );
        }
    }

    // 0, or 1 + a core whose broadcast meets another core's.
    inline uint32_t meet(const std::vector<Cast>& casts) {
        std::map<std::pair<uint32_t, int>, uint32_t> passes;  // a router's caster
        for (const Cast& cast : casts) {
            for (const int router : cast.routers) {
                const auto [at, added] = passes.try_emplace(
                    {cast.noc, router}, cast.core
                );
                if (!added && at->second != cast.core) {
                    return 1 + cast.core;
                }
            }
        }
        return 0;
    }

    inline uint32_t meet(const nn::Product& p, uint32_t cores) {
        std::vector<Cast> casts;
        for (uint32_t core = 0; core < cores; ++core) {
            const nn::Seat here(p, core);
            if (!here.in) {
                continue;
            }
            // each group once, by its first core
            if (here.a.core(0, p.grid_x) == core) {
                add(casts, here.a, p.panels, p.grid_x, p.swapped, p.lanes_a, p.relays);
            }
            if (here.b.core(0, p.grid_x) == core) {
                add(
                    casts,
                    here.b,
                    p.panels,
                    p.grid_x,
                    1 ^ p.swapped,
                    p.lanes_b,
                    p.relays
                );
            }
        }
        return meet(casts);
    }

    // Of the keys of an attention or its gradients, cast down strips of a grid column,
    // the first lane on NoC 1 (whole_chunks in contract/stream.hpp). `far`: by the
    // first core of each strip instead, where NoC 1 leaves it, which no kernel does.
    template <typename Seat, typename Plan>
    inline uint32_t meet_down(const Plan& p, uint32_t cores, bool far) {
        std::vector<Cast> casts;
        for (uint32_t core = 0; core < cores; ++core) {
            const Seat here(p, core);
            if (!here.in || here.strip.rank != 0) {
                continue;
            }
            const nn::Group group{here.x, here.strip.first, 0, 1, 1, here.strip.count};
            if (far && p.strip > 1) {
                casts.push_back(cast(
                    1,
                    core,
                    group.core(0, p.grid_x),
                    group.core(p.strip - 1, p.grid_x),
                    p.grid_x
                ));
            } else {
                const uint8_t none[nn::kPanels] = {0xFF, 0xFF, 0xFF, 0xFF};
                add(casts, group, none, p.grid_x, 1, p.lanes, false);
            }
        }
        return meet(casts);
    }

}  // namespace routes
