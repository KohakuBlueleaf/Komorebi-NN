// Plans a sort: runs of each line on a core each, then merges of two runs until a line
// is one; of a topk every run is cut at the elements asked for.
#pragma once

#include <algorithm>

#include "../sort/exchange.h"
#include "scatter.hpp"
#include "topk_tiles.hpp"

namespace nn::plan {

    // How long lines are shared out among cores for an exchange: `teams` of `team` cores,
    // each with units of `span` elements; 0 cores: not by one.
    struct Teams {
        uint32_t team = 0, teams = 0, samples = 0;
        int64_t span = 0;
        double cycles = 0;
    };

    // The samples of a run with which no core can be given more than it holds; 0: it
    // cannot be.
    inline uint32_t samples_for(int64_t each, uint32_t team) {
        for (uint32_t n = 32; n <= kMostSamples; n += 16) {
            if (most_taken(each, team, n) <= kExMost) {
                return n;
            }
        }
        return 0;
    }

    // Digits of 8 bits that a run's keys have.
    inline uint32_t key_digits(uint8_t type) {
        return type == kU8 ? 1 : type == kBf16 ? 2 : 4;
    }

    // Cycles of a core, measured: for an element and a digit of its key, sorted by one
    // CPU or in an exchange by three; for an element besides; for each core of a team;
    // at the least; for an element in a round of merges.
    constexpr double kAloneDigit = 40, kExchangeDigit = 17, kExchangeItem = 28;
    constexpr double kExchangeCore = 3200, kExchangeStart = 20000, kMergeItem = 60;

    inline Teams teams_of(int64_t lines, int64_t n, uint8_t type, const Card& card) {
        Teams best;
        const uint32_t most = std::min<uint32_t>(card.cores, kMostTeam);
        for (uint32_t teams = 1; teams <= most; ++teams) {
            for (uint32_t team = most / teams; team >= 2; team = team * 7 / 8) {
                // the whole line, or as few units as the cores' memory allows
                int64_t cut = 1, span = n;
                while (samples_for((span + team - 1) / team, team) == 0) {
                    ++cut;
                    const int64_t pages = (n + kPageItems - 1) / kPageItems;
                    span = (pages + cut - 1) / cut * kPageItems;
                }
                const int64_t units = lines * ((n + span - 1) / span);
                const int64_t turns = (units + teams - 1) / teams;
                if (
                    teams > units || turns > kExTurns ||
                    span < int64_t(team) * kSplitWays * 8
                ) {
                    continue;
                }
                const double each = double(span) / team;
                const int64_t runs = (n + span - 1) / span;
                const double rounds = runs == 1 ? 0 : 1 + log2_floor(runs - 1);
                const double cycles = turns * (
                    each * (kExchangeDigit * key_digits(type) + kExchangeItem) +
                    kExchangeCore * team + kExchangeStart
                ) + rounds * (double(lines * n) / card.cores * kMergeItem + kExchangeStart);
                if (best.team == 0 || cycles < best.cycles) {
                    best = {
                        team,
                        teams,
                        samples_for((span + team - 1) / team, team),
                        span,
                        cycles
                    };
                }
            }
            card.look();
        }
        return best;
    }

    // The first out.sizes[dim] elements of `in` along `dim` in order, and their places;
    // equal ones stay in order, NaN is the largest.
    inline void plan_sort(
        const View& in,
        size_t dim,
        bool descending,
        const View& out,
        const View& places,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const size_t rank = in.sizes.size();
        const View from = last_of(in, dim), to = last_of(out, dim);
        const int64_t n = from.sizes.back(), keep = to.sizes.back();
        int64_t lines = 1;
        for (size_t i = 0; i + 1 < rank; ++i) {
            lines *= from.sizes[i];
        }
        if (lines == 0 || keep == 0) {
            return;
        }
        if (plan_topk_tiles(
            from, descending, to, last_of(places, dim), card, commands
        )) {
            return;
        }
        const auto paged = [](int64_t items) {
            return (items + kPageItems - 1) / kPageItems;
        };
        Sort call{};
        call.type = in.store.type;
        call.descending = descending;
        call.lines = lines;
        call.n = n;
        call.keep = keep;
        std::tie(call.source, call.first) = in_rows(from, card, commands);
        const int64_t share = paged((lines * n + card.cores - 1) / card.cores);
        call.span = std::clamp<int64_t>(share * kPageItems, kPageItems, kRunItems);
        call.span = n <= kPageItems ? kPageItems : call.span;
        // several short lines in a page where there are more lines than cores want
        call.group = 1;
        const bool one = n <= call.span;
        while (
            one && 2 * call.group * keep <= kPageItems &&
            2 * call.group * n <= kRunItems && lines / call.group > 4 * card.cores
        ) {
            call.group *= 2;
        }
        int64_t runs = paged(n) <= call.span / kPageItems ? 1 : (n - 1) / call.span + 1;
        // one core sorts a run on one CPU, and then come rounds of merges
        Teams teams;
        if (call.group == 1 && keep >= n / 4) {
            teams = teams_of(lines, n, call.type, card);
            const double alone = (
                double((lines * runs + card.cores - 1) / card.cores) *
                    std::min<int64_t>(call.span, n) * kAloneDigit * key_digits(call.type) +
                kExchangeStart / 2
            );
            if (runs == 1 && alone <= teams.cycles) {
                teams.team = 0;
            }
        }
        if (teams.team != 0) {
            call.span = teams.span;
            runs = (n + teams.span - 1) / teams.span;
        }
        const auto pages_kept = [&] {  // of a run, or a group
            const int64_t held = std::min<int64_t>({call.span, n, keep});
            return paged(held);
        };
        call.stride = kPageItems / call.group;
        call.to_pages = pages_kept();
        Store values{0, in.store.type, false, {}}, order{0, kI32, false, {}};
        for (;;) {
            call.last = runs == 1;
            const int64_t units = (
                call.group > 1 ? (lines - 1) / call.group + 1 : lines * runs
            );
            const int64_t pages = units * call.to_pages;
            values.type = call.last ? in.store.type : uint8_t(kI32);
            values.shape = order.shape = {pages * kPageItems};
            call.values = values.address = scratch_of(values, card);
            call.places = order.address = scratch_of(order, card);
            Command command;
            command.kernel = Kernel::sort;
            command.cores = std::min<int64_t>(card.cores, call.merge ? pages : units);
            command.reads = {call.source};
            if (call.merge) {
                command.reads.push_back(call.source_places);
            }
            command.writes = {call.values, call.places};
            command.block = bytes_of(call);
            if (teams.team != 0 && !call.merge) {
                SortExchange all{};
                all.type = call.type;
                all.descending = call.descending;
                all.last = call.last;
                all.samples = teams.samples;
                all.source = call.source;
                all.first = call.first;
                all.values = call.values;
                all.places = call.places;
                all.lines = lines;
                all.n = n;
                all.keep = keep;
                all.span = call.span;
                all.to_pages = call.to_pages;
                all.teams = teams.teams;
                all.team = teams.team;
                command.kernel = Kernel::sort_exchange;
                command.cores = teams.teams * teams.team;
                command.exclusive = true;
                command.block = bytes_of(all);
            }
            commands.push_back(std::move(command));
            if (call.last) {
                break;
            }
            if (call.merge) {
                call.span *= 2;
            }
            call.merge = 1;
            call.first = 0;
            call.source = call.values;
            call.source_places = call.places;
            call.from_pages = call.to_pages;
            const int64_t held = std::min<int64_t>({2 * int64_t(call.span), n, keep});
            call.to_pages = paged(held);
            runs = (runs + 1) / 2;
        }
        // the lines from their pages to where they belong
        const int64_t step = (
            call.group > 1 ? call.stride : int64_t(call.to_pages) * kPageItems
        );
        const auto lay = [&](const Store& store, const View& target) {
            View made{store, target.sizes, target.sizes, 0};
            int64_t stride = step;
            made.strides.back() = 1;
            for (size_t i = rank - 1; i-- > 0;) {
                made.strides[i] = stride;
                stride *= target.sizes[i];
            }
            plan_move(target.sizes, made, target, card, commands);
        };
        lay(values, to);
        lay(order, last_of(places, dim));
    }

}  // namespace nn::plan
