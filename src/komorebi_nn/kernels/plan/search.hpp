// Plans a search in sorted lines: where the keys are held, and how many, by what each
// way is reckoned to take.
#pragma once

#include <algorithm>

#include "../search/search.h"
#include "scatter.hpp"

namespace nn::plan {

    // Cycles of a core, reckoned from what loads, vectors and reads took on a card.
    constexpr double kSearchStart = 12000;  // a command's
    constexpr double kTurnKey = 6, kOwnKey = 5, kHeldKey = 1.7;  // turned, made, read
    constexpr double kSoughtStep = 4, kSought = 25;  // an element's, all three CPUs
    constexpr double kBlockRead = 50;                // and its block
    constexpr double kBlockByte = 0.4;               // all cores reading DRAM
    constexpr double kProbe = 110, kProbeRound = 3500;

    // `sorted`: lines of its last dim, one for all elements or one for each of theirs.
    inline void plan_search(
        const View& sorted,
        const View& in,
        bool right,
        bool hits,
        const View& out,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const int64_t n = sorted.sizes.back();
        int64_t lines = 1, count = 1;
        for (size_t i = 0; i + 1 < sorted.sizes.size(); ++i) {
            lines *= sorted.sizes[i];
        }
        for (const int64_t size : in.sizes) {
            count *= size;
        }
        if (count == 0) {
            return;
        }
        Search call{};
        call.type = in.store.type;
        call.right = right;
        call.hits = hits;
        call.lines = lines;
        call.n = n;
        call.m = count / lines;
        call.group = 1;
        call.batch = kPageItems;
        std::tie(call.elements, call.elements_first) = in_rows(in, card, commands);
        std::tie(call.source, call.source_first) = in_rows(sorted, card, commands);

        const int64_t cores = std::min<int64_t>(card.cores, (count + 63) / 64);
        const double each = double(count) / cores;
        const double held = std::max(1.0, double(lines) / cores);  // lines a core needs
        const double steps = log2_floor(n) + 1;
        const double turned = (
            kSearchStart + double(lines * n) / card.cores * kTurnKey
        );
        // in DRAM, by halving
        double best = kSearchStart + (steps + 2) * (
            each * kProbe + std::ceil(each / call.batch) * kProbeRound
        );
        call.walk = 1;
        const auto better = [&](double cycles, bool turn, uint32_t shift) {
            if (cycles < best) {
                best = cycles;
                call.walk = 0;
                call.turned = turn;
                call.shift = shift;
            }
        };
        const double sought = kSearchStart + each * (kSought + kSoughtStep * steps);
        if (n <= kHeldKeys) {
            better(sought + held * n * kOwnKey, false, 0);
            better(sought + held * n * kHeldKey + turned, true, 0);
        }
        for (uint32_t shift = kLeastStride; shift <= kMostStride; ++shift) {
            const int64_t keys = (n + (int64_t(1) << shift) - 1) >> shift;
            if (keys <= kHeldKeys) {
                const double read = std::max(
                    kBlockRead + kSoughtStep * steps, kBlockByte * (4 << shift)
                );
                better(
                    kSearchStart + turned + held * keys * kHeldKey +
                        each * (kSought + read),
                    true,
                    shift
                );
            }
        }
        if (call.turned) {
            const auto made = [&](int64_t items) {
                Store store{0, kI32, false, {lines * pages_for(items) * kPageItems}};
                store.address = scratch_of(store, card);
                return store.address;
            };
            call.keys = made(n);
            call.samples = call.shift == 0 ? 0 : made(held_of(call));
            Search turn = call;
            turn.turn = 1;
            Command command;
            command.kernel = Kernel::search;
            command.cores = std::min<int64_t>(card.cores, lines * pages_for(n));
            command.reads = {call.source};
            command.writes = {call.keys};
            if (call.shift != 0) {
                command.writes.push_back(call.samples);
                call.batch = std::min<uint32_t>(kPageItems, kBlockKeys >> call.shift);
            }
            command.block = bytes_of(turn);
            command.anywhere = true;
            commands.push_back(std::move(command));
        } else if (!call.walk) {
            // short lines together: their elements share batches
            call.group = std::clamp<int64_t>(kGroupKeys / n, 1, lines);
        }
        std::vector<std::pair<View, View>> after;
        call.out = made_in_rows(out, card, after);
        Command command;
        command.kernel = Kernel::search;
        command.cores = cores;
        command.reads = {call.elements};
        command.reads.push_back(call.turned ? call.keys : call.source);
        if (call.shift != 0) {
            command.reads.push_back(call.samples);
        }
        command.writes = {call.out};
        command.block = bytes_of(call);
        command.anywhere = true;
        commands.push_back(std::move(command));
        for (const auto& [from, to] : after) {
            plan_move(to.sizes, from, to, card, commands);
        }
    }

}  // namespace nn::plan
