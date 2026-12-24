// What an attention becomes: one command, its cores and blocks chosen by time.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../attention/attention.h"
#include "contract.hpp"
#include "plan.hpp"

namespace nn::plan {

    // Whether an attention reads (or writes) a view [.., rows, columns] as it lies:
    // bf16 tiles that are whole pages of its storage, heads side by side in it or not.
    inline bool attends(const View& view) {
        Pages pages{};
        return (
            view.store.type == kBf16 && view.sizes.back() % 32 == 0 &&
            whole_pages(view, pages) && !pages.turned
        );
    }

    // Lays `p` out in `arena` bytes; false: it does not fit.
    inline bool lay_out(Attention& p, uint32_t arena) {
        uint64_t at = 0;
        const auto place = [&](uint32_t& where, uint64_t bytes) {
            where = static_cast<uint32_t>(at);
            at += bytes;
        };
        const uint64_t rows = p.block_rows;
        const uint64_t block = uint64_t(block_tiles(p, p.block_keys)) * kBf16Tile;
        place(p.at_ones, kBf16Tile);
        place(p.at_mask, kBf16Tile);
        place(p.at_p, 2 * kStep * kBf16Tile);
        place(p.at_state, 2 * rows * kSumBytes);
        place(p.at_sum, rows * (p.value + 1) * kSumBytes);
        place(p.at_out, rows * p.value * kBf16Tile);
        place(p.at_q, p.slots_q * rows * p.head * kBf16Tile);
        place(p.at_k, p.slots_k * block);
        place(p.at_stage, p.strip > 1 ? p.stages * p.lanes * block : 0);
        return at <= arena;
    }

    // The largest blocks that fit: keys to 12 tiles, rows to `most`; false: none do.
    inline bool best_blocks(Attention& p, uint32_t most) {
        for (uint32_t rows = std::min(most, 13u); rows > 0; --rows) {
            for (uint32_t keys = 12; keys > 0; keys -= kStep) {
                p.block_rows = rows;
                p.block_keys = std::min(keys, up(p.keys, kStep) * kStep);
                p.blocks = up(p.keys, p.block_keys);
                p.slots_k = 2;
                for (const uint32_t slots : {2u, 1u}) {
                    p.slots_q = slots;
                    if (lay_out(p, kArenaBytes)) {
                        return true;
                    }
                }
                if (keys == 6 && rows > 4) {
                    break;  // fewer rows rather than smaller blocks
                }
            }
        }
        return false;
    }

    // The cycles of `p`, its blocks chosen.
    inline double cycles_of(const Attention& p, const Rates& rates) {
        const double wide = p.head + p.value;
        const double rows = up(uint64_t(p.runs) * p.rows, p.strips);
        const uint32_t turn = std::min<uint32_t>(p.rows, p.block_rows * p.strip);
        const double turns = std::ceil(rows / turn) + (turn < p.rows ? 0 : 1);
        // A score tile: its products, the exponential, what goes to L1 and back.
        const double tile = rates.phases[p.fidelity] * (wide + 1) + 480;
        const double compute = std::ceil(rows / p.strip) * p.keys * tile;
        const double cast = turns * p.keys * wide * (p.strip > 1 ? 2 : 1) * rates.cast;
        const double dram = (p.strips * turns * p.keys * wide * kBf16Tile / rates.dram);
        return (
            rates.start + std::max(compute, std::max(cast, dram)) + 0.3 * (cast + dram)
        );
    }

    // out [.., Sq, Dv] = softmax(scale q k^T) v; q [.., Sq, D], k [.., Sk, D] and v
    // [.., Sk, Dv] with the same heads, views that attends() takes.
    inline double plan_attention(
        const View& q,
        const View& k,
        const View& v,
        const View& out,
        double scale,
        Fidelity fidelity,
        const Card& card,
        std::vector<Command>& commands
    ) {
        Attention p{};
        const View* views[] = {&q, &k, &v, &out};
        Pages* const pages[] = {&p.q, &p.k, &p.v, &p.out};
        for (int i = 0; i < 4; ++i) {
            if (!attends(*views[i])) {
                throw std::logic_error("attention: an operand is not whole bf16 tiles");
            }
            whole_pages(*views[i], *pages[i]);
            join(*pages[i]);
        }
        const size_t rank = q.sizes.size();
        const int64_t keys = k.sizes[rank - 2];
        const int64_t head = q.sizes[rank - 1] / 32, value = v.sizes[rank - 1] / 32;
        p.runs = 1;
        for (size_t i = 0; i + 2 < rank; ++i) {
            p.runs *= q.sizes[i];
        }
        p.rows = up(q.sizes[rank - 2], 32);
        p.keys = up(keys, 32);
        p.rest = keys % 32;
        p.head = std::min<int64_t>(head, 255);
        p.value = std::min<int64_t>(value, 254);
        p.fidelity = fidelity;
        const float factor = static_cast<float>(scale * std::log2(std::exp(1.0)));
        std::memcpy(&p.scale, &factor, sizeof(factor));
        p.grid_x = card.columns;
        p.stages = p.lanes = 1;
        const uint32_t high = card.cores / card.columns, total = p.runs * p.rows;
        Attention best{};
        double least = 1e30;
        for (uint32_t strip = std::min(high, total); strip > 0; --strip) {
            Attention now = p;
            now.strip = strip;
            now.strips = std::min(high / strip * card.columns, up(total, strip));
            if (
                head > 255 || value > 254 ||
                !best_blocks(now, up(up(total, now.strips), strip))
            ) {
                continue;
            }
            const double cycles = cycles_of(now, {});
            if (cycles < least) {
                least = cycles;
                best = now;
            }
        }
        if (least >= 1e30) {
            throw std::runtime_error(
                "attention: one query tile row of heads " + std::to_string(head * 32) +
                " wide does not fit the arena of " + std::to_string(kArenaBytes) +
                " bytes; make kArenaBytes (common/nn_abi.h) larger"
            );
        }
        Command command;
        command.kernel = Kernel::attention;
        const uint32_t down = (best.strips - 1) / card.columns + 1;
        const uint32_t last = down > 1 ? card.columns : best.strips;
        command.cores = (down * best.strip - 1) * card.columns + last;
        command.reads = {p.q.address, p.k.address, p.v.address};
        command.writes = {p.out.address};
        command.exclusive = best.strip > 1;
        command.block = bytes_of(best);
        commands.push_back(command);
        return least;
    }

}  // namespace nn::plan
