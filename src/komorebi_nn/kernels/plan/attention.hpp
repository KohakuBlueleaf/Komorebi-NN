// What an attention becomes: one command, its cores and blocks chosen by time.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../attention/attention.h"
#include "../attention/backward.h"
#include "contract.hpp"
#include "reduce.hpp"

namespace nn::plan {

    // The matrices of a view [.., rows, columns] as whole bf16 tiles, those that lie so
    // already or a copy's.
    inline Pages heads_of(
        const View& view, const Card& card, std::vector<Command>& commands
    ) {
        Pages pages{};
        if (!whole_pages(view, pages) || pages.turned) {
            whole_pages(View::whole(kept(view, card, commands)), pages);
        }
        join(pages);
        return pages;
    }

    // Where a result is made: in the view, where its tiles hold nothing else, or in
    // scratch, from which `after` moves it.
    class Results {
    public:
        explicit Results(const Card& card) : card_(card) {
        }

        Pages place(const View& view) {
            Pages pages{};
            const size_t rank = view.sizes.size();
            const auto alone = [](int64_t size, int64_t all) {
                return size % 32 == 0 || size == all;
            };
            if (
                !whole_pages(view, pages) || pages.turned ||
                !alone(view.sizes[rank - 1], view.store.width()) ||
                !alone(view.sizes[rank - 2], view.store.height())
            ) {
                Store store{0, view.store.type, true, view.sizes};
                store.address = scratch_of(store, card_);
                after_.push_back({View::whole(store), view});
                whole_pages(View::whole(store), pages);
            }
            join(pages);
            return pages;
        }

        uint32_t lines(const View& view) {
            const View made = in_lines(view, card_);
            if (made.store.address != view.store.address) {
                after_.push_back({made, view});
            }
            return made.store.address;
        }

        void move(std::vector<Command>& commands) const {
            for (const auto& [made, view] : after_) {
                plan_move(view.sizes, made, view, card_, commands);
            }
        }

    private:
        const Card& card_;
        std::vector<std::pair<View, View>> after_;
    };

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
        place(p.at_lse, p.lse != 0 ? rows * kSumBytes : 0);
        place(p.at_line, p.lse != 0 ? rows * kLineBytes : 0);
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

    // out [.., Sq, Dv] = softmax(scale q k^T) v of the same heads, bf16; lse, if given:
    // fp32 [.., Sq, 1], the logarithms of the sums of exponentials.
    inline double plan_attention(
        const View& q,
        const View& k,
        const View& v,
        const View& out,
        const View* lse,
        double scale,
        Fidelity fidelity,
        const Card& card,
        std::vector<Command>& commands
    ) {
        Attention p{};
        Results results(card);
        p.q = heads_of(q, card, commands);
        p.k = heads_of(k, card, commands);
        p.v = heads_of(v, card, commands);
        p.out = results.place(out);
        p.lse = lse != nullptr ? results.lines(*lse) : 0;
        const size_t rank = q.sizes.size();
        const int64_t keys = k.sizes[rank - 2];
        const int64_t head = up(q.sizes[rank - 1], 32);
        const int64_t value = up(v.sizes[rank - 1], 32);
        p.runs = 1;
        for (size_t i = 0; i + 2 < rank; ++i) {
            p.runs *= q.sizes[i];
        }
        p.rows = up(q.sizes[rank - 2], 32);
        p.keys = up(keys, 32);
        p.rest = keys % 32;
        p.rest_head = q.sizes[rank - 1] % 32;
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
        if (p.lse != 0) {
            command.writes.push_back(p.lse);
        }
        command.exclusive = best.strip > 1;
        command.block = bytes_of(best);
        commands.push_back(command);
        results.move(commands);
        return least;
    }

    // Lays `p` out in the arena; false: it does not fit.
    inline bool lay_out(AttentionBackward& p) {
        uint64_t at = 0;
        const auto place = [&](uint32_t& where, uint64_t bytes) {
            where = static_cast<uint32_t>(at);
            at += bytes;
        };
        const uint64_t rows = p.block_rows, tiles = row_tiles(p), keys = key_tiles(p);
        const uint64_t pairs = rows * p.block_keys * kBf16Tile;
        place(p.at_mask, kBf16Tile);
        place(p.at_blank, kSumBytes);
        place(p.at_lse, p.slots_rows * rows * kSumBytes);
        place(p.at_rows, p.slots_rows * rows * tiles * kBf16Tile);
        place(p.at_turned, rows * keys * kBf16Tile);
        place(p.at_state, rows * kSumBytes);
        place(p.at_p, pairs);
        place(p.at_d, pairs);
        place(p.at_dq, rows * p.head * kSumBytes);
        place(p.at_sums, p.keys * keys * kSumBytes);
        place(p.at_keys, uint64_t(p.slots_keys) * p.block_keys * keys * kBf16Tile);
        place(
            p.at_out,
            std::max<uint64_t>(
                rows * p.head * kBf16Tile, p.results * tile_bytes(p.dk.type)
            )
        );
        place(p.at_lines, p.slots_rows * rows * kLineBytes);
        return at <= kArenaBytes;
    }

    // The most pairs of tiles at once that fit, two slots worth twice as many; false:
    // not one does.
    inline bool best_blocks(AttentionBackward& p) {
        p.results = 16;
        AttentionBackward best = p;
        uint32_t most = 0;
        for (const uint32_t slots : {2u, 1u}) {
            p.slots_rows = p.slots_keys = slots;
            for (uint32_t keys = std::min(p.keys, 32u); keys > 0; keys /= 2) {
                p.block_keys = keys;
                for (uint32_t rows = std::min(up(p.rows, p.parts), 8u); rows; --rows) {
                    p.block_rows = rows;
                    if (rows * keys * slots > most && lay_out(p)) {
                        most = rows * keys * slots;
                        best = p;
                    }
                }
            }
        }
        p = best;
        return most != 0;
    }

    // One head's sizes: queries and keys, columns of q and k, of v.
    inline bool set_head(
        AttentionBackward& p, int64_t rows, int64_t keys, int64_t head, int64_t value
    ) {
        p.rows = up(rows, 32);
        p.keys = up(keys, 32);
        p.rest_rows = rows % 32;
        p.rest_keys = keys % 32;
        p.rest_head = head % 32;
        p.rest_value = value % 32;
        p.head = std::min<int64_t>(up(head, 32), 64);
        p.value = std::min<int64_t>(up(value, 32), 64);
        return head <= 64 * 32 && value <= 64 * 32;
    }

    // Whether the gradients of heads of these sizes fit a core.
    inline bool fits_backward(int64_t rows, int64_t keys, int64_t head, int64_t value) {
        AttentionBackward p{};
        p.parts = 1;
        p.dk.type = kFp32;
        return set_head(p, rows, keys, head, value) && best_blocks(p);
    }

    // The gradients of plan_attention's q, k and v for that of out, g; lse as it gave.
    inline void plan_attention_backward(
        const View& g,
        const View& q,
        const View& k,
        const View& v,
        const View& out,
        const View& lse,
        double scale,
        Fidelity fidelity,
        const View& dq,
        const View& dk,
        const View& dv,
        const Card& card,
        std::vector<Command>& commands
    ) {
        AttentionBackward p{};
        const size_t rank = q.sizes.size();
        const bool narrow = (
            set_head(
                p,
                q.sizes[rank - 2],
                k.sizes[rank - 2],
                q.sizes[rank - 1],
                v.sizes[rank - 1]
            )
        );
        p.runs = 1;
        for (size_t i = 0; i + 2 < rank; ++i) {
            p.runs *= q.sizes[i];
        }
        p.fidelity = fidelity;
        const float times = static_cast<float>(scale);
        const float factor = static_cast<float>(scale * std::log2(std::exp(1.0)));
        std::memcpy(&p.scale, &times, sizeof(times));
        std::memcpy(&p.factor, &factor, sizeof(factor));

        // Parts of a head cost the sum of what they give for its keys.
        const Rates rates;
        const double sums = double(p.keys) * key_tiles(p) * kSumBytes * p.runs;
        const double pair = rates.phases[fidelity] * (3 * p.head + 2 * p.value) + 1500;
        double least = 1e30;
        p.parts = 1;
        for (uint32_t parts = 1; parts <= std::min(p.rows, card.cores); ++parts) {
            const double cycles = (
                double(up(uint64_t(p.runs) * parts, card.cores)) * up(p.rows, parts) *
                    p.keys * pair +
                (parts > 1 ? rates.start + 2 * parts * sums / rates.dram : 0)
            );
            if (cycles < least) {
                least = cycles;
                p.parts = parts;
            }
        }
        p.cores = std::min(card.cores, p.runs * p.parts);
        p.dk.type = p.parts > 1 ? kFp32 : kBf16;
        if (!narrow || !best_blocks(p)) {
            throw std::runtime_error(
                "attention's gradient: a head of " + std::to_string(k.sizes[rank - 2]) +
                " keys does not fit the arena of " + std::to_string(kArenaBytes) +
                " bytes; make kArenaBytes (common/nn_abi.h) larger"
            );
        }

        Results results(card);
        p.g = heads_of(g, card, commands);
        p.q = heads_of(q, card, commands);
        p.k = heads_of(k, card, commands);
        p.v = heads_of(v, card, commands);
        p.out = heads_of(out, card, commands);
        const View lines = in_lines(lse, card);
        if (lines.store.address != lse.store.address) {
            plan_move(lse.sizes, lse, lines, card, commands);
        }
        p.lse = lines.store.address;
        p.dq = results.place(dq);
        std::vector<std::pair<View, View>> terms;  // the parts' sums, and their sum
        const auto place = [&](const View& view) {
            if (p.parts == 1) {
                return results.place(view);
            }
            std::vector<int64_t> sizes{p.parts};
            sizes.insert(sizes.end(), view.sizes.begin(), view.sizes.end());
            Store store{0, kFp32, true, sizes};
            store.address = scratch_of(store, card);
            terms.push_back({View::whole(store), view});
            Pages pages{};
            pages.address = store.address;
            pages.type = kFp32;
            pages.row = up(view.sizes.back(), 32);
            pages.column = 1;
            pages.loops = 1;
            pages.sizes[0] = p.parts * p.runs;
            pages.steps[0] = pages.row * p.keys;
            return pages;
        };
        p.dk = place(dk);
        p.dv = place(dv);

        Command command;
        command.kernel = Kernel::attention_backward;
        command.cores = p.cores;
        command.reads = {
            p.g.address, p.q.address, p.k.address, p.v.address, p.out.address, p.lse
        };
        command.writes = {p.dq.address, p.dk.address, p.dv.address};
        command.block = bytes_of(p);
        commands.push_back(command);
        for (const auto& [parts, view] : terms) {
            Program same;
            same.steps.push_back({Op::input, false, 0, 0});
            same.outputs = {0};
            same.integer = {false};
            std::vector<int64_t> sizes = view.sizes, strides = view.strides;
            sizes.insert(sizes.begin(), 1);
            strides.insert(strides.begin(), 0);
            const View sum{view.store, sizes, strides, view.offset};
            plan_reduce(
                {ReduceOp::sum, 1}, same, {parts}, parts.sizes, {sum}, card, commands
            );
        }
        results.move(commands);
    }

}  // namespace nn::plan
