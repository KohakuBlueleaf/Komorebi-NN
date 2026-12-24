// A product's plan: which cores hold which part, the blocks that fit a core's L1, and
// the time that choice takes. Among the forms the grid allows the shortest is taken.
#pragma once

#include <algorithm>
#include <cmath>
#include <string>

#include "../contract/product.h"
#include "move.hpp"

namespace nn::plan {

    // What the parts of a product cost, in the cores' clock cycles, as measured on a
    // Blackhole card (tests/kernels/contract_times.py measures them again).
    struct Rates {
        double phases[4] = {36, 54, 72, 2600};  // a tile product, by Fidelity
        double pack = 110;                      // a tile of sums into L1
        double finish = 150;                    // a tile of sums to its result
        double turn = 90;                       // a tile of a transposed in L1
        double chunk = 350;                     // the start of a chunk
        double cast = 38;                       // a bf16 tile's way over a NoC
        double issue = 70;                      // a page read or written by a mover
        double dram = 360;                      // bytes a cycle, all banks together
        double start = 2700;                    // a command, its first read and its end
        double hop = 700;                       // a message between two cores
    };

    struct Estimate {
        double cycles = 1e30;
        double compute = 0, dram = 0, movers = 0;  // the parts that run side by side
    };

    inline uint32_t up(uint64_t n, uint64_t of) {
        return static_cast<uint32_t>((n + of - 1) / of);
    }

    // The runs of columns [first, first + count) the card's panels cut.
    inline uint32_t panel_runs(const Card& card, uint32_t first, uint32_t count) {
        uint32_t runs = 1;
        for (const uint32_t start : card.panels) {
            runs += start > first && start < first + count;
        }
        return runs;
    }

    // Lays the blocks of `p` out in `arena` bytes; false: they do not fit.
    inline bool lay_out(Product& p, uint32_t arena) {
        const uint32_t block = p.block_m * p.block_n;
        const uint32_t shares = p.split_x * p.split_y;
        const uint32_t a = p.block_m * p.block_k * tile_bytes(p.a.type);
        const uint32_t b = p.block_n * p.block_k * tile_bytes(p.b.type);
        const bool cast_a = p.split_x == 1 && p.cell_x > 1;
        const bool cast_b = p.split_y == 1 && p.cell_y > 1;
        uint64_t at = 0;
        const auto place = [&](uint32_t& where, uint64_t bytes) {
            where = static_cast<uint32_t>(at);
            at += (bytes + 63) / 64 * 64;
        };
        place(p.at_sum, uint64_t(block) * 4096);
        p.at_out = p.at_sum;
        if (!p.in_place) {
            place(p.at_out, uint64_t(up(block, shares)) * tile_bytes(p.out_type));
        }
        place(p.at_bias, p.bias ? p.block_n * tile_bytes(p.bias_type) : 0);
        place(p.at_came, shares > 1 ? uint64_t(up(block, shares)) * shares * 4096 : 0);
        place(p.at_turned, p.a.turned ? a : 0);
        place(p.stage_a, cast_a ? a : 0);
        place(p.stage_b, cast_b ? b : 0);
        place(p.at_a, uint64_t(a) * p.slots_a);
        place(p.at_b, uint64_t(b) * p.slots_b);
        return at <= arena;
    }

    // The time of `p`, its blocks chosen.
    inline Estimate estimate(const Product& p, const Card& card, const Rates& rates) {
        const double shares = p.split_x * p.split_y;
        const uint32_t cores = uint32_t(p.cells) * p.cell_x * p.cell_y;
        const uint32_t bands_m = p.cell_y / p.split_y, bands_n = p.cell_x / p.split_x;
        const double m = up(p.rows, bands_m), n = up(p.columns, bands_n);
        const double k = up(p.inner, p.split_x * p.split_y);
        const double turns = p.turns, chunks = turns * p.down * p.across * p.chunks;
        const double sub = p.sub_m * p.sub_n;
        const double products = m * n * k * turns, sums = m * n * turns;
        const double width = rates.phases[p.fidelity] * (sub < 2 ? 1.3 : sub < 4 ? 1.12 : 1);

        Estimate e;
        const double math = products * width, packs = sums * p.chunks * rates.pack;
        e.compute = std::max(math, packs) + chunks * rates.chunk + sums * rates.finish;
        if (p.a.turned) {
            e.compute += m * k * turns * p.across * rates.turn;
        }
        if (shares > 1) {
            e.compute += sums * rates.pack + turns * p.down * p.across * rates.hop * 2;
        }

        // An operand cast over a strip is read once a strip, else by every core.
        const bool cast_a = p.split_x == 1 && p.cell_x > 1;
        const bool cast_b = p.split_y == 1 && p.cell_y > 1;
        double strips = 0;
        for (uint32_t i = 0; i < p.cells; ++i) {
            strips += cast_a
                ? panel_runs(card, i % p.cells_x * p.cell_x, p.cell_x) * double(p.cell_y)
                : double(p.cell_x) * p.cell_y;
        }
        const double size_a = tile_bytes(p.a.type), size_b = tile_bytes(p.b.type);
        const double size_out = tile_bytes(p.out_type);
        const double tiles_a = m * k * turns * p.across, tiles_b = n * k * turns * p.down;
        const double times_b = cast_b ? double(p.cells) * p.cell_x : double(cores);
        const double out = double(p.runs) * p.rows * p.columns;
        e.dram = (
            tiles_a * strips * size_a + tiles_b * times_b * size_b + out * size_out
        ) / rates.dram;
        const double wide = cores / strips;
        const double mover_a = (
            tiles_a * (rates.issue / wide + (cast_a ? rates.cast * size_a / 2048 : 0))
        );
        const double mover_b = (
            tiles_b * (
                rates.issue / (cast_b ? p.cell_y : 1) +
                (cast_b ? rates.cast * size_b / 2048 : 0)
            ) +
            sums / shares * rates.issue + (shares > 1 ? sums * rates.cast * 2 : 0)
        );
        e.movers = std::max(mover_a, mover_b);

        // The first chunk is read before the first product, the last block written after.
        const double lead = 1.0 / std::max(1.0, chunks), tail = 1.0 / (turns * p.down * p.across);
        const double inputs = e.dram - out * size_out / rates.dram;
        e.cycles = (
            rates.start + std::max({e.compute, e.dram, e.movers}) + inputs * lead +
            0.5 * out * size_out / rates.dram * tail +
            (cast_a || cast_b ? rates.hop * 2 : 0)
        );
        return e;
    }

    // The largest subblock Dst's four fp32 tiles hold, for a block of m x n.
    inline void subblock(Product& p) {
        const uint32_t m = p.block_m, n = p.block_n;
        p.sub_m = m >= 2 && n >= 2 ? 2 : m >= 4 ? 4 : m;
        p.sub_n = m >= 2 && n >= 2 ? 2 : m >= 2 ? 1 : std::min(n, 4u);
    }

    // The best blocks for the cores of `p`; its cycles are 1e30 where none fit.
    inline Estimate best_blocks(Product& p, const Card& card, const Rates& rates) {
        const uint32_t m = up(p.rows, p.cell_y / p.split_y);
        const uint32_t n = up(p.columns, p.cell_x / p.split_x);
        const uint32_t k = up(p.inner, p.split_x * p.split_y);
        Product best = p;
        Estimate time;
        for (uint32_t down = 1; down <= m; down += up(down, 4)) {
            bool fitted = false;
            for (uint32_t across = 1; across <= n && !fitted; across += up(across, 4)) {
                if (up(m, down) > 255 || up(n, across) > 255) {
                    continue;
                }
                Product q = p;
                q.block_m = up(m, down);
                q.block_n = up(n, across);
                q.down = up(m, q.block_m);
                q.across = up(n, q.block_n);
                subblock(q);
                const bool alone = q.down * q.across * q.turns == 1;
                const uint32_t most = kMostTiles / std::max(q.block_m, q.block_n);
                for (const uint32_t inner : {k, 16u, 12u, 8u, 6u, 4u, 3u, 2u, 1u}) {
                    if (inner > k || inner > most || inner > 64) {
                        continue;
                    }
                    q.block_k = inner;
                    q.chunks = up(k, inner);
                    q.in_place = alone;
                    q.slots_a = q.slots_b = std::min<uint32_t>(2, chunks_of(q));
                    if (!lay_out(q, card.arena)) {
                        q.in_place = 1;
                        if (!lay_out(q, card.arena)) {
                            continue;
                        }
                    }
                    const Estimate now = estimate(q, card, rates);
                    fitted = fitted || inner >= std::min(k, 8u);
                    if (now.cycles < time.cycles) {
                        time = now;
                        best = q;
                    }
                }
            }
            if (fitted && down > 1 && time.cycles < 1e30) {
                break;
            }
        }
        p = best;
        return time;
    }

    // Fills the cores and blocks of `p`, whose whole is set, with the shortest form.
    inline Estimate choose(Product& p, const Card& card, const Rates& rates = {}) {
        const uint32_t high = card.cores / card.columns;
        Product best = p;
        Estimate time;
        for (uint32_t cell_x = 1; cell_x <= card.columns; ++cell_x) {
            for (uint32_t cell_y = 1; cell_y <= high; ++cell_y) {
                const uint32_t cells = std::min(
                    p.runs, card.columns / cell_x * (high / cell_y)
                );
                for (uint32_t split_x = 1; split_x <= cell_x; ++split_x) {
                    for (uint32_t split_y = 1; split_y <= cell_y; ++split_y) {
                        const uint32_t bands_n = cell_x / split_x;
                        const uint32_t bands_m = cell_y / split_y;
                        if (cell_x % split_x || cell_y % split_y || bands_n > p.columns ||
                            bands_m > p.rows || split_x * split_y > p.inner) {
                            continue;
                        }
                        // Bound: the products of the fullest core alone.
                        const double turns = up(p.runs, cells);
                        const double least = rates.start + rates.phases[p.fidelity] *
                            turns * up(p.rows, bands_m) * up(p.columns, bands_n) *
                            up(p.inner, split_x * split_y);
                        if (least >= time.cycles || turns > 65535) {
                            continue;
                        }
                        Product q = p;
                        q.grid_x = card.columns;
                        q.cells_x = card.columns / cell_x;
                        q.cells = cells;
                        q.cell_x = cell_x;
                        q.cell_y = cell_y;
                        q.split_x = split_x;
                        q.split_y = split_y;
                        q.turns = up(p.runs, cells);
                        const Estimate now = best_blocks(q, card, rates);
                        if (now.cycles < time.cycles) {
                            time = now;
                            best = q;
                        }
                    }
                }
            }
        }
        p = best;
        return time;
    }

    // The matrices of `view` as whole pages; false: its tiles are not the storage's.
    inline bool whole_pages(const View& view, Pages& pages) {
        const Store& store = view.store;
        const size_t rank = view.sizes.size();
        const int64_t width = store.width(), height = store.height();
        if (!store.tiles || rank - 2 > kBatchLoops || width == 0 || height == 0) {
            return false;
        }
        const int64_t plane = width * height, wide = up(width, 32);
        const int64_t matrix = wide * up(height, 32);
        int64_t down = view.strides[rank - 2], along = view.strides[rank - 1];
        int64_t rows = view.sizes[rank - 2], columns = view.sizes[rank - 1];
        const int64_t in = view.offset % plane;
        const int64_t row = in / width, column = in % width;
        // A dimension of size 1 has any stride: the one the other leaves.
        const bool turned = (columns > 1 && along == width && width > 1) ||
            (rows > 1 && down == 1 && width > 1) ||
            (columns > 1 && rows == 1 && along == width);
        if (turned) {
            std::swap(down, along);
            std::swap(rows, columns);
        }
        if ((rows > 1 && down != width) || (columns > 1 && along != 1) || row % 32 ||
            column % 32 || row + rows > height || column + columns > width) {
            return false;
        }
        pages = {};
        pages.address = store.address;
        pages.type = store.type;
        pages.turned = turned;
        pages.first = view.offset / plane * matrix + row / 32 * wide + column / 32;
        pages.row = turned ? 1 : wide;
        pages.column = turned ? wide : 1;
        pages.loops = rank - 2;
        for (size_t i = 0; i + 2 < rank; ++i) {
            if (view.sizes[i] > 1 && view.strides[i] % plane) {
                return false;
            }
            pages.sizes[i] = view.sizes[i];
            pages.steps[i] = view.sizes[i] > 1 ? view.strides[i] / plane * matrix : 0;
        }
        return true;
    }

    // A view as whole pages, copied to a storage of its own shape where it is not.
    inline Pages operand(View view, const Card& card, std::vector<Command>& commands) {
        Pages pages{};
        if (!whole_pages(view, pages)) {
            Store kept{0, view.store.type, true, view.sizes};
            kept.address = card.scratch(pages_of(kept), kPageItems << item_shift(kept.type));
            const View all = View::whole(kept);
            plan_move(view.sizes, view, all, card, commands);
            whole_pages(all, pages);
        }
        return pages;
    }

    // Drops the batch dimensions of size 1 and joins those that step on evenly.
    inline void join(Pages& pages) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < pages.loops; ++i) {
            const uint32_t size = pages.sizes[i];
            const int32_t step = pages.steps[i];
            if (size == 1) {
                continue;
            }
            if (n && pages.steps[n - 1] == step * static_cast<int32_t>(size)) {
                pages.sizes[n - 1] *= size;
                pages.steps[n - 1] = step;
            } else {
                pages.sizes[n] = size;
                pages.steps[n++] = step;
            }
        }
        pages.loops = n;
    }

    // out [.., m, n] = a [.., m, k] b [.., k, n] + bias [n], out a storage in tiles.
    // `fast`: bf16 operands in two phases of the matrix unit.
    inline Estimate plan_matmul(
        const View& a,
        const View& b,
        const View* bias,
        const Store& out,
        bool fast,
        const Card& card,
        std::vector<Command>& commands,
        const Rates& rates = {}
    ) {
        const size_t rank = out.shape.size();
        const int64_t m = out.shape[rank - 2], n = out.shape[rank - 1];
        const int64_t k = a.sizes.back();
        if (out.count() == 0) {
            return {};
        }
        if (k == 0) {
            throw std::invalid_argument(
                "matmul: the inner dimension is 0, so the result is the bias alone; "
                "fill or copy it instead of planning a product"
            );
        }
        // Each operand with the result's batch dimensions, one it lacks or has once
        // with step 0.
        const auto spread = [&](const View& view) {
            View all = view;
            all.sizes = out.shape;
            all.strides.assign(rank, 0);
            const size_t skip = rank - view.sizes.size();
            for (size_t i = skip; i < rank; ++i) {
                const bool matrix = i + 2 >= rank;
                all.strides[i] = view.sizes[i - skip] == 1 && !matrix
                    ? 0 : view.strides[i - skip];
                all.sizes[i] = matrix ? view.sizes[i - skip] : out.shape[i];
            }
            return all;
        };
        Product p{};
        const auto pages = [&](const View& view) {
            Pages made{};
            if (!whole_pages(spread(view), made)) {
                const Pages kept = operand(view, card, commands);
                Store store{kept.address, view.store.type, true, view.sizes};
                whole_pages(spread(View::whole(store)), made);
            }
            join(made);
            return made;
        };
        p.a = pages(a);
        p.b = pages(b);
        p.out = out.address;
        p.out_type = out.type;
        p.banks = card.banks;
        if (bias) {
            View line = *bias;
            line.sizes.insert(line.sizes.begin(), 1);
            line.strides.insert(line.strides.begin(), 0);
            Pages made = operand(line, card, commands);
            if (made.turned || made.first || made.column != 1) {
                View kept = line;
                kept.store = {0, bias->store.type, true, {1, n}};
                kept.store.address = card.scratch(
                    pages_of(kept.store), kPageItems << item_shift(kept.store.type)
                );
                plan_move(line.sizes, line, View::whole(kept.store), card, commands);
                made.address = kept.store.address;
            }
            p.bias = made.address;
            p.bias_type = made.type;
        }
        const bool wide = p.a.type == kFp32 || p.b.type == kFp32;
        p.fidelity = wide ? kVector : fast ? kHiFi2 : kHiFi4;
        p.rest = k % 32;
        p.matrix = up(m, 32);
        p.columns = up(n, 32);
        p.inner = up(k, 32);
        p.rows = p.matrix;
        p.runs = 1;
        for (size_t i = 0; i + 2 < rank; ++i) {
            p.runs *= out.shape[i];
        }
        if (p.b.loops == 0) {
            p.rows *= p.runs;
            p.runs = 1;
        }
        std::fill(std::begin(p.panels), std::end(p.panels), 0xFF);
        for (size_t i = 0; i < card.panels.size() && i < kPanels; ++i) {
            p.panels[i] = card.panels[i];
        }
        // Past the inner dimension's end one operand's elements are made zero.
        (p.b.type == kBfp8 || p.b.type == kBfp4 ? p.a : p.b).clear = p.rest != 0;

        const Estimate time = choose(p, card, rates);
        if (time.cycles >= 1e30) {
            throw std::runtime_error(
                "matmul: no block of the product fits the arena of " +
                std::to_string(card.arena) + " bytes; load the kernels with a larger one"
            );
        }
        Command command;
        command.kernel = Kernel::contract_product;
        // The cores are 0 .. cores - 1: whole grid rows but for the last cell's.
        const uint32_t last = p.cells - 1;
        command.cores = p.cells_x == 0 ? 1
            : (last / p.cells_x + 1) * p.cell_y * p.grid_x;
        if (p.cells <= p.cells_x) {
            command.cores = (p.cell_y - 1) * p.grid_x + p.cells * p.cell_x;
        }
        command.reads = {p.a.address, p.b.address};
        if (p.bias) {
            command.reads.push_back(p.bias);
        }
        command.writes = {p.out};
        command.exclusive = p.cell_x * p.cell_y > 1;
        command.block = bytes_of(p);
        commands.push_back(command);
        return time;
    }

}  // namespace nn::plan
