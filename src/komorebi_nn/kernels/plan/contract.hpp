// The plan of a product, which a matmul and a convolution of any dimensions both are:
// of the ways to share it among the cores in blocks that fit their L1, the shortest.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "../contract/product.h"
#include "move.hpp"
#include "source.hpp"

namespace nn::plan {

    // What the parts of a product cost, in the cores' clock cycles, as measured on a
    // Blackhole card (tests/kernels/contract_times.py measures them again).
    struct Rates {
        double phases[4] = {36, 54, 72, 3600};  // a tile product, by Fidelity
        double pack = 110;                      // a tile of sums into L1
        double finish = 150;                    // a tile of sums to its result
        double turn = 90;                       // a tile of a transposed in L1
        double chunk = 350;                     // the start of a chunk
        double cast = 34;                       // a bf16 tile's way over a NoC
        double issue = 70;                      // a page read or written by a mover
        double latency = 2000;                  // from a read's issue to its data
        double dram = 360;                      // bytes a cycle, all banks together
        double noc = 200;                       // of them, by one of the two NoCs
        double start = 9500;                    // a command, its first read and its end
        double exchange = 5000;                 // sums between a group's cores, a block
        double share = 230;                     // a tile of sums, from core to core
        double turns = 430;                     // from one maker's cast to the next's
        double copy = 45;                       // a run of rows copied in L1
        double beside_compute = 0.39, beside_dram = 0.7;  // of each, beside the others
        double beside_movers = 0.89;
        double few = 0.38;   // of a chunk's time: the first comes before any product
        double tail = 0.61;  // of a block's writes: the last one's come after them all
        double stall = 1.39;  // the same where a block's sums become its result in place
        double slots = 0.15;  // of a chunk's time, where a cast has two slots
    };

    struct Estimate {
        double cycles = 1e30;
        double compute = 0, dram = 0, movers = 0;  // the parts that run side by side
    };

    inline uint32_t up(uint64_t n, uint64_t of) {
        return static_cast<uint32_t>((n + of - 1) / of);
    }

    // The taps whose source rows a maker holds at a time.
    inline uint32_t held_taps(const Product& p) {
        return p.keeps_rows ? p.taps : p.block_t;
    }

    // Lays the blocks of `p` out in `arena` bytes; false: they do not fit.
    inline bool lay_out(Product& p, uint32_t arena, Copies* copies) {
        const uint32_t block = p.block_m * p.block_n;
        const uint32_t shares = p.split_x * p.split_y;
        const uint32_t a = p.block_m * p.block_t * p.block_c * tile_bytes(p.a.type);
        const uint32_t b = p.block_n * p.block_t * p.block_c * tile_bytes(p.b.type);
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
            place(p.at_out, uint64_t(up(block, shares)) * tile_bytes(p.out.type));
        }
        place(p.at_bias, p.biased ? p.block_n * tile_bytes(p.bias.type) : 0);
        place(p.at_came, shares > 1 ? uint64_t(up(block, shares)) * shares * 4096 : 0);
        const uint32_t inner = p.block_t * p.block_c;
        const bool wide = p.fidelity == kVector;
        place(
            p.at_turned,
            !wide
                ? (p.a.turned ? a : 0)
                : p.a.turned || p.a.type != kFp32
                    ? uint64_t(p.block_m) * inner * kSumBytes
                    : 0
        );
        place(
            p.at_turned_b,
            wide && !(p.b.turned && p.b.type == kFp32)
                ? uint64_t(p.block_n) * inner * kSumBytes
                : 0
        );
        place(p.stage_a, cast_a ? uint64_t(a) * p.lanes_a * p.stages_a : 0);
        place(p.stage_b, cast_b ? uint64_t(b) * p.lanes_b * p.stages_b : 0);
        if (p.gather) {
            const Copies::Need need = copies->need(p.block_m, p.block_t);
            p.raw_rows = copies->need(p.block_m, held_taps(p)).rows;
            p.table_pages = need.pages;
            place(p.at_table, uint64_t(need.pages) * kTablePage * p.lanes_a);
            place(p.at_zero, kZeroBytes * p.lanes_a);
            place(
                p.at_raw,
                uint64_t(p.raw_rows) * p.block_c * tile_bytes(p.a.type) * p.lanes_a
            );
        }
        place(p.at_a, uint64_t(a) * p.slots_a);
        place(p.at_b, uint64_t(b) * p.slots_b);
        return at <= arena;
    }

    // The cycles of the fullest core's compute, however its chunks are brought.
    inline double compute_of(const Product& p, const Rates& rates) {
        const double shares = p.split_x * p.split_y;
        const double m = up(p.rows, row_bands(p));
        const double n = up(p.columns, p.cell_x / p.split_x);
        const double c = up(p.channels, p.split_x * p.split_y), k = c * p.taps;
        const double blocks = double(p.turns) * p.down * p.across;
        const double chunks = blocks * p.groups * p.pieces;
        const double sub = p.sub_m * p.sub_n, sums = m * n * p.turns;
        const double products = m * n * k * p.turns;
        const double math = (
            products * rates.phases[p.fidelity] *
            (
                p.fidelity == kVector || sub > 3 ? 1 : sub < 2 ? 1.3 : 1.12
            )
        );
        const double packs = sums * p.groups * p.pieces * rates.pack;
        double cycles = (
            std::max(math, packs) + chunks * rates.chunk + sums * rates.finish
        );
        if (p.a.turned) {
            cycles += m * k * p.turns * p.across * rates.turn;
        }
        if (shares > 1) {
            cycles += sums * rates.pack + blocks * rates.exchange;
        }
        return cycles;
    }

    // Tiles of a and of b all cores together read from the DRAM: one cast over a strip
    // once a strip, else by each core that needs it.
    inline std::pair<double, double> reads_of(const Product& p) {
        const double k = double(p.channels) * p.taps;
        const double times_a = p.split_x == 1 ? 1 : p.cell_x / p.split_x;
        const double times_b = p.split_y == 1 ? 1 : p.cell_y / p.split_y;
        const double cells = p.runs == 1 ? p.cells : p.runs;
        return {
            k * p.runs * p.rows * p.across * times_a,
            k * cells * p.columns * p.down * times_b
        };
    }

    // What no way to bring the chunks of `p` is shorter than: compute, and the DRAM
    // without the rows a gather reads.
    inline double least_of(const Product& p, const Rates& rates) {
        const auto [a, b] = reads_of(p);
        const double out = double(p.runs) * p.rows * p.columns;
        const double dram = (
            (
                (p.gather ? 0 : a * tile_bytes(p.a.type)) + b * tile_bytes(p.b.type) +
                out * tile_bytes(p.out.type)
            ) /
            rates.dram
        );
        const double compute = compute_of(p, rates);
        return (
            rates.start +
            std::max(compute, rates.beside_compute * compute + rates.beside_dram * dram)
        );
    }

    // The time of `p`, its blocks chosen.
    inline Estimate estimate(
        const Product& p, const Card& card, const Rates& rates, Copies* copies
    ) {
        const double shares = p.split_x * p.split_y;
        const uint32_t cores = uint32_t(p.cells) * p.cell_x * p.cell_y;
        const uint32_t bands_m = row_bands(p), bands_n = p.cell_x / p.split_x;
        const double m = up(p.rows, bands_m), n = up(p.columns, bands_n);
        const double c = up(p.channels, p.split_x * p.split_y), k = c * p.taps;
        const double blocks = double(p.turns) * p.down * p.across;
        const double chunks = blocks * p.groups * p.pieces;
        const double sums = m * n * p.turns;
        Estimate e;
        e.compute = compute_of(p, rates);

        // An operand cast over a strip is read once a strip, else by every core.
        const bool cast_a = p.split_x == 1 && p.cell_x > 1;
        const bool cast_b = p.split_y == 1 && p.cell_y > 1;
        const double strips = cores / (cast_a ? double(p.cell_x) : 1);
        const double size_a = tile_bytes(p.a.type), size_b = tile_bytes(p.b.type);
        const double size_out = tile_bytes(p.out.type);
        const double tiles_a = m * k * p.turns * p.across;  // a strip's, or a core's
        const double tiles_b = n * k * p.turns * p.down;
        // Tiles of a read: the source rows of a chunk's taps once, whole tiles as they
        // are.
        const double read = (
            p.gather
                ? copies->need(p.block_m, held_taps(p)).read * p.down * c * p.turns *
                    p.across
                : tiles_a
        );
        const auto [whole_a, whole_b] = reads_of(p);
        const double bytes_a = (p.gather ? read * strips : whole_a) * size_a;
        const double bytes_b = whole_b * size_b;
        const double out = double(p.runs) * p.rows * p.columns;
        e.dram = (bytes_a + bytes_b + out * size_out) / rates.dram;

        // A strip's cores, and a core's movers where both make chunks, read and make
        // side by side; what a mover has to do, the busier of the two sets the time.
        const double make = p.gather ? 2 * copies->runs() * rates.copy : 0;
        const double cast_1 = cast_a ? rates.cast * size_a / 2048 : 0;
        const double cast_2 = cast_b ? rates.cast * size_b / 2048 : 0;
        const double first_a = p.block_m * p.block_t * p.block_c;
        const double first_b = p.block_n * p.block_t * p.block_c;
        const auto page = [&](double tiles, bool cast, uint32_t slots) {
            return std::max(rates.issue, rates.latency / (tiles * (cast ? 1 : slots)));
        };
        const double page_a = (
            p.gather ? 4 * rates.issue : page(first_a, cast_a, p.slots_a)
        );
        const double page_b = page(first_b, cast_b, p.slots_b);
        const double strip_a = cast_a ? p.cell_x : 1, strip_b = cast_b ? p.cell_y : 1;
        const double work_a = (
            (read * page_a + tiles_a * (make + cast_1)) /
            std::min(strip_a * p.lanes_a, chunks)
        );
        const double work_b = (
            tiles_b * (page_b + cast_2) / std::min(strip_b * p.lanes_b, chunks)
        );
        const double results = (
            sums / shares * rates.issue + (shares > 1 ? sums * rates.cast * 2 : 0)
        );
        const double mover_a = work_a + (p.lanes_b > 1 ? work_b : 0);
        const double mover_b = work_b + (p.lanes_a > 1 ? work_a : 0) + results;
        // A NoC brings less than the DRAM gives; lane 0 of a and lane 1 of b are on
        // one.
        const double noc_0 = bytes_a / p.lanes_a + (p.lanes_b > 1 ? bytes_b / 2 : 0);
        const double noc_1 = bytes_b / p.lanes_b + (p.lanes_a > 1 ? bytes_a / 2 : 0);
        e.dram = std::max(e.dram, std::max(noc_0, noc_1) / rates.noc);
        e.movers = std::max({mover_a, mover_b, tiles_a * cast_1, tiles_b * cast_2});

        // A strip's chunks are cast one after another, once for each panel it lies in.
        uint32_t parts = 1;
        for (uint32_t cell = 0; cast_a && cell < p.cells_x; ++cell) {
            const uint32_t first = cell * p.cell_x, end = first + p.cell_x;
            parts = std::max<uint32_t>(
                parts,
                1 +
                    std::count_if(
                        card.panels.begin(), card.panels.end(), [&](uint32_t x) {
                            return x > first && x < end;
                        }
                    )
            );
        }
        const double casts = (
            (cast_a ? tiles_a * parts * cast_1 + chunks * rates.turns : 0) +
            (cast_b ? tiles_b * cast_2 + chunks * rates.turns : 0)
        );
        const uint32_t slots = (
            std::min(cast_a ? p.slots_a : kMostSlots, cast_b ? p.slots_b : kMostSlots)
        );
        const double chunk = (e.compute + e.dram + e.movers) / chunks;
        const double block = out * size_out / rates.dram / blocks;
        const double mixed = (
            rates.beside_compute * e.compute + rates.beside_dram * e.dram +
            rates.beside_movers * e.movers + casts +
            (shares > 1 ? sums * rates.share : 0) + rates.few * chunk
        );
        e.cycles = (
            rates.start + std::max(e.compute, mixed) + rates.tail * block +
            (p.in_place ? rates.stall * block * (blocks - 1) : 0) +
            (
                slots < 3        ? rates.slots : slots == 3 ? 0.4 * rates.slots : 0
            ) *
                chunk
        );
        return e;
    }

    // The largest subblock Dst's four fp32 tiles hold, for a block of m x n.
    inline void subblock(Product& p) {
        const uint32_t m = p.block_m, n = p.block_n;
        p.sub_m = m >= 2 && n >= 2 ? 2 : m >= 4 ? 4 : m;
        p.sub_n = m >= 2 && n >= 2 ? 2 : m >= 2 ? 1 : std::min(n, 4u);
    }

    // The sizes of a chunk worth trying: all taps of some channel tiles, or some taps
    // of one.
    inline std::vector<std::pair<uint32_t, uint32_t>> chunk_sizes(
        uint32_t taps, uint32_t channels
    ) {
        std::vector<std::pair<uint32_t, uint32_t>> sizes;
        uint32_t last = 0;
        for (const uint32_t inner : {32u, 24u, 16u, 12u, 8u, 6u, 4u, 3u, 2u, 1u}) {
            const uint32_t c = std::min(channels, inner / taps);
            if (c != 0 && c != last) {
                sizes.push_back({taps, c});
                last = c;
            }
        }
        for (uint32_t parts = 1; taps > 1 && parts <= taps; parts += up(parts, 3)) {
            if (parts > 1 || last == 0) {
                sizes.push_back({up(taps, parts), 1});
            }
        }
        return sizes;
    }

    // The shortest way to bring the operands of `p` that fits: slots, and which movers
    // make the chunks. An operand of one core alone has several chunks under way.
    inline Estimate bring(
        Product& p, const Card& card, const Rates& rates, Copies* copies
    ) {
        const bool cast_a = p.split_x == 1 && p.cell_x > 1;
        const uint32_t chunks = chunks_of(p);
        Product best = p;
        Estimate time;
        p.ahead = 2;
        const bool one = blocks_of(p) == 1;  // its sums become the result with no wait
        const auto consider = [&](bool in_place) {
            p.in_place = in_place;
            if (!lay_out(p, kArenaBytes, copies)) {
                return false;
            }
            const Estimate now = estimate(p, card, rates, copies);
            if (now.cycles < time.cycles) {
                time = now;
                best = p;
            }
            return true;
        };
        for (uint32_t lanes = 1; lanes < 4; ++lanes) {
            p.lanes_a = lanes == 2 ? 2 : 1;
            p.lanes_b = lanes == 3 ? 2 : 1;
            if (lanes > 1 && chunks == 1) {
                break;
            }
            p.keeps_rows = p.gather && !cast_a && p.lanes_a == 1 && p.pieces > 1;
            bool in_sums = false;  // the result in the sums' place was weighed
            for (const uint32_t slots : {4u, 3u, 2u, 1u}) {  // 1: two slots and one
                                                             // stage
                const uint32_t held = std::max(slots, 2u);
                const uint32_t made = p.gather ? p.lanes_a + 1u : held;
                p.slots_a = std::min(cast_a ? held : made, chunks);
                p.slots_b = std::min(held, chunks);
                p.stages_a = slots > 1 && chunks > p.cell_x * p.lanes_a ? 2 : 1;
                p.stages_b = 1;
                in_sums = in_sums || consider(true);
                if (one ? in_sums : consider(false)) {
                    break;
                }
            }
        }
        p = best;
        return time;
    }

    // Whether some way to bring the chunks of `p` can fit: the smallest is tried.
    inline bool can_fit(Product p, Copies* copies) {
        if (uint64_t(p.block_m) * p.block_n * kSumBytes > kArenaBytes) {
            return false;
        }
        const uint32_t chunks = chunks_of(p);
        p.slots_a = p.slots_b = std::min(2u, chunks);
        p.lanes_a = p.lanes_b = p.stages_a = p.stages_b = p.in_place = 1;
        p.keeps_rows = 0;
        return lay_out(p, kArenaBytes, copies);
    }

    // The best blocks for the cores of `p`; its cycles are 1e30 where none take less
    // than `most`.
    inline Estimate best_blocks(
        Product& p, const Card& card, const Rates& rates, Copies* copies, double most
    ) {
        const uint32_t m = up(p.rows, row_bands(p));
        const uint32_t n = up(p.columns, p.cell_x / p.split_x);
        const uint32_t c = up(p.channels, p.split_x * p.split_y);
        const auto sizes = chunk_sizes(p.taps, c);
        Product best = p;
        Estimate time;
        time.cycles = most;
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
                for (const auto& [taps, channels] : sizes) {
                    q.block_t = taps;
                    q.block_c = channels;
                    q.pieces = up(p.taps, taps);
                    q.groups = up(c, channels);
                    q.in_place = blocks_of(q) == 1;
                    if (std::max(q.block_m, q.block_n) * taps * channels > kMostTiles) {
                        continue;
                    }
                    // One that ends the search if it fits is brought even if it is
                    // slow.
                    const bool ends = (
                        !fitted && taps * channels >= std::min(c * p.taps, 8u)
                    );
                    if (
                        (!ends && least_of(q, rates) >= time.cycles) ||
                        !can_fit(q, copies)
                    ) {
                        continue;
                    }
                    const Estimate now = bring(q, card, rates, copies);
                    fitted = fitted || (ends && now.cycles < 1e30);
                    if (now.cycles < time.cycles) {
                        time = now;
                        best = q;
                    }
                }
            }
            if (fitted && down > 1) {
                break;
            }
        }
        if (time.cycles >= most) {
            time.cycles = 1e30;
        }
        p = best;
        return time;
    }

    // Fills the cores and blocks of `p`, whose whole is set, with the shortest form.
    inline Estimate choose(
        Product& p, const Card& card, const Rates& rates, Copies* copies
    ) {
        const uint32_t high = card.cores / card.columns;
        Product best = p;
        Estimate time;
        for (uint32_t cell_x = card.columns; cell_x > 0; --cell_x) {
            for (uint32_t cell_y = high; cell_y > 0; --cell_y) {
                const uint32_t most = card.columns / cell_x * (high / cell_y);
                const uint32_t cells = std::min(p.runs == 1 ? p.rows : p.runs, most);
                for (uint32_t split_x = 1; split_x <= cell_x; ++split_x) {
                    for (uint32_t split_y = 1; split_y <= cell_y; ++split_y) {
                        const uint32_t bands_n = cell_x / split_x;
                        const uint32_t bands_m = (
                            cell_y / split_y * (p.runs == 1 ? cells : 1)
                        );
                        if (
                            cell_x % split_x || cell_y % split_y ||
                            bands_n > p.columns || bands_m > p.rows ||
                            split_x * split_y > p.channels
                        ) {
                            continue;
                        }
                        // Bound: the products of the fullest core alone.
                        const double turns = up(p.runs, cells);
                        const double least = (
                            rates.start +
                            rates.phases[p.fidelity] * turns * up(p.rows, bands_m) *
                                up(p.columns, bands_n) *
                                up(p.channels, split_x * split_y) * p.taps
                        );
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
                        const Estimate now = (
                            best_blocks(q, card, rates, copies, time.cycles)
                        );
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
        // Rows go on in the next matrix where they fill their tiles.
        const auto within = [&](int64_t end) {
            return height % 32 == 0 || end <= height;
        };
        // A dimension of size 1 has any stride: the other says how the tiles lie.
        const bool plain = (rows == 1 || down == width) && (columns == 1 || along == 1);
        const bool turned = (
            !plain && (rows == 1 || down == 1) && (columns == 1 || along == width)
        );
        if (turned) {
            std::swap(rows, columns);
        }
        if (
            (!plain && !turned) || row % 32 || column % 32 || !within(row + rows) ||
            column + columns > width
        ) {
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
            int64_t step = view.sizes[i] > 1 ? view.strides[i] : 0;
            pages.sizes[i] = view.sizes[i];
            if (step % plane == 0) {
                pages.steps[i] = step / plane * matrix;
                continue;
            }
            // A step inside a matrix, by whole tiles: a slice of its columns or rows.
            const int64_t reach = step * (view.sizes[i] - 1);
            if (step % 32 == 0 && step > 0 && column + columns + reach <= width) {
                pages.steps[i] = step / 32;
            } else if (
                step % (32 * width) == 0 && step > 0 &&
                within(row + rows + reach / width)
            ) {
                pages.steps[i] = step / (32 * width) * wide;
            } else {
                return false;
            }
        }
        return true;
    }

    // A storage of `sizes` in tiles that holds a view's elements, by a copy of its own.
    inline Store kept(
        const View& view, const Card& card, std::vector<Command>& commands
    ) {
        Store store{0, view.store.type, true, view.sizes};
        store.address = (
            card.scratch(pages_of(store), kPageItems << item_shift(store.type))
        );
        plan_move(view.sizes, view, View::whole(store), card, commands);
        return store;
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

    // The storage's row a step of `stride` elements moves by, a matrix's padding rows
    // counted; false: it is not whole rows, or leaves its matrix part of the way.
    inline bool row_step(
        const Store& store, int64_t stride, int64_t reach, int64_t& step
    ) {
        const int64_t width = store.width(), plane = width * store.height();
        if (stride % plane == 0) {
            step = stride / plane * up(store.height(), 32) * 32;
            return stride >= 0;
        }
        step = stride / width;
        return stride > 0 && stride % width == 0 && reach * step < store.height();
    }

    // Where a view's rows begin and each axis' step, in rows of the storage; false: the
    // movers cannot gather it, its columns are not whole tiles of a tiled storage.
    inline bool source_rows(
        const View& view,
        const std::vector<int64_t>& strides,
        int64_t columns,
        RowSource& source,
        Pages& pages
    ) {
        const Store& store = view.store;
        const int64_t width = store.width(), height = store.height();
        if (!store.tiles || store.count() == 0) {
            return false;
        }
        const int64_t plane = width * height, in = view.offset % plane;
        const int64_t padded = int64_t(up(height, 32)) * 32;
        int64_t row = in / width;
        if (in % width % 32 || in % width + columns > width) {
            return false;
        }
        int64_t last = row;
        for (size_t d = 0; d < source.axes.size(); ++d) {
            RowAxis& axis = source.axes[d];
            if (axis.extent == 1) {
                axis.step = 0;
                continue;
            }
            if (!row_step(store, strides[d], axis.extent - 1, axis.step)) {
                return false;
            }
            if (strides[d] % plane) {
                last += axis.step * (axis.extent - 1);
            }
        }
        if (last >= height) {
            return false;
        }
        source.first = view.offset / plane * padded + row;
        pages = {};
        pages.address = store.address;
        pages.type = store.type;
        pages.first = in % width / 32;
        pages.row = up(width, 32);
        pages.column = 1;
        return true;
    }

    // Whether each tile of the output reads one whole tile of the storage; `pages` then
    // steps over them, `matrix` tile rows of the output at a time.
    inline bool whole_rows(const RowSource& source, Pages& pages, uint32_t& matrix) {
        const RowAxis& inner = source.axes.back();
        const size_t outer = source.axes.size() - 1;
        if (
            source.matrix != 0 || source.taps() != 1 || !inner.plain() ||
            source.first % 32 || (inner.step != 1 && inner.extent != 1) ||
            outer > kBatchLoops || (outer != 0 && inner.room % 32)
        ) {
            return false;
        }
        Pages all = pages;
        all.first += source.first / 32 * pages.row;
        all.loops = outer;
        for (size_t d = 0; d < outer; ++d) {
            const RowAxis& axis = source.axes[d];
            const int64_t step = axis.stride * axis.step;
            if (
                axis.before != 0 || step % 32 ||
                (axis.size - 1) * axis.stride >= axis.extent
            ) {
                return false;
            }
            all.sizes[d] = axis.size;
            all.steps[d] = step / 32 * pages.row;
        }
        pages = all;
        matrix = up(inner.room, 32);
        return true;
    }

    // The products one card has planned, by all but their addresses: cores, blocks, and
    // the table of copies, which stays in the card's memory.
    class Products {
    public:
        // Keeps a table's words, whole pages of kTablePage bytes, in the card's memory
        // while this lives; returns their bank address.
        using Keep = std::function<uint32_t(const std::vector<uint32_t>& words)>;

        struct Made {
            Product product;
            Estimate time;
        };

        explicit Products(Keep keep) : keep_(std::move(keep)) {
        }

        size_t count() const {
            return made_.size();
        }

        void clear() {
            made_.clear();
        }

        // The plan of `p`, whose addresses are 0, for `source` where it is not null.
        const Made& of(Product p, const RowSource* source, const Card& card) {
            std::vector<uint8_t> key = bytes_of(p);
            if (source) {
                const auto add = [&](int64_t value) {
                    const auto* from = reinterpret_cast<const uint8_t*>(&value);
                    key.insert(key.end(), from, from + sizeof(value));
                };
                add(source->first);
                add(source->matrix);
                for (const RowAxis& x : source->axes) {
                    for (
                        const int64_t value :
                        {
                            x.size,
                            x.room,
                            x.taps,
                            x.stride,
                            x.dilation,
                            x.before,
                            x.extent,
                            x.step
                        }
                    ) {
                        add(value);
                    }
                }
            }
            const auto found = made_.find(key);
            if (found != made_.end()) {
                return found->second;
            }
            std::unique_ptr<Copies> copies;
            if (source) {
                copies = std::make_unique<Copies>(*source);
            }
            const Estimate time = choose(p, card, {}, copies.get());
            if (time.cycles >= 1e30) {
                throw std::runtime_error(
                    "product: no block of it fits the arena of " +
                    std::to_string(kArenaBytes) +
                    " bytes; make kArenaBytes (common/nn_abi.h) larger"
                );
            }
            if (source) {
                p.table = keep_(copies->table(p));
            }
            return made_.emplace(std::move(key), Made{p, time}).first->second;
        }

    private:
        Keep keep_;
        std::map<std::vector<uint8_t>, Made> made_;
    };

    // Finishes the plan of `p`, whose operands, sizes and result are set: a's rows are
    // those of `source`, or whole pages already where it is null.
    inline Estimate plan_product(
        Product& p,
        RowSource* source,
        Fidelity fidelity,
        const Card& card,
        Products& products,
        std::vector<Command>& commands
    ) {
        p.gather = 0;
        if (source) {
            source->join();
            p.gather = p.runs != 1 || !whole_rows(*source, p.a, p.matrix);
        }
        const bool wide = p.a.type == kFp32 || p.b.type == kFp32;
        p.fidelity = wide ? kVector : fidelity;
        p.each = p.each == 0 ? p.channels : p.each;
        // Past the channels' end one operand's elements are made zero; compute does it
        // to both on the vector unit.
        const bool packed = p.b.type == kBfp8 || p.b.type == kBfp4;
        (packed && !p.gather ? p.a : p.b).clear = p.rest != 0 && !wide;
        std::fill(std::begin(p.panels), std::end(p.panels), 0xFF);
        for (size_t i = 0; i < card.panels.size() && i < kPanels; ++i) {
            p.panels[i] = card.panels[i];
        }
        Pages* const parts[] = {&p.a, &p.b, &p.out, &p.bias};
        uint32_t addresses[4];
        for (int i = 0; i < 4; ++i) {
            addresses[i] = std::exchange(parts[i]->address, 0);
        }
        const Products::Made& made = products.of(p, p.gather ? source : nullptr, card);
        p = made.product;
        for (int i = 0; i < 4; ++i) {
            parts[i]->address = addresses[i];
        }
        Command command;
        command.kernel = Kernel::contract_product;
        // Cores 0 .. cores - 1 of the grid's rows; those outside every cell do nothing.
        const uint32_t row = (p.cells - 1) / p.cells_x;
        const uint32_t last = p.cells - row * p.cells_x;
        const uint32_t end = (
            row != 0 && last < p.cells_x && p.cell_y == 1
                ? last * p.cell_x
                : std::min<uint32_t>(p.cells, p.cells_x) * p.cell_x
        );
        command.cores = ((row + 1) * p.cell_y - 1) * p.grid_x + end;
        command.reads = {p.a.address, p.b.address};
        if (p.biased) {
            command.reads.push_back(p.bias.address);
        }
        command.writes = {p.out.address};
        command.exclusive = p.cell_x * p.cell_y > 1;
        if (p.gather) {
            command.reads.push_back(p.table);
        }
        command.block = bytes_of(p);
        commands.push_back(command);
        return made.time;
    }

    // Sets the bias of the p.runs products, or of all where they are one run.
    inline void set_bias(
        Product& p,
        const View& bias,
        int64_t runs,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const int64_t each = bias.sizes[0] / runs, step = bias.strides[0];
        p.bias = {};
        if (
            !bias.store.tiles && (step == 1 || bias.sizes[0] == 1) &&
            bias.offset % 32 == 0 && (runs == 1 || each % 32 == 0)
        ) {
            p.biased = kBiasLine;
            p.bias.address = bias.store.address;
            p.bias.type = bias.store.type;
            p.bias.first = bias.offset / 32;
            p.bias.column = p.bias.loops = 1;
            p.bias.sizes[0] = runs;
            p.bias.steps[0] = each / 32;
            return;
        }
        p.biased = kBiasTiles;
        const View lines{
            bias.store, {runs, 1, each}, {each * step, 0, step}, bias.offset
        };
        if (!whole_pages(lines, p.bias) || p.bias.turned) {
            whole_pages(View::whole(kept(lines, card, commands)), p.bias);
        }
        join(p.bias);
    }

    // Plans a product whose result is written to `out`: into tiles, which are moved
    // where `out` lies in dense rows (a tensor of one row does).
    template <typename Plan>
    inline Estimate into_tiles(
        const Store& out, const Card& card, std::vector<Command>& commands, Plan plan
    ) {
        if (out.tiles) {
            return plan(out);
        }
        Store tiles = out;
        tiles.tiles = true;
        tiles.address = (
            card.scratch(pages_of(tiles), kPageItems << item_shift(tiles.type))
        );
        const Estimate time = plan(tiles);
        plan_move(out.shape, View::whole(tiles), View::whole(out), card, commands);
        return time;
    }

    // out [m, n] = the sum over t of a [t, m, k] b [t, k, n], + bias [n], out in tiles:
    // one product, whose channels are those of all matrices.
    inline Estimate plan_summed(
        const View& a,
        const View& b,
        const View* bias,
        const Store& out,
        Fidelity fidelity,
        const Card& card,
        Products& products,
        std::vector<Command>& commands
    ) {
        Product p{};
        const int64_t k = a.sizes[2];
        p.each = up(k, 32);
        // [t, k, lines] with the tile rows of all matrices evenly apart
        const auto pages_of = [&](const View& view, Pages& pages) {
            const auto even = [&] {
                return pages.steps[0] == int64_t(p.each) * pages.row;
            };
            if (!whole_pages(view, pages) || !even()) {
                whole_pages(View::whole(kept(view, card, commands)), pages);
            }
            pages.loops = 0;
        };
        View turned = a;
        std::swap(turned.sizes[1], turned.sizes[2]);
        std::swap(turned.strides[1], turned.strides[2]);
        pages_of(turned, p.a);
        std::swap(p.a.row, p.a.column);
        p.a.turned = !p.a.turned;
        pages_of(b, p.b);
        p.taps = 1;
        p.rest = k % 32;
        p.matrix = p.rows = up(a.sizes[1], 32);
        p.columns = up(b.sizes[2], 32);
        p.channels = a.sizes[0] * p.each;
        p.runs = 1;
        whole_pages(View::whole(out), p.out);
        p.out.loops = 1;
        p.out.sizes[0] = 1;
        p.out.steps[0] = p.rows * p.columns;
        if (bias) {
            set_bias(p, *bias, 1, card, commands);
        }
        return plan_product(p, nullptr, fidelity, card, products, commands);
    }

    // out [.., m, n] = a [.., m, k] b [.., k, n] + bias [n], out in tiles; one matrix
    // of several of a and b: their sum. `fidelity`: the phases where none is fp32.
    inline Estimate plan_matmul(
        View a,
        View b,
        const View* bias,
        const Store& out,
        Fidelity fidelity,
        const Card& card,
        Products& products,
        std::vector<Command>& commands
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
        if (a.sizes.size() > rank) {
            return plan_summed(a, b, bias, out, fidelity, card, products, commands);
        }
        // The operand with the result's batch dimensions: one it lacks, or has once,
        // steps by 0.
        const auto spread = [&](const View& view) {
            View all = view;
            all.sizes = out.shape;
            all.strides.assign(rank, 0);
            const size_t skip = rank - view.sizes.size();
            for (size_t i = skip; i < rank; ++i) {
                const bool batch = i + 2 < rank;
                const bool once = batch && view.sizes[i - skip] == 1;
                all.strides[i] = once ? 0 : view.strides[i - skip];
                all.sizes[i] = batch ? out.shape[i] : view.sizes[i - skip];
            }
            return all;
        };
        Product p{};
        if (!whole_pages(spread(b), p.b)) {
            whole_pages(spread(View::whole(kept(b, card, commands))), p.b);
        }
        join(p.b);
        if (p.b.loops == 1 && p.b.steps[0] == 0) {
            p.b.loops = 0;  // one b for all batches
        }
        p.taps = 1;
        p.rest = k % 32;
        p.matrix = up(m, 32);
        p.columns = up(n, 32);
        p.channels = up(k, 32);
        p.rows = p.matrix;
        p.runs = 1;
        for (size_t i = 0; i + 2 < rank; ++i) {
            p.runs *= out.shape[i];
        }
        if (p.b.loops == 0) {
            p.rows *= p.runs;
            p.runs = 1;
        }
        // a as whole pages; else as rows to gather, where b has no batches; else a
        // copy.
        RowSource source;
        bool rows = false;
        if (!whole_pages(spread(a), p.a)) {
            const View all = spread(a);
            if (p.runs == 1 && (k == 1 || all.strides[rank - 1] == 1)) {
                for (size_t i = 0; i + 1 < rank; ++i) {
                    const int64_t size = all.strides[i] == 0 ? 1 : all.sizes[i];
                    RowAxis axis;
                    axis.size = axis.room = axis.extent = all.sizes[i];
                    axis.stride = size == 1 && all.sizes[i] > 1 ? 0 : 1;
                    axis.extent = size;
                    if (i + 2 == rank) {
                        axis.room = int64_t(p.matrix) * 32;
                    }
                    source.axes.push_back(axis);
                }
                rows = source_rows(
                    all, {all.strides.begin(), all.strides.end() - 1}, k, source, p.a
                );
            }
            if (!rows) {
                whole_pages(spread(View::whole(kept(a, card, commands))), p.a);
            }
        }
        if (!rows) {
            join(p.a);
        }
        whole_pages(View::whole(out), p.out);
        p.out.loops = 1;  // the batches lie one after the other
        p.out.sizes[0] = p.runs;
        p.out.steps[0] = p.rows * p.columns;
        if (bias) {
            set_bias(p, *bias, 1, card, commands);
        }
        return (
            plan_product(
                p, rows ? &source : nullptr, fidelity, card, products, commands
            )
        );
    }

    // The window of a convolution, one value for each spatial dimension.
    struct Window {
        std::vector<int64_t> stride, before, dilation;
    };

    // out [N, O, ..] of x [N, C, ..], w [O, C / groups, ..] and bias [O]; out,
    // in tiles, holds [N, .., O], or its pixels and O.
    inline Estimate plan_conv(
        const View& x,
        const View& w,
        const View* bias,
        const Window& window,
        const std::vector<int64_t>& sizes,
        const Store& out,
        Fidelity fidelity,
        const Card& card,
        Products& products,
        std::vector<Command>& commands
    ) {
        const size_t rank = x.sizes.size(), spatial = rank - 2;
        const int64_t outputs = w.sizes[0], each = w.sizes[1];
        const int64_t groups = x.sizes[1] / each, wide = outputs / groups;
        if (out.count() == 0) {
            return {};
        }
        Product p{};
        // w as [group, taps, channels, outputs].
        View weights{w.store, {groups}, {w.strides[0] * wide}, w.offset};
        int64_t taps = 1;
        for (size_t d = 0; d < spatial; ++d) {
            weights.sizes.push_back(w.sizes[2 + d]);
            weights.strides.push_back(w.strides[2 + d]);
            taps *= w.sizes[2 + d];
        }
        weights.sizes.insert(weights.sizes.end(), {each, wide});
        weights.strides.insert(weights.strides.end(), {w.strides[1], w.strides[0]});
        const auto weight_pages = [&](const View& view) {
            Pages found{};
            if (!whole_pages(view, found)) {
                return false;
            }
            const int32_t group = found.steps[0];
            found.sizes[0] = 1;
            join(found);
            if (found.loops > 1) {
                return false;
            }
            p.b = found;
            p.b.tap = found.loops == 1 ? found.steps[0] : 0;
            p.b.loops = 1;
            p.b.sizes[0] = groups;
            p.b.steps[0] = group;
            return true;
        };
        if (!weight_pages(weights)) {
            weight_pages(View::whole(kept(weights, card, commands)));
        }

        p.taps = taps;
        p.rest = each % 32;
        p.channels = up(each, 32);
        p.columns = up(wide, 32);
        p.runs = groups;

        // Each batch and spatial dimension is an axis of the rows.
        const auto rows_of = [&](const View& view, int64_t held, RowSource& source) {
            source.axes.clear();
            std::vector<int64_t> strides;
            for (size_t d = 0; d < rank; ++d) {
                if (d == 1) {
                    continue;
                }
                RowAxis axis;
                axis.size = axis.room = sizes[d];
                axis.extent = view.sizes[d];
                if (d > 1) {
                    axis.taps = w.sizes[d];
                    axis.stride = window.stride[d - 2];
                    axis.dilation = window.dilation[d - 2];
                    axis.before = window.before[d - 2];
                }
                source.axes.push_back(axis);
                strides.push_back(view.strides[d]);
            }
            source.matrix = out.height();
            return source_rows(view, strides, held, source, p.a);
        };
        RowSource source;
        const bool even = groups == 1 || each % 32 == 0;
        if (
            !even || (x.sizes[1] > 1 && x.strides[1] != 1) ||
            !rows_of(x, x.sizes[1], source)
        ) {
            // A copy of x channels last, each group's channels a matrix of their own.
            int64_t pixels = x.sizes[0];
            for (size_t d = 2; d < rank; ++d) {
                pixels *= x.sizes[d];
            }
            Store store{0, x.store.type, true, {groups, pixels, each}};
            store.address = (
                card.scratch(pages_of(store), kPageItems << item_shift(store.type))
            );
            View from{x.store, {groups}, {x.strides[1] * each}, x.offset};
            View to{store, {groups}, {pixels * each}, 0};
            View last = x;  // the copy's first group, seen as x is
            last.store = store;
            last.offset = 0;
            last.strides[1] = 1;
            int64_t step = pixels * each;
            for (size_t d = 0; d < rank; ++d) {
                if (d == 1) {
                    continue;
                }
                step /= x.sizes[d];
                from.sizes.push_back(x.sizes[d]);
                from.strides.push_back(x.strides[d]);
                to.strides.push_back(step);
                last.strides[d] = step;
            }
            from.sizes.push_back(each);
            from.strides.push_back(x.strides[1]);
            to.sizes = from.sizes;
            to.strides.push_back(1);
            plan_move(from.sizes, from, to, card, commands);
            if (!rows_of(last, each, source)) {
                throw std::logic_error("conv: the copy of x is not in rows");
            }
            p.a.steps[0] = up(pixels, 32) * up(each, 32);
        } else {
            p.a.steps[0] = each / 32;
        }
        p.a.sizes[0] = groups;
        p.a.loops = groups > 1;
        const int64_t rows = source.rows();
        p.rows = p.matrix = up(rows, 32);

        // The result, or a storage with each group's outputs a matrix of their own.
        const bool aside = groups > 1 && wide % 32;
        Store result = out;
        if (aside) {
            result = {0, out.type, true, {groups, rows, wide}};
            result.address = (
                card.scratch(pages_of(result), kPageItems << item_shift(out.type))
            );
        }
        p.out = {};
        p.out.address = result.address;
        p.out.type = out.type;
        p.out.row = up(result.width(), 32);
        p.out.column = 1;
        p.out.loops = 1;
        p.out.sizes[0] = groups;
        p.out.steps[0] = aside ? int64_t(p.rows) * p.columns : wide / 32;
        if (bias) {
            set_bias(p, *bias, groups, card, commands);
        }
        const int64_t inside = out.height(), line = int64_t(up(inside, 32)) * 32;
        const int64_t matrices = out.count() / (inside * outputs);
        const Estimate time = (
            plan_product(p, &source, fidelity, card, products, commands)
        );
        if (aside) {
            const View from{
                result,
                {matrices, inside, groups, wide},
                {line * wide, wide, rows * wide, 1},
                0
            };
            const View to{
                out,  // padding rows are no elements of a pitched storage
                from.sizes,
                {inside * outputs, outputs, wide, 1},
                0
            };
            plan_move(from.sizes, from, to, card, commands);
        }
        return time;
    }

}  // namespace nn::plan
