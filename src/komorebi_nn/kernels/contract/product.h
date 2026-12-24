// The words of a product, out = a b + bias in tiles, as its planner fills them
// (plan/contract.hpp), and what each core makes of them: its rows, columns, share of
// the inner dimension and the cores it shares an operand with. Plain data.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    constexpr uint32_t kBatchLoops = 6;
    constexpr uint32_t kPanels = 4;
    constexpr uint32_t kMostSlots = 8;    // blocks of an operand in L1
    constexpr uint32_t kMostTiles = 240;  // of a block: the reads a transaction id counts

    // What multiplies: the matrix unit in 2 to 4 phases, or the vector unit in fp32.
    enum Fidelity : uint8_t { kHiFi2, kHiFi3, kHiFi4, kVector };

    // An operand's tiles as whole pages: the page of tile row i and column k of batch b
    // is first + (b's steps) + i row + k column.
    struct Pages {
        uint32_t address;
        int32_t first, row, column;
        uint32_t sizes[kBatchLoops];  // the batch's dimensions, the outer first
        int32_t steps[kBatchLoops];
        uint8_t type;
        uint8_t turned;  // 1: each tile holds its transpose
        uint8_t clear;   // 1: elements past the inner dimension's end are zeroed in L1
        uint8_t loops;
    };

    struct Product {
        Pages a, b;
        uint32_t out, bias;  // bank addresses; bias 0: none
        uint8_t out_type, bias_type, fidelity, banks;

        // The whole, in tiles. Where b has no batches, a's are more rows (`runs` 1).
        uint32_t rows, columns, inner;
        uint32_t runs;    // products one after the other, spread over the cells
        uint32_t matrix;  // tile rows of one matrix of a
        uint32_t rest;    // elements of the last inner tile; 0: all 32

        // The cores: cells of cell_x x cell_y of them, cells_x a row of the grid. In a
        // cell the rows are cut in bands down it and the columns across it; split_x x
        // split_y neighbours make one band's sum together, each a share of the inner.
        uint8_t grid_x, cells_x, cells, cell_x, cell_y, split_x, split_y;
        uint8_t panels[kPanels];  // first columns a multicast stops at; 0xFF: none

        // A core's work: at most down x across blocks of block_m x block_n tiles, each
        // the sum of chunks of block_k inner tiles; sub_m x sub_n tiles in Dst.
        uint8_t block_m, block_n, block_k, sub_m, sub_n;
        uint16_t down, across, chunks, turns;  // turns: the most runs of a cell

        // L1, in bytes from the arena's start.
        uint8_t slots_a, slots_b;
        uint8_t in_place;  // 1: the result is packed over the sums it is made from
        uint32_t at_a, stage_a, at_b, stage_b, at_turned, at_sum, at_out, at_bias, at_came;
    };
    static_assert(sizeof(Product) <= kBlockBytes);

    struct Band {
        uint32_t first, count;
    };

    // Part `index` of n things in `parts` even parts.
    inline Band band(uint32_t n, uint32_t parts, uint32_t index) {
        const uint32_t first = n * index / parts;
        return {first, n * (index + 1) / parts - first};
    }

    // Cores in a row or a column of the grid that hold the same blocks of an operand.
    struct Strip {
        uint32_t first, count, rank;  // grid column (or row) of the first
    };

    // What core `core` of the grid does in a product.
    struct Seat {
        bool in;
        uint32_t x, y;
        Band runs, rows, columns, inner;
        Strip a, b;             // along its row, down its column
        uint32_t share, shares;  // in the group that sums one band
        uint32_t group_x, group_y;

        Seat(const Product& p, uint32_t core) {
            x = core % p.grid_x;
            y = core / p.grid_x;
            const uint32_t cell_x = x / p.cell_x, cell_y = y / p.cell_y;
            const uint32_t cell = cell_y * p.cells_x + cell_x;
            in = cell_x < p.cells_x && cell < p.cells;
            if (!in) {
                return;
            }
            const uint32_t cx = x - cell_x * p.cell_x, cy = y - cell_y * p.cell_y;
            const uint32_t bx = cx / p.split_x, by = cy / p.split_y;
            const uint32_t sx = cx - bx * p.split_x, sy = cy - by * p.split_y;
            share = sy * p.split_x + sx;
            shares = p.split_x * p.split_y;
            group_x = x - sx;
            group_y = y - sy;
            runs = band(p.runs, p.cells, cell);
            rows = band(p.rows, p.cell_y / p.split_y, by);
            columns = band(p.columns, p.cell_x / p.split_x, bx);
            inner = band(p.inner, shares, share);
            a = {x, 1, 0};
            b = {y, 1, 0};
            if (p.split_x == 1 && p.cell_x > 1) {
                uint32_t low = x - cx, high = low + p.cell_x;
                for (uint32_t i = 0; i < kPanels && p.panels[i] != 0xFF; ++i) {
                    const uint32_t start = p.panels[i];
                    if (start <= x) {
                        low = low > start ? low : start;
                    } else {
                        high = high < start ? high : start;
                        break;
                    }
                }
                a = {low, high - low, x - low};
            }
            if (p.split_y == 1 && p.cell_y > 1) {
                b = {y - cy, p.cell_y, cy};
            }
        }
    };

    // Chunk number `at` of a core: which run, block and inner tiles.
    struct Chunk {
        uint32_t run, block;            // block: down * across + across'
        uint32_t row, rows;             // in the whole, in tiles; rows 0: past the band
        uint32_t column, columns;
        uint32_t inner, inners;

        Chunk(const Product& p, const Seat& here, uint32_t at) {
            const uint32_t blocks = at / p.chunks, chunk = at - blocks * p.chunks;
            const uint32_t each = uint32_t(p.down) * p.across;
            const uint32_t turn = blocks / each;
            run = here.runs.first + turn;
            block = blocks - turn * each;
            const bool none = turn >= here.runs.count;
            const uint32_t i = block / p.across, j = block - i * p.across;
            cut(here.rows, none, i * p.block_m, p.block_m, row, rows);
            cut(here.columns, none, j * p.block_n, p.block_n, column, columns);
            cut(here.inner, none, chunk * p.block_k, p.block_k, inner, inners);
        }

    private:
        static void cut(
            const Band& band, bool none, uint32_t at, uint32_t most, uint32_t& first,
            uint32_t& count
        ) {
            const uint32_t left = none || at >= band.count ? 0 : band.count - at;
            first = band.first + at;
            count = left < most ? left : most;
        }
    };

    inline uint32_t chunks_of(const Product& p) {
        return uint32_t(p.turns) * p.down * p.across * p.chunks;
    }

    constexpr uint32_t tile_bytes(uint8_t type) {
        return type == kBfp8 ? 1088 : type == kBfp4 ? 576 : kPageItems << item_shift(type);
    }

    // The page step of batch `b`, its dimensions row-major.
    inline int32_t batch_page(const Pages& pages, uint32_t b) {
        int32_t page = 0;
        for (uint32_t i = pages.loops; i-- > 0;) {
            const uint32_t next = b / pages.sizes[i];
            page += static_cast<int32_t>(b - next * pages.sizes[i]) * pages.steps[i];
            b = next;
        }
        return page;
    }

}  // namespace nn
