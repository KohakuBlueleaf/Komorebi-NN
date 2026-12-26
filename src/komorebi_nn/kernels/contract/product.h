// A product, out[i, j] = sum over k = (tap t, channel c) of a[i, k] b[k, j] + bias[j];
// a[i, (t, c)] is row source(i, t), column c of a's storage, or 0.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    constexpr uint32_t kBatchLoops = 6;
    constexpr uint32_t kPanels = 4;
    constexpr uint32_t kMostSlots = 4;     // chunks of an operand in L1
    constexpr uint32_t kTablePage = 2048;  // bytes of a page of the table of copies
    constexpr uint32_t kMostTiles = 240;   // of a chunk: a transaction id counts 255
    constexpr uint32_t kSumBytes = 4096;   // a tile of sums, fp32
    constexpr uint32_t kZeroBytes = 1024;  // sixteen rows of a face, fp32

    // What multiplies: the matrix unit in 2 to 4 phases, or the vector unit in fp32;
    // in 1 phase, kLoFi, attention's alone.
    enum Fidelity : uint8_t { kHiFi2, kHiFi3, kHiFi4, kVector, kLoFi };

    // Tiles as whole pages: tile row i and column j of tap t of batch n is page first +
    // (n's steps) + t tap + i row + j column.
    struct Pages {
        uint32_t address;
        int32_t first, tap, row, column;
        uint32_t sizes[kBatchLoops];  // the batch's dimensions, the outer first
        int32_t steps[kBatchLoops];
        uint8_t type;
        uint8_t turned;  // 1: each tile holds its transpose
        uint8_t clear;   // 1: elements past the channels' end are made zero in L1
        uint8_t loops;
    };

    // Where a bias lies: tiles, or a dense line, of which its Pages count 32 elements
    // as a page.
    enum Bias : uint8_t { kNoBias, kBiasTiles, kBiasLine };

    struct Product {
        Pages a, b, out, bias;
        uint8_t fidelity;
        uint8_t biased;  // a Bias
        uint8_t gather;  // 1: a's tiles are made of rows of its storage, by the table

        // The whole, in tiles. Where b has no batches, a's are more rows (`runs` 1).
        uint32_t rows, columns, channels;
        uint32_t taps;
        uint32_t runs;    // products one after the other, spread over the cells
        uint32_t matrix;  // tile rows of one matrix of a and out
        uint32_t rest;    // elements of the last channel tile; 0: all 32
        uint32_t each;    // of every so many channels, where they are several matrices'

        // Cells of cell_x x cell_y cores, each with some runs or some rows of one run,
        // cut in bands; split_x x split_y neighbours share the channels of a sum.
        uint8_t grid_x, cells_x, cells, cell_x, cell_y, split_x, split_y;
        uint8_t panels[kPanels];  // first columns of the runs one multicast covers

        // A core's work: down x across blocks of block_m x block_n tiles, sums of
        // chunks of block_t taps x block_c channel tiles; sub_m x sub_n tiles in Dst.
        uint8_t block_m, block_n, block_c, sub_m, sub_n;
        uint16_t block_t, pieces, groups;  // chunks a group of channels, groups a block
        uint16_t down, across, turns;      // turns: the most runs of a cell

        // The table of copies: table_pages pages for each block row of each band.
        uint32_t table;
        uint16_t table_pages;
        uint16_t raw_rows;   // the most source tile rows held
        uint8_t keeps_rows;  // for a group's next taps

        // L1, in bytes from the arena's start.
        uint8_t slots_a, slots_b;
        uint8_t lanes_a, lanes_b;    // movers of a core that make an operand's chunks
        uint8_t stages_a, stages_b;  // chunks to be cast that a maker holds
        uint8_t ahead;     // chunks before its turn that pages to be cast are read
        uint8_t in_place;  // 1: the result is packed over the sums it is made from
        uint32_t at_a, stage_a, at_b, stage_b, at_sum, at_out, at_bias, at_came;
        uint32_t at_turned, at_turned_b;     // tiles compute transposes, or makes fp32
        uint32_t at_table, at_raw, at_zero;  // of a gather's lane 0; lane 1's behind
    };

    static_assert(sizeof(Product) <= kBlockBytes);

    // Of a word of the table that names a source tile row to read: its place in L1
    // above.
    constexpr uint32_t kRowBits = 21;

    // A run of rows copied into a tile, as a word of the table: from row `from` of the
    // block row's source rows (or zeros) to row `to` of the tile, inside one face.
    struct Span {
        uint32_t word;

        static constexpr uint32_t kZero = 1u << 30, kLast = 1u << 31;

        uint32_t from() const {
            return word & 0xFFFF;
        }

        uint32_t to() const {
            return word >> 16 & 31;
        }

        uint32_t rows() const {
            return (word >> 21 & 15) + 1;
        }
    };

    struct Band {
        uint32_t first, count;
    };

    // The bands the rows of a run are cut in, over all cells that share it.
    inline uint32_t row_bands(const Product& p) {
        return p.cell_y / p.split_y * (p.runs == 1 ? p.cells : 1);
    }

    // Part `index` of n things in `parts` even parts.
    inline Band band(uint32_t n, uint32_t parts, uint32_t index) {
        const uint32_t first = n * index / parts;
        return {first, n * (index + 1) / parts - first};
    }

    // Cores in a row or a column of the grid that hold the same chunks of an operand.
    struct Strip {
        uint32_t first, count, rank;  // grid column (or row) of the first
    };

    // What core `core` of the grid does in a product.
    struct Seat {
        bool in;
        uint32_t x, y;
        Band runs, rows, columns, channels;
        uint32_t row_band;
        Strip a, b;              // along its row, down its column
        uint32_t share, shares;  // in the group that sums one band
        uint32_t group_x, group_y;
        uint32_t first_group;  // of the channels, of a block's chunks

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
            first_group = cell * p.groups / p.cells;
            row_band = by + (p.runs == 1 ? cell * (p.cell_y / p.split_y) : 0);
            runs = p.runs == 1 ? Band{0, 1} : band(p.runs, p.cells, cell);
            rows = band(p.rows, row_bands(p), row_band);
            columns = band(p.columns, p.cell_x / p.split_x, bx);
            channels = band(p.channels, shares, share);
            a = {x, 1, 0};
            b = {y, 1, 0};
            if (p.split_x == 1 && p.cell_x > 1) {
                a = {x - cx, p.cell_x, cx};
            }
            if (p.split_y == 1 && p.cell_y > 1) {
                b = {y - cy, p.cell_y, cy};
            }
        }

        // The grid's core that holds share `s` of this core's group.
        uint32_t peer(const Product& p, uint32_t s) const {
            const uint32_t sy = s / p.split_x;
            return (group_y + sy) * p.grid_x + group_x + s - sy * p.split_x;
        }
    };

    // ProductBlock number `at` of a core: which run, and which tiles of the whole.
    struct ProductBlock {
        uint32_t run, row_block, column_block;
        Band rows, columns;  // count 0: past the core's band

        ProductBlock(const Product& p, const Seat& here, uint32_t at) {
            const uint32_t each = uint32_t(p.down) * p.across;
            const uint32_t turn = at / each;
            const uint32_t block = at - turn * each;
            const bool none = turn >= here.runs.count;
            run = here.runs.first + turn;
            row_block = block / p.across;
            column_block = block - row_block * p.across;
            rows = cut(here.rows, none, row_block * p.block_m, p.block_m);
            columns = cut(here.columns, none, column_block * p.block_n, p.block_n);
        }

        static Band cut(const Band& band, bool none, uint32_t at, uint32_t most) {
            const uint32_t left = none || at >= band.count ? 0 : band.count - at;
            return {band.first + at, left < most ? left : most};
        }

        uint32_t tiles() const {
            return rows.count * columns.count;
        }
    };

    // Chunk number `at` of a core: its block, and which taps of which channels.
    struct Chunk {
        ProductBlock block;
        uint32_t piece;  // of the chunks of its group of channels
        Band channels, taps;

        Chunk(const Product& p, const Seat& here, uint32_t at) :
            Chunk(p, here, at / (uint32_t(p.groups) * p.pieces), at) {
        }

        uint32_t inner() const {
            return channels.count * taps.count;
        }

        bool empty() const {
            return block.tiles() == 0 || inner() == 0;
        }

    private:
        Chunk(const Product& p, const Seat& here, uint32_t number, uint32_t at) :
            block(p, here, number) {
            const uint32_t chunk = at - number * p.groups * p.pieces;
            // Channels in the inner loop, for a channel's pages are often in one bank;
            // where source rows are kept, the taps that share them.
            const uint32_t inner = p.keeps_rows ? p.pieces : p.groups;
            const uint32_t outer = chunk / inner, in = chunk - outer * inner;
            piece = p.keeps_rows ? in : outer;
            uint32_t group = (p.keeps_rows ? outer : in) + here.first_group;
            group -= group >= p.groups ? p.groups : 0;
            channels = (
                ProductBlock::cut(here.channels, false, group * p.block_c, p.block_c)
            );
            taps = ProductBlock::cut({0, p.taps}, false, piece * p.block_t, p.block_t);
        }
    };

    inline uint32_t blocks_of(const Product& p) {
        return uint32_t(p.turns) * p.down * p.across;
    }

    inline uint32_t chunks_of(const Product& p) {
        return blocks_of(p) * p.groups * p.pieces;
    }

    constexpr uint32_t tile_bytes(uint8_t type) {
        return (
            type == kBfp8
                ? 1088
                : type == kBfp4
                    ? 576
                    : kPageItems << item_shift(type)
        );
    }

    // The page of batch `n`, its dimensions row-major.
    template <typename Batched>
    inline int32_t batch_page(const Batched& pages, uint32_t n) {
        int32_t page = pages.first;
        for (uint32_t i = pages.loops; i-- > 0;) {
            const uint32_t next = n / pages.sizes[i];
            page += static_cast<int32_t>(n - next * pages.sizes[i]) * pages.steps[i];
            n = next;
        }
        return page;
    }

    // The page of tile `tile` of a block of the result, its tiles row-major.
    inline uint32_t out_page(
        const Product& p, const ProductBlock& block, uint32_t tile
    ) {
        const uint32_t i = tile / block.columns.count;
        const uint32_t j = tile - i * block.columns.count;
        return (
            batch_page(p.out, block.run) +
            static_cast<int32_t>(block.rows.first + i) * p.out.row +
            static_cast<int32_t>(block.columns.first + j) * p.out.column
        );
    }

}  // namespace nn
