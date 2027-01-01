// A product, out[i, j] = sum over k = (tap t, channel c) of a[i, k] b[k, j] + bias[j];
// a[i, (t, c)] is row source(i, t), column c of a's storage, or 0. Or it is b that is
// gathered: b[k, (c, t)] is row source(k, t), column c.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    constexpr uint32_t kBatchLoops = 6;
    constexpr uint32_t kPanels = 4;
    constexpr uint32_t kMostSlots = 4;     // chunks or parts a mover makes at once
    constexpr uint32_t kMostPlaces = 16;   // of an operand's chunks in L1
    constexpr uint32_t kMadeTokens = 16;   // of kernels.py's `made` and `made_a`
    constexpr uint32_t kTablePage = 2048;  // bytes of a page of the table of copies
    constexpr uint32_t kMostTiles = 240;   // of a chunk: a transaction id counts 255
    constexpr uint32_t kSumBytes = 4096;   // a tile of sums, fp32
    constexpr uint32_t kZeroBytes = 1024;  // sixteen rows of a face, fp32

    // What multiplies: the matrix unit in 1 to 4 phases, or the vector unit in fp32.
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

    // Whose tiles the movers make of rows of its storage, by the table.
    enum Gathered : uint8_t { kNone, kOfA, kOfB };

    // A second weight or its bias: its pages lie as those of the first.
    struct Twin {
        uint32_t address;
        int32_t first;
    };

    struct Product {
        Pages a, b, out, bias;
        Twin gate, gate_bias;  // with `pairs`
        uint8_t fidelity;
        uint8_t biased;  // a Bias
        uint8_t gather;  // a Gathered
        uint8_t adds;    // 1: the result is a sum with `plus`, whose pages lie as out's
        uint8_t plus_type;
        uint8_t ends;  // what the formula behind this takes a result; 0: none (Ends)
        // 1: of two sums. Dst's tiles that it takes beside them, for all in turns.
        uint8_t pairs : 4, spares : 4;
        uint8_t ahead;   // chunks of b still to come when a block's `plus` is asked for
        uint32_t plus;   // its address
        // With `scaled`: a dense line of bf16, 32 factors a column. The first column's
        // are the `scale_first`-th 32, a next matrix's `scale_step` such behind.
        uint32_t scale;
        int32_t scale_first, scale_step;
        uint32_t total;  // with `totals`: where the sums of a's rows go, a dense line

        // The whole, in tiles. Where b has no batches, a's are more rows (`runs` 1).
        // With `pairs` a column of the result is made of two of sums side by side, b's
        // and gate's: the formula is of the two. `columns` counts the sums'.
        uint32_t rows, columns, channels;
        uint32_t taps;
        uint32_t runs;    // products one after the other, spread over the cells
        uint32_t matrix;  // tile rows of one matrix of a and out
        uint32_t rest;    // elements of the last channel tile; 0: all 32
        uint32_t ends_at;  // and of the last run's, where it has fewer; 0: as `rest`
        uint32_t each;    // of every so many channels, where they are several matrices'
        // Of a gathered b: column j of the sums is channel j / fan of the storage at
        // tap j % fan, and in the result column j / fan of the tap's matrix. Else 0.
        uint32_t fan;

        // A cell has some runs; each of its split_x x split_y areas a share of the
        // channels; an area's rect_x x rect_y cores the same rows, each other columns.
        uint8_t grid_x, cells_x, cells, cell_x, cell_y;
        uint8_t rect_x, rect_y, split_x, split_y;
        uint8_t panels[kPanels];  // first columns of the runs one multicast covers

        // A core's work: down x across blocks of block_m x block_n tiles, sums of
        // chunks of block_t taps x block_c channel tiles; sub_m x sub_n tiles in Dst.
        uint8_t block_m, block_n, block_c, sub_m, sub_n;
        uint16_t block_t, pieces, groups;  // chunks a group of channels, groups a block
        uint16_t down, across, turns;      // turns: the most runs of a cell

        // The table of copies: table_pages pages for each block row of each band; of a
        // gathered b for every table_each chunks of each share, in their channels'
        // order. With `indexed` these stand behind an index that says of each where its
        // pages begin and how many tiles to add to its source rows: parts that are alike
        // but for these are there once.
        uint32_t table;
        uint16_t table_pages, table_each;
        uint16_t raw_rows;   // the most source tile rows held
        uint8_t raw_wide;    // and their most channel tiles
        uint8_t keeps_rows : 4, indexed : 4;  // keeps them for a group's next taps
        // A chunk of what is gathered is read as whole tiles of the source, and compute
        // makes its tiles by the table's patterns: 1: each core for itself; 2: of a,
        // the cores of a row in turns, each for all of them.
        uint8_t selects;
        uint8_t tables;     // block rows whose parts of that table are in L1; 0: each
                            // chunk's part is at_table behind its tiles
        uint32_t patterns;  // where in such a part they begin, in bytes

        // How chunks come: in parts of some tiles, line by line.
        uint8_t slots_a, slots_b;  // chunks in L1
        uint8_t parts_a, parts_b;  // of a chunk
        uint8_t held_a, held_b;    // 1: one chunk serves all blocks of a run
        uint8_t swapped;           // 1: lane 0 of a is mover B, of b mover A
        uint8_t lanes_a, lanes_b;  // casters of a group, one on each mover's NoC
        uint8_t hands;  // movers of a core that make parts of what is gathered
        // An area's rectangles in groups of share_x x share_y: b's chunks are read once
        // for the cores of a group that have the same columns.
        uint8_t share_x, share_y;
        // 1: where a column of DRAM parts a row's cores, the first part sends on to the
        // next (each_cast); 0: the caster sends to each.
        uint8_t relays;
        // Parts to be handed to the caster that each core of a group makes; 0: the
        // caster reads all, each into its own place.
        uint8_t stages_a, stages_b;

        // How results go: by mover A `by_a` blocks of eight, by mover B the others,
        // each from places of its own for so many blocks, a power of two.
        uint8_t by_a, places_a, places_b;
        uint8_t in_place;  // 1: a result is packed over the sums it is made from
        uint8_t stays;     // 1: the whole result is at at_out after the command
        uint8_t joined;    // 1: the bias is one more channel, times ones
        // 1: made as its transpose, b^T a^T, so that b lies in SrcB: at HiFi2 the
        // matrix unit reads seven bits of a number there, of one in SrcA all eight. b
        // holds transposes, and each tile of the result is turned at the end.
        uint8_t flipped;
        // 1: b's last column is ones, which its makers have in L1 at at_bias, and so
        // the result's is the sums of a's rows: not a column of `out`, the line at
        // `total`.
        uint8_t totals;
        // 1: before `plus` is added each column of the sums is taken times its factor.
        uint8_t scaled;

        // L1, in bytes from the arena's start.
        uint32_t at_a, stage_a, at_b, stage_b, at_sum, at_out, at_bias, at_came;
        uint32_t at_turned, at_turned_b;     // tiles compute transposes, or makes fp32
        uint32_t at_table, at_raw, at_zero;  // of a gather's lane 0; lane 1's behind
        uint32_t chunk_a, chunk_b;           // from a chunk to the next one
    };

    static_assert(sizeof(Product) <= kBlockBytes);

    inline bool selects_a(const Product& p) {
        return p.selects && p.gather == kOfA;
    }

    inline bool selects_b(const Product& p) {
        return p.selects && p.gather == kOfB;
    }

    // Source tiles of a chunk and the part of the table behind them, `tables` 0.
    inline uint32_t raw_bytes(const Product& p) {
        return p.at_table + p.table_pages * kTablePage;
    }

    // Whether the cores of a row select in turns.
    inline bool takes_turns(const Product& p) {
        return p.selects == 2;
    }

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

    // The bands the rows of a run are cut in, over the rectangles of an area.
    inline uint32_t row_bands(const Product& p) {
        return (p.cell_x / p.rect_x / p.split_x * (p.cell_y / p.rect_y / p.split_y));
    }

    // The groups that each read the columns of b that they share.
    inline uint32_t copies_of_b(const Product& p) {
        return row_bands(p) / (uint32_t(p.share_x) * p.share_y);
    }

    // Whether each core of one row of tiles reads its own part of b, as it lies in the
    // pages: it may do so while the commands before go on (nn::wait_early). A small b
    // is read sooner than a core has asked whether they do.
    inline bool owns_b(const Product& p) {
        return p.rows == 1 && p.runs == 1 && p.channels * p.columns >= 256 &&
            p.gather == kNone && !p.totals && p.share_x * p.share_y == 1;
    }

    inline uint32_t column_bands(const Product& p) {
        return uint32_t(p.rect_x) * p.rect_y;
    }

    // Part `index` of n things in `parts` even parts.
    inline Band band(uint32_t n, uint32_t parts, uint32_t index) {
        const uint32_t first = n * index / parts;
        return {first, n * (index + 1) / parts - first};
    }

    // Cores in a row or a column of the grid that hold the same rows or keys.
    struct Strip {
        uint32_t first, count, rank;  // grid column (or row) of the first
    };

    // A place on the grid, or cores of a row of it.
    inline uint8_t small(uint32_t cores) {
        return static_cast<uint8_t>(cores);
    }

    // Cores that hold the same chunks of an operand: across x down, evenly apart. One
    // of them casts to all on a NoC: two casters in one rectangle can lose a flit.
    struct Group {
        uint8_t x, y;  // of the first; short: it lies on pack's stack
        uint8_t step_x, step_y, across, down;

        uint32_t count() const {
            return uint32_t(across) * down;
        }

        // The core of the grid.
        uint32_t core(uint32_t rank, uint32_t grid_x) const {
            const uint32_t line = rank / across;
            return (y + line * step_y) * grid_x + x + (rank - line * across) * step_x;
        }

        // The caster on NoC `noc`: where that NoC's way through the group begins.
        uint32_t caster(uint32_t noc, uint32_t grid_x) const {
            return core(noc == 0 ? 0 : count() - 1, grid_x);
        }
    };

    // Calls each(first core, columns, rows) for the parts of a group one broadcast
    // reaches: cores that touch, in one panel of the grid.
    template <typename Each>
    inline void each_run(
        const Group& g, const uint8_t* panels, uint32_t grid_x, const Each& each
    ) {
        const uint32_t high = g.step_y == 1 ? g.down : 1;
        for (uint32_t row = 0; row < g.down; row += high) {
            for (uint32_t column = 0, end; column < g.across; column = end) {
                end = g.step_x == 1 ? g.across : column + 1;
                for (uint32_t i = 0; end > column + 1 && i < kPanels; ++i) {
                    const uint32_t panel = panels[i];
                    if (panel > g.x + column && panel < g.x + end) {
                        end = panel - g.x;
                    }
                }
                each(g.core(row * g.across + column, grid_x), end - column, high);
            }
        }
    }

    // Calls each(core, first core, columns, rows) for every broadcast of a group on NoC
    // `noc`, `core` the one that sends it: the caster. With `relays`, rectangles side
    // by side, which only a column of DRAM parts, get a part one from the other: the
    // caster sends to its own alone, and the core there before the next one sends it
    // on.
    template <typename Each>
    inline void each_cast(
        const Group& g,
        const uint8_t* panels,
        uint32_t grid_x,
        uint32_t noc,
        bool relays,
        const Each& each
    ) {
        const bool beside = relays && g.step_x == 1 && (g.step_y == 1 || g.down == 1);
        const uint32_t caster = g.caster(noc, grid_x);
        each_run(g, panels, grid_x, [&](uint32_t first, uint32_t wide, uint32_t high) {
            const uint32_t x = first % grid_x;
            uint32_t core = caster;
            if (beside && noc == 0 && x != g.x) {
                core = first - 1;
            } else if (beside && noc != 0 && x + wide != uint32_t(g.x) + g.across) {
                core = first + (high - 1) * grid_x + wide;
            }
            each(core, first, wide, high);
        });
    }

    // Whether core `core` of a group, not its caster, sends on to the next rectangle
    // what comes on NoC `noc` (each_cast with `relays`): it lies before a cut, in the
    // caster's row.
    inline bool sends_on(
        const Group& g,
        const uint8_t* panels,
        uint32_t grid_x,
        uint32_t noc,
        uint32_t core
    ) {
        const uint32_t next = core % grid_x + (noc == 0);  // where the rectangle ends
        const uint32_t row = g.y + (noc == 0 ? 0 : (g.down - 1) * g.step_y);
        if (g.step_x != 1 || (g.step_y != 1 && g.down != 1) || core / grid_x != row) {
            return false;
        }
        for (uint32_t i = 0; i < kPanels; ++i) {
            if (panels[i] == next && next > g.x && next < uint32_t(g.x) + g.across) {
                return true;
            }
        }
        return false;
    }

    // The number of core `core` counted from a product's place on the grid
    // (KNQ_A_PLACE: column | row << 8), which says what it does; one before the place
    // has no part.
    inline uint32_t from_place(const Product& p, uint32_t core, uint32_t place) {
        return core - (place >> 8) * p.grid_x - (place & 0xFF);
    }

    // What core `core` of the grid does in a product.
    struct Seat {
        bool in;
        Band runs, rows, columns, channels;
        uint32_t row_band;
        Group a, b;              // a rectangle; its place in all rectangles of an area
        uint16_t share, shares;  // among the cores that sum one band
        uint16_t first_group;    // of the channels, of a block's chunks
        uint16_t first_block;    // of columns, of a row of blocks

        Seat(const Product& p, uint32_t core, uint32_t place = 0) {
            const uint32_t left = place & 0xFF, above = place >> 8;
            core = from_place(p, core, place);
            const uint32_t x = core % p.grid_x, y = core / p.grid_x;
            const uint32_t cell_x = x / p.cell_x, cell_y = y / p.cell_y;
            const uint32_t cell = cell_y * p.cells_x + cell_x;
            in = cell_x < p.cells_x && cell < p.cells;
            if (!in) {
                return;
            }
            const uint32_t in_x = x % p.cell_x, in_y = y % p.cell_y;
            // This rectangle of the cell, then of its area.
            const uint32_t rx = in_x / p.rect_x, ry = in_y / p.rect_y;
            const uint32_t wide = p.cell_x / p.rect_x / p.split_x;
            const uint32_t high = p.cell_y / p.rect_y / p.split_y;
            const uint32_t ax = rx % wide, ay = ry % high;
            const uint32_t px = in_x % p.rect_x, py = in_y % p.rect_y;
            share = ry / high * p.split_x + rx / wide;
            shares = uint32_t(p.split_x) * p.split_y;
            area_x_ = wide * p.rect_x;
            area_y_ = high * p.rect_y;
            first_ = core - rx / wide * area_x_ - ry / high * area_y_ * p.grid_x;
            // Cores that share neither rows nor columns begin at other channels: a
            // channel's tiles may all lie in one bank of the DRAM.
            const uint32_t apart = ay / p.share_y * (wide / p.share_x) + ax / p.share_x;
            const uint32_t many = p.cells * copies_of_b(p);
            first_group = (
                p.gather == kOfB ? 0 : (cell * copies_of_b(p) + apart) * p.groups / many
            );
            row_band = ay * wide + ax;
            runs = band(p.runs, p.cells, cell);
            rows = band(p.rows, wide * high, row_band);
            // A block of few columns is read from few banks and written to few: the
            // same ones for all bands, did each begin with its first.
            const uint32_t column_band = py * p.rect_x + px;
            first_block = column_band % p.across;
            columns = band(p.columns >> p.pairs, column_bands(p), column_band);
            columns = {columns.first << p.pairs, columns.count << p.pairs};
            channels = band(p.channels, shares, share);
            a = {small(x - px), small(y - py), 1, 1, p.rect_x, p.rect_y};
            if (selects_a(p) && !takes_turns(p)) {
                a = {small(x), small(y), 1, 1, 1, 1};
            }
            b = {
                small(x - ax % p.share_x * p.rect_x),
                small(y - ay % p.share_y * p.rect_y),
                p.rect_x,
                p.rect_y,
                p.share_x,
                p.share_y
            };
            for (Group* group : {&a, &b}) {
                group->x = small(group->x + left);
                group->y = small(group->y + above);
            }
            first_ += above * p.grid_x + left;
        }

        // The grid's core that holds share `s` of this core's band.
        uint32_t peer(const Product& p, uint32_t s) const {
            const uint32_t down = s / p.split_x;
            return (
                first_ + (s - down * p.split_x) * area_x_ + down * area_y_ * p.grid_x
            );
        }

    private:
        uint32_t first_;            // share 0's core
        uint16_t area_x_, area_y_;  // an area's sides
    };

    // ProductBlock number `at` of a core: which run, and which tiles of the whole.
    struct ProductBlock {
        uint32_t run, row_block, column_block;
        Band rows, columns;  // count 0: past the core's band

        ProductBlock() = default;

        ProductBlock(const Product& p, const Seat& here, uint32_t at) {
            const uint32_t each = uint32_t(p.down) * p.across;
            const uint32_t turn = at / each;
            const uint32_t block = at - turn * each;
            const bool none = turn >= here.runs.count;
            run = here.runs.first + turn;
            row_block = block / p.across;
            column_block = block - row_block * p.across + here.first_block;
            column_block -= column_block >= p.across ? p.across : 0;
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

    // ProductBlock(p, here, at), not inline, for what needs it once a block: a program
    // lies in L1. Where parts are asked for the call took 2 us of a product's 70.
    __attribute__((noinline)) inline ProductBlock block_of(
        const Product& p, const Seat& here, uint32_t at
    ) {
        return ProductBlock(p, here, at);
    }

    // Of a gathered b the makers of a group take turns, and each walks down channels
    // (source rows) of its own, side by side, to keep the rows that its next chunk
    // needs too: how many walk, and the group of channels of a block's chunk `at`.
    inline uint32_t walkers(const Product& p) {
        const uint32_t makers = uint32_t(p.share_x) * p.share_y * p.hands;
        return makers < p.groups ? makers : p.groups;
    }

    inline uint32_t walked(const Product& p, uint32_t at) {
        const uint32_t makers = walkers(p), turn = at / makers;
        const uint32_t maker = at - turn * makers;
        const uint32_t each = p.groups / makers, more = p.groups - each * makers;
        return maker * each + (maker < more ? maker : more) + turn;
    }

    // Chunk number `at` of a core: its block, and which taps of which channels.
    struct Chunk {
        ProductBlock block;
        uint32_t piece;  // of the chunks of its group of channels
        Band channels, taps;

        Chunk() = default;

        Chunk(const Product& p, const Seat& here, uint32_t at) :
            Chunk(p, here, at / (uint32_t(p.groups) * p.pieces), at) {
        }

        uint32_t inner() const {
            return channels.count * taps.count;
        }

        bool empty() const {
            return block.tiles() == 0 || inner() == 0;
        }

        // The block's.
        uint32_t number() const {
            return number_;
        }

    private:
        uint32_t number_;

        Chunk(const Product& p, const Seat& here, uint32_t number, uint32_t at) :
            block(p, here, number), number_(number) {
            const uint32_t chunk = at - number * p.groups * p.pieces;
            // Channels in the inner loop, for a channel's pages are often in one bank;
            // where source rows are kept, the taps that share them.
            const uint32_t inner = p.keeps_rows ? p.pieces : p.groups;
            const uint32_t outer = chunk / inner, in = chunk - outer * inner;
            piece = p.keeps_rows ? in : outer;
            uint32_t group = (p.keeps_rows ? outer : in) + here.first_group;
            group -= group >= p.groups ? p.groups : 0;
            if (p.gather == kOfB) {
                group = walked(p, in);
            }
            channels = (
                ProductBlock::cut(here.channels, false, group * p.block_c, p.block_c)
            );
            taps = ProductBlock::cut({0, p.taps}, false, piece * p.block_t, p.block_t);
        }
    };

    // The blocks of a run, and those that one chunk of an operand serves.
    inline uint32_t blocks_a_run(const Product& p) {
        return uint32_t(p.down) * p.across;
    }

    inline uint32_t served(const Product& p, bool held) {
        return held ? blocks_a_run(p) : 1;
    }

    inline uint32_t blocks_of(const Product& p) {
        return uint32_t(p.turns) * p.down * p.across;
    }

    inline uint32_t chunks_of(const Product& p) {
        return blocks_of(p) * p.groups * p.pieces;
    }

    // The parts of an operand (a: `left`) that come to a core.
    inline uint32_t parts_of(const Product& p, bool left) {
        const uint32_t each = served(p, left ? p.held_a : p.held_b);
        return chunks_of(p) / each * (left ? p.parts_a : p.parts_b);
    }

    // Tiles of a part of a chunk of so many.
    inline uint32_t part_tiles(uint32_t tiles, uint32_t parts) {
        return (tiles + parts - 1) / parts;
    }

    // Whether mover A writes a block's result.
    inline bool written_by_a(const Product& p, uint32_t block) {
        const uint32_t n = block & 7;
        return (n + 1) * p.by_a / 8 != n * p.by_a / 8;
    }

    // Tiles between two blocks' places at at_out: the largest share of a block.
    inline uint32_t place_tiles(const Product& p) {
        const uint32_t shares = uint32_t(p.split_x) * p.split_y;
        const uint32_t tiles = uint32_t(p.block_m) * p.block_n >> p.pairs;
        return (tiles + shares - 1) / shares;
    }

    // Columns of b that lie in the DRAM, and of the result in `out`.
    inline uint32_t stored_columns(const Product& p) {
        return p.columns - p.totals;
    }

    struct Phases {
        uint32_t count, step;
    };

    // The matrix unit's phases, each `step` after the last: the even ones take SrcA's
    // low bits, which bfp4 and ones do not have, those from the 3rd on SrcB's last.
    inline Phases phases_of(const Product& p, bool ones = false) {
        if (!p.flipped && (ones || p.b.type == kBfp4)) {
            const bool last = ones || p.fidelity == kHiFi3 || p.fidelity == kHiFi4;
            return {1u + last, 2};
        }
        return {p.fidelity == kLoFi ? 1u : 2u + p.fidelity, 1};
    }

    // Whether the band's or the block's last column is that of ones.
    inline bool has_totals(const Product& p, const Band& columns) {
        return p.totals != 0 && columns.first + columns.count == p.columns;
    }

    // Between two shares' places of a block's sums.
    inline uint32_t place_sums(const Product& p) {
        return place_tiles(p) << p.pairs;
    }

    // The tiles of a block's result that share `s` of a band finishes; of its sums.
    inline Band results_of(
        const Product& p, const ProductBlock& block, uint32_t shares, uint32_t s
    ) {
        return band(block.tiles() >> p.pairs, shares, s);
    }

    inline Band sums_of(
        const Product& p, const ProductBlock& block, uint32_t shares, uint32_t s
    ) {
        const Band own = results_of(p, block, shares, s);
        return {own.first << p.pairs, own.count << p.pairs};
    }

    // Where a core's tiles of `plus` wait: among the sums that come from the others,
    // its own place.
    inline uint32_t plus_place(const Product& p, const Seat& here) {
        return p.at_came + here.share * place_sums(p) * kSumBytes;
    }

    // The factors of a block's columns, for each of its matrices: 32 in four rows of
    // a tile of fp32, eight such to a tile. Behind these they come as read, 64 bytes.
    constexpr uint32_t kScaleBytes = 64, kScalesTile = 8;

    // The matrices that `rows` tile rows touch at most, of whose factors each has some.
    inline uint32_t scales_most(const Product& p, uint32_t rows) {
        return p.scale_step == 0 ? 1 : (rows + p.matrix - 2) / p.matrix + 1;
    }

    inline uint32_t scale_tiles(const Product& p) {
        return (scales_most(p, p.block_m) * p.block_n + kScalesTile - 1) / kScalesTile;
    }

    constexpr uint32_t kOnesBytes = 2048;  // a tile whose column 0 is ones
    constexpr uint32_t kRawBytes = 128;    // 32 elements of a bias, as they are read

    // Blocks one after the other that take the same bias, and how many are in L1.
    inline uint32_t bias_serves(const Product& p) {
        return p.across == 1 ? p.down : 1;
    }

    inline uint32_t bias_places(const Product& p) {
        return p.across == 1 && p.turns == 1 ? 1 : 2;
    }

    // Of a gathered b: the channel tiles whose taps some of its columns are.
    inline Band channels_of(const Product& p, const Band& columns) {
        const uint32_t first = columns.first / p.fan;
        return {first, (columns.first + columns.count - 1) / p.fan - first + 1};
    }

    // Where the part of the table is by which compute selects a chunk of block row
    // `row_block` from the tiles at `from` (its words: Copies::parts_of_picks()).
    inline uint32_t part_at(
        const Product& p, uint32_t arena, uint32_t from, uint32_t row_block
    ) {
        if (p.tables == 0) {
            return from + p.at_table;
        }
        return arena + p.at_table + row_block % p.tables * p.table_pages * kTablePage;
    }

    constexpr uint32_t kPatternBytes = tile_bytes(kBfp4);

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

    // Whether mover `mover` of core `core` reads and casts pages of a (`left`) or b.
    inline bool casts(
        const Product& p, const Seat& here, uint32_t core, bool left, uint32_t mover
    ) {
        const uint32_t lane = mover ^ (left ? p.swapped : 1 ^ p.swapped);
        return (
            lane < (left ? p.lanes_a : p.lanes_b) &&
            (left ? here.a : here.b).caster(mover, p.grid_x) == core
        );
    }

    // Whether mover A makes the bias' tiles in core `core`: where mover B casts, or may
    // send on, and A does not cast or all blocks wait for what B casts.
    inline bool bias_by_a(const Product& p, const Seat& here, uint32_t core) {
        if (!p.biased || p.gather != kNone) {
            return false;
        }
        bool busy[2] = {};
        for (uint32_t i = 0; i < 4; ++i) {
            busy[i >> 1] |= casts(p, here, core, (i & 1) != 0, i >> 1);
        }
        return (
            busy[0] ? busy[1] && (p.swapped ? p.held_a : p.held_b) : busy[1] || p.relays
        );
    }

    // Where they lie: behind the sums, as if they were more tiles of them.
    inline uint32_t scale_place(const Product& p) {
        return p.at_sum + uint32_t(p.block_m) * p.block_n * kSumBytes;
    }

    // Which of the block's matrices, by their factors, its tile row `row` is of.
    inline uint32_t scale_of(
        const Product& p, const ProductBlock& block, uint32_t row
    ) {
        const uint32_t first = block.rows.first;
        return p.scale_step == 0 ? 0 : (first + row) / p.matrix - first / p.matrix;
    }

    // Column `j` of the sums of batch `run` in b, or in the bias: which pages it is of,
    // and which one of them.
    struct Column {
        uint32_t address, page;
    };

    inline Column column_of(
        const Product& p, const Pages& pages, const Twin& twin, uint32_t run, uint32_t j
    ) {
        const bool second = (j & p.pairs) != 0;
        const int32_t page = (
            batch_page(pages, run) + static_cast<int32_t>(j >> p.pairs) * pages.column +
            (second ? twin.first - pages.first : 0)
        );
        return {second ? twin.address : pages.address, static_cast<uint32_t>(page)};
    }

    // The page of the result's tile [i, j] of batch `run`.
    inline uint32_t result_page(
        const Product& p, uint32_t run, uint32_t i, uint32_t j
    ) {
        int32_t page = batch_page(p.out, run) + static_cast<int32_t>(i) * p.out.row;
        if (p.fan > 1) {
            const uint32_t channel = j / p.fan;
            page += static_cast<int32_t>(j - channel * p.fan) * p.out.tap;
            j = channel;
        }
        return page + static_cast<int32_t>(j) * p.out.column;
    }

    // Whether tile `tile` of a block of the result holds sums of a's rows, and then
    // which 32 elements of the line at `total` they are.
    inline bool is_total(const Product& p, const ProductBlock& block, uint32_t tile) {
        const uint32_t wide = block.columns.count;
        return has_totals(p, block.columns) && (tile + 1) % wide == 0;
    }

    inline uint32_t total_place(const ProductBlock& block, uint32_t tile) {
        return block.rows.first + tile / block.columns.count;
    }

    // The page of tile `tile` of a block of the result, its tiles row-major.
    inline uint32_t out_page(
        const Product& p, const ProductBlock& block, uint32_t tile
    ) {
        const uint32_t wide = block.columns.count >> p.pairs;
        const uint32_t i = tile / wide, j = tile - i * wide;
        return (
            result_page(
                p, block.run, block.rows.first + i, (block.columns.first >> p.pairs) + j
            )
        );
    }

}  // namespace nn
