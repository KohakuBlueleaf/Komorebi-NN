// y = (x - mean) rstd weight + bias over groups of columns and all rows of an image. An
// image is a matrix of tiles, a row a pixel, a column a channel; a cell is the fewest
// of its tile columns that hold whole groups. A core has an even run of the tiles, down
// a tile column, then the next: it adds up its own by column, tells the cores it shares
// a cell with, and makes y of the tiles it still holds.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
#include "../common/team.h"
#include "../contract/product.h"

namespace nn {

    // How the tiles are shared out.
    struct CellGrid {
        uint32_t cores;
        uint32_t images, rows, wide;  // tile rows and tile columns of an image
        uint32_t cell;                // tile columns of a cell, but an image's last
        uint32_t down;  // the runs go down the grid, so many cores; 0: along

        // Which run is a core's, and whose is a run. DRAM serves the grid's near lines
        // of cores first: a cell's cores are of all lines, so that no cell is late.
        uint32_t run_of(uint32_t core) const {
            if (down == 0) {
                return core;
            }
            const uint32_t along = cores / down, line = core / along;
            return (core - line * along) * down + line;
        }

        uint32_t core_of(uint32_t run) const {
            if (down == 0) {
                return run;
            }
            const uint32_t column = run / down;
            return (run - column * down) * (cores / down) + column;
        }

        uint32_t image_tiles() const {
            return rows * wide;
        }

        uint32_t cells() const {  // of an image
            return (wide + cell - 1) / cell;
        }

        uint32_t tiles() const {
            return images * image_tiles();
        }

        // The first tile of a run. Tiles times cores are fewer than 2^32: a
        // card's memory holds no 35 million tiles.
        uint32_t first(uint32_t run) const {
            return tiles() * run / cores;
        }

        uint32_t owner(uint32_t tile) const {
            uint32_t run = tile * cores / tiles();
            while (run + 1 < cores && first(run + 1) <= tile) {
                ++run;
            }
            return run;
        }

        // The tile column of a tile, among those of all images.
        uint32_t column_of(uint32_t tile) const {
            return tile / rows;
        }

        uint32_t cell_of(uint32_t tile) const {
            const uint32_t column = column_of(tile), image = column / wide;
            return image * cells() + (column - image * wide) / cell;
        }

        // The tiles of a cell.
        Band band_of(uint32_t number) const {
            const uint32_t image = number / cells(), k = number - image * cells();
            const uint32_t column = k * cell, left = wide - column;
            return {(image * wide + column) * rows, (left < cell ? left : cell) * rows};
        }

        // The runs with tiles of a cell.
        Team team_of(uint32_t number) const {
            const Band tiles = band_of(number);
            const uint32_t from = owner(tiles.first);
            const uint32_t count = owner(tiles.first + tiles.count - 1) - from + 1;
            return {from, count, Team::square(count)};
        }
    };

    // What the blocks of a normalisation of groups and of its gradients have alike.
    // Places in the arena are in bytes from its start.
    struct GroupWork {
        uint32_t x, x_page, g, g_page;  // bank addresses, and the views' first pages
        uint32_t y, y_page;             // the result, of x's shape: y, or dx
        uint32_t weight, weight_page;   // dense, a value a column
        CellGrid grid;
        uint32_t high;      // tile rows of a matrix: an image is one or several
        uint32_t lines;     // rows of a matrix' last tile row
        uint32_t channels;  // columns of an image
        uint32_t group;     // columns of a group
        uint32_t over;      // 1 / the elements of a group, fp32 bits
        uint32_t tensors;   // read together: x, or x and g
        uint32_t batch;     // the most tiles of each brought to the registers together
        uint32_t kept;      // tiles of a core that stay in L1 from sums to the result
        uint32_t places;    // of batches, for tiles that are read twice
        uint32_t senders;   // the most parts of a cell a core hears, both hops
        uint32_t share;     // bytes of a cell's parts, a multiple of 16
        uint32_t at_batches, at_notes, at_affine, at_page, at_factors, at_parts;
        uint32_t at_came, at_tiles;
        uint8_t type, weight_type, bias_type, weighted;  // `type`: of all tiles

        uint32_t page_bytes() const {
            return kPageItems << item_shift(type);
        }

        // Of a tile of each tensor.
        uint32_t set_bytes() const {
            return tensors * page_bytes();
        }

        uint32_t groups() const {  // of an image
            return channels / group;
        }

        uint32_t cell_groups() const {  // of a cell, but an image's last
            const uint32_t all = groups(), whole = grid.cell * 32 / group;
            return whole < all ? whole : all;
        }

        // Of cell `k` of an image.
        Band groups_of(uint32_t k) const {
            const uint32_t first = k * cell_groups(), left = groups() - first;
            return {first, left < cell_groups() ? left : cell_groups()};
        }

        // The page of tile `tile` of the runs, from the view's first.
        uint32_t page_of(uint32_t tile) const {
            const uint32_t column = grid.column_of(tile), image = column / grid.wide;
            const uint32_t row = tile - column * grid.rows;
            return (image * grid.rows + row) * grid.wide + column - image * grid.wide;
        }
    };

    // The block of the normalisation.
    struct GroupNorm : GroupWork {
        uint32_t bias, bias_page;  // as the weight
        uint32_t mean, rstd;       // dense fp32, `stats` values an image
        uint32_t stats;            // an image's groups, up to a multiple of four
        uint32_t eps;              // fp32 bits
        uint32_t at_lines;
    };

    // What a core has of a group, and sends: elements, mean, squared distances from it.
    // Once those of all cores are joined: mean and rstd.
    struct GroupPart {
        float count, mean, squares, rstd;
    };

    constexpr uint32_t kBatch = 4;          // GroupNorm's `batch`
    constexpr uint32_t kAffineBytes = 128;  // for a tile column's 32 weights, or biases

    // Tiles of a run that lie below one another in the image and side by side in L1;
    // of two tensors, those of x and then those of g.
    struct GroupBatch {
        uint32_t data, tile, count;
        uint32_t flags;  // BatchFlag
    };

    enum BatchFlag : uint32_t {
        kColumnBegins = 1,  // the first of the run's in its tile column
        kColumnEnds = 2,
        kRaggedRows = 4,  // one tile, of a matrix' last rows
        kReadTwice = 8,
    };

    // The word that names a batch to compute: its place, and this for making y of it.
    constexpr uint32_t kMakes = 1;

    // A core's run cut in batches.
    class Batches {
    public:
        Batches(const GroupWork& p, uint32_t run) :
            p_(p), first_(p.grid.first(run)), end_(p.grid.first(run + 1)) {
            again();
        }

        void again() {
            at_ = first_;
        }

        bool next(GroupBatch& batch) {
            if (at_ >= end_) {
                return false;
            }
            const uint32_t rows = p_.grid.rows, row = at_ % rows, in = row % p_.high;
            const uint32_t whole = p_.high - (p_.lines != 32);
            uint32_t end = at_ - row + rows;
            end = end < end_ ? end : end_;
            uint32_t count = end - at_;
            batch.flags = at_ == first_ || row == 0 ? kColumnBegins : 0;
            if (in == whole) {
                count = 1;
                batch.flags |= kRaggedRows;
            } else if (whole - in < count) {
                count = whole - in;
            }
            count = count < p_.batch ? count : p_.batch;
            const uint32_t from = at_ - first_;
            if (from >= p_.kept) {
                batch.flags |= kReadTwice;
            } else if (p_.kept - from < count) {
                count = p_.kept - from;
            }
            batch.tile = at_;
            batch.count = count;
            at_ += count;
            batch.flags |= at_ == end ? kColumnEnds : 0;
            return true;
        }

    private:
        const GroupWork& p_;
        const uint32_t first_, end_;
        uint32_t at_;
    };

    // What pack tells mover B: pages of y, `step` from each other, or statistics.
    struct GroupNote {
        uint32_t data, address, page, count, step;
        uint32_t bytes;         // of a page
        uint32_t offset, part;  // where in the page `part` bytes go
    };

    // The statistics of a cell go out as one or two notes each: a page may end inside.
    constexpr uint32_t stat_notes(uint32_t first, uint32_t count) {
        return first % kPageItems + count > kPageItems ? 2 : 1;
    }

    static_assert(sizeof(GroupPart) == 16 && sizeof(GroupBatch) == 16);
    static_assert(sizeof(GroupNote) == 32);
    constexpr uint32_t kColumnsAt = 256;  // after the block: two values a column of a tile
    constexpr uint32_t kGroupHeadBytes = kColumnsAt + 2 * 128;
    static_assert(sizeof(GroupNorm) <= kColumnsAt);

    // A core's work among the cells, as the movers and compute both see it.
    struct GroupSeat {
        uint32_t first, end;  // tiles
        uint32_t first_cell, last_cell;
        uint32_t sides;  // cells shared with others may be: 1 or 2

        GroupSeat(const GroupWork& p, uint32_t run) :
            first(p.grid.first(run)), end(p.grid.first(run + 1)) {
            first_cell = p.grid.cell_of(first);
            last_cell = p.grid.cell_of(end - 1);
            sides = first_cell == last_cell ? 1 : 2;
        }

        uint32_t cell(uint32_t side) const {
            return side == 0 ? first_cell : last_cell;
        }

        // Whether this core writes a cell's statistics: it has the cell's first tile.
        bool tells(const GroupWork& p, uint32_t cell) const {
            const uint32_t tile = p.grid.band_of(cell).first;
            return tile >= first && tile < end;
        }

        // Where a cell's statistics begin among those of all images, and how many.
        Band stats(const GroupNorm& p, uint32_t cell) const {
            const uint32_t image = cell / p.grid.cells();
            const Band groups = p.groups_of(cell - image * p.grid.cells());
            return {image * p.stats + groups.first, (groups.count + 3) & ~3u};
        }

        uint32_t notes(const GroupNorm& p) const {
            uint32_t count = 0;
            for (uint32_t cell = first_cell; cell <= last_cell; ++cell) {
                if (tells(p, cell)) {
                    const Band to = stats(p, cell);
                    count += 2 * stat_notes(to.first, to.count);
                }
            }
            return count;
        }
    };

    // The cells a run shares with others: worked out once, while the first tiles come.
    struct GroupTeams {
        struct Side {
            Team team;
            TeamSeat seat;
            bool shared;
        };

        const GroupSeat here;
        const Side sides[2];

        GroupTeams(const GroupWork& p, uint32_t run) :
            here(p, run), sides{side(p, run, 0), side(p, run, 1)} {
        }

    private:
        Side side(const GroupWork& p, uint32_t run, uint32_t which) const {
            const Team team = p.grid.team_of(here.cell(which));
            const bool shared = team.count > 1 && which < here.sides;
            return {team, TeamSeat(team, run), shared};
        }
    };

}  // namespace nn
