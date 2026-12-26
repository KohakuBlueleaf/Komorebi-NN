// y = (x - mean) rstd weight + bias over groups of columns and all rows of an image. An
// image is a matrix of tiles, a row a pixel, a column a channel; a cell is the fewest
// of its tile columns that hold whole groups. A core has an even run of the tiles, down
// a tile column, then the next: it adds up its own by column, tells the cores it shares
// a cell with, and makes y of the tiles it still holds. The cells come in turns, each
// all cores' work: while y of one is written, the tiles of the next are read.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
#include "../common/tail.h"
#include "../common/team.h"
#include "../contract/product.h"

namespace nn {

    // How the tiles are shared out.
    struct CellGrid {
        uint32_t cores;
        uint32_t images, rows, wide;  // tile rows and tile columns of an image
        uint32_t cell;                // tile columns of a cell, but an image's last
        uint32_t down;          // the runs go down the grid, so many cores; 0: along
        uint32_t begin, count;  // the tiles shared out: of all cells, or of a turn's

        // Which run is a core's, and whose is a run.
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
            return begin + count * run / cores;
        }

        uint32_t owner(uint32_t tile) const {
            uint32_t run = (tile - begin) * cores / count;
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

    // The result's address where none is asked for: of the normalisation the mean and
    // the variance alone, of the gradients the sums by column.
    constexpr uint32_t kNoResult = 0xffffffff;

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
        uint32_t ahead;     // batches a core reads at once
        uint32_t kept;      // tiles of a core that stay in L1 from sums to the result
        uint32_t places;    // of batches, for tiles that are read twice
        uint32_t turns;     // the cells come in, at most kMostTurns
        uint32_t helps;     // whether mover A writes too once it has nothing to read
        uint32_t columns, cells;  // the most of a core, in all turns
        uint32_t senders;         // the most parts of a cell a core hears, both hops
        uint32_t share;           // bytes of a cell's parts, a multiple of 16
        uint32_t at_teams, at_batches, at_notes, at_affine, at_page, at_factors,
            at_parts;
        uint32_t at_came, at_tiles;
        uint8_t type, weight_type, bias_type, weighted;  // `type`: of all tiles

        uint32_t page_bytes() const {
            return kPageItems << item_shift(type);
        }

        bool makes() const {
            return y != kNoResult;
        }

        // The grid whose runs are the cells of turn `t`.
        CellGrid turn(uint32_t t) const {
            const uint32_t all = grid.images * grid.cells();
            const uint32_t from = all * t / turns, last = all * (t + 1) / turns - 1;
            CellGrid made = grid;
            made.begin = grid.band_of(from).first;
            const Band end = grid.band_of(last);
            made.count = end.first + end.count - made.begin;
            return made;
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

        // Where the parts of a turn's first or last cell of a core come to.
        uint32_t came(uint32_t t, uint32_t side) const {
            return at_came + (2 * t + side) * senders * share;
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
        uint32_t mean, rstd;       // dense fp32, `stats` values an image; without a
                                   // result rstd's place is the variance's
        uint32_t stats;            // an image's groups, up to a multiple of four
        uint32_t eps;              // fp32 bits
        uint32_t at_lines;
        Tail tail;  // y is this of the normalised values: bf16 only
    };

    // What a core has of a group, and sends: elements, mean, squared distances from it.
    // Once those of all cores are joined: mean and rstd.
    struct GroupPart {
        float count, mean, squares, rstd;
    };

    constexpr uint32_t kBatch = 4;          // GroupNorm's `batch`
    constexpr uint32_t kAffineBytes = 128;  // for a tile column's 32 weights, or biases

    constexpr uint32_t kMostTurns = 4;

    // Tiles of a run that lie below one another in the image and side by side in L1;
    // of two tensors, those of x and then those of g.
    struct GroupBatch {
        uint32_t data, tile;
        uint32_t page;  // the first one's, from the view's first
        uint8_t count;
        uint8_t flags;  // BatchFlag
        uint8_t turn;
        uint8_t column;  // the tile column's place among the core's
    };

    enum BatchFlag : uint32_t {
        kColumnBegins = 1,  // the first of the run's in its tile column
        kColumnEnds = 2,
        kRaggedRows = 4,  // one tile, of a matrix' last rows
        kReadTwice = 8,
        kTurnEnds = 16,
    };

    // The word that names a batch to compute: its place, and with these.
    constexpr uint32_t kMakes = 1;   // make y of it
    constexpr uint32_t kHelped = 2;  // which mover A writes

    // Other words between mover A and compute, about a turn, their number added.
    constexpr uint32_t kTurnParts = 16;  // to A: this core's parts are whole
    constexpr uint32_t kTurnLine = 32;   // its line's have come; to A: and are joined
    constexpr uint32_t kTurnWhole = 48;  // all have come: the statistics
    constexpr uint32_t kAddedTwice = 64;  // to A: a batch that is read twice is added up
    constexpr uint32_t kPlaceWords = 128;  // a batch's place is above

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

    // A core's work in a turn, as the movers and compute both see it. Mover A works it
    // out once, from the turn's before, and leaves it in L1.
    struct GroupSeat {
        CellGrid grid;
        uint32_t first, end;  // tiles
        uint32_t first_cell, last_cell;
        uint32_t sides;                       // cells shared with others may be: 1 or 2
        uint32_t tiles_before, cells_before;  // in the core's turns before
        uint32_t columns_before;
        uint32_t begins, ends;  // the first and the last tile column

        // `before`: the core's seat in the turn before; null in the first.
        GroupSeat(
            const GroupWork& p, uint32_t t, uint32_t run, const GroupSeat* before
        ) :
            grid(p.turn(t)),
            first(grid.first(run)),
            end(grid.first(run + 1)),
            first_cell(grid.cell_of(first)),
            last_cell(grid.cell_of(end - 1)),
            sides(first_cell == last_cell ? 1 : 2),
            tiles_before(before ? before->held_tiles() : 0),
            cells_before(before ? before->held(before->last_cell) + 1 : 0),
            columns_before(before ? before->place(before->ends) + 1 : 0),
            begins(grid.column_of(first)),
            ends(grid.column_of(end - 1)) {
        }

        // The tiles of the core up to this turn's end.
        uint32_t held_tiles() const {
            return tiles_before + end - first;
        }

        uint32_t cell(uint32_t side) const {
            return side == 0 ? first_cell : last_cell;
        }

        // The place of a cell, and of a tile column, among the core's.
        uint32_t held(uint32_t cell) const {
            return cells_before + cell - first_cell;
        }

        uint32_t place(uint32_t column) const {
            return columns_before + column - begins;
        }

        // The tile column in place `place`, among those of all images.
        uint32_t column(uint32_t place) const {
            return begins + place - columns_before;
        }

        // Whether this core writes a cell's statistics: it has the cell's first tile.
        bool tells(uint32_t cell) const {
            const uint32_t tile = grid.band_of(cell).first;
            return tile >= first && tile < end;
        }

        // Where a cell's statistics begin among those of all images, and how many.
        Band stats(const GroupNorm& p, uint32_t cell) const {
            const uint32_t image = cell / grid.cells();
            const Band groups = p.groups_of(cell - image * grid.cells());
            return {image * p.stats + groups.first, (groups.count + 3) & ~3u};
        }

        uint32_t notes(const GroupNorm& p) const {
            uint32_t count = 0;
            for (uint32_t cell = first_cell; cell <= last_cell; ++cell) {
                if (tells(cell)) {
                    const Band to = stats(p, cell);
                    count += 2 * stat_notes(to.first, to.count);
                }
            }
            return count;
        }
    };

    // The batches of a core's turn.
    class Batches {
    public:
        Batches(const GroupWork& p, const GroupSeat& here, uint32_t t) :
            p_(&p),
            here_(&here),
            turn_(t),
            at_(here.first),
            row_(here.first - here.begins * here.grid.rows),
            in_(row_ % p.high),
            page_(p.page_of(here.first)),
            column_(here.columns_before) {
        }

        bool next(GroupBatch& batch) {
            if (at_ >= here_->end) {
                return false;
            }
            const GroupWork& p = *p_;
            const uint32_t whole = p.high - (p.lines != 32);
            uint32_t end = at_ - row_ + p.grid.rows;
            end = end < here_->end ? end : here_->end;
            uint32_t count = end - at_;
            batch.flags = at_ == here_->first || row_ == 0 ? kColumnBegins : 0;
            if (in_ == whole) {
                count = 1;
                batch.flags |= kRaggedRows;
            } else if (whole - in_ < count) {
                count = whole - in_;
            }
            count = count < p.batch ? count : p.batch;
            const uint32_t from = place();
            if (from >= p.kept) {
                batch.flags |= kReadTwice;
            } else if (p.kept - from < count) {
                count = p.kept - from;
            }
            batch.tile = at_;
            batch.page = page_;
            batch.count = count;
            batch.turn = turn_;
            batch.column = column_;
            at_ += count;
            batch.flags |= at_ == end ? kColumnEnds : 0;
            batch.flags |= at_ == here_->end ? kTurnEnds : 0;
            // no division but at a tile column's end: this is for every batch
            row_ += count;
            in_ = in_ + count == p.high ? 0 : in_ + count;
            page_ += count * p.grid.wide;
            if (row_ == p.grid.rows) {
                row_ = in_ = 0;
                ++column_;
                page_ = at_ < here_->end ? p.page_of(at_) : 0;
            }
            return true;
        }

        // The place of the next tile among those the core holds.
        uint32_t place() const {
            return here_->tiles_before + at_ - here_->first;
        }

    private:
        const GroupWork* p_;
        const GroupSeat* here_;
        uint32_t turn_, at_;
        uint32_t row_, in_;  // of the tile column, and of its matrix
        uint32_t page_, column_;
    };

    // The cells of a turn that a run shares with others.
    struct GroupTeams {
        struct Side {
            Team team;
            TeamSeat seat;
            bool shared;
        };

        GroupSeat here;
        Side sides[2];

        GroupTeams(
            const GroupWork& p, uint32_t t, uint32_t run, const GroupSeat* before
        ) :
            here(p, t, run, before), sides{side(run, 0), side(run, 1)} {
        }

        // The hops its parts need to all cores: 0, 1 or 2.
        uint32_t hops() const {
            uint32_t most = 0;
            for (const Side& one : sides) {
                const uint32_t hops = !one.shared ? 0 : one.seat.lines == 1 ? 1 : 2;
                most = hops > most ? hops : most;
            }
            return most;
        }

    private:
        Side side(uint32_t run, uint32_t which) const {
            const Team team = here.grid.team_of(here.cell(which));
            const bool shared = team.count > 1 && which < here.sides;
            return {team, TeamSeat(team, run), shared};
        }
    };

}  // namespace nn
