// Pixels of a result made of pixels of an image, all channels alike: weighed, or moved
// and the largest of them kept. An image is tiles of 32 pixels in a row by 32 channels.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"
#include "../contract/product.h"

namespace nn {

    // A result tile row is a sum of weights times tile rows of the image, or the
    // largest over the taps of a window of its pixels moved there.
    enum WindowWay : uint8_t { kWeighs, kMoves };

    // Pages of images: that of image n, tile row r, channel tile c.
    struct ImagePages {
        uint32_t address;
        int32_t first, image, row, column;

        uint32_t page(uint32_t n, uint32_t r, uint32_t c) const {
            return first + n * image + r * row + c * column;
        }
    };

    // `count` images, planes, side by side in the channels of one, their tile rows
    // counted as one's: `line` of a line of pixels, of each `side` planes in turn.
    struct WindowPlanes {
        uint16_t count, side, line;
        uint16_t each;  // channel tiles of a plane that lie together

        struct Row {
            uint32_t row, plane;
        };

        Row at(uint32_t k) const {
            if (count == 1) {
                return {k, 0};
            }
            const uint32_t lines = uint32_t(line) * side;
            const uint32_t whole = uint32_t(line) * count;
            const uint32_t block = k / whole, in = k - block * whole;
            const uint32_t outer = in / lines, near = in - outer * lines;
            const uint32_t row = near / side;
            return {block * line + row, outer * side + near - row * side};
        }

        // at()'s inverse.
        uint32_t of(uint32_t row, uint32_t plane) const {
            const uint32_t block = row / line, outer = plane / side;
            return (
                (block * count + outer * side) * line + (row - block * line) * side +
                plane - outer * side
            );
        }

        // The image's channel tile that is tile c of a plane.
        uint32_t column(uint32_t plane, uint32_t c) const {
            if (count == 1) {
                return c;
            }
            const uint32_t group = c / each;
            return (group * count + plane) * each + c - group * each;
        }
    };

    // Of each tile row of a result image: its pattern, the image's tile rows it takes,
    // `base` and `ahead` in all, and the first that it or a later one takes.
    struct WindowRow {
        uint16_t pattern, ahead;
        uint32_t base, low;
        int32_t place;  // added to the pattern's places
    };

    static_assert(sizeof(WindowRow) == 16);

    // The block; WindowRows follow it where `inlined`.
    struct Window {
        ImagePages from, values, places;
        WindowPlanes from_planes, to_planes;
        uint32_t table;      // its pages: WindowRows, patterns, the tile of -inf
        uint32_t patterns;   // the page they begin at
        uint32_t fill_page;  // kNoFill: no tap lies outside the image
        uint32_t images, rows, tall, columns;  // tile rows of a result and of an image
        uint32_t bands, across;                // cores: rows by channels
        uint32_t ring;                         // tile rows of images in L1
        uint32_t held, pattern_pages;          // patterns in L1, table pages of one
        uint32_t made;                         // result rows that have places
        uint32_t at_rows, at_fill, at_patterns, at_made, at_ring;
        uint32_t at_sent;   // mover A's word: groups it has written
        uint8_t way, wide;  // wide: channel tiles of a group
        uint8_t taps, inlined, located;
        uint8_t from_step, to_step;  // rows between a run's moves
        uint8_t share;               // of kTurns groups those that mover A writes
        uint32_t header;             // bytes of a pattern before its tiles
    };

    constexpr uint32_t kTurns = 8;
    constexpr uint32_t kNoFill = 0xFFFFFFFF;
    constexpr uint32_t kWindowPage = 2048;  // of the table, and a bf16 tile
    constexpr uint32_t kInlineRows = (kBlockBytes - sizeof(Window)) / sizeof(WindowRow);

    // A pattern: its count of sources, and of each its tile row past `base`; then from
    // `header` on a tile of weights for each.
    struct WeighPattern {
        uint32_t count;
        uint16_t source[2];
    };

    // Or: a word of what each two taps add to a place, the pieces, their runs; from
    // `header` on tiles of the first tap's places and, with `edges`, the first inside.
    struct MovePattern {
        uint16_t pieces;
        uint16_t edges;
        uint16_t offset[2];
    };

    // Rows of one source tile to one tap's.
    struct WindowPiece {
        uint16_t source;  // tile row past `base`; kFillTile: the tile of -inf
        uint8_t runs;
        uint8_t last;  // of the tap
    };

    constexpr uint16_t kFillTile = 0xFFFF;

    // A run in both within half a tile's rows.
    constexpr uint16_t window_run(uint32_t to, uint32_t from, uint32_t count) {
        return static_cast<uint16_t>(to | from << 5 | (count - 1) << 10);
    }

    // A core's share, and where things of it lie.
    struct WindowSeat {
        uint32_t first, end;       // result tile rows of all images
        uint32_t column, columns;  // channel tiles
        uint32_t groups;           // of a tile row

        WindowSeat(const Window& p, uint32_t rank) {
            const uint32_t band = rank / p.across, part = rank % p.across;
            const uint32_t all = p.images * p.rows;
            first = all * band /
                p.bands;  // 32 bits: a card's memory holds no 2^25 rows
            end = all * (band + 1) / p.bands;
            column = p.columns * part / p.across;
            columns = p.columns * (part + 1) / p.across - column;
            groups = (columns + p.wide - 1) / p.wide;
        }

        uint32_t kept_rows(const Window& p) const {
            return end - first < p.rows ? end - first : p.rows;
        }
    };

    // Whose the groups are, asked for each in turn: pack and both movers count alike.
    class WindowTurns {
    public:
        explicit WindowTurns(const Window& p) : share_(p.share) {
        }

        bool reader() {
            turn_ += share_;
            const bool is = turn_ >= kTurns;
            turn_ -= is ? kTurns : 0;
            return is;
        }

        // Mover A's of the first `groups`.
        static uint32_t reads_of(const Window& p, uint32_t groups) {
            return groups * p.share / kTurns;
        }

        // Tokens for mover A that pack adds for their number to be whole rings.
        static uint32_t left_of(const Window& p, const WindowSeat& here) {
            return -reads_of(p, (here.end - here.first) * here.groups) % kMadeTokens;
        }

    private:
        const uint32_t share_;
        uint32_t turn_ = 0;
    };

    // The WindowRows at hand of a core: from its first on, then from the image's first.
    // Both parts lie as in the table within 64 bytes, as a read from DRAM asks.
    class WindowRows {
    public:
        WindowRows(
            const Window& p, uint32_t block, uint32_t arena, const WindowSeat& here
        ) :
            rows_(
                reinterpret_cast<const WindowRow*>(
                    p.inlined ? block + sizeof(Window) : arena + p.at_rows
                )
            ),
            all_(p.rows),
            tall_(p.tall),
            skipped_(p.inlined ? 0 : here.first % p.rows),
            shift_(skipped_ % kInLine),
            again_((shift_ + all_ - skipped_ + kInLine - 1) / kInLine * kInLine) {
        }

        // Of tile row `row` of all images: goes on from the one asked for before.
        const WindowRow& at(uint32_t row) {
            while (row >= begin_ + all_) {
                begin_ += all_;
                ++image_;
            }
            const uint32_t local = row - begin_;
            return (
                rows_[local >= skipped_ ? local - skipped_ + shift_ : local + again_]
            );
        }

        // Where the first of the core's rows lies, and the image's first after them.
        uint32_t shift() const {
            return shift_;
        }

        uint32_t again() const {
            return again_;
        }

        // Where the image of the row asked for last begins, in tile rows of images.
        uint32_t tall() const {
            return image_ * tall_;
        }

        uint32_t image() const {
            return image_;
        }

        uint32_t local(uint32_t row) const {
            return row - begin_;
        }

        static constexpr uint32_t kInLine = 64 / sizeof(WindowRow);

    private:
        const WindowRow* rows_;
        const uint32_t all_, tall_, skipped_, shift_, again_;
        uint32_t begin_ = 0, image_ = 0;
    };

    static_assert(sizeof(Window) + 16 * sizeof(WindowRow) <= kBlockBytes);

}  // namespace nn
