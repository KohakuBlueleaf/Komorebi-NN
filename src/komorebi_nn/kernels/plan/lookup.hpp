// Plans a lookup by an index: by the lookup's kernel, or as a move that walks the index
// (plan/move.hpp), whichever takes less time.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

#include "../lookup/lookup.h"
#include "move.hpp"

namespace nn::plan {

    class LookupPlanner {
    public:
        LookupPlanner(
            const View& from,
            size_t dim,
            const View& index,
            const View& to,
            const Card& card
        ) :
            card_(card) {
            fits_ = shape(from, dim, index, to);
        }

        // Seconds a bank is busy with a request. Measured: under some 500 bytes the
        // requests count, not their bytes.
        static double request(double bytes) {
            return std::max(16e-9, 8e-9 + bytes * 1.45e-11);
        }

        // The same of whole tiles down a column, which lie apart in their bank: half
        // the bytes a second of neighbours'.
        static double apart(double bytes) {
            return std::max(request(bytes), bytes * 3.1e-11 - 1e-8);
        }

        // The same of a row's piece out of a source in rows.
        static double of_row(double bytes) {
            return std::max({2e-8, 1.1e-8 + bytes * 2e-11, bytes * 2.5e-11});
        }

        // The seconds of the move that walks the index instead: a request for every row
        // asked of a tile, or for every element.
        double walk() const {
            const double pages = double(p_.matrices) * rows_ * columns_;
            const double cores = std::min<double>(card_.cores, pages);
            if (p_.look.way == kRowsByTile) {
                const double line = 256 * item_bytes() + 64, asked = 32 * pages;
                return (
                    kWalkStart +
                    std::max(
                        1.1 * asked * request(line) / card_.banks,
                        asked / cores * 1.4e-7
                    )
                );
            }
            const double page = (
                std::min(p_.look.high, 32u) * std::min(p_.look.wide, 32u)
            );
            return (
                kWalkStart +
                std::max(
                    page * pages * request(64) / card_.banks,
                    std::ceil(pages / cores) * page * kWalkElement
                )
            );
        }

        // The best cut and its seconds; none: not such a lookup, or none fits L1.
        std::optional<std::pair<Lookup, double>> plan() {
            if (!fits_) {
                return std::nullopt;
            }
            double least = INFINITY;
            Lookup best{};
            const auto hold = [&](Lookup p) {
                if (const double time = lay(p); time < least) {
                    least = time;
                    best = p;
                }
            };
            const Lookup& all = p_.look;
            const uint32_t pages = across(all) ? columns_ : rows_;
            for (uint32_t chunks = 1; chunks <= pages; chunks = chunks * 5 / 4 + 1) {
                Lookup p = all;
                p.chunk = (pages + chunks - 1) / chunks;
                if (all.way == kRowsOfRows) {
                    hold(p);
                } else if (all.way == kRowsByTile) {
                    p.part_tiles = std::min(kLookupBatch, 32u >> p.item);
                    p.strips = kLookupStrips;
                    p.parts = 1;
                    hold(p);
                } else if (all.way == kPickAcross) {
                    for (const uint32_t band : {32, 16, 8, 4}) {
                        p.band = band;
                        p.parts = 32 / band;
                        p.part_tiles = p.tiles;
                        hold(p);
                    }
                } else {
                    for (const uint32_t halves : {1, 2}) {
                        for (uint32_t parts = 1; parts <= 16; parts *= 2) {
                            p.halves = halves;
                            p.lines = halves == 1 ? columns_ : (p.wide + 15) / 16;
                            p.parts = parts;
                            p.part_tiles = (p.tiles + parts - 1) / parts;
                            p.parts = (p.tiles + p.part_tiles - 1) / p.part_tiles;
                            hold(p);
                        }
                    }
                }
            }
            if (least == INFINITY) {
                return std::nullopt;
            }
            return std::pair{best, least};
        }

        uint32_t cores(const Lookup& p) const {
            return std::min(card_.cores, p.units);
        }

    private:
        // Fitted to the kernel's times on a P150A: a command's beginning and end;
        // pack's 1,024 elements, or a row of 32; a row's place in the lists.
        static constexpr double kStart = 6e-6, kWalkStart = 1.05e-5;
        static constexpr double kWalkElement = 3.8e-7;
        static constexpr double kPage = 4.9e-6, kRow = 2e-8, kRowItem = 1.3e-8;
        static constexpr double kLink = 1.3e-8, kHead = 1e-9;
        static constexpr double kCoreBytes = 4e10;  // a second, that one core reads
        static constexpr double kAsk = 3.5e-8;      // a request of a core's mover
        static constexpr double kTile = 5e-7, kLoop = 2e-8;  // of rows: a page, a row

        // Whether a line of units is a tile row of the output.
        static bool across(const Lookup& p) {
            return p.way == kPickAcross || p.way == kRowsOfRows;
        }

        double item_bytes() const {
            return 1 << p_.look.item;
        }

        // The outer dims as one, its step; false: they are not even.
        static bool as_one(const View& view, size_t dims, int64_t& step) {
            int64_t count = 1;
            step = 0;
            for (size_t i = dims; i-- > 0;) {
                const int64_t size = view.sizes[i];
                if (size == 1) {
                    continue;
                }
                if (count == 1) {
                    step = view.strides[i];
                } else if (view.strides[i] != step * count) {
                    return false;
                }
                count *= size;
            }
            return true;
        }

        bool shape(const View& from, size_t dim, const View& index, const View& to) {
            const size_t rank = to.sizes.size();
            const Store &source = from.store, &out = to.store;
            if (
                rank < 2 || dim + 2 < rank || !out.tiles || source.type != out.type ||
                (out.type != kBf16 && out.type != kFp32) || index.store.tiles ||
                !in_order(to) || to.sizes[rank - 1] != out.width() ||
                to.sizes[rank - 2] != out.height()
            ) {
                return false;
            }
            const int64_t length = from.sizes[dim];
            const int64_t high = from.sizes[rank - 2], wide = from.sizes[rank - 1];
            const int64_t row = high > 1 ? from.strides[rank - 2] : 0;
            if (wide > 1 && from.strides[rank - 1] != 1) {
                return false;
            }
            // tiles: whole ones from the first on
            const int64_t width = source.tiles ? source.width() : 1;
            const int64_t height = source.tiles ? source.height() : 1;
            const Place at = source.tiles ? place_of(source, from.offset) : Place{};
            if (
                source.tiles
                    ? (high > 1 && row != width) || at.r % 32 != 0 || at.c % 32 != 0 ||
                        at.r + high > height || at.c + wide > width
                    : dim + 2 != rank || row < 0 || row > INT32_MAX
            ) {
                return false;
            }
            View by = index;
            by.sizes = to.sizes;
            for (size_t i = 0; i < rank; ++i) {
                by.strides[i] = index.sizes[i] == 1 ? 0 : index.strides[i];
            }
            int64_t matrix = 0, index_matrix = 0;
            if (
                !as_one(from, rank - 2, matrix) ||
                !as_one(by, rank - 2, index_matrix) || matrix % (width * height) != 0 ||
                matrix < 0 || index_matrix < 0
            ) {
                return false;
            }
            const Side in = side_of(source), made = side_of(out);
            Lookup& p = p_.look;
            p = {};
            const int64_t along = by.strides[rank - 1], down = by.strides[rank - 2];
            const bool one_wide = to.sizes[rank - 1] == 1;
            const bool one_high = to.sizes[rank - 2] == 1;
            if (down < 0 || (!one_wide && along != 1 && along != 0)) {
                return false;
            }
            if (dim + 1 == rank) {
                if (!one_wide && along != 1) {
                    return false;
                }
                p.way = kPickAcross;
                p.shared = !one_high && down == 0;
            } else if (source.tiles && (along == 1 || one_wide)) {
                p.way = kPickDown;
            } else if ((along == 0 || one_wide) && (one_high || down == 1)) {
                p.way = source.tiles ? kRowsByTile : kRowsOfRows;
            } else {
                return false;
            }
            p.from = source.address;
            p.to = out.address;
            p.index = index.store.address;
            if (source.tiles) {
                p.from_first = at.m * in.matrix + at.r / 32 * in.wide + at.c / 32;
                p.from_wide = in.wide;
                p.from_matrix = matrix / (width * height) * in.matrix;
            } else {
                p.from_first = from.offset;
                p.from_wide = row;
                p.from_matrix = matrix;
            }
            p.to_wide = made.wide;
            p.to_matrix = made.matrix;
            p.index_first = index.offset;
            p.index_row = down;
            p.index_matrix = index_matrix;
            p.length = length;
            p.high = out.height();
            p.wide = out.width();
            p.item = item_shift(out.type);
            p.tiles = (length + 31) / 32;
            p.halves = 1;
            p.band = 32;
            rows_ = (p.high + 31) / 32;
            columns_ = made.wide;
            p.lines = across(p) ? rows_ : columns_;
            p_.matrices = made.pages / made.matrix;
            // the numbers the kernel counts in 32 bits, the lists' rows in 16
            return (
                length <= INT32_MAX / 32 && index.store.count() < int64_t(1) << 30 &&
                source.count() <= UINT32_MAX && from.offset >= 0 && index.offset >= 0 &&
                made.pages < int64_t(1) << 24
            );
        }

        // Lays out L1 for a cut and gives its seconds; infinite: it does not fit.
        double lay(Lookup& p) const {
            const uint32_t page = kPageItems << p.item, room = kOutsideMade;
            const uint32_t line = across(p) ? columns_ : rows_;
            p.chunks = (line + p.chunk - 1) / p.chunk;
            const uint64_t units = uint64_t(p_.matrices) * p.lines * p.chunks;
            const uint32_t rows = across(p) ? 32 : 32 * p.chunk;
            const uint32_t columns = across(p) ? 32 * p.chunk : 32 / p.halves;
            if (
                units * card_.cores > UINT32_MAX || rows >= kNoRow ||
                (p.way == kRowsByTile && p.tiles > 0xFFFF) ||
                (p.way == kPickAcross && p.shared == 0 && p.index_row > INT32_MAX / 128)
            ) {
                return INFINITY;
            }
            p.units = units;
            uint64_t index = 0, strip = 0;
            uint32_t heads = 0;
            if (p.way == kRowsOfRows) {  // where a unit's rows lie; the index itself
                index = 4 * 32;
                heads = 4 * kPageItems + 64;
                strip = 32 * ((uint64_t(columns) << p.item) + 64);
            } else if (p.way == kRowsByTile) {
                index = 4 * rows + 64;
                heads = (
                    (lookup_heads(p.tiles) + std::min(rows, p.tiles) + 31) / 32 * 64
                );
                strip = uint64_t(p.part_tiles) * page;
            } else {
                index = uint64_t(4 * columns + 64 + 64) * (p.shared ? 1 : rows) + 64;
                strip = (
                    p.way == kPickAcross
                        ? uint64_t(p.tiles) * p.band * 32 << p.item
                        : uint64_t(p.part_tiles) * page / p.halves
                );
            }
            if (strip > room || (p.way == kRowsOfRows && 32 * pieces(p) > 255)) {
                return INFINITY;  // 255: the reads a transaction id counts
            }
            p.index_bytes = (index + 63) / 64 * 64;
            p.strip_bytes = strip;
            const uint64_t unit = uint64_t(p.index_bytes) + uint64_t(p.chunk) * page;
            const auto fits = [&](uint32_t slots, uint32_t strips) {
                return (
                    kLookupHeadBytes + heads + slots * unit +
                        uint64_t(strips) * p.strip_bytes <=
                    room
                );
            };
            const uint32_t cores = std::min<uint64_t>(card_.cores, units);
            const uint32_t each = (units + cores - 1) / cores;  // of the fullest core
            p.slots = std::min(each, p.way == kRowsOfRows ? kLookupSlots : 2);
            if (across(p) || p.way == kPickDown) {
                p.strips = 2;
            }
            if (p.way == kRowsOfRows) {  // a strip a unit
                while (p.slots > 0 && !fits(p.slots, p.slots)) {
                    --p.slots;
                }
                p.strips = p.slots;
                if (p.slots == 0) {
                    return INFINITY;
                }
            }
            while (!fits(p.slots, p.strips)) {
                if (p.way == kRowsByTile ? p.strips > 2 : p.strips > 1) {
                    --p.strips;
                } else if (p.slots > 1) {
                    --p.slots;
                } else {
                    return INFINITY;
                }
            }
            p.at_index = kLookupHeadBytes;
            p.at_heads = p.at_index + p.slots * p.index_bytes;
            p.at_strips = p.at_heads + heads;
            p.at_out = p.at_strips + p.strips * p.strip_bytes;
            return seconds(p, each, rows);
        }

        // The slower of the banks, which serve all units' requests, and the fullest
        // core.
        double seconds(const Lookup& p, uint32_t each, uint32_t rows) const {
            if (p.way == kRowsOfRows) {
                return seconds_of_rows(p, each);
            }
            const double page = kPageItems << p.item, pages = p.chunk;
            const double columns = p.way == kPickAcross ? 32 * p.chunk : 32 / p.halves;
            double loads = 0, bytes = page, busy = 0, runs = 1, run = 4 * rows;
            if (p.way == kRowsByTile) {
                // the tiles that so many rows ask for, by chance
                const double tiles = p.tiles, asked = std::min(rows, p.high);
                loads = tiles * (1 - std::pow(1 - 1 / tiles, asked));
                busy = (
                    asked * (kRow + kRowItem * p.item + kLink) +
                    pages * page / kCoreBytes
                );
            } else {
                const uint32_t pieces = (
                    p.way == kPickDown ? p.halves : (p.band < 16 ? 64 : 32) / p.band
                );
                if (p.way == kPickAcross) {
                    bytes = p.band == 32 ? page : page / pieces;
                } else if (p.halves == 2) {
                    bytes = page / 4;
                }
                loads = double(p.tiles) * pieces;
                if (p.parts == 1) {  // units of one line use a core's strip again
                    loads *= std::min(1.0, 1.0 / each + 1.0 / p.chunks);
                }
                busy = (
                    pages * kPage / p.halves * (p.shared ? 0.55 : 1) *
                    (p.way == kPickDown ? p.parts : 1)
                );
                run = 4 * columns;
                if (!p.shared && p.index_row == columns) {
                    run *= rows;
                } else if (!p.shared) {
                    runs = rows;
                }
            }
            const double requests = (
                loads * (p.way == kPickAcross ? request(bytes) : apart(bytes)) +
                runs * std::ceil(run / 4096) * request(std::min(run, 4096.0)) +
                pages * p.halves * request(p.halves == 2 ? page / 4 : page)
            );
            const double brought = loads * std::max(bytes / kCoreBytes, kAsk);
            const double banks = p.units * requests / card_.banks;
            // the first strip is waited for, the others come while pack works
            const double first = (
                brought / std::ceil(double(p.tiles) / p.part_tiles) /
                (p.way == kPickAcross ? p.parts : 1)
            );
            const double loads_left = each * brought - first;  // one strip: in turns
            const double core = (
                p.strips == 1
                    ? each * busy + loads_left
                    : std::max(each * busy, loads_left)
            );
            const double heads = p.way == kRowsByTile ? p.tiles * kHead : 0;
            return (
                kStart + heads + first + std::max(banks, core) +
                std::min(banks, core) / 4
            );
        }

        // Whether a unit's rows, out of a source in rows, all begin where a page of it
        // or an even part of one does: none goes past a page's end but at the next.
        static bool even(const Lookup& p) {
            const uint32_t items = 32 * p.chunk, wide = p.from_wide;
            return (
                p.from_first % kPageItems == 0 && p.from_matrix % kPageItems == 0 &&
                (wide % kPageItems == 0 || kPageItems % wide == 0) &&
                (items % kPageItems == 0 || kPageItems % items == 0)
            );
        }

        // The most reads of a row of a unit.
        static uint32_t pieces(const Lookup& p) {
            return (32 * p.chunk + kPageItems - 1) / kPageItems + (even(p) ? 0 : 1);
        }

        double seconds_of_rows(const Lookup& p, uint32_t each) const {
            const double page = kPageItems << p.item, pages = p.chunk;
            const double full = pages * 32 / kPageItems;  // pages that a row is long
            const double reads = 32 * (even(p) ? std::ceil(full) : 1 + full);
            const double bytes = pages * page / reads;
            const double busy = (
                std::max(
                    pages * (p.item == 2 ? 2 : 1) * kTile + 32 * kLoop, reads * kAsk
                )
            );
            const double banks = (
                p.units * (reads * of_row(bytes) + pages * request(page)) / card_.banks
            );
            const double core = each * std::max(busy, reads * bytes / kCoreBytes);
            return kStart + std::max(banks, core) + std::min(banks, core) / 4;
        }

        struct All {
            Lookup look;
            uint32_t matrices;
        };

        const Card& card_;
        All p_{};
        uint32_t rows_ = 0, columns_ = 0;  // tile rows and columns of an output matrix
        bool fits_ = false;
    };

    // to[.., i, ..] = from[.., index[.., i, ..], ..] along `dim`, as plan_gather.
    inline void plan_lookup(
        const View& from,
        size_t dim,
        const View& index,
        const View& to,
        const Card& card,
        std::vector<Command>& commands
    ) {
        LookupPlanner planner(from, dim, index, to, card);
        const auto found = planner.plan();
        if (!found || (from.store.tiles && found->second >= planner.walk())) {
            plan_gather(from, dim, index, to, card, commands);
            return;
        }
        Command command;
        command.kernel = Kernel::lookup;
        command.cores = planner.cores(found->first);
        command.reads = {from.store.address, index.store.address};
        command.writes = {to.store.address};
        command.indexed = true;
        command.block = bytes_of(found->first);
        commands.push_back(std::move(command));
    }

}  // namespace nn::plan
