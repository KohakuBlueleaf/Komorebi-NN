// The plan of a product, which a matmul and a convolution of any dimensions both are:
// of the ways to share it among the cores in blocks that fit their L1, the shortest.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "../common/groups.h"
#include "../contract/ends.h"
#include "../contract/product.h"
#include "move.hpp"
#include "recent.hpp"
#include "source.hpp"

namespace nn::plan {

    // Clock cycles of a core, as attention's planner counts them: fitted to the strip
    // heights of 36 shapes (tests/kernels/attention_times.py).
    struct Rates {
        double phases[4] = {36, 54, 72, 3600};  // a tile product, by Fidelity
        double issue = 70;                      // a page read by a mover
        double start = 9500;                    // a command, its first read and its end
        // the forward
        double tile = 200;     // a score tile, beside its products
        double dram = 210;     // bytes of keys and values a cycle, all banks together
        double feed = 200;     // a tile of keys and values along its strip
        double alone = 14000;  // a turn of a core with no strip to share its reads
        // The gradients in one command, fitted to the times of 441 of them.
        double pair_start = 24800;
        double pair = 910;      // a pair of tiles, beside its products
        double pair_row = 700;  // a tile row of queries, and each tile of its q
        double pair_wide = 1400;
        double exchange = 460;    // a round of sums between cores
        double share = 700;       // a tile of sums, added at the strip and written
        double pair_alone = 400;  // of a core with no strip
        double pair_dram = 481;   // bytes a cycle, all banks together
        // Those for long keys, a command by queries or by keys: 354 of them.
        double long_start = 29000;
        double long_turn = 600;
        double long_pair = 550;
        double long_sums = 2170;  // a block's sums: by queries of each row
        double long_row = 1490;   // by queries: a tile of a row's q
        double long_cast = 200;   // by keys: a row that comes, and each tile of it
        double long_turned = 127;
        double long_dram = 189;
        double long_first = 365;  // of the first blocks, for which compute waits
        uint32_t strip = 0;  // for measurements: the only strip height weighed; 0: all
    };

    // What the parts of a product take, in a core's clock cycles: fitted to the
    // measured times of some 11,000 plans of 870 products.
    struct Costs {
        double phase = 16;     // of a tile product in the matrix unit
        double unpacked = 16;  // a tile of a subblock's operands, as it multiplies
        double vector = 3600;  // a tile product in the vector unit
        double chunk = 1170;   // the start of a chunk
        double change = 170;   // the units set for subblocks of another shape
        double step = 70;      // the least of a subblock's products with one of k
        double single = 56;    // the same in one phase
        double sum = 43;       // a tile of sums loaded and packed, a chunk
        double packed = 107;   // a tile packed as the result at once
        double turn = 90;      // a tile of a transposed in L1
        double finish = 98;    // a tile of sums to its result
        double begin = 64;     // a tile that a sum begins with, or that is added to it
        double early = 10800;  // from asking for what is added to a block to its use
        double flip = 250;     // a tile of a flipped product's result, turned
        double scale = 320;    // a tile of sums times its columns' factors
        // Sums between a band's cores: a block, and each other core in it; before the
        // next block nothing else goes on meanwhile.
        double exchange = 0, partner = 220, pause = 1450, pause_each = 350;
        double share = 403;    // a tile of sums, from core to core
        double start = 14600;  // a command, its first read and its end
        // A product behind its like: its last core comes late, 1.6 us from the
        // runtime's end of a command, the rest its own set-up. Up to calls so long.
        double meets = 4000, meets_until = 24500;
        // Bytes a cycle: the DRAM's, and what each mover's NoC reads and writes.
        double dram = 409, read_a = 302, read_b = 180, write_a = 116, write_b = 205;
        double gathered = 1.40;  // of a byte of a tile read by its faces
        double crowd = 0.19;     // more for a byte where all cores read for themselves
        double issue = 135;      // a page, by the mover that asks for it and casts it
        double wait = 0;         // from a free place to its next part, beside its tiles
        double stall = 0.5;  // of a block's writes, where the sums' place is its result's
        double held = 0.565;    // of a chunk that serves all blocks, before compute begins
        double read = 667;   // a tile read by its faces
        double copy = 37.4;  // a run of rows copied in L1
        // Of a gathered b, where a run serves few channels: the run beside its copies,
        // and a tap of a row of tiles, of which only some columns may be the block's.
        double run = 25, tap = 90;
        double clear = 678;  // a tile's padding made zero

        // Of what compute selects: a tile packed, and one source of it; up to four
        // tiles side by side, and the least of one of their sources; a chunk.
        struct Select {
            double pack, pick, some, least, chunk;
        };

        Select alone{40, 36, 80, 90, 4000};
        Select in_turns{0, 32.5, 97, 65, 1700};  // from marks around it on the cores
        double picks = 0;  // the sources of a tile of the plan's, on average
        // A bf16 tile cast down a column, along a row's run, over a rectangle's; sent.
        double down = 64, along = 70, over = 108, sent = 40;
        double link = 111;    // for each copy that a link of the grid passes on
        double hot = 0.4365;  // of the reads that wait in one bank
        // Of the DRAM's time, what a gather's makers wait beside `read`.
        double serial = 0.3;
        // Of the DRAM's time for all operands, what makers of a's tiles hold up, for
        // each copy that half a tile takes: the same movers bring b.
        double behind = 0.01;

        // Those of a product with gathered rows, fitted with its form: what its makers
        // wait for lies in other parts of the estimate.
        static Costs gathering() {
            Costs costs;
            costs.chunk = 563;
            costs.change = 0;
            costs.step = 85;
            costs.exchange = 3600;
            costs.partner = costs.pause = costs.pause_each = costs.crowd = 0;
            costs.issue = 89;
            costs.wait = 7800;
            costs.stall = 1;
            return costs;
        }
    };

    struct Estimate {
        double cycles = 1e30;
        double compute = 0, dram = 0, movers = 0;  // the parts that run side by side
    };

    // The time of parts that run side by side, some of it one after another: their norm
    // of order 4.
    inline double beside(std::initializer_list<double> times) {
        double sum = 0;
        for (const double time : times) {
            const double some = std::max(time, 0.0);
            sum += some * some * some * some;
        }
        return std::sqrt(std::sqrt(sum));
    }

    inline uint32_t up(uint64_t n, uint64_t of) {
        return static_cast<uint32_t>((n + of - 1) / of);
    }

    // The taps whose source rows a maker holds at a time.
    inline uint32_t held_taps(const Product& p) {
        return p.keeps_rows ? p.taps : p.block_t;
    }

    // Tile columns of sums of the fullest core.
    inline uint32_t columns_most(const Product& p) {
        return up(p.columns >> p.pairs, column_bands(p)) << p.pairs;
    }

    // Bytes of a tile of what is added to the result.
    inline uint32_t added_bytes(const Product& p) {
        return p.adds ? tile_bytes(p.plus_type) : 0;
    }

    // The cores that take the same tiles of a.
    inline uint32_t cores_of_a(const Product& p) {
        return selects_a(p) && !takes_turns(p) ? 1 : column_bands(p);
    }

    // Of a core's chunks of a the share that it selects, of those of its row.
    inline double turns_of(const Product& p) {
        const uint32_t chunks = chunks_of(p);
        return double(up(chunks, cores_of_a(p))) / chunks;
    }

    // The bands of rows of a, each read once.
    inline double groups_of_a(const Product& p) {
        const uint32_t alone = column_bands(p) / cores_of_a(p);
        return double(p.cells) * row_bands(p) * p.split_x * p.split_y * alone;
    }

    // And those that share b's: `copies_of_b` are of one band of one cell.
    inline double groups_of_b(const Product& p) {
        return (
            double(p.cells) * column_bands(p) * p.split_x * p.split_y * copies_of_b(p)
        );
    }

    inline bool gathers_b(const Product& p) {
        return p.gather == kOfB;
    }

    // Tiles of sums that a core adds up for the others of its band, a block.
    inline double added_of(const Product& p) {
        const double shares = p.split_x * p.split_y;
        const double sums = (
            double(up(p.rows, row_bands(p))) * columns_most(p) * p.turns
        );
        // few tiles for many cores: one of them adds up a tile of every other
        return (
            gathers_b(p)
                ? std::max(sums, blocks_of(p) * (shares - 1) * place_sums(p))
                : sums
        );
    }

    // What all cores write, and read to add to it.
    inline double out_bytes(const Product& p) {
        const uint32_t columns = stored_columns(p) >> p.pairs;
        return double(p.runs) * p.rows * columns * tile_bytes(p.out.type);
    }

    inline double plus_bytes(const Product& p) {
        return double(p.runs) * p.rows * p.columns * added_bytes(p);
    }

    // Whether a block is one chunk that is packed as the result, as multiply.hpp says.
    inline bool straight(const Product& p) {
        return (
            p.groups * p.pieces == 1 && p.split_x * p.split_y == 1 &&
            p.fidelity != kVector && !p.flipped && !p.adds && (!p.biased || p.joined)
        );
    }

    // Sets the source tiles of a chunk that compute selects from and its part of the
    // table; false: that has too many pages, or too many rows or columns are met.
    inline bool lay_out_picks(Product& p, Copies* copies) {
        const bool of_b = gathers_b(p);
        const Copies::Picks& picks = (
            copies->picks(
                of_b ? p.block_c : p.block_m, of_b ? p.fan : p.block_t, takes_turns(p)
            )
        );
        const uint32_t wide = of_b ? copies->touched(p).most : p.block_c;
        p.raw_rows = picks.rows;
        p.raw_wide = wide;
        p.patterns = up(picks.words, 16) * 64;
        const uint32_t pages = (
            up(p.patterns + uint64_t(picks.patterns) * kPatternBytes, kTablePage)
        );
        p.table_pages = pages;
        return pages <= 32 && wide <= 255 && picks.rows < 1u << (32 - kRowBits);
    }

    // Lays the blocks of `p` out in `arena` bytes; false: they do not fit.
    inline bool lay_out(Product& p, uint32_t arena, Copies* copies) {
        if (p.in_place && p.places_a + p.places_b != 1) {
            return false;  // the sums' place holds one result
        }
        const uint32_t block = p.block_m * p.block_n;
        const uint32_t shares = p.split_x * p.split_y;
        const uint32_t inner = p.block_t * p.block_c;
        const uint32_t line_a = inner * tile_bytes(p.a.type);
        const uint32_t line_b = inner * tile_bytes(p.b.type);
        const uint32_t a = p.block_m * line_a, b = p.block_n * line_b;
        uint64_t at = 0;
        const auto place = [&](uint32_t& where, uint64_t bytes) {
            where = static_cast<uint32_t>(at);
            at += (bytes + 63) / 64 * 64;
        };
        const uint64_t factors =
            (  // behind the sums (scale_place)
                !p.scaled
                    ? 0
                    : uint64_t(scale_tiles(p)) * kSumBytes +
                        uint64_t(scales_most(p, p.block_m)) * p.block_n * kScaleBytes
            );
        place(p.at_sum, straight(p) ? 0 : uint64_t(block) * kSumBytes + factors);
        p.at_out = p.at_sum;
        if (!p.in_place) {
            place(
                p.at_out,
                uint64_t(p.places_a + p.places_b) * place_tiles(p) *
                    tile_bytes(p.out.type)
            );
        }
        const uint32_t biases = p.biased ? bias_places(p) * p.block_n : 0;
        place(
            p.at_bias,
            uint64_t(biases) * (tile_bytes(p.bias.type) + (p.joined ? kRawBytes : 0)) +
                (p.joined ? kOnesBytes : 0) + (p.totals ? tile_bytes(p.b.type) : 0)
        );
        // What is added comes to this core's own place among the others' sums.
        place(
            p.at_came,
            place_sums(p) * (shares > 1 ? uint64_t(shares) * kSumBytes : added_bytes(p))
        );
        const bool wide = p.fidelity == kVector;
        place(
            p.at_turned,
            !wide
                ? (p.a.turned || (selects_a(p) && !takes_turns(p)) ? a : 0)
                : p.a.turned || p.a.type != kFp32
                    ? uint64_t(p.block_m) * inner * kSumBytes
                    : 0
        );
        place(
            p.at_turned_b,
            wide && !(p.b.turned && p.b.type == kFp32)
                ? uint64_t(p.block_n) * inner * kSumBytes
                : selects_b(p)
                    ? b
                    : 0
        );
        const auto stage = [&](uint32_t lines, uint32_t parts, uint32_t line) {
            return uint64_t(part_tiles(lines * inner, parts)) * (line / inner);
        };
        place(p.stage_a, stage(p.block_m, p.parts_a, line_a) * p.hands * p.stages_a);
        place(
            p.stage_b,
            stage(p.block_n, p.parts_b, line_b) * (gathers_b(p) ? p.hands : p.lanes_b) *
                p.stages_b
        );
        if (p.selects) {
            const bool of_b = gathers_b(p), turns = takes_turns(p);
            if (!lay_out_picks(p, copies)) {
                return false;
            }
            const uint32_t pages = p.table_pages;
            p.table_each = 1;
            // Of b, and in turns, each chunk's part lies behind its tiles.
            p.tables = of_b || turns ? 0 : std::min<uint32_t>(p.down, p.slots_a + 1);
            place(p.at_table, uint64_t(p.tables) * pages * kTablePage);
            if (p.tables == 0) {
                p.at_table = uint32_t(p.raw_rows) * p.raw_wide * tile_bytes(kBf16);
            }
            place(p.at_raw, turns ? uint64_t(raw_bytes(p)) * p.stages_a : 0);
        } else if (p.gather) {
            const uint32_t lines = gathers_b(p) ? p.block_c : p.block_m;
            const uint32_t taps = gathers_b(p) ? p.fan : p.block_t;
            const Copies::Need need = copies->need(lines, taps);
            p.raw_rows = (
                gathers_b(p) ? need.rows : copies->need(lines, held_taps(p)).rows
            );
            const uint32_t wide = gathers_b(p) ? copies->touched(p).most : p.block_c;
            const uint32_t pages = (
                gathers_b(p) ? up(need.words * 4, kTablePage) : need.pages
            );
            if (wide > 255 || pages > 0xFFFF) {
                return false;
            }
            p.raw_wide = wide;
            p.table_pages = pages;
            p.table_each = std::max(kTablePage / 4 / need.words, 1u);
            place(p.at_table, uint64_t(p.table_pages) * kTablePage * p.hands);
            place(p.at_zero, kZeroBytes * p.hands);
            place(
                p.at_raw,
                uint64_t(p.raw_rows) * p.raw_wide *
                    tile_bytes(gathers_b(p) ? p.b.type : p.a.type) * p.hands
            );
        }
        p.chunk_a = (
            selects_a(p) && !takes_turns(p)
                ? uint32_t(p.raw_rows) * p.raw_wide * tile_bytes(kBf16)
                : a
        );
        p.chunk_b = selects_b(p) ? raw_bytes(p) : b;
        place(p.at_a, uint64_t(p.chunk_a) * p.slots_a);
        place(p.at_b, uint64_t(p.chunk_b) * p.slots_b);
        return at <= arena;
    }

    // Tiles of sums of the fullest core, and the channel tiles of each.
    inline double sums_of(const Product& p) {
        return (double(up(p.rows, row_bands(p))) * columns_most(p) * p.turns);
    }

    inline double inner_of(const Product& p) {
        return double(up(p.channels, p.split_x * p.split_y)) * p.taps;
    }

    // A tile that compute selects, of chunks of `channels` tiles of them.
    inline double select_of(const Product& p, const Costs& costs, uint32_t channels) {
        const Costs::Select& at = takes_turns(p) ? costs.in_turns : costs.alone;
        const double wide = double(channels) / up(channels, 4);
        const double source = std::max(at.pick, at.least / wide);
        return at.pack + at.some / wide + costs.picks * source;
    }

    // The cycles of a subblock's products with one of k: each takes a new tile of one
    // operand, a line of them one of the other, for which a single phase waits.
    inline double step_of(
        const Product& p, const Costs& costs, double high, double wide
    ) {
        const double tiles = high * wide;
        if (p.fidelity == kVector) {
            return tiles * costs.vector;
        }
        const uint32_t phases = phases_of(p).count;
        const double least = phases == 1 ? costs.single : costs.step;
        const double read = (tiles + std::min(high, wide)) * costs.unpacked;
        return std::max({tiles * phases * costs.phase, read, tiles == 0 ? 0 : least});
    }

    // The cycles of a core's compute.
    inline double compute_of(const Product& p, const Costs& costs) {
        const double sums = sums_of(p), k = inner_of(p), shares = p.split_x * p.split_y;
        // One of k with a block, by its subblocks, some of them smaller at the edges.
        const auto step = [&](uint32_t high, uint32_t wide) {
            return step_of(p, costs, high, wide);
        };
        const uint32_t down = p.block_m / p.sub_m, high = p.block_m % p.sub_m;
        const uint32_t across = p.block_n / p.sub_n, wide = p.block_n % p.sub_n;
        const double steps = (
            down * across * step(p.sub_m, p.sub_n) + across * step(high, p.sub_n) +
            down * step(p.sub_m, wide) + step(high, wide)
        );
        // One shape of subblocks stays set; of several each is set in every chunk.
        const double shapes = (
            ((down != 0) + (high != 0)) * ((across != 0) + (wide != 0))
        );
        const double tiles = double(p.block_m) * p.block_n;
        const double full = sums / (blocks_of(p) * tiles);  // of the blocks, a share
        const double each = straight(p) ? costs.packed : costs.sum;
        double cycles = (
            full * blocks_of(p) * (k + p.joined) * steps +
            chunks_of(p) *
                (
                    costs.chunk + full * tiles * each +
                    (shapes > 1 ? shapes * costs.change : 0)
                )
        );
        if (p.a.turned) {
            cycles += (up(p.rows, row_bands(p)) * k * p.turns * p.across * costs.turn);
        }
        if (takes_turns(p)) {
            const double tiles = up(p.rows, row_bands(p)) * k;
            cycles += (
                turns_of(p) *
                (
                    tiles * select_of(p, costs, p.block_c) +
                    chunks_of(p) * costs.in_turns.chunk
                )
            );
        } else if (p.selects) {
            const bool of_b = gathers_b(p);
            const double times = of_b && p.held_b ? 1.0 / p.down : 1.0;
            const double tiles = (
                of_b
                    ? columns_most(p) * k * p.turns * (p.held_b ? 1 : p.down)
                    : up(p.rows, row_bands(p)) * k
            );
            const uint32_t wide = of_b ? up(p.block_n, p.fan) : p.block_c;
            cycles += (
                tiles * select_of(p, costs, wide) +
                chunks_of(p) * times * costs.alone.chunk
            );
        }
        if (p.biased && !p.joined) {
            cycles += sums * costs.begin;
        }
        if (!straight(p)) {
            cycles += sums / shares * (costs.finish + (p.flipped ? costs.flip : 0));
        }
        if (shares > 1) {
            cycles += (
                blocks_of(p) * (costs.exchange + (shares - 1) * costs.partner) +
                added_of(p) * costs.share
            );
        }
        if (p.adds) {
            cycles += blocks_of(p) * costs.chunk + sums / shares * costs.begin;
        }
        if (p.scaled) {
            cycles += sums / shares * costs.scale;
        }
        // Pack ends tiles beside the products of the next ones; where the sums went by
        // way of L1, between two blocks.
        const double tail = (sums / shares / (1 + p.pairs) * p.ends * kEndsUnit);
        if (straight(p)) {
            return std::max(cycles, tail == 0 ? 0 : tail + chunks_of(p) * costs.chunk);
        }
        return cycles + tail;
    }

    // The multicasts of `wide` columns of the grid from `first` on.
    inline uint32_t runs_across(uint32_t first, uint32_t wide, const Card& card) {
        return 1 +
            std::count_if(card.panels.begin(), card.panels.end(), [&](uint32_t x) {
                return x > first && x < first + wide;
            });
    }

    // The cycles a caster takes to send a tile to its group: of a, a rectangle; of
    // b, the same place in all rectangles of an area.
    struct Sends {
        double a = 0, b = 0;
    };

    inline Sends sends_of(
        const Product& p, const Card& card, const Costs& costs, bool relays = false
    ) {
        const auto most = [&](uint32_t wide) {
            uint32_t runs = 1;
            for (uint32_t x = 0; x + wide <= p.cells_x * p.cell_x; x += wide) {
                runs = std::max(runs, relays ? 1 : runs_across(x, wide, card));
            }
            return runs;
        };
        const auto cast = [&](uint32_t wide, uint32_t high) {
            return (
                wide * high == 1
                    ? 0.0
                    : wide == 1
                        ? costs.down
                        : most(wide) * (high == 1 ? costs.along : costs.over)
            );
        };
        const uint32_t cores = uint32_t(p.share_x) * p.share_y;
        const bool alone = selects_a(p) && !takes_turns(p);
        Sends sends{alone ? 0 : cast(p.rect_x, p.rect_y), 0};
        if (p.rect_x > 1 && p.rect_y > 1) {
            // To one core after another: the copies of all casters that stand side by
            // side pass the link behind the last of them.
            const double along = p.rect_x * (p.share_x - 1) * p.share_y;
            const double down = p.rect_y * (p.share_y - 1);
            const double copies = std::max(along, down);
            sends.b = std::max((cores - 1) * costs.sent, copies * costs.link);
        } else {
            sends.b = cast(p.share_x, p.share_y);
        }
        return sends;
    }

    // Pages by the bank they lie in, `step` pages from one to the next.
    class Spread {
    public:
        Spread(uint32_t banks, int64_t step) :
            banks_(banks), step_((step % banks + banks) % banks), pages_(banks) {
        }

        // `count` pages from number `first` on: every `banks` of them lie the same.
        void add(uint64_t first, uint32_t count) {
            const uint32_t rounds = count / banks_, rest = count % banks_;
            uint64_t bank = first % banks_ * step_ % banks_;
            for (uint32_t i = 0; i < (rounds ? banks_ : rest); ++i) {
                pages_[bank] += rounds + (i < rest);
                bank = (bank + step_) % banks_;
            }
        }

        // How many times its even share the fullest bank gives, of these pages in each
        // of `lines`.
        double hot(const Spread& lines) const {
            uint64_t most = 0, all = 0;
            for (uint32_t bank = 0; bank < banks_; ++bank) {
                uint64_t sum = 0;
                for (uint32_t i = 0; i < banks_; ++i) {
                    sum += pages_[i] * lines.pages_[(bank + banks_ - i) % banks_];
                }
                most = std::max(most, sum);
                all += sum;
            }
            return double(most) * banks_ / double(all);
        }

    private:
        const uint32_t banks_, step_;
        std::vector<uint64_t> pages_;
    };

    struct Hot {
        double a = 1, b = 1;
    };

    // How a product's reads fall on the banks, remembered for its plans.
    class Banks {
    public:
        explicit Banks(uint32_t banks) : banks_(banks) {
        }

        // Cores that share chunks read the same channels at a time; the groups of them
        // that share none begin at channels of their own (Seat::first_group).
        const Hot& of(const Product& p) {
            const uint32_t many = p.cells * copies_of_b(p);
            // In turns the shares of the channels are read side by side too.
            const uint32_t shares = takes_turns(p) ? p.split_x * p.split_y : 1;
            const auto [at, added] = known_.try_emplace({
                many,
                p.groups,
                p.block_c,
                shares
            });
            if (added) {
                Spread of_a(banks_, p.a.column), of_b(banks_, p.b.row);
                for (uint32_t share = 0; share < shares; ++share) {
                    const uint32_t begin = band(p.channels, shares, share).first;
                    for (uint32_t i = 0; i < many; ++i) {
                        const uint32_t first = i * p.groups / many * p.block_c;
                        of_a.add(begin + first, p.block_c);
                        of_b.add(begin + first, p.block_c);
                    }
                }
                const auto lines = [&](uint32_t count, int32_t step) {
                    Spread spread(banks_, step);
                    spread.add(0, count < 8 * banks_ ? count : banks_);
                    return spread;
                };
                const uint32_t columns = gathers_b(p) ? p.columns / p.fan : p.columns;
                at->second = {
                    of_a.hot(lines(p.rows, p.a.row)),
                    of_b.hot(lines(columns, p.b.column))
                };
            }
            return at->second;
        }

    private:
        const uint32_t banks_;
        std::map<std::array<uint32_t, 4>, Hot> known_;
    };

    // Bytes of the operands that all cores read, a bank's waits counted in.
    struct Reads {
        double a, b;
        double gathered;  // tiles by their faces, each bank as quick as the others
    };

    constexpr double kManyReaders = 120;  // where Costs::crowd is all there

    // `held`: the taps whose rows a gather's maker holds.
    inline Reads reads_of(
        const Product& p,
        const Costs& costs,
        const Hot& hot,
        Copies* copies,
        uint32_t held
    ) {
        const double k = double(p.channels) * p.taps * p.runs;
        double a = p.rows * k * (p.held_a ? 1 : p.across), gathered = 0;
        double b = stored_columns(p) * k * copies_of_b(p) * (p.held_b ? 1 : p.down);
        if (selects_b(p)) {  // each core its chunks' and their parts of the table
            const double cores = double(p.cells) * p.cell_x * p.cell_y;
            b = (
                cores * chunks_of(p) / served(p, p.held_b) *
                (
                    copies->read(p.block_c, p.fan) * copies->touched(p).mean +
                    p.table_pages
                )
            );
            gathered = b;
        } else if (gathers_b(p)) {  // each walk's rows once
            const uint32_t walks = walkers(p), shares = p.split_x * p.split_y;
            const uint32_t each = (
                std::max<uint32_t>(up(up(p.channels, shares), walks), p.block_c)
            );
            const double groups = (
                double(p.cells) * column_bands(p) * shares * copies_of_b(p)
            );
            b = (
                copies->read(std::min(each, p.channels), p.fan) * walks *
                copies->touched(p).mean * p.across * (p.held_b ? 1 : p.down) * p.turns *
                groups * costs.gathered
            );
            gathered = b;
        } else if (p.gather) {
            a = (
                copies->read(p.block_m, held) * p.block_c / p.pieces *
                (p.held_a ? p.turns : chunks_of(p)) * groups_of_a(p) *
                (p.selects ? 1 : costs.gathered)
            );
            if (takes_turns(p)) {  // each chunk its part of the table
                a += p.table_pages * chunks_of(p) * groups_of_a(p);
            }
            gathered = a;
        }
        const auto crowd = [&](double readers) {
            return 1 + costs.crowd * std::min(readers / kManyReaders, 1.0);
        };
        return {
            a * tile_bytes(p.a.type) * (1 + (hot.a - 1) * costs.hot) *
                crowd(groups_of_a(p)),
            b * tile_bytes(p.b.type) * (1 + (hot.b - 1) * costs.hot) *
                crowd(groups_of_b(p)),
            gathered
        };
    }

    // The time of the products of cores that select in turns, from the command's start:
    // `cast`: a tile's; `round`: the first chunks of all rows are read; `held`: compute
    // waits as long for what is held; `compute`: the products and this core's turns.
    inline double chain_in_turns(
        const Product& p,
        const Costs& costs,
        double cast,
        double round,
        double held,
        double compute
    ) {
        const double tiles = double(p.block_m) * p.block_t * p.block_c;
        const double select = (
            tiles * select_of(p, costs, p.block_c) + costs.in_turns.chunk
        );
        const double chunks = chunks_of(p);
        const double row = cores_of_a(p);
        const double used = compute / chunks;
        // The network serves the rows near its start first. The last ones wait while
        // those ask for more: for all, unless one cast of b, of a few places, serves
        // them together.
        const double all = std::ceil(chunks / row);
        const double most = (
            p.held_b || copies_of_b(p) > 1
                ? all
                : std::min(all, std::max(2.0, std::ceil(p.slots_b / row)))
        );
        const double load = std::min(1.0, round / (used * row));
        const double waited = round * (1 + (most - 1) * load);
        // A core selects `slots_a` chunks ahead of its products: a chunk is here a
        // selection, a cast and a chunk's products after the one before those.
        const double each = tiles * cast + select + used - turns_of(p) * select;
        const double selected = each * (1 + (chunks - 1) / (p.slots_a + 1));
        return std::max(waited, held) + std::max(tiles * cast + compute, selected);
    }

    // Bytes of all cores' first chunks, of what is read of a and b.
    inline double first_of(const Product& p, double bytes_a, double bytes_b) {
        const double inner = double(p.block_t) * p.block_c, chunks = chunks_of(p);
        const double a =
            (takes_turns(p)  // of each core of a row: all are read at once
                 ? bytes_a * std::min(cores_of_a(p), chunks_of(p)) / chunks
                 : selects_a(p)
                     ? bytes_a / chunks
                     : p.block_m * inner * tile_bytes(p.a.type) * groups_of_a(p));
        const double b = (
            selects_b(p)
                ? bytes_b * served(p, p.held_b) / chunks
                : p.block_n * inner * tile_bytes(p.b.type) * groups_of_b(p)
        );
        return a + b;
    }

    // What the makers of a core's gathered tiles take for `tiles` of them, one after
    // another: rows are read by their faces and copied, and a maker makes no tiles while
    // it waits for them. `bytes` are read for all cores, `rows` tiles for this one; of
    // a b whose block has `wide` columns each tap asks for its runs anew.
    inline double making(
        const Product& p,
        const Costs& costs,
        Copies* copies,
        double tiles,
        double bytes,
        double rows,
        double wide
    ) {
        if (p.selects) {
            return rows * costs.issue;
        }
        const double made = (
            rows * costs.read + tiles * 2 * copies->runs() * costs.copy +
            bytes / costs.dram * costs.serial
        );
        return gathers_b(p)
            ? made + tiles * p.fan / wide * (costs.tap + copies->runs() * costs.run)
            : made;
    }

    // What making the elements past the channels' end zero takes of a core's mover.
    inline double clearing(const Product& p, const Costs& costs) {
        if (p.rest == 0 || p.fidelity == kVector) {
            return 0;
        }
        return (
            (gathers_b(p) ? p.a.clear * p.block_m : p.block_n) * p.block_t *
            std::ceil(double(p.block_c) / p.each) * chunks_of(p) * (32 - p.rest) / 28 *
            costs.clear
        );
    }

    constexpr uint8_t kMostByA = 3;  // blocks of eight that mover A writes

    // The time of `p`, its blocks and their feed chosen. `least`: what it is not below
    // with any places for chunks and results; `p` has the most parts of a chunk.
    // `compute`: what compute_of() says of `p`.
    inline Estimate estimate(
        const Product& p,
        const Card& card,
        const Costs& costs,
        const Hot& hot,
        const Sends& sends,
        Copies* copies,
        double compute,
        bool least = false
    ) {
        const double shares = p.split_x * p.split_y;
        const double groups_a = groups_of_a(p);
        const double groups_b = groups_of_b(p);
        const double k = inner_of(p);
        const double size_a = tile_bytes(p.a.type), size_b = tile_bytes(p.b.type);
        const double parts_a = parts_of(p, true), parts_b = parts_of(p, false);
        Estimate e;
        e.compute = compute;

        // Tiles that come to a core, and are read for all cores.
        const double a = (
            up(p.rows, row_bands(p)) * k * p.turns * (p.held_a ? 1 : p.across)
        );
        const double b = (columns_most(p) * k * p.turns * (p.held_b ? 1 : p.down));
        const Reads reads = reads_of(p, costs, hot, copies, held_taps(p));
        const double bytes_a = reads.a, bytes_b = reads.b;
        const double out = out_bytes(p), plus = plus_bytes(p);
        e.dram = (bytes_a + bytes_b + plus + out) / costs.dram;

        // Each mover's NoC: what it reads, and the results it writes.
        const bool left_first = !p.swapped;
        const double by_b = p.lanes_a == 2 ? bytes_a / 2 : left_first ? 0 : bytes_a;
        const double of_b = p.lanes_b == 2 ? bytes_b / 2 : left_first ? bytes_b : 0;
        const double noc_a = (
            (bytes_a + bytes_b - by_b - of_b) / costs.read_a +
            out * (least ? 0 : p.by_a) / 8 / costs.write_a
        );
        const double noc_b = (
            (by_b + of_b + plus) / costs.read_b +
            out * (8 - (least ? kMostByA : p.by_a)) / 8 / costs.write_b
        );

        // A mover's own work: the caster's, or its share of the parts it makes.
        const double cores_b = double(row_bands(p)) / copies_of_b(p);
        const double makers_a = (
            gathers_b(p)
                ? std::min(double(p.lanes_a), parts_a)
                : std::min(
                    (p.stages_a ? double(cores_of_a(p)) : 1.0) * p.hands, parts_a
                )
        );
        // Parts of a gathered b come in rounds, one of each maker; the last round may
        // be fewer or smaller ones.
        const double rounds = std::ceil(parts_b / (cores_b * p.hands));
        const double makers_b = (
            gathers_b(p)
                ? k * parts_b / p.groups / (rounds * p.block_c)
                : std::min(double(p.lanes_b), parts_b)
        );
        const double wide = double(p.columns) / column_bands(p) / p.across;
        double make_a = (
            p.gather == kOfA
                ? making(p, costs, copies, a, bytes_a, reads.gathered / groups_a, wide)
                : a * costs.issue
        );
        double make_b = (
            gathers_b(p)
                ? making(p, costs, copies, b, bytes_b, reads.gathered / groups_b, wide)
                : b * costs.issue
        );
        (gathers_b(p) ? make_a : make_b) += clearing(p, costs);
        e.movers = std::max(make_a / makers_a, make_b / makers_b);
        if (p.hands + p.lanes_b > 2) {
            e.movers = make_a / makers_a + make_b / makers_b;
        }
        const double cast_a = a * size_a / 2048 * sends.a / p.lanes_a;
        double cast_b = b * size_b / 2048 * sends.b / p.lanes_b;
        if (!gathers_b(p) && p.lanes_b == 2 && p.share_x > 1 && p.share_y > 1) {
            // Over one rectangle two lanes wait for one another: as one that asks for
            // all pages and casts them.
            cast_b = 2 * cast_b + make_b;
        }

        // A place is free for the next chunk once its own is used: so many cycles a
        // chunk for `slots` of them, or for the first.
        const auto refill =
            [&](
                double tiles, double chunks, uint32_t parts, uint32_t lanes, double each
            ) {
                const double share = std::ceil(double(parts) / lanes) / parts;
                return costs.wait + tiles / chunks * share * each;
            };
        const double streams = chunks_of(p), used = e.compute / streams;
        const double each_a = std::max(size_a / 2048 * sends.a, costs.issue);
        const double each_b = std::max(size_b / 2048 * sends.b, costs.issue);
        const double refill_a = (
            refill(a, p.held_a ? p.turns : streams, p.parts_a, p.lanes_a, each_a)
        );
        const double refill_b = (
            refill(b, p.held_b ? p.turns : streams, p.parts_b, p.lanes_b, each_b)
        );
        const auto places = [&](bool held, uint32_t slots, double fill) {
            const bool all = least || held || slots >= streams;
            return all ? 0.0 : streams * (used + fill) / slots;
        };
        const double places_a = (
            p.gather == kOfA ? 0 : places(p.held_a, p.slots_a, refill_a)
        );
        const double places_b = (
            gathers_b(p) ? 0 : places(p.held_b, p.slots_b, refill_b)
        );

        // Compute waits for the first chunks, and the last block's writes for it.
        const double first = first_of(p, bytes_a, bytes_b);
        const double begins = std::max({
            std::min(first, bytes_a + bytes_b) / costs.dram,
            p.held_a ? costs.held * refill_a : 0,
            p.held_b ? costs.held * refill_b : 0,
            gathers_b(p) ? make_b / makers_b / rounds : 0
        });
        const double blocks = blocks_of(p), writes = out / costs.dram / blocks;
        const double stalls = (
            p.in_place && !least ? (blocks - 1) * writes * costs.stall : 0
        );
        const double pauses = (
            shares > 1
                ? (blocks - 1) * (costs.pause + (shares - 1) * costs.pause_each)
                : 0
        );
        const bool makes = p.gather == kOfA && !p.selects;
        const double behind = (
            makes ? costs.behind * copies->runs() * (e.dram - writes) : 0
        );
        const double chain = (
            takes_turns(p)
                ? chain_in_turns(
                    p, costs, sends.a, first / costs.dram, begins, e.compute
                )
                : begins + e.compute
        );
        // The movers go on from the start, compute once it has something to multiply.
        const double together = beside(
            {chain,
             e.dram - writes,
             noc_a,
             noc_b,
             e.movers + behind,
             cast_a,
             cast_b + (takes_turns(p) ? make_b / makers_b : 0),  // one mover does both
             places_a,
             places_b}
        );
        e.cycles = costs.start + together + stalls + pauses + writes;
        return e;
    }

    constexpr uint32_t kDstRegisters = 4;  // fp32, of half of Dst

    // The largest subblock Dst's four fp32 tiles hold, for a block of m x n.
    inline void subblock(Product& p) {
        const uint32_t m = p.block_m, n = p.block_n;
        p.sub_m = m >= 2 && n >= 2 ? 2 : m >= 4 ? 4 : m;
        p.sub_n = m >= 2 && n >= 2 ? 2 : m >= 2 ? 1 : std::min(n, 4u);
        // Fewer where a formula takes some; a pair of sums lies side by side.
        if (p.spares != 0 && straight(p)) {
            const uint32_t most = (kDstRegisters - p.spares) >> p.pairs;
            const uint32_t wide = n >> p.pairs;
            p.sub_m = m >= most ? most : m >= 2 && wide < most ? 2 : 1;
            p.sub_n = (p.sub_m > 1 ? 1 : std::min(wide, most)) << p.pairs;
        }
    }

    constexpr uint32_t kMostInner = 128;  // tiles of a chunk along the channels and taps

    constexpr uint32_t kMostTapPieces = 24;  // of one with some of the taps

    // The sizes of a chunk worth trying: all taps of some channel tiles, or some taps
    // of one, or where cores select in turns of a few.
    inline std::vector<std::pair<uint32_t, uint32_t>> chunk_sizes(
        uint32_t taps, uint32_t channels, bool in_turns
    ) {
        std::vector<std::pair<uint32_t, uint32_t>> sizes;
        uint32_t last = 0;
        for (
            const uint32_t inner :
            {kMostInner, 80u, 64u, 48u, 40u, 32u, 24u, 16u, 12u, 8u, 6u, 4u, 3u, 2u, 1u}
        ) {
            const uint32_t c = std::min(channels, inner / taps);
            if (c != 0 && c != last) {
                sizes.push_back({taps, c});
                last = c;
            }
        }
        for (uint32_t parts = 1; taps > 1 && parts <= taps; parts += up(parts, 3)) {
            for (uint32_t c = std::min(channels, 8u); in_turns && c > 1; --c) {
                if (parts > 1 && up(taps, parts) * c <= kMostTapPieces) {
                    sizes.push_back({up(taps, parts), c});
                }
            }
            if (parts > 1 || last == 0) {
                sizes.push_back({up(taps, parts), 1});
            }
        }
        return sizes;
    }

    // Tiles of a part: a caster reads some beside the one it sends.
    constexpr uint32_t kPartTiles = 32;

    // Sets how the chunks of `p` come, with `slots` of a streamed operand. False: a
    // part has too many tiles.
    inline bool feed(Product& p, uint32_t slots) {
        const uint32_t inner = p.block_t * p.block_c, chunks = chunks_of(p);
        const auto one = [&](
            uint32_t lines,
            uint32_t cores,
            bool held,
            bool gathers,
            uint32_t lanes,
            uint8_t& in_l1,
            uint8_t& parts,
            uint8_t& stages
        ) {
            const bool whole = gathers && p.selects && cores == 1;  // no tiles of it
            const uint32_t streamed = held ? p.turns : chunks;
            const bool alone = cores == 1;
            in_l1 = (
                std::min(
                    held
                        ? 2u
                        : gathers && alone
                            ? lanes + 1
                            : slots,
                    streamed
                )
            );
            const uint32_t tiles = lines * inner;
            parts = (
                gathers ? 1 : std::clamp(up(tiles, kPartTiles), 1u, kMostPlaces / in_l1)
            );
            stages = !gathers || alone ? 0 : streamed > cores * p.hands ? 2 : 1;
            return whole || part_tiles(tiles, parts) <= kMostTiles;
        };
        const uint32_t cores_a = cores_of_a(p);
        const uint32_t cores_b = selects_b(p) ? 1 : row_bands(p);
        p.keeps_rows = (
            p.gather == kOfA && cores_a == 1 && p.hands == 1 && p.pieces > 1 &&
            !p.selects
        );
        return (
            one(
                p.block_m,
                cores_a,
                p.held_a,
                p.gather == kOfA,
                p.lanes_a,
                p.slots_a,
                p.parts_a,
                p.stages_a
            ) &&
            one(
                p.block_n,
                cores_b,
                p.held_b,
                gathers_b(p),
                p.lanes_b,
                p.slots_b,
                p.parts_b,
                p.stages_b
            )
        );
    }

    // Whether no two broadcasts of `p` meet on a NoC: where both operands are cast,
    // each has one to itself.
    inline bool apart(const Product& p) {
        const bool single = p.rect_x > 1 && p.rect_y > 1;  // b is sent core by core
        const bool casts_b = !single && row_bands(p) > copies_of_b(p);
        return p.lanes_a + p.lanes_b == 2 || !casts_b || cores_of_a(p) == 1;
    }

    // The groups of an area's rectangles that may each read b for themselves. The cores
    // of a group touch, so that no broadcast of b leaves it: where a rectangle is a row
    // of cores, a group is a column of them, and the other way round.
    inline std::vector<std::pair<uint8_t, uint8_t>> shares_of(const Product& p) {
        const uint8_t wide = p.cell_x / p.rect_x / p.split_x;
        const uint8_t high = p.cell_y / p.rect_y / p.split_y;
        std::vector<std::pair<uint8_t, uint8_t>> shares;
        if (selects_b(p)) {
            return {{1, 1}};
        }
        if (p.rect_x > 1 && p.rect_y > 1) {
            return {{wide, high}};  // sent core by core
        }
        if (p.rect_x == 1 && p.rect_y == 1) {
            shares.push_back({wide, high});
        }
        for (uint8_t n = 1; n <= high && p.rect_y == 1; ++n) {
            if (high % n == 0 && (wide > 1 || n < high || p.rect_x > 1)) {
                shares.push_back({1, n});
            }
        }
        for (uint8_t n = 1; n <= wide && p.rect_y > 1; ++n) {
            if (wide % n == 0) {
                shares.push_back({n, 1});
            }
        }
        return shares;
    }

    // Whether one chunk of an operand serves all blocks of a run.
    inline void hold(Product& p) {
        const bool one = p.groups * p.pieces == 1;
        p.held_a = (one && p.down == 1 && p.across > 1 && !p.a.turned && !selects_a(p));
        p.held_b = one && p.across == 1 && p.down > 1;
    }

    // Whether the sums and chunks of `p` alone, two at least of an operand that
    // streams, and what a gathered b is made of are past `arena` bytes: no way to bring
    // them fits.
    inline bool too_large(const Product& p, uint32_t arena, Copies* copies) {
        const uint64_t inner = p.block_t * p.block_c, chunks = chunks_of(p);
        const bool one = p.groups * p.pieces == 1;
        const uint64_t a = (
            (selects_a(p) && !takes_turns(p)) || (one && p.down == 1)
                ? 1
                : std::min<uint64_t>(2, chunks)
        );
        const uint64_t b = (
            selects_b(p) || (one && p.across == 1) ? 1 : std::min<uint64_t>(2, chunks)
        );
        const uint64_t chosen = (
            (straight(p) ? 0 : uint64_t(p.block_m) * p.block_n * kSumBytes) +
            inner * p.block_m * tile_bytes(p.a.type) * a +
            inner * p.block_n * tile_bytes(p.b.type) * b
        );
        if (chosen > arena || !gathers_b(p)) {
            return chosen > arena;
        }
        const Copies::Need& need = copies->need(p.block_c, p.fan);
        const uint64_t raw = (
            uint64_t(need.rows) * copies->touched(p).most * tile_bytes(p.b.type)
        );
        return chosen + raw + (p.selects ? need.picks[0] : need.words) * 4 > arena;
    }

    // How a group of cores that share b may be, its casts, and how its reads fall on
    // the banks.
    struct Share {
        uint8_t across, down;
        Sends sends;
        bool relays;  // a relay makes the casts shorter
        Hot hot;
    };

    // Those of a cut of the cores, whatever its blocks are: `hot` is not told yet.
    inline std::vector<Share> told_shares(
        Product p, const Card& card, const Costs& costs
    ) {
        std::vector<Share> shares;
        for (const auto& [across, down] : shares_of(p)) {
            p.share_x = across;
            p.share_y = down;
            const Sends sends = sends_of(p, card, costs);
            const Sends relayed = sends_of(p, card, costs, true);
            const bool relays = relayed.a + relayed.b < sends.a + sends.b;
            shares.push_back({across, down, sends, relays, {}});
        }
        return shares;
    }

    // Whether mover B brings a, and not b. NoC 0 brings the DRAM's pages down the
    // columns, NoC 1 along the rows: a caster of a column reads by the first, one of a
    // row by the other. Rows are gathered by mover A, results written by the other.
    inline bool swaps(const Product& p) {
        if (p.gather) {
            return gathers_b(p);
        }
        if (p.rect_x > 1 && p.rect_y > 1) {
            return (
                double(p.columns) * tile_bytes(p.b.type) >
                double(p.rows) * tile_bytes(p.a.type)
            );
        }
        return p.rect_x > 1;
    }

    constexpr uint32_t kMostSlotsEach = 8;  // chunks of an operand that streams

    // The shortest way to bring the operands of `p` and take its results that fits and
    // takes less than `most` (else 1e30).
    inline Estimate bring(
        Product& p,
        const std::vector<Share>& shares,
        const Card& card,
        const Costs& costs,
        Copies* copies,
        double compute,
        double most
    ) {
        const uint32_t blocks = blocks_of(p), chunks = chunks_of(p);
        const bool through = straight(p);

        Product best = p;
        Estimate time;
        time.cycles = most;
        hold(p);
        const auto consider = [&] {
            if (!lay_out(p, card.arena, copies)) {
                return false;
            }
            const uint8_t stages = p.stages_b;
            for (const Share& share : shares) {
                p.share_x = share.across;
                p.share_y = share.down;
                // Rows gathered for this core alone are made in their place.
                const bool alone = gathers_b(p) && copies_of_b(p) == row_bands(p);
                if (!apart(p) || (alone && p.hands > p.lanes_b)) {
                    continue;
                }
                p.stages_b = alone ? 0 : stages;
                const Estimate now = (
                    estimate(
                        p, card, costs, share.hot, share.sends, copies, compute
                    )
                );
                if (now.cycles < time.cycles) {
                    time = now;
                    best = p;
                    // Weighed for this cut alone: what a relay gains is no reason for
                    // another one. With eight places some were slower.
                    best.relays = share.relays && p.slots_a < 8 && p.slots_b < 8;
                }
            }
            p.stages_b = stages;
            return true;
        };
        // False: nothing fits, for more lanes neither.
        const auto weigh = [&](uint32_t lanes) {
            p.lanes_a = lanes == 2 ? 2 : 1;
            p.lanes_b = lanes == 3 ? 2 : 1;
            // Both movers make what one casts: a gathered chunk is passed to it.
            p.hands = lanes == (gathers_b(p) ? 3 : 2) || lanes == 4 ? 2 : 1;
            const uint32_t cores = gathers_b(p) ? row_bands(p) : column_bands(p);
            if (
                (p.selects && p.hands == 2) ||
                (lanes == 4 && (!p.gather || cores == 1)) ||
                (lanes == 2 && gathers_b(p))
            ) {
                return true;
            }
            p.swapped = swaps(p);
            // With the fewest places, and the sums' for the result, it takes the least.
            if (!feed(p, kMostSlotsEach)) {
                return true;
            }
            feed(p, 2);
            Product low = p;
            low.slots_a = kMostSlotsEach;
            const bool shorter = std::any_of(shares.begin(), shares.end(), [&](auto& x) {
                low.share_x = x.across;
                low.share_y = x.down;
                return estimate(low, card, costs, x.hot, x.sends, copies, compute, true)
                           .cycles < time.cycles;
            });
            if (!shorter) {
                return true;
            }
            p.by_a = p.places_a = 0;
            p.places_b = p.in_place = 1;
            if (!lay_out(p, card.arena, copies)) {
                return p.keeps_rows != 0;  // two hands keep none, and hold fewer
            }
            bool in_sums = false;  // the result in the sums' place was weighed
            for (const uint32_t slots : {kMostSlotsEach, 6u, 4u, 3u, 2u}) {
                if (!feed(p, slots)) {
                    break;
                }
                p.by_a = p.places_a = 0;
                p.places_b = p.in_place = 1;
                in_sums = in_sums || (!through && consider());
                p.in_place = 0;
                if (blocks == 1) {
                    if (through ? consider() : in_sums) {
                        break;
                    }
                    continue;
                }
                p.places_b = 2;
                const bool fits = consider();
                if (fits) {
                    p.by_a = kMostByA;
                    p.places_a = 1;
                    consider();
                    break;
                }
            }
            return true;
        };
        for (uint32_t lanes = 1; lanes < (chunks == 1 ? 2u : 5u); ++lanes) {
            if (!weigh(lanes)) {
                break;
            }
        }
        if (time.cycles >= most) {
            time.cycles = 1e30;
        }
        p = best;
        return time;
    }

    // What no way to bring the chunks of `p` is shorter than, by its products
    // (compute_of tells `compute`) and what it surely reads.
    inline double least_of(const Product& p, const Costs& costs, double compute) {
        const double k = double(p.channels) * p.taps * p.runs;
        const bool held = p.groups * p.pieces == 1;
        const double again_a = held && p.down == 1 ? 1 : p.across;
        const double again_b = held && p.across == 1 ? 1 : p.down;
        const double reads = (
            (p.gather == kOfA ? 0 : p.rows * k * again_a * tile_bytes(p.a.type)) +
            (gathers_b(p) ? 0 : stored_columns(p) * k * again_b * tile_bytes(p.b.type))
        );
        const double writes = out_bytes(p) / costs.dram;
        const double last = writes / blocks_of(p);
        const double dram = (reads + plus_bytes(p)) / costs.dram + writes;
        return costs.start + std::max(compute, dram - last) + last;
    }

    // The same for `share`, which `p` has, closer and dearer: by what the banks give,
    // the first chunks, the casts and the movers' work, however these are split.
    inline double least_of(
        Product& p,
        const Share& share,
        const Costs& costs,
        Copies* copies,
        double compute
    ) {
        double a = 1e30, b = 1e30;  // bytes read
        double gathered = 1e30;     // and the tiles of them for what is made of rows
        p.hands = 1;                // the fewest walks through a gathered b
        for (const uint32_t held : {uint32_t(p.block_t), p.taps}) {
            const Reads now = reads_of(p, costs, share.hot, copies, held);
            a = std::min(a, now.a);
            b = std::min(b, now.b);
            gathered = std::min(gathered, now.gathered);
            if (p.gather != kOfA) {
                break;
            }
        }
        const double blocks = blocks_of(p), out = out_bytes(p), plus = plus_bytes(p);
        const double writes = out / costs.dram / blocks;
        const double dram = (a + b + plus + out) / costs.dram - writes;
        const double first = std::min(first_of(p, a, b), a + b);
        const double chain = compute + first / costs.dram;
        // Tiles that come to a core, and what a mover alone takes for all of them.
        const double k = inner_of(p) * p.turns;
        const double tiles_a = up(p.rows, row_bands(p)) * k * (p.held_a ? 1 : p.across);
        const double tiles_b = columns_most(p) * k * (p.held_b ? 1 : p.down);
        const double cast_a = tiles_a * tile_bytes(p.a.type) / 2048 * share.sends.a;
        const double cast_b = tiles_b * tile_bytes(p.b.type) / 2048 * share.sends.b;
        // Mover A may write three of eight results.
        const double made = out * (blocks > 1 ? 5.0 / 8 : 1) / costs.write_b;
        const bool swapped = swaps(p);
        const auto split = [&](double lanes_a, double lanes_b, double movers) {
            const double by_b = lanes_a == 2 ? a / 2 : swapped ? a : 0;
            const double of_b = lanes_b == 2 ? b / 2 : swapped ? 0 : b;
            return beside({
                chain,
                dram,
                (a + b - by_b - of_b) / costs.read_a,
                (by_b + of_b + plus) / costs.read_b + made,
                movers,
                cast_a / lanes_a,
                cast_b / lanes_b
            });
        };
        if (p.gather) {  // by one mover of each core that casts, or by both
            const bool of_b = gathers_b(p);
            const double wide = double(p.columns) / column_bands(p) / p.across;
            const double makers = (
                of_b ? double(row_bands(p)) / copies_of_b(p) : cores_of_a(p)
            );
            const double rows = gathered / (of_b ? groups_of_b(p) : groups_of_a(p));
            const double make = (
                making(
                    p, costs, copies, of_b ? tiles_b : tiles_a, of_b ? b : a, rows, wide
                ) /
                makers
            );
            const double other = (
                (of_b ? tiles_a : tiles_b) * costs.issue + clearing(p, costs)
            );
            const double alone = split(1, 1, std::max(make, other));
            const double both = (
                split(of_b ? 1 : 2, of_b ? 2 : 1, make / 2 + (of_b ? 0 : other))
            );
            const double apart = split(1, 1, make / 2 + (of_b ? 0 : other));
            const double two = of_b ? both : split(1, 2, make + other / 2);
            return costs.start + std::min({alone, both, apart, two}) + writes;
        }
        const double make_a = tiles_a * costs.issue, make_b = tiles_b * costs.issue;
        const double together = std::min({
            split(1, 1, std::max(make_a, make_b)),
            split(2, 1, make_a / 2 + make_b),
            split(1, 2, make_a + make_b / 2)
        });
        return costs.start + together + writes;
    }

    // Keeps the whole result in L1 after the command where there is room.
    inline void keep_result(Product& p, uint32_t arena, Copies* copies) {
        Product q = p;
        q.stays = 1;
        const uint32_t blocks = blocks_of(p);
        if (blocks > 1) {
            q.places_b = std::bit_ceil(std::min(blocks, 2 * kMadeTokens));
            q.in_place = 0;
        }
        if (q.by_a == 0 && blocks <= kMadeTokens && lay_out(q, arena, copies)) {
            p = q;
        }
    }

    // What a cut of the cores takes at the least, whatever its blocks are.
    struct Floor {
        double m, n;     // tiles of the fullest core's rows and columns
        double compute;  // its products, sums and results, in so many chunks
        double chunks;
        double sends_a = 0, sends_b = 1e30;  // a tile's casts
        double copies_b = 1e30;              // reads of b
    };

    inline Floor floor_of(Product p, const Card& card, const Costs& costs) {
        Floor floor{double(up(p.rows, row_bands(p))), double(columns_most(p)), 0, 0};
        const uint32_t shares = p.split_x * p.split_y, c = up(p.channels, shares);
        const double sums = floor.m * floor.n * p.turns;
        const double chunks = up(uint64_t(c) * p.taps, kMostInner);
        const double end = costs.sum + costs.finish / shares;
        floor.chunks = chunks;
        floor.compute = (
            sums * (double(c) * p.taps + p.joined) * step_of(p, costs, 1, 4) / 4 +
            p.turns * chunks * costs.chunk +
            (
                p.selects
                    ? (gathers_b(p) ? floor.n * p.turns : floor.m / cores_of_a(p)) * c *
                        p.taps * select_of(p, costs, 4)
                    : 0
            ) +
            sums *
                (
                    chunks > 1
                        ? (chunks - 1) * costs.sum + end
                        : std::min(costs.packed, end)
                ) +
            (
                shares > 1
                    ? p.turns * (costs.exchange + (shares - 1) * costs.partner) +
                        sums * costs.share
                    : 0
            ) +
            (p.adds ? sums / shares * costs.begin : 0)
        );
        for (const auto& [across, down] : shares_of(p)) {
            p.share_x = across;
            p.share_y = down;
            const Sends sends = sends_of(p, card, costs);
            floor.sends_a = sends.a;
            floor.sends_b = std::min(floor.sends_b, sends.b);
            floor.copies_b = std::min(floor.copies_b, double(copies_of_b(p)));
        }
        return floor;
    }

    // The compute of a core whose bands are cut into `down` x `across` blocks: at least
    // so much, whatever their chunks are.
    inline double compute_of(
        const Product& p,
        const Floor& floor,
        const Costs& costs,
        double down,
        double across
    ) {
        const double shares = p.split_x * p.split_y;
        const double more = p.turns * (down * across - 1);  // blocks
        const double exchange = (
            shares > 1 ? costs.exchange + (shares - 1) * costs.partner : 0
        );
        const double turned = p.a.turned ? floor.m * inner_of(p) * p.turns : 0;
        return (
            floor.compute + more * (floor.chunks * costs.chunk + exchange) +
            turned * across * costs.turn
        );
    }

    // What no plan of `p` in `down` x `across` blocks of `block_m` tile rows is shorter
    // than, with so much `compute`. An operand held for all blocks is read once.
    inline double least_of(
        const Product& p,
        const Floor& floor,
        double compute,
        const Costs& costs,
        Copies* copies,
        uint32_t block_m,
        double down,
        double across
    ) {
        const double shares = p.split_x * p.split_y;
        const double k = double(up(p.channels, p.split_x * p.split_y)) * p.taps;
        const double whole = double(p.channels) * p.taps * p.runs;
        const double size_a = tile_bytes(p.a.type), size_b = tile_bytes(p.b.type);
        // Tiles that come to a core; two movers at most make and cast them.
        const double a = floor.m * k * p.turns * across;
        const double b = floor.n * k * p.turns * down;
        double read = p.rows * whole * across, make = a * costs.issue;
        double read_b = stored_columns(p) * whole * floor.copies_b * down, make_b = b;
        if (gathers_b(p)) {
            read_b = make_b = 0;
        } else if (p.selects) {
            const double each = (
                copies->read(block_m, p.taps) * k / p.taps * p.turns * down
            );
            read = each * groups_of_a(p);
            make = each * costs.issue / cores_of_a(p);
        } else if (p.gather) {
            const double groups = double(p.cells) * row_bands(p) * shares;
            read = (
                copies->read(block_m, p.taps) * k / p.taps * p.turns * down *
                across * groups * costs.gathered
            );
            make = (
                (
                    read / groups * costs.read + a * 2 * copies->runs() * costs.copy +
                    read * size_a / costs.dram * costs.serial
                ) /
                column_bands(p)
            );
        }
        const double bytes = (
            read * size_a + read_b * size_b + out_bytes(p) + plus_bytes(p)
        );
        return costs.start +
            beside({
                compute,
                bytes / costs.dram,
                std::max(make, make_b * costs.issue) / 2,
                a * size_a / 2048 * floor.sends_a / 2,
                b * size_b / 2048 * floor.sends_b / 2
            });
    }

    // The same by what the makers of a gathered b take, where a mover makes its tiles.
    inline double least_made(
        const Product& p,
        const Floor& floor,
        const Costs& costs,
        Copies* copies,
        double down,
        double across
    ) {
        if (!gathers_b(p) || p.selects) {
            return 0;
        }
        const double tiles = floor.n * inner_of(p) * p.turns * (across > 1 ? down : 1);
        const double wide = double(p.columns) / column_bands(p) / across;
        const double make = making(p, costs, copies, tiles, 0, 0, wide);
        return costs.start + make / (2 * row_bands(p));
    }

    // Into how many blocks a band of `most` lines is cut: some numbers, each a quarter
    // above the one before, and every line for itself.
    inline std::vector<uint32_t> cuts_of(uint32_t most) {
        std::vector<uint32_t> cuts;
        for (uint32_t steps = 1; steps < most; steps += up(steps, 4)) {
            cuts.push_back(steps);
        }
        cuts.push_back(most);
        return cuts;
    }

    // The best blocks for the cores of `p`; its cycles are 1e30 where none take less
    // than `most`.
    inline Estimate best_blocks(
        Product& p,
        const Floor& floor,
        const Card& card,
        const Costs& costs,
        Banks& banks,
        Copies* copies,
        double most
    ) {
        const uint32_t m = up(p.rows, row_bands(p));
        const uint32_t n = columns_most(p);
        const uint32_t c = up(p.channels, p.split_x * p.split_y);
        std::vector<Share> shares = told_shares(p, card, costs);
        Product best = p, q = p;
        Estimate time;
        time.cycles = most;
        const auto consider = [&](
            uint32_t down, uint32_t across, uint32_t taps, uint32_t channels
        ) {
            const bool one = taps == p.taps && channels == c;
            if (
                (selects_a(p) && across > 1) ||
                (selects_b(p) && down > 1 && !(one && across == 1))
            ) {
                return;  // its tiles would be made anew for each block
            }
            const uint32_t wide = up(n >> p.pairs, across) << p.pairs;
            const bool many = up(c, channels) > 65535;  // more than q.groups holds
            if (up(m, down) > 255 || wide > 255 || channels > 255 || many) {
                return;
            }
            q.block_m = up(m, down);
            q.block_n = up(n >> p.pairs, across) << p.pairs;
            q.down = up(m, q.block_m);
            q.across = up(n, q.block_n);
            q.block_t = taps;
            q.block_c = channels;
            q.pieces = up(p.taps, taps);
            q.groups = up(c, channels);
            // By its chunks alone most are too long.
            const double more = double(q.pieces) * q.groups - floor.chunks;
            const double least = (
                compute_of(p, floor, costs, q.down, q.across) +
                p.turns * more *
                    (
                        double(q.down) * q.across * costs.chunk +
                        floor.m * floor.n * costs.sum
                    )
            );
            if (costs.start + least >= time.cycles) {
                return;
            }
            if (too_large(q, card.arena, copies)) {
                return;
            }
            subblock(q);
            hold(q);  // what compute selects of a held chunk it selects once
            // As bring() says of what does not fit or takes longer.
            const double compute = compute_of(q, costs);
            if (least_of(q, costs, compute) >= time.cycles) {
                return;
            }
            // First as if all banks gave alike: how they do takes longer to tell.
            for (const bool told : {false, true}) {
                double least = 1e30;
                for (Share& share : shares) {
                    q.share_x = share.across;
                    q.share_y = share.down;
                    share.hot = told ? banks.of(q) : Hot{};
                    least = std::min(least, least_of(q, share, costs, copies, compute));
                }
                if (least >= time.cycles) {
                    return;
                }
            }
            Product made = q;
            const Estimate now = (
                bring(made, shares, card, costs, copies, compute, time.cycles)
            );
            if (now.cycles < time.cycles) {
                time = now;
                best = made;
            }
        };
        // Without the sizes of which not even one line by one column fits.
        auto sizes = chunk_sizes(p.taps, c, takes_turns(p));
        std::erase_if(sizes, [&](const auto& size) {
            const auto [taps, channels] = size;
            q.block_m = 1;
            q.block_n = 1 << p.pairs;
            q.down = m;
            q.across = up(n, q.block_n);
            q.block_t = taps;
            q.block_c = std::min(channels, 255u);
            q.pieces = up(p.taps, taps);
            q.groups = std::min(up(c, channels), 65535u);
            return (
                too_large(q, card.arena, copies) ||
                (p.selects && !lay_out_picks(q, copies))
            );
        });
        q = p;  // without a size's table, which the bounds would count
        if (sizes.empty()) {
            time.cycles = 1e30;
            return time;
        }
        for (const auto& [taps, channels] : sizes) {
            if (taps == p.taps && channels == c) {  // one operand is held, one streams
                for (const uint32_t steps : cuts_of(m)) {
                    consider(steps, 1, taps, channels);
                }
                for (const uint32_t steps : cuts_of(n >> p.pairs)) {
                    consider(1, steps, taps, channels);
                }
            }
        }
        const auto least = [&](uint32_t down, uint32_t across) {
            const uint32_t block_m = std::min(up(m, down), 255u);
            const uint32_t block_n = up(n >> p.pairs, across) << p.pairs;
            const double rows = double(m) / block_m, columns = up(n, block_n);
            const double compute = compute_of(p, floor, costs, rows, columns);
            return std::max(
                least_of(p, floor, compute, costs, copies, block_m, rows, columns),
                least_made(p, floor, costs, copies, rows, columns)
            );
        };
        for (uint32_t down = 1; down <= m; down += up(down, 4)) {
            if (least(down, 1) >= time.cycles) {
                break;
            }
            const uint32_t most = n >> p.pairs;
            for (uint32_t across = 1; across <= most; across += up(across, 4)) {
                card.look();
                if (least(down, across) >= time.cycles) {
                    break;
                }
                for (const auto& [taps, channels] : sizes) {
                    if (taps == p.taps && channels == c && down * across > 1) {
                        continue;
                    }
                    consider(down, across, taps, channels);
                }
            }
        }
        if (time.cycles >= most) {
            time.cycles = 1e30;
        }
        p = best;
        return time;
    }

    // How a cell's cores are cut: `rows` x `columns` bands and `shares` of the
    // channels.
    struct CoreCut {
        uint8_t cell_x, cell_y, rect_x, rect_y, split_x, split_y;
        double sends;
        uint32_t cells;
    };

    // By the row bands, column bands and shares of a cell.
    using CoreCuts = std::map<std::array<uint32_t, 3>, CoreCut>;

    // The best layout of each cut a grid holds: the most cells, then the fewest sends.
    inline CoreCuts core_cuts(const Card& card, const Costs& costs, bool one) {
        CoreCuts cuts;
        const uint32_t high = card.cores / card.columns;
        const auto divisors = [](uint32_t n, auto each) {
            for (uint32_t d = 1; d <= n; ++d) {
                if (n % d == 0) {
                    each(d);
                }
            }
        };
        const auto weigh = [&](const CoreCut& cut) {
            Product p{};
            p.cell_x = cut.cell_x;
            p.cell_y = cut.cell_y;
            p.rect_x = cut.rect_x;
            p.rect_y = cut.rect_y;
            p.split_x = cut.split_x;
            p.split_y = cut.split_y;
            p.cells_x = one ? 1 : card.columns / cut.cell_x;
            const auto [across, down] = shares_of(p).front();
            p.share_x = across;
            p.share_y = down;
            const Sends sends = sends_of(p, card, costs);
            CoreCut now = cut;
            now.sends = sends.a + sends.b;
            now.cells = one ? 1 : p.cells_x * (high / cut.cell_y);
            const std::array<uint32_t, 3> key{
                row_bands(p), column_bands(p), uint32_t(cut.split_x) * cut.split_y
            };
            const auto [at, added] = cuts.emplace(key, now);
            if (
                !added &&
                (
                    now.cells > at->second.cells ||
                    (now.cells == at->second.cells && now.sends < at->second.sends)
                )
            ) {
                at->second = now;
            }
        };
        for (uint32_t x = 1; x <= card.columns; ++x) {
            for (uint32_t y = 1; y <= high; ++y) {
                divisors(x, [&](uint32_t rx) {
                    divisors(y, [&](uint32_t ry) {
                        divisors(x / rx, [&](uint32_t sx) {
                            divisors(y / ry, [&](uint32_t sy) {
                                const auto u8 = [](uint32_t v) {
                                    return static_cast<uint8_t>(v);
                                };
                                weigh({
                                    u8(x),
                                    u8(y),
                                    u8(rx),
                                    u8(ry),
                                    u8(sx),
                                    u8(sy),
                                    0,
                                    0
                                });
                            });
                        });
                    });
                });
            }
        }
        return cuts;
    }

    // The cut of one row of tiles by a long weight, which no estimate finds: every core
    // has asked for its own b before the command begins (owns_b).
    inline std::optional<CoreCut> cut_of_row(const Product& p, const Card& card) {
        constexpr double kLong = 1.2e6;  // bytes of b
        constexpr double kParts = 2.5;
        constexpr uint32_t kWide = 6;
        const uint8_t high = card.cores / card.columns < 10 ? 8 : 10;
        const double channels = p.channels, columns = p.columns;
        if (
            p.rows != 1 || p.runs != 1 || p.taps != 1 || p.gather != kNone || p.pairs ||
            p.totals || p.flipped || p.fidelity == kVector || card.columns < kWide ||
            card.cores / card.columns < high ||
            channels * columns * tile_bytes(p.b.type) < kLong
        ) {
            return std::nullopt;
        }
        // In s parts of the channels a core takes channels / s tiles of a and adds s
        // parts of its columns' sums: both are least at s ~ sqrt(channels / columns).
        const double wanted = std::log(kParts * std::sqrt(channels / columns));
        std::optional<CoreCut> cut;
        double least = 1e30;
        for (const uint8_t parts : {uint8_t(1), uint8_t(2), uint8_t(high / 2)}) {
            const uint8_t down = high / parts;
            const double off = std::abs(std::log(double(parts)) - wanted);
            if (kWide * down <= p.columns && parts <= p.channels && off < least) {
                least = off;
                cut = CoreCut{kWide, high, kWide, down, 1, parts, 0, 1};
            }
        }
        return cut;
    }

    // The sides of the rectangle that all cells of `p` fill.
    inline uint8_t wide_of(const Product& p) {
        return std::min(p.cells, p.cells_x) * p.cell_x;
    }

    inline uint8_t high_of(const Product& p) {
        return up(p.cells, p.cells_x) * p.cell_y;
    }

    // `cycles` of a product and what it loses behind its like, whose last core is late
    // where it has a part again (Queue::place): less in a long one, others end later.
    inline double in_a_row(
        const Product& p, double cycles, const Card& card, const Costs& costs
    ) {
        const bool apart = (
            2 * wide_of(p) <= card.columns ||
            2 * high_of(p) <= card.cores / card.columns
        );
        if (p.gather != kNone || apart) {
            return cycles;
        }
        return std::max(cycles, std::min(cycles + costs.meets, costs.meets_until));
    }

    // Fills the cores and blocks of `p`, whose whole is set, with the shortest form;
    // its cycles are 1e30 where none takes less than `most`.
    inline Estimate choose(
        Product& p,
        const CoreCuts& cuts,
        const Card& card,
        const Costs& costs,
        Copies* copies,
        double most = 1e30
    ) {
        Banks banks(card.banks);
        Product best = p;
        Estimate time;
        time.cycles = most;

        // The cuts, those that may be shortest first.
        struct Cut {
            Floor floor;
            Product p;
        };

        std::vector<Cut> all;
        std::vector<std::pair<double, uint32_t>> order;
        all.reserve(cuts.size());
        order.reserve(cuts.size());
        for (const auto& [bands, cut] : cuts) {
            const auto [rows, columns, shares] = bands;
            const uint32_t cells = std::min(p.runs, cut.cells);
            const double turns = up(p.runs, cells);
            if (
                rows > p.rows || columns > p.columns >> p.pairs ||
                shares > p.channels || turns > 65535 || (takes_turns(p) && columns == 1)
            ) {
                continue;
            }
            Product q = p;
            q.grid_x = card.columns;
            q.cells_x = p.runs == 1 ? 1 : card.columns / cut.cell_x;
            q.cells = cells;
            q.cell_x = cut.cell_x;
            q.cell_y = cut.cell_y;
            q.rect_x = cut.rect_x;
            q.rect_y = cut.rect_y;
            q.split_x = cut.split_x;
            q.split_y = cut.split_y;
            q.turns = turns;
            const Floor floor = floor_of(q, card, costs);
            const uint32_t block = std::min<uint32_t>(floor.m, 255);  // the highest
            const double down = floor.m / block;
            const double least = (
                least_of(q, floor, floor.compute, costs, copies, block, down, 1)
            );
            order.push_back({in_a_row(q, least, card, costs), all.size()});
            all.push_back({floor, q});
        }
        std::sort(order.begin(), order.end(), [](const auto& x, const auto& y) {
            return x.first < y.first;
        });
        double beat = most;  // the best one's in a row
        for (const auto& [least, number] : order) {
            if (least >= beat) {
                break;
            }
            auto& [floor, q] = all[number];
            if (least_made(q, floor, costs, copies, 1, 1) >= beat) {
                continue;
            }
            const Estimate now = (
                best_blocks(q, floor, card, costs, banks, copies, beat)
            );
            const double whole = in_a_row(q, now.cycles, card, costs);
            if (whole < beat) {
                time = now;
                beat = whole;
                best = q;
            }
        }
        p = best;
        if (time.cycles < most) {
            keep_result(p, card.arena, copies);
        } else {
            time.cycles = 1e30;
        }
        if (p.adds) {  // asked for sooner, it holds up the chunks
            p.ahead = std::min(costs.early * chunks_of(p) / time.compute, 255.0);
        }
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
        // A dimension of size 1 has any stride: the other says how the tiles lie. In a
        // storage of one column a step of 1 is a row.
        const bool plain = (
            (rows == 1 || down == width) &&
            (columns == 1 || (along == 1 && columns <= width))
        );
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

    // How much shorter the estimate in turns must be than the other ways': measured,
    // where it was the shorter one the two were off by up to 1.24 against each other.
    constexpr double kSurer = 1.25;

    // The products one card has planned, by all but where their operands lie: cores,
    // blocks, and the table of copies, which stays in the card's memory.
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

        // Drops all; false: there was nothing.
        bool clear() {
            return made_.clear();
        }

        // The tables of plans dropped since it was asked last, by their addresses: for
        // the caller to free once no call that it plans names them.
        std::vector<uint32_t> dropped() {
            std::vector<uint32_t> tables;
            for (const auto& generation : made_.dropped()) {
                for (const auto& [key, held] : generation) {
                    if (held.value.product.table != 0) {
                        tables.push_back(held.value.product.table);
                    }
                }
            }
            return tables;
        }

        // The plan of `p`, whose addresses are 0, for `source` where it is not null;
        // `turns`: the cores of a row may select in turns.
        const Made& of(
            Product p, const RowSource* source, const Card& card, bool turns = false
        ) {
            std::vector<uint8_t> key = bytes_of(p);
            key.push_back(turns);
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
            if (const Made* const found = made_.find(key)) {
                return *found;
            }
            Weight weight{key.size() + sizeof(Made)};
            std::unique_ptr<Copies> copies;
            if (source) {
                copies = std::make_unique<Copies>(*source);
            }
            const bool one = p.runs == 1;
            CoreCuts& cuts = cuts_[one];
            if (cuts.empty()) {
                cuts = core_cuts(card, {}, one);
            }
            const Product whole = p;
            const Costs base = p.gather ? Costs::gathering() : Costs{};
            Estimate time;
            if (const auto row = cut_of_row(p, card)) {
                const uint32_t bands = uint32_t(row->rect_x) * row->rect_y;
                const CoreCuts one = {{{1, bands, row->split_y}, *row}};
                time = choose(p, one, card, base, nullptr);
            }
            const bool of_a = p.gather == kOfA && p.runs == 1 && !p.a.turned;
            const bool of_b = p.gather == kOfB && p.b.type == kBf16;
            const bool may_select = (
                (of_a || of_b) && p.a.type == kBf16 && p.fidelity != kVector
            );
            Costs costs = base;
            Product other = whole;
            if (may_select) {
                // Measured, the other way's estimates fall shorter than this one's: it
                // must be by so much. This one is weighed first, which is soon done.
                const double kShorter = of_b ? 0.8 : 0.9;
                costs.picks = copies->summed();
                other.selects = 1;
                if (of_b) {
                    other.a.clear = 0;  // the rows of b that would meet it are zeros
                }
                const Estimate now = choose(other, cuts, card, costs, copies.get());
                // a hair more, for what the last bits of a quotient make of it
                const double most = std::min(now.cycles * kShorter * (1 + 1e-9), 1e30);
                time = choose(p, cuts, card, base, copies.get(), most);
                if (now.cycles < 1e30 && now.cycles < time.cycles / kShorter) {
                    time = now;
                    p = other;
                }
            } else if (time.cycles >= 1e30) {  // no rule, or no block of its cut fits
                p = whole;
                time = choose(p, cuts, card, base, copies.get());
            }
            if (may_select && of_a && turns) {
                other = whole;
                other.selects = 2;
                const double less = std::min(time.cycles / kSurer, 1e30);
                const Estimate in_turns = (
                    choose(other, cuts, card, costs, copies.get(), less)
                );
                if (in_turns.cycles < 1e30) {
                    time = in_turns;
                    p = other;
                }
            }
            if (time.cycles >= 1e30) {
                throw std::runtime_error(
                    "product: no block of it fits the arena of " +
                    std::to_string(card.arena) +
                    " bytes; make it larger (arena_bytes, kernels/local.py)"
                );
            }
            if (source) {
                const std::vector<uint32_t> table = copies->table(p);
                weight.card = table.size() * sizeof(table[0]);
                p.table = keep_(table);
            }
            return made_.put(key, Made{p, time}, weight);
        }

    private:
        Keep keep_;
        CoreCuts cuts_[2];  // of the grid: for a batch, and for one matrix
        static constexpr Weight kEach{32 << 20, 768 << 20};  // of a generation
        Recent<std::vector<uint8_t>, Made> made_{kEach};
    };

    // Finishes the plan of `p`, whose operands, sizes and result are set: a's rows, or
    // b's where it has a fan of taps, are those of `source`; where that is null, both
    // are whole pages already.
    inline Estimate plan_product(
        Product& p,
        RowSource* source,
        Fidelity fidelity,
        const Card& card,
        Products& products,
        std::vector<Command>& commands,
        bool turns = false
    ) {
        p.gather = kNone;
        const bool of_b = p.fan != 0;
        if (source) {
            source->join();
            if (of_b) {
                p.gather = kOfB;
            } else if (p.runs != 1 || !whole_rows(*source, p.a, p.matrix)) {
                p.gather = kOfA;
            }
        }
        const bool wide = p.a.type == kFp32 || p.b.type == kFp32;
        p.fidelity = wide ? kVector : fidelity;
        p.each = p.each == 0 ? p.channels : p.each;
        p.joined = (
            p.biased && p.fidelity != kVector && p.a.type == kBf16 &&
            p.b.type == kBf16 && p.bias.type == kBf16
        );
        p.flipped = (
            p.flipped && p.fidelity != kVector && p.a.type == kBf16 &&
            p.b.type == kBf16 && !p.a.turned && (!p.biased || p.joined)
        );
        // Past the channels' end one operand's elements are made zero; compute does it
        // to both on the vector unit. A block float's are zeros already.
        const bool packed = is_block_float(p.b.type);
        (of_b || packed ? p.a : p.b)
            .clear = (p.rest != 0 && !wide && !(packed && p.gather));
        std::fill(std::begin(p.panels), std::end(p.panels), 0xFF);
        for (size_t i = 0; i < card.panels.size() && i < kPanels; ++i) {
            p.panels[i] = card.panels[i];
        }
        Pages* const parts[] = {&p.a, &p.b, &p.out, &p.bias};
        uint32_t addresses[4];
        int32_t firsts[4];  // where views begin: no estimate asks for it
        for (int i = 0; i < 4; ++i) {
            addresses[i] = std::exchange(parts[i]->address, 0);
            firsts[i] = std::exchange(parts[i]->first, 0);
        }
        const uint32_t plus = std::exchange(p.plus, 0);
        const uint32_t scale = std::exchange(p.scale, 0);
        const int32_t scale_first = std::exchange(p.scale_first, 0);
        const Twin gate = std::exchange(p.gate, {});
        const Twin gate_bias = std::exchange(p.gate_bias, {});
        const uint32_t total = std::exchange(p.total, 0);
        const Products::Made& made = (
            products.of(p, p.gather ? source : nullptr, card, turns)
        );
        p = made.product;
        for (int i = 0; i < 4; ++i) {
            parts[i]->address = addresses[i];
            parts[i]->first = firsts[i];
        }
        p.plus = plus;
        p.scale = scale;
        p.scale_first = scale_first;
        p.gate = gate;
        p.gate_bias = gate_bias;
        p.total = total;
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
        command.early = owns_b(p) ? 1 : -1;
        if (p.biased) {
            command.reads.push_back(p.bias.address);
        }
        if (p.adds) {
            command.reads.push_back(p.plus);
        }
        if (p.scaled) {
            command.reads.push_back(p.scale);
        }
        if (p.pairs) {
            command.reads.push_back(p.gate.address);
            if (p.biased) {
                command.reads.push_back(p.gate_bias.address);
            }
        }
        command.writes = {p.out.address};
        if (p.totals) {
            command.writes.push_back(p.total);
        }
        command.exclusive = p.cell_x * p.cell_y > 1;
        if (p.gather) {
            command.reads.push_back(p.table);
        } else {
            command.wide = wide_of(p);
            command.high = high_of(p);
        }
        command.block = bytes_of(p);
        commands.push_back(command);
        return made.time;
    }

    // Sets the bias of `runs` products, `each` elements of it to one; the last may have
    // fewer, the others of their tile anything.
    inline void set_bias(
        Product& p,
        const View& bias,
        int64_t runs,
        int64_t each,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const int64_t count = bias.sizes[0], step = bias.strides[0];
        p.bias = {};
        if (
            !bias.store.tiles && (step == 1 || count == 1) && bias.offset % 32 == 0 &&
            (runs == 1 || each % 32 == 0)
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
        if (runs * each != count) {
            View line = View::whole({0, bias.store.type, false, {runs * each}});
            line.store.address = scratch_of(line.store, card);
            plan_move({count}, bias, {line.store, {count}, {1}, 0}, card, commands);
            set_bias(p, line, runs, each, card, commands);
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

    // What a product makes of each result, of its sum or a pair of them, before it is
    // written (formula_of, ends.hpp).
    struct Formula {
        std::vector<uint8_t> block;  // an Ends and what is behind it
        uint8_t cost = 0;            // of a result, in kEndsUnit cycles
        uint8_t spares = 0;          // of Dst's tiles, beside the sums
    };

    // A second weight, and its bias where the first has one: views of the first ones'
    // shapes. Where their pages lie otherwise than those, all are copied.
    struct Gate {
        const View* b = nullptr;
        const View* bias = nullptr;
    };

    // Whether two operands' pages differ in where they begin alone.
    inline bool twins(const Pages& a, const Pages& b) {
        return (
            a.tap == b.tap && a.row == b.row && a.column == b.column &&
            a.type == b.type && a.turned == b.turned && a.loops == b.loops &&
            std::equal(a.sizes, a.sizes + a.loops, b.sizes) &&
            std::equal(a.steps, a.steps + a.loops, b.steps)
        );
    }

    // Makes each column of the result of one of b and one of the gate: p.b, p.bias and
    // p.columns are set for the first weight alone.
    inline void set_gate(
        Product& p,
        const Gate& gate,
        const View& b,
        const View* bias,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const auto lies = [&](const View& view) {
            Pages pages{};
            if (!whole_pages(view, pages)) {
                whole_pages(View::whole(kept(view, card, commands)), pages);
            }
            join(pages);
            pages.loops = 0;
            return pages;
        };
        Pages second = lies(*gate.b);
        if (!twins(p.b, second)) {
            p.b = lies(View::whole(kept(b, card, commands)));
            second = lies(View::whole(kept(*gate.b, card, commands)));
        }
        p.gate = {second.address, second.first};
        if (bias) {
            Product other{};
            set_bias(other, *gate.bias, 1, gate.bias->sizes[0], card, commands);
            if (other.biased != p.biased || !twins(p.bias, other.bias)) {
                const View first = View::whole(kept(*bias, card, commands));
                const View next = View::whole(kept(*gate.bias, card, commands));
                set_bias(p, first, 1, first.sizes[0], card, commands);
                set_bias(other, next, 1, next.sizes[0], card, commands);
            }
            p.gate_bias = {other.bias.address, other.bias.first};
        }
        p.pairs = 1;
        p.columns *= 2;
    }

    // Adds `plus`, of the result's shape, to the result, whose elements lie in `out`, a
    // storage of tiles, by `strides`; one that lies otherwise by a copy that does not.
    inline void set_plus(
        Product& p,
        const View& plus,
        const std::vector<int64_t>& strides,
        const Store& out,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const Store& in = plus.store;
        bool alike = (
            in.tiles && plus.offset == 0 && in.count() == out.count() &&
            in.width() == out.width() &&
            (
                in.height() == out.height() ||
                (in.height() % 32 == 0 && out.height() % 32 == 0)
            )
        );
        for (size_t d = 0; d < strides.size(); ++d) {
            alike = alike && (plus.sizes[d] == 1 || plus.strides[d] == strides[d]);
        }
        p.adds = 1;
        p.plus = in.address;
        p.plus_type = in.type;
        if (!alike) {
            Store copy{0, in.type, true, out.shape};
            p.plus = (
                copy.address = (card.scratch(
                    pages_of(copy), kPageItems << item_shift(in.type)
                ))
            );
            plan_move(plus.sizes, plus, {copy, plus.sizes, strides, 0}, card, commands);
        }
    }

    // Takes the product's columns times `scale` [.., 1, n] before `plus` is added: a
    // row for all matrices, or for each. Other rows than Product's are copied.
    inline void set_scale(
        Product& p, const View& scale, const Card& card, std::vector<Command>& commands
    ) {
        const size_t last = scale.sizes.size() - 1;
        const int64_t n = scale.sizes[last];
        const bool ends = p.flipped || p.ends != 0;
        if (!p.adds || ends || scale.store.type != kBf16) {
            throw std::invalid_argument(
                "matmul: a row of factors is bf16 and stands before a sum alone"
            );
        }
        int64_t matrices = 1, step = 0;
        bool dense = (
            !scale.store.tiles && (n == 1 || scale.strides[last] == 1) &&
            scale.offset % 32 == 0
        );
        for (size_t i = last - 1; i-- > 0;) {
            if (scale.sizes[i] == 1) {
                continue;
            }
            step = matrices == 1 ? scale.strides[i] : step;
            dense = dense && scale.strides[i] == step * matrices;
            matrices *= scale.sizes[i];
        }
        p.scaled = 1;
        if (dense && step % 32 == 0 && step >= 0) {
            p.scale = scale.store.address;
            p.scale_first = scale.offset / 32;
            p.scale_step = step / 32;
            return;
        }
        const int64_t wide = int64_t(up(n, 32)) * 32;
        Store lines{0, kBf16, false, {matrices, wide}};
        lines.address = card.scratch(pages_of(lines), kPageItems << item_shift(kBf16));
        View to{lines, scale.sizes, std::vector<int64_t>(last + 1, 0), 0};
        int64_t each = wide;
        for (size_t i = last - 1; i-- > 0;) {
            to.strides[i] = each;
            each *= scale.sizes[i];
        }
        to.strides[last] = 1;
        plan_move(scale.sizes, scale, to, card, commands);
        p.scale = lines.address;
        p.scale_first = 0;
        p.scale_step = matrices == 1 ? 0 : wide / 32;
    }

    // The sums of a's rows [m] too, beside a product of one matrix b that nothing else
    // is added to: `total` is a dense line of the result's type.
    inline void set_total(Product& p, const Store& total) {
        if (
            total.tiles || total.type != p.out.type || p.runs != 1 ||
            p.rows != p.matrix || p.biased || p.adds || p.ends != 0
        ) {
            throw std::invalid_argument(
                "matmul: the sums of a's rows are a dense line of the result's type "
                "beside a plain product of one matrix; sum a by itself"
            );
        }
        p.totals = 1;
        p.total = total.address;
        p.columns += 1;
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
    // + plus, one product, whose channels are those of all matrices.
    inline Estimate plan_summed(
        const View& a,
        const View& b,
        const View* bias,
        const View* plus,
        const Store& out,
        const Store* total,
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
            set_bias(p, *bias, 1, bias->sizes[0], card, commands);
        }
        if (plus) {
            set_plus(p, *plus, View::whole(out).strides, out, card, commands);
        }
        if (total) {
            set_total(p, *total);
        }
        return plan_product(p, nullptr, fidelity, card, products, commands);
    }

    // out [.., m, n] = a [.., m, k] b [.., k, n] + bias [n] + plus [.., m, n], out in
    // tiles, or `formula` (null: none) of that; one matrix of several of a and b: their
    // sum. `fidelity`: the phases where none is fp32. With a gate, a matrix as b is:
    // `formula` of a b + bias and of a gate + its bias. total (null: none) [m]: as
    // set_total() says. With `scale` [.., 1, n] (a b + bias) scale + plus.
    inline Estimate plan_matmul(
        View a,
        View b,
        const View* bias,
        const View* plus,
        const Formula* formula,
        const Gate& gate,
        const Store& out,
        const Store* total,
        const View* scale,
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
            if (formula) {
                throw std::invalid_argument("matmul: a sum ends with no formula");
            }
            return (
                plan_summed(
                    a, b, bias, plus, out, total, fidelity, card, products, commands
                )
            );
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
        if (formula) {
            p.ends = formula->cost;
            p.spares = formula->spares;
        }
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
            set_bias(p, *bias, 1, bias->sizes[0], card, commands);
        }
        if (plus) {
            set_plus(p, *plus, View::whole(out).strides, out, card, commands);
        }
        if (gate.b) {
            set_gate(p, gate, b, bias, card, commands);
        }
        if (total) {
            set_total(p, *total);
        }
        if (scale) {
            set_scale(p, *scale, card, commands);
        }
        const Estimate time = (
            plan_product(
                p, rows ? &source : nullptr, fidelity, card, products, commands
            )
        );
        if (formula) {
            std::vector<uint8_t>& block = commands.back().block;
            block.insert(block.end(), formula->block.begin(), formula->block.end());
        }
        return time;
    }

    // Whether a product [.., m, k] by [k, n] that ends itself, with a gate or without,
    // is sooner done by the estimates than one that writes its sums and a map that ends
    // them. `scaled`: one with a row of factors and a sum; 2: the row is copied first.
    inline bool ends_sooner(
        const std::vector<int64_t>& rows,  // of a: its sizes but the last
        int64_t k,
        int64_t n,
        uint8_t type,    // a's
        uint8_t type_b,  // and b's
        uint8_t out,
        bool biased,
        const Formula* formula,
        int gates,  // 0, or the products that make the two factors for the map
        int scaled,
        Fidelity fidelity,
        Card card,
        Products& products
    ) {
        card.scratch = [](int64_t, uint32_t) {
            return uint32_t(0);
        };
        const auto sized = [&](int64_t last) {
            std::vector<int64_t> sizes = rows;
            sizes.push_back(last);
            return sizes;
        };
        const View a = View::whole({0, type, true, sized(k)});
        const auto cycles = [&](int64_t wide, bool ends) {
            const bool pairs = ends && gates != 0;
            const View b = View::whole({0, type_b, true, {k, wide}});
            const View bias = View::whole({0, type, false, {wide}});
            const View* const line = biased ? &bias : nullptr;
            const Gate gate{pairs ? &b : nullptr, pairs ? line : nullptr};
            const Store to{0, out, true, sized(wide)};
            const View plus = View::whole(to);
            const std::vector<int64_t> ones(rows.size(), 1);
            View row = View::whole({0, kBf16, false, ones});
            row.sizes.push_back(wide);
            row.strides.push_back(1);
            const bool sums = scaled && ends;
            std::vector<Command> none;
            return (
                plan_matmul(
                    a,
                    b,
                    line,
                    sums ? &plus : nullptr,
                    ends ? formula : nullptr,
                    gate,
                    to,
                    nullptr,
                    sums ? &row : nullptr,
                    fidelity,
                    card,
                    products,
                    none
                )
                .cycles
            );
        };
        // What the map reads and writes, at six tenths of what the DRAM gives.
        double bytes = (gates || scaled ? 3 : 2) * double(n) * (1u << item_shift(out));
        for (const int64_t size : rows) {
            bytes *= size;
        }
        // Or its steps, on all cores.
        double steps = formula ? formula->cost * kEndsUnit * double(up(n, 32)) : 0;
        for (size_t d = 0; d < rows.size(); ++d) {
            steps *= d + 1 == rows.size() ? double(up(rows[d], 32)) : double(rows[d]);
        }
        const double map = std::max(bytes / (0.48 * Costs{}.dram), steps / card.cores);
        const double apart = (
            gates == 1 ? cycles(2 * n, false) : std::max(gates, 1) * cycles(n, false)
        );
        const double one = cycles(n, true) + (scaled == 2 ? Costs{}.start : 0);
        return one < apart + map;
    }

    // Whether the sums of the rows of a [m, k], columns of its storage, are sooner made
    // beside the product by [k, n] than by a reduction of a.
    inline bool totals_sooner(
        int64_t m,
        int64_t k,
        int64_t n,
        uint8_t type,
        uint8_t out,
        Fidelity fidelity,
        Card card,
        Products& products
    ) {
        card.scratch = [](int64_t, uint32_t) {
            return uint32_t(0);
        };
        const View a{{0, type, true, {k, m}}, {m, k}, {1, m}, 0};
        const View b = View::whole({0, type, true, {k, n}});
        const Store to{0, out, true, {m, n}}, line{0, out, false, {m}};
        const auto cycles = [&](const Store* total) {
            std::vector<Command> none;
            return plan_matmul(
                a,
                b,
                nullptr,
                nullptr,
                nullptr,
                {},
                to,
                total,
                nullptr,
                fidelity,
                card,
                products,
                none
            ).cycles;
        };
        // Fitted to sums of 640 to 16,384 tiles: a command, and bytes read a cycle.
        constexpr double kStart = 8000, kRead = 250;
        const double bytes = double(up(m, 32)) * up(k, 32) * tile_bytes(type);
        return cycles(&line) < cycles(nullptr) + kStart + bytes / kRead;
    }

    // The window of a convolution, one value for each spatial dimension.
    struct Window {
        std::vector<int64_t> stride, before, dilation;
        bool adjoint = false;  // of a gradient to x, or of a transposed convolution
    };

    // The rows of an image x [N, C, ..] that the taps of a `kernel` meet, by the pixels
    // of the other image, of `sizes` [N, _, ..] and `inside` pixels a matrix of its
    // storage; `pages`: x's, a step for each of `groups` of `each` channels. An x that
    // cannot be read so is copied.
    inline RowSource image_rows(
        const View& x,
        int64_t each,
        int64_t groups,
        const std::vector<int64_t>& kernel,
        const Window& window,
        const std::vector<int64_t>& sizes,
        int64_t inside,
        Pages& pages,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const size_t rank = x.sizes.size();
        RowSource source;
        // Each batch and spatial dimension is an axis of the rows.
        const auto rows_of = [&](const View& view, int64_t held) {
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
                    axis.taps = kernel[d - 2];
                    axis.stride = window.stride[d - 2];
                    axis.dilation = window.dilation[d - 2];
                    axis.before = window.before[d - 2];
                }
                source.axes.push_back(axis);
                strides.push_back(view.strides[d]);
            }
            source.matrix = inside;
            return source_rows(view, strides, held, source, pages);
        };
        const bool even = groups == 1 || each % 32 == 0;
        if (even && (x.sizes[1] == 1 || x.strides[1] == 1) && rows_of(x, x.sizes[1])) {
            pages.steps[0] = each / 32;
        } else {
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
            if (!rows_of(last, each)) {
                throw std::logic_error("conv: the copy of x is not in rows");
            }
            pages.steps[0] = up(pixels, 32) * up(each, 32);
        }
        pages.sizes[0] = groups;
        pages.loops = groups > 1;
        return source;
    }

    // out [N, O, ..], in tiles as [N, .., O], of x [N, C, ..], w [O, C / groups, ..],
    // bias [O] and plus as out. w's last group may go on past C and O, with zeros.
    inline Estimate plan_conv(
        const View& x,
        const View& w,
        const View* bias,
        const View* plus,
        const Window& window,
        const std::vector<int64_t>& sizes,
        const Store& out,
        Fidelity fidelity,
        const Card& card,
        Products& products,
        std::vector<Command>& commands
    ) {
        const size_t rank = x.sizes.size(), spatial = rank - 2;
        const int64_t outputs = sizes[1], each = w.sizes[1];
        const int64_t groups = up(x.sizes[1], each), wide = w.sizes[0] / groups;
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
        if (!weight_pages(weights)) {  // a copy, outputs by channels
            View& w = weights;
            const size_t last = w.sizes.size() - 1;
            std::swap(w.sizes[last - 1], w.sizes[last]);
            std::swap(w.strides[last - 1], w.strides[last]);
            View copy = View::whole(kept(w, card, commands));
            std::swap(copy.sizes[last - 1], copy.sizes[last]);
            std::swap(copy.strides[last - 1], copy.strides[last]);
            weight_pages(copy);
        }

        // A tile of one number lies both ways: at HiFi2 it is a rounded one, Product.
        if (each == 1 && wide == 1 && fidelity == kHiFi2 && p.b.type == kBf16) {
            p.b.turned = 1;
        }
        p.flipped = p.b.turned;
        p.taps = taps;
        p.rest = each % 32;
        // Joined groups: the last run's channels may end inside its tile, and fp32's
        // vector unit would meet what lies behind them.
        p.ends_at = x.sizes[1] % each % 32;
        p.channels = up(each, 32);
        p.columns = up(wide, 32);
        p.runs = groups;

        const std::vector<int64_t> window_sizes(w.sizes.begin() + 2, w.sizes.end());
        RowSource source = (
            image_rows(
                x,
                each,
                groups,
                window_sizes,
                window,
                sizes,
                out.height(),
                p.a,
                card,
                commands
            )
        );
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
            set_bias(p, *bias, groups, wide, card, commands);
        }
        const int64_t inside = out.height(), line = int64_t(up(inside, 32)) * 32;
        const int64_t matrices = out.count() / (inside * outputs);
        if (plus) {
            std::vector<int64_t> steps(rank, 1);
            int64_t step = outputs;
            for (size_t d = rank; d-- > 0;) {
                if (d != 1) {
                    steps[d] = step;
                    step *= sizes[d];
                }
            }
            set_plus(p, *plus, steps, out, card, commands);
        }
        // padding rows are no elements of a pitched storage
        const View lies{
            out,
            {matrices, inside, groups, wide},
            {inside * outputs, outputs, wide, 1},
            0
        };
        const View apart{result, lies.sizes, {line * wide, wide, rows * wide, 1}, 0};
        if (plus && aside) {
            View from = lies, to = apart;
            from.store.type = to.store.type = p.plus_type;
            from.store.address = p.plus;
            p.plus = (
                to.store.address = (card.scratch(
                    pages_of(to.store), kPageItems << item_shift(p.plus_type)
                ))
            );
            plan_move(from.sizes, from, to, card, commands);
        }
        const Estimate time = (
            plan_product(
                p, &source, fidelity, card, products, commands, !window.adjoint
            )
        );
        if (aside) {
            plan_move(apart.sizes, apart, lies, card, commands);
        }
        return time;
    }

    // An image's channels as matrices [groups, .., wide] in tiles, as they lie or by a
    // copy: `pages` of their transposes, so that a line is `wide`'s and the pixels go
    // along it. Returns the pixels of one matrix; the matrices of a group lie one after
    // the other.
    inline int64_t pixel_pages(
        const View& image,
        int64_t groups,
        int64_t wide,
        Pages& pages,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const size_t rank = image.sizes.size();
        std::vector<int64_t> last;  // the sizes, channels last
        std::vector<int64_t> steps;
        for (size_t d = 0; d < rank; ++d) {
            if (d != 1) {
                last.push_back(image.sizes[d]);
                steps.push_back(image.strides[d]);
            }
        }
        int64_t pixels = 1;
        for (const int64_t size : last) {
            pixels *= size;
        }
        const Store& in = image.store;
        View flat{in, last, steps, image.offset};
        flat.sizes.push_back(image.sizes[1]);
        flat.strides.push_back(image.strides[1]);
        const bool lies = (
            in.tiles && in.width() == image.sizes[1] && in_order(flat) &&
            (groups == 1 || wide % 32 == 0)
        );
        Store held = in;
        if (!lies) {
            held = {0, in.type, true, {groups, pixels, wide}};
            held.address = (
                card.scratch(pages_of(held), kPageItems << item_shift(held.type))
            );
            View from{in, {groups}, {image.strides[1] * wide}, image.offset};
            from.sizes.insert(from.sizes.end(), last.begin(), last.end());
            from.strides.insert(from.strides.end(), steps.begin(), steps.end());
            from.sizes.push_back(wide);
            from.strides.push_back(image.strides[1]);
            View to = View::whole({held.address, held.type, true, from.sizes});
            to.store = held;
            plan_move(from.sizes, from, to, card, commands);
        }
        pages = {};
        pages.address = held.address;
        pages.type = held.type;
        pages.turned = 1;
        pages.row = 1;
        pages.column = up(held.width(), 32);
        pages.loops = groups > 1;
        pages.sizes[0] = groups;
        pages.steps[0] = lies ? wide / 32 : int64_t(up(pixels, 32)) * up(wide, 32);
        return held.height();
    }

    // out, a view of the sizes of a weight [O, C / groups, ..]: the gradient of the
    // weight of a convolution of x [N, C, ..], from its result's, grad [N, O, ..]. For
    // each tap the products grad^T x, summed over the pixels, which are the product's
    // channels.
    inline Estimate plan_conv_weight_grad(
        const View& grad,
        const View& x,
        const Window& window,
        const View& out,
        Fidelity fidelity,
        const Card& card,
        Products& products,
        std::vector<Command>& commands
    ) {
        const int64_t inputs = out.sizes[1], groups = x.sizes[1] / inputs;
        const int64_t outputs = out.sizes[0] / groups;
        const std::vector<int64_t> kernel(out.sizes.begin() + 2, out.sizes.end());
        int64_t taps = 1;
        for (const int64_t size : kernel) {
            taps *= size;
        }
        // Groups of few channels are computed as one; what its groups make of each
        // other is left where it lies.
        const int64_t joined = groups_as_one(groups, inputs, outputs);
        const int64_t each = inputs * joined, wide = outputs * joined;
        Product p{};
        p.runs = up(groups, joined);
        const int64_t inside = pixel_pages(grad, p.runs, wide, p.a, card, commands);
        RowSource source = (
            image_rows(
                x, each, p.runs, kernel, window, grad.sizes, inside, p.b, card, commands
            )
        );
        p.taps = 1;
        p.fan = taps;
        p.rest = inside % 32;
        p.each = up(inside, 32);
        p.channels = up(source.rows(), 32);
        p.rows = p.matrix = up(wide, 32);
        p.columns = up(each, 32) * taps;

        // The result: matrices [taps, wide, each] a run, as `out` lies or for a move.
        const Store matrices{0, out.store.type, true, {p.runs, taps, wide, each}};
        View made{matrices, {wide, each}, {each, 1}, 0};
        made.sizes.insert(made.sizes.end(), kernel.begin(), kernel.end());
        int64_t step = matrices.count() / p.runs;
        for (const int64_t size : kernel) {
            step /= size;
            made.strides.push_back(step);
        }
        const bool straight = (
            groups == 1 && out.store.tiles && out.offset == 0 &&
            out.strides == made.strides && out.store.width() == each &&
            out.store.height() == wide
        );
        made.store.address = (
            straight
                ? out.store.address
                : card.scratch(
                    pages_of(matrices), kPageItems << item_shift(matrices.type)
                )
        );
        p.out.address = made.store.address;
        p.out.type = matrices.type;
        p.out.row = up(each, 32);
        p.out.column = 1;
        p.out.tap = p.out.row * p.rows;
        p.out.loops = 1;
        p.out.sizes[0] = p.runs;
        p.out.steps[0] = p.out.tap * taps;
        const Estimate time = (
            plan_product(p, &source, fidelity, card, products, commands)
        );
        // Group u of run q: outputs and inputs both u groups on.
        const auto take = [&](int64_t first, int64_t runs, int64_t count) {
            View from = made, to = out;
            const int64_t whole = matrices.count() / p.runs;
            from.offset = first * whole;
            to.offset += first * joined * outputs * out.strides[0];
            from.sizes[0] = to.sizes[0] = outputs;
            from.sizes[1] = to.sizes[1] = inputs;
            const auto outer = [](View& view, int64_t size, int64_t stride) {
                view.sizes.insert(view.sizes.begin(), size);
                view.strides.insert(view.strides.begin(), stride);
            };
            outer(from, count, outputs * each + inputs);
            outer(to, count, outputs * out.strides[0]);
            outer(from, runs, whole);
            outer(to, runs, joined * outputs * out.strides[0]);
            plan_move(from.sizes, from, to, card, commands);
        };
        const int64_t many = groups / joined, rest = groups % joined;
        if (!straight && many) {
            take(0, many, joined);
        }
        if (!straight && rest) {
            take(many, 1, rest);
        }
        return time;
    }

}  // namespace nn::plan
