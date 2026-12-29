// What an attention becomes: one command, its cores and blocks chosen by time.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../attention/attention.h"
#include "../attention/backward.h"
#include "contract.hpp"
#include "map.hpp"
#include "reduce.hpp"

namespace nn::plan {

    // `pages`, whose batch is of two dimensions, as an attention holds them.
    inline HeadPages head_pages(Pages pages) {
        join(pages);
        HeadPages to{};
        to.address = pages.address;
        to.first = pages.first;
        to.row = pages.row;
        to.column = pages.column;
        to.type = pages.type;
        to.loops = pages.loops;
        for (uint32_t i = 0; i < pages.loops; ++i) {
            to.sizes[i] = pages.sizes[i];
            to.steps[i] = pages.steps[i];
        }
        return to;
    }

    // The matrices of a view [B, H, rows, columns] as whole bf16 tiles, those that lie
    // so already or a copy's.
    inline HeadPages heads_of(
        const View& view, const Card& card, std::vector<Command>& commands
    ) {
        Pages pages{};
        if (!whole_pages(view, pages) || pages.turned) {
            whole_pages(View::whole(kept(view, card, commands)), pages);
        }
        return head_pages(pages);
    }

    // Where a result is made: in the view, where its tiles hold nothing else, or in
    // scratch, from which `after` moves it.
    class Results {
    public:
        explicit Results(const Card& card) : card_(card) {
        }

        HeadPages place(const View& view) {
            Pages pages{};
            const size_t rank = view.sizes.size();
            const auto alone = [](int64_t size, int64_t all) {
                return size % 32 == 0 || size == all;
            };
            if (
                !whole_pages(view, pages) || pages.turned ||
                !alone(view.sizes[rank - 1], view.store.width()) ||
                !alone(view.sizes[rank - 2], view.store.height())
            ) {
                Store store{0, view.store.type, true, view.sizes};
                store.address = scratch_of(store, card_);
                after_.push_back({View::whole(store), view});
                whole_pages(View::whole(store), pages);
            }
            return head_pages(pages);
        }

        uint32_t lines(const View& view) {
            const View made = in_lines(view, card_);
            if (made.store.address != view.store.address) {
                after_.push_back({made, view});
            }
            return made.store.address;
        }

        void move(std::vector<Command>& commands) const {
            for (const auto& [made, view] : after_) {
                plan_move(view.sizes, made, view, card_, commands);
            }
        }

    private:
        const Card& card_;
        std::vector<std::pair<View, View>> after_;
    };

    // What a call asks of the weights of scores [B, H, Sq, Sk].
    struct Weighing {
        const View* mask = nullptr;  // u8: 1 where a key is seen; else added
        bool causal = false;
        double dropout = 0;
        Draw draw{};  // its steps along the four dimensions
    };

    // `mask` as Weights holds it. Each row's largest value is taken from one that is
    // added, so that a row of -1e9 alone keeps its scores' digits; below -1e28 hides.
    inline HeadPages mask_pages(
        const View& mask,
        const std::vector<int64_t>& scores,
        double scale,
        const Card& card,
        std::vector<Command>& commands
    ) {
        constexpr uint8_t s = kScalarBit;
        const bool keeps = mask.store.type == kU8;
        const bool alike = mask.sizes[2] == 1;  // rows; a tile holds 32 of them
        Program program;
        program.outputs = {0};
        program.integer = {false};
        program.steps.push_back({Op::input, keeps, 0, 0});
        std::vector<View> inputs{mask};
        if (keeps) {
            program.scalars = {0, -1e30};
            program.steps.push_back({Op::where, false, 0, 0, s, s + 1});
        } else {
            Program same = program;
            Store most{0, kFp32, true, mask.sizes};
            most.shape[3] = 1;
            most.address = scratch_of(most, card);
            inputs.push_back(View::whole(most));
            plan_reduce(
                {ReduceOp::max, 1u << 3},
                same,
                {mask},
                mask.sizes,
                {inputs[1]},
                card,
                commands
            );
            program.scalars = {-1e28, 1 / scale, -1e30};
            program.steps.push_back({Op::input, false, 1, 1});
            program.steps.push_back({Op::sub, false, 0, 0, 1});
            program.steps.push_back({Op::lt, false, 1, s, 0});  // of a NaN too: 0
            program.steps.push_back({Op::mul, false, 0, 0, s + 1});
            program.steps.push_back({Op::where, false, 0, 1, 0, s + 2});
        }
        Store store{0, keeps ? kBf16 : kFp32, true, {}};
        store.shape = {mask.sizes[0], mask.sizes[1], alike ? 32 : scores[2], scores[3]};
        store.address = scratch_of(store, card);
        plan_map(program, inputs, {View::whole(store)}, {}, card, commands);
        Pages pages{};
        pages.address = store.address;
        pages.type = store.type;
        const int32_t wide = up(scores[3], 32), plane = wide * up(store.shape[2], 32);
        pages.row = alike ? 0 : wide;
        pages.column = 1;
        pages.loops = 2;
        pages.sizes[0] = scores[0];
        pages.sizes[1] = scores[1];
        pages.steps[0] = mask.sizes[0] == 1 ? 0 : plane * mask.sizes[1];
        pages.steps[1] = mask.sizes[1] == 1 ? 0 : plane;
        return head_pages(pages);
    }

    // A mask alike for all queries of a head, read by the movers: its rows, dense.
    inline bool raw_rows(const View& mask, const std::vector<int64_t>& scores) {
        const uint8_t type = mask.store.type;
        return (
            mask.sizes[2] == 1 && mask.sizes[3] == scores[3] && scores[3] > 1 &&
            (type == kU8 || type == kBf16 || type == kFp32)
        );
    }

    inline HeadPages row_pages(
        const View& mask,
        const std::vector<int64_t>& scores,
        const Card& card,
        std::vector<Command>& commands
    ) {
        View from = mask;
        if (mask.store.tiles || (scores[3] > 1 && mask.strides[3] != 1)) {
            Store dense{0, mask.store.type, false, mask.sizes};
            dense.address = scratch_of(dense, card);
            from = View::whole(dense);
            plan_move(mask.sizes, mask, from, card, commands);
        }
        HeadPages rows{};
        rows.address = from.store.address;
        rows.first = static_cast<int32_t>(from.offset);
        rows.column = 1;
        rows.type = from.store.type;
        rows.loops = 2;
        for (int i = 0; i < 2; ++i) {
            rows.sizes[i] = scores[i];
            rows.steps[i] = mask.sizes[i] == 1 ? 0 : from.strides[i];
        }
        return rows;
    }

    inline Weights weights_of(
        const Weighing& how,
        const std::vector<int64_t>& scores,
        double scale,
        const Card& card,
        std::vector<Command>& commands,
        bool raw = false  // the movers may read a mask's rows themselves
    ) {
        Weights w{};
        w.heads = scores[1];
        w.causal = how.causal;
        if (how.mask != nullptr && raw && raw_rows(*how.mask, scores)) {
            w.lengths = 1;
            w.mask = row_pages(*how.mask, scores, card, commands);
            w.mask.row = static_cast<int32_t>(scores[3]);
            const float per = static_cast<float>(1 / scale);
            std::memcpy(&w.mask.column, &per, sizeof(per));
        } else if (how.mask != nullptr) {
            w.masked = 1;
            w.mask = mask_pages(*how.mask, scores, scale, card, commands);
        }
        const double keep = 1 - how.dropout;
        const float times = how.dropout > 0 && keep > 0 ? 1 / keep : keep > 0;
        std::memcpy(&w.times, &times, sizeof(times));
        if (how.dropout > 0) {
            const Draw& draw = how.draw;
            const uint32_t low = uint32_t(draw.seed), high = uint32_t(draw.seed >> 32);
            w.drops = 1;
            w.batch_step = draw.steps[0];
            w.head_step = draw.steps[1];
            w.row_step = draw.steps[2];
            // the offset is even: a draw begins at a pair
            w.counter[0] = uint32_t(draw.offset >> 1) + low;
            w.counter[1] = uint32_t(draw.offset >> 33) + high;
            w.key[0] = low;
            w.key[1] = high;
            w.below = std::ceil(double(float(keep)) * (1 << 16));
        }
        return w;
    }

    // Lays `p` out in `arena` bytes; false: it does not fit.
    inline bool lay_out(Attention& p, uint32_t arena) {
        uint64_t at = 0;
        const auto place = [&](uint32_t& where, uint64_t bytes) {
            where = static_cast<uint32_t>(at);
            at += aligned(bytes);
        };
        const uint64_t rows = p.block_rows;
        const uint64_t block = uint64_t(block_tiles(p, p.block_keys)) * kBf16Tile;
        place(p.at_ones, kBf16Tile);
        const uint64_t last = (p.weights.causal ? kLastKeys : 1) * kBf16Tile;
        place(
            p.at_mask,
            p.weights.lengths
                ? p.slots_q * kTurnBytes + 2 * table_bytes(p) +
                    2 * uint64_t(row_bytes(p.weights))
                : last
        );
        place(p.at_p, 4 * uint64_t(p.block_keys) * kBf16Tile);
        place(p.at_kept, p.weights.drops ? 4 * uint64_t(p.block_keys) * kBf16Tile : 0);
        place(p.at_masks, mask_bytes(p));
        place(p.at_state, kStates * rows * kSumBytes);
        place(p.at_sum, rows * (p.value + 1) * kSumBytes);
        place(p.at_out, rows * p.value * kBf16Tile);
        place(p.at_q, p.slots_q * rows * p.head * kBf16Tile);
        place(p.at_k, p.slots_k * block);
        place(p.at_stage, p.strip > 1 ? p.stages * p.lanes * block : 0);
        place(p.at_lse, p.lse != 0 ? rows * kSumBytes : 0);
        place(p.at_line, p.lse != 0 ? rows * kLineBytes : 0);
        place(p.at_norm, kSumBytes);
        return at <= arena;
    }

    // The cycles a weight's tile takes more, with dropout and a mask; of its products,
    // how much of them a causal attention has.
    inline double weight_cycles(const Weights& w, const Rates& rates) {
        return (w.drops ? 3000 : 0) + (w.masked ? 200 + 2 * rates.issue : 0);
    }

    inline double seen_share(const Weights& w, double rows, double keys) {
        const double beside = std::min(rows, keys);
        return w.causal ? 1 - (beside - 1) * beside / 2 / (rows * keys) : 1;
    }

    // The largest blocks that fit: keys to 12 tiles, rows to `most`; false: none do.
    inline bool best_blocks(Attention& p, uint32_t most, uint32_t arena) {
        for (uint32_t rows = std::min(most, 13u); rows > 0; --rows) {
            for (uint32_t keys = 12; keys > 0; keys -= kStep) {
                p.block_rows = rows;
                p.block_keys = std::min(keys, up(p.keys, kStep) * kStep);
                p.first_keys = p.keys > p.block_keys ? kStep : p.block_keys;
                p.blocks = (
                    p.keys > p.block_keys
                        ? 1 + up(p.keys - p.first_keys, p.block_keys)
                        : 1
                );
                p.slots_k = 2;
                for (const uint32_t slots : {2u, 1u}) {
                    p.slots_q = slots;
                    if (lay_out(p, arena)) {
                        return true;
                    }
                }
                if (keys == 6 && rows > 4) {
                    break;  // fewer rows rather than smaller blocks
                }
            }
        }
        return false;
    }

    // Whether a query tile row of heads of these sizes fits a core, with any weights
    // and any number of keys.
    inline bool fits_attention(int64_t head, int64_t value) {
        Attention p{};
        p.head = std::min<int64_t>(up(head, 32), 255);
        p.value = std::min<int64_t>(up(value, 32), 254);
        p.keys = kStep;
        p.strip = p.stages = p.lanes = 1;
        p.lse = 1;
        p.weights.causal = p.weights.masked = p.weights.drops = 1;
        p.weights.mask.type = kFp32;
        p.weights.mask.row = 1;
        return head <= 255 * 32 && value <= 254 * 32 && best_blocks(p, 1, kArenaLeast);
    }

    // What the strips of `p` do, by Turns: a turn is some rows of one head, whose keys
    // the strip reads for it.
    struct Dealt {
        uint32_t turns, rows;  // the most of a strip's turns, and of a core's rows
        uint32_t all;          // turns of all strips
    };

    inline Dealt dealt_of(const Attention& p) {
        Dealt most{};
        const uint32_t total = p.runs * p.rows, each = p.block_rows * p.strip;
        for (uint32_t strip = 0; strip < p.strips; ++strip) {
            const Band rows = band(total, p.strips, strip);
            const uint32_t end = rows.first + rows.count;
            uint32_t turns = 0, core = 0;
            for (uint32_t at = rows.first; at < end; ++turns) {
                const uint32_t some = std::min({each, p.rows - at % p.rows, end - at});
                core += up(some, p.strip);
                at += some;
            }
            most.turns = std::max(most.turns, turns);
            most.rows = std::max(most.rows, core);
            most.all += turns;
        }
        return most;
    }

    // The cycles of `p`, its blocks chosen: the longer of the compute of a strip, which
    // goes turn by turn at its slowest core's pace, and of bringing the keys.
    inline double cycles_of(const Attention& p, const Rates& rates) {
        const double wide = p.head + p.value;
        const Dealt dealt = dealt_of(p);
        // A score tile: its products, the exponential, what goes to L1 and back.
        const double tile = (
            rates.phases[p.fidelity == kLoFi ? kHiFi2 : p.fidelity] * (wide + 1) +
            rates.tile + weight_cycles(p.weights, rates)
        );
        const double compute = (
            double(dealt.rows) * p.keys * tile * seen_share(p.weights, p.rows, p.keys)
        );
        const double keys = p.keys * wide;  // tiles a turn reads
        const double fed = p.strip > 1 ? keys * rates.feed : rates.alone;
        const double data = (
            dealt.all * keys * kBf16Tile / rates.dram + dealt.turns * fed
        );
        return rates.start + std::max(compute, data);
    }

    // out [.., Sq, Dv] = softmax(scale q k^T) v of the same heads, bf16; lse, if given:
    // fp32 [.., Sq, 1], the logarithms of the sums of exponentials.
    inline double plan_attention(
        const View& q,
        const View& k,
        const View& v,
        const View& out,
        const View* lse,
        double scale,
        const Weighing& how,
        Fidelity fidelity,
        const Card& card,
        std::vector<Command>& commands,
        const Rates& rates = {}
    ) {
        Attention p{};
        Results results(card);
        p.q = heads_of(q, card, commands);
        p.k = heads_of(k, card, commands);
        p.v = heads_of(v, card, commands);
        p.out = results.place(out);
        p.lse = lse != nullptr ? results.lines(*lse) : 0;
        const size_t rank = q.sizes.size();
        const int64_t keys = k.sizes[rank - 2];
        const int64_t head = up(q.sizes[rank - 1], 32);
        const int64_t value = up(v.sizes[rank - 1], 32);
        const std::vector<int64_t> scores{q.sizes[0], q.sizes[1], q.sizes[2], keys};
        p.weights = weights_of(how, scores, scale, card, commands, true);
        p.runs = q.sizes[0] * q.sizes[1];
        p.share = q.sizes[1] / k.sizes[1];
        p.rows = up(q.sizes[rank - 2], 32);
        p.keys = up(keys, 32);
        p.rest = keys % 32;
        p.rest_head = q.sizes[rank - 1] % 32;
        p.rest_rows = q.sizes[rank - 2] % 32;
        p.head = std::min<int64_t>(head, 255);
        p.value = std::min<int64_t>(value, 254);
        p.fidelity = fidelity;
        const float factor = static_cast<float>(scale * std::log2(std::exp(1.0)));
        std::memcpy(&p.scale, &factor, sizeof(factor));
        // Short form while |factor| |q| |k| <= T, powers in [2^-T, 2^T]: P v of 2^14
        // keys sums in fp32 while |v| < 2^49; a row near -T loses |v| under 2^-62.
        constexpr double kShortT = 64;
        // bits / 2^23 - 127 of |q|^2, |k|^2 is at least log2 x - 0.0861, and the norms
        // are up to 1.6 % low: 0.23 for both.
        double most = std::log2(kShortT * kShortT / (double(factor) * factor)) - 0.23;
        most = most > -254 ? std::min(most, 512.0) : -254.0;  // a NaN: -254
        // Under 16 key tiles the norms cost as much as the short form saves: none of
        // it.
        p.short_limit = (
            p.keys < 16
                ? -1
                : static_cast<int32_t>(std::floor((most + 254) * (1 << 15)))
        );
        p.grid_x = card.columns;
        p.stages = p.lanes = 1;
        const uint32_t high = card.cores / card.columns, total = p.runs * p.rows;
        Attention best{};
        double least = 1e30;
        for (uint32_t strip = std::min(high, total); strip > 0; --strip) {
            if (rates.strip != 0 && strip != rates.strip) {
                continue;
            }
            Attention now = p;
            now.strip = strip;
            now.strips = std::min(high / strip * card.columns, up(total, strip));
            if (
                head > 255 || value > 254 ||
                !best_blocks(now, up(up(total, now.strips), strip), card.arena)
            ) {
                continue;
            }
            const double cycles = cycles_of(now, rates);
            if (cycles < least) {
                least = cycles;
                best = now;
            }
        }
        if (least >= 1e30) {
            throw std::runtime_error(
                "attention: one query tile row of heads " + std::to_string(head * 32) +
                " wide does not fit the arena of " + std::to_string(card.arena) +
                " bytes; make it larger (arena_bytes, kernels/local.py)"
            );
        }
        Command command;
        command.kernel = Kernel::attention;
        const uint32_t down = (best.strips - 1) / card.columns + 1;
        const uint32_t last = down > 1 ? card.columns : best.strips;
        command.cores = (down * best.strip - 1) * card.columns + last;
        command.reads = {p.q.address, p.k.address, p.v.address};
        if (p.weights.masked || p.weights.lengths) {
            command.reads.push_back(p.weights.mask.address);
        }
        command.writes = {p.out.address};
        if (p.lse != 0) {
            command.writes.push_back(p.lse);
        }
        command.exclusive = best.strip > 1;
        command.block = bytes_of(best);
        command.cuts = {[p = best](uint32_t rank, Patches& made) {
            const AttentionSeat here(p, rank);
            for (Turns turns(p, here); turns.next();) {
                for (uint32_t i = 0; i < turns.count * p.value; ++i) {
                    const uint32_t row = i / p.value;
                    made.add(
                        batch_page(p.out, turns.run) +
                            int32_t(turns.first + row * p.strip) * p.out.row +
                            int32_t(i - row * p.value) * p.out.column,
                        1
                    );
                }
            }
        }};
        commands.push_back(command);
        results.move(commands);
        return least;
    }

    // Lays `p` out in the arena; false: it does not fit.
    inline bool lay_out(AttentionBackward& p, uint32_t arena) {
        uint64_t at = 0;
        const auto place = [&](uint32_t& where, uint64_t bytes) {
            where = static_cast<uint32_t>(at);
            at += aligned(bytes);
        };
        const uint64_t rows = p.block_rows, tiles = row_tiles(p), keys = key_tiles(p);
        const uint64_t pairs = rows * p.block_keys * kBf16Tile;
        const uint64_t block = p.block_keys * keys * kBf16Tile;
        const uint64_t last = (p.weights.causal ? kLastKeys : 1) * kBf16Tile;
        place(
            p.at_mask,
            p.weights.lengths
                ? p.slots_rows * kTurnBytes + table_bytes(p) +
                    uint64_t(row_bytes(p.weights))
                : last
        );
        place(p.at_blank, 2 * kSumBytes);  // and a tile of -1
        place(p.at_masks, mask_bytes(p));
        // the logarithms' tiles and, after a pass, the means' behind them
        const uint64_t lines = p.pass == kGivenMeans ? 2 : 1;
        place(p.at_lse, p.slots_rows * rows * kSumBytes * lines);
        place(p.at_rows, p.slots_rows * rows * tiles * kBf16Tile);
        place(p.at_turned, rows * keys * kBf16Tile);
        place(p.at_state, rows * kSumBytes);
        place(p.at_p, pairs);
        place(p.at_d, pairs);
        // dq, then r a row; the pass keeps only r, and no sums of keys
        place(p.at_dq, rows * (p.pass == kMeansPass ? 1 : p.head + 1) * kSumBytes);
        place(p.at_sums, p.pass == kMeansPass ? 0 : p.keys * keys * kSumBytes);
        place(p.at_keys, p.slots_keys * block);
        place(p.at_stage, p.strip > 1 ? p.stages * p.lanes * block : 0);
        place(
            p.at_came,
            p.strip > 1 && p.pass != kMeansPass
                ? uint64_t(p.strip) * p.chunk * kSumBytes
                : 0
        );
        place(p.at_out, uint64_t(p.places) * result_bytes(p));
        place(p.at_lines, p.slots_rows * rows * kLineBytes * lines);
        return at <= arena;
    }

    // The most pairs of tiles at once that fit, two slots worth twice as many; false:
    // not one does.
    inline bool best_blocks(AttentionBackward& p, uint32_t arena) {
        p.results = 16;
        p.chunk = 4;
        p.places = 1;
        AttentionBackward best = p;
        uint32_t most = 0;
        // All keys in one block, where one command takes them, come before more pairs:
        // else D's rows are centred by a pass, about a forward's work.
        bool one = false;
        for (const uint32_t slots : {2u, 1u}) {
            p.slots_rows = p.slots_keys = slots;
            for (uint32_t keys = std::min(p.keys, 32u); keys > 0; keys /= 2) {
                p.block_keys = keys;
                p.blocks = up(p.keys, keys);
                const bool alone = p.blocks == 1 && p.dq.type != kFp32;
                const uint32_t share = up(p.rows, p.strip);
                for (uint32_t rows = std::min(share, 8u); rows; --rows) {
                    p.block_rows = rows;
                    const bool more = (
                        (alone && !one) || (alone == one && rows * keys * slots > most)
                    );
                    if (more && lay_out(p, arena)) {
                        most = rows * keys * slots;
                        best = p;
                        one = alone;
                    }
                }
            }
        }
        // A second place for a result where those blocks leave the room for it.
        p = best;
        p.places = 2;
        if (most != 0 && !lay_out(p, arena)) {
            p.places = 1;
            lay_out(p, arena);
        }
        return most != 0;
    }

    // One head's sizes: queries and keys, columns of q and k, of v.
    inline bool set_head(
        AttentionBackward& p, int64_t rows, int64_t keys, int64_t head, int64_t value
    ) {
        p.rows = up(rows, 32);
        p.keys = up(keys, 32);
        p.rest_rows = rows % 32;
        p.rest_keys = keys % 32;
        p.rest_head = head % 32;
        p.rest_value = value % 32;
        p.head = std::min<int64_t>(up(head, 32), 64);
        p.value = std::min<int64_t>(up(value, 32), 64);
        return head <= 64 * 32 && value <= 64 * 32;
    }

    // The most ranges of keys, a command each, that a gradient is taken in.
    constexpr uint32_t kKeyRanges = 64;

    // The key tiles a command takes, so that their sums leave half the arena to the
    // rest; 0: more than kKeyRanges commands.
    inline uint32_t key_range(const AttentionBackward& p, uint32_t arena) {
        const uint64_t each = uint64_t(key_tiles(p)) * kSumBytes;
        const uint32_t most = std::max<uint64_t>(arena / 2 / each, 1);
        const uint32_t ranges = up(p.keys, most);
        return ranges <= kKeyRanges ? up(p.keys, ranges) : 0;
    }

    // Whether the gradients of heads of these sizes fit a core of any load, with any
    // mask, and with the means of a pass before them.
    inline bool fits_backward(int64_t rows, int64_t keys, int64_t head, int64_t value) {
        AttentionBackward p{};
        p.strip = p.share = p.stages = p.lanes = 1;
        p.dk.type = p.dq.type = kFp32;
        p.weights.causal = p.weights.masked = 1;
        p.weights.mask.type = kFp32;
        p.weights.mask.row = 1;
        if (!set_head(p, rows, keys, head, value)) {
            return false;
        }
        p.keys = key_range(p, kArenaLeast);
        p.pass = kGivenMeans;
        return p.keys != 0 && best_blocks(p, kArenaLeast);
    }

    // fp32 pages in scratch for the terms of a sum: `terms` of `view`'s sizes, their
    // batches of matrices in one loop.
    inline HeadPages term_pages(
        const View& view,
        uint32_t terms,
        std::vector<std::pair<View, View>>& sums,
        const Card& card
    ) {
        std::vector<int64_t> sizes{terms};
        sizes.insert(sizes.end(), view.sizes.begin(), view.sizes.end());
        Store store{0, kFp32, true, sizes};
        store.address = scratch_of(store, card);
        sums.push_back({View::whole(store), view});
        const size_t rank = view.sizes.size();
        HeadPages pages{};
        pages.address = store.address;
        pages.type = kFp32;
        pages.row = up(view.sizes[rank - 1], 32);
        pages.column = 1;
        pages.loops = 1;
        pages.sizes[0] = terms * view.sizes[0] * view.sizes[1];
        pages.steps[0] = pages.row * up(view.sizes[rank - 2], 32);
        return pages;
    }

    // `pages` from key tile `key` on, a key tile's `step` pages from the one before.
    inline HeadPages keys_on(HeadPages pages, uint32_t key, int32_t step) {
        pages.first += static_cast<int32_t>(key) * step;
        return pages;
    }

    // The gradients of plan_attention's q, k and v for that of out, g; lse as it gave.
    inline double plan_attention_backward(
        const View& g,
        const View& q,
        const View& k,
        const View& v,
        const View& out,
        const View& lse,
        double scale,
        const Weighing& how,
        Fidelity fidelity,
        const View& dq,
        const View& dk,
        const View& dv,
        const Card& card,
        std::vector<Command>& commands,
        const Rates& rates = {}
    ) {
        AttentionBackward p{};
        const size_t rank = q.sizes.size();
        const int64_t keys = k.sizes[rank - 2];
        const bool narrow = (
            set_head(p, q.sizes[rank - 2], keys, q.sizes[rank - 1], v.sizes[rank - 1])
        );
        p.runs = q.sizes[0] * q.sizes[1];
        p.share = q.sizes[1] / k.sizes[1];
        const std::vector<int64_t> scores{q.sizes[0], q.sizes[1], q.sizes[2], keys};
        p.weights = weights_of(how, scores, scale, card, commands, true);
        p.fidelity = fidelity;
        const float times = static_cast<float>(scale);
        const float factor = static_cast<float>(scale * std::log2(std::exp(1.0)));
        std::memcpy(&p.scale, &times, sizeof(times));
        std::memcpy(&p.factor, &factor, sizeof(factor));

        // Long heads' keys are taken a range a command.
        const uint32_t all = p.keys, rest = p.rest_keys;
        const uint32_t range = key_range(p, card.arena);
        const uint32_t ranges = range != 0 ? up(all, range) : 1;
        p.keys = range != 0 ? range : all;

        // Heads of k are dealt to strips of cores; the strip is chosen by time: the
        // pairs of the busiest core or the DRAM's bytes, and what the strip exchanges.
        const uint32_t heads = p.runs / p.share;
        p.grid_x = card.columns;
        p.stages = p.lanes = 1;
        const uint32_t high = card.cores / card.columns;
        p.dk.type = kBf16;
        p.dq.type = ranges > 1 ? kFp32 : kBf16;
        const double pair = (
            (
                rates.phases[fidelity == kLoFi ? kHiFi2 : fidelity] *
                    (3 * p.head + 2 * p.value) +
                rates.pair + weight_cycles(p.weights, rates)
            ) *
            seen_share(p.weights, p.rows, p.keys)
        );
        // The strip whose estimate is least, with the blocks that fit at it.
        double least = 1e30;
        const auto cheapest = [&](const AttentionBackward& from) {
            AttentionBackward best{};
            least = 1e30;
            for (uint32_t strip = std::min(high, from.rows); strip > 0; --strip) {
                if (rates.strip != 0 && strip != rates.strip) {
                    continue;
                }
                AttentionBackward now = from;
                now.strip = strip;
                now.strips = std::min(high / strip * card.columns, heads);
                if (!narrow || range == 0 || !best_blocks(now, card.arena)) {
                    continue;
                }
                const uint32_t mine = up(heads, now.strips);
                const double reads = now.blocks == 1 ? 1 : now.share * head_turns(now);
                const double sums = double(now.keys) * key_tiles(now);
                const double compute = (
                    double(mine) * now.share * up(now.rows, strip) * now.keys * pair
                );
                const double dram = (
                    heads * sums * (reads + 1) * kBf16Tile / rates.pair_dram
                );
                const double exchange = (
                    mine *
                    (
                        strip == 1
                            ? rates.pair_alone
                            : sum_rounds(now) * rates.exchange + sums * rates.share
                    )
                );
                const bool pass = now.blocks > 1 || ranges > 1;
                const double cycles = (
                    (rates.start + std::max(compute, dram) + exchange) *
                    (pass ? 1.4 : 1)  // the pass before them
                );
                if (cycles < least) {
                    least = cycles;
                    best = now;
                }
            }
            return best;
        };
        AttentionBackward best = cheapest(p);
        // Keys in several blocks or commands: D's rows are centred by a pass first.
        if (best.strip != 0 && (best.blocks > 1 || ranges > 1)) {
            p.pass = kGivenMeans;
            best = cheapest(p);
        }
        if (best.strip == 0) {
            throw std::runtime_error(
                "attention's gradient: a head of " + std::to_string(keys) +
                " keys does not fit the arena of " + std::to_string(card.arena) +
                " bytes; make it larger (arena_bytes, kernels/local.py)"
            );
        }
        p = best;

        Results results(card);
        p.g = heads_of(g, card, commands);
        p.q = heads_of(q, card, commands);
        const HeadPages whole_k = heads_of(k, card, commands);
        const HeadPages whole_v = heads_of(v, card, commands);
        p.out = heads_of(out, card, commands);
        const View lines = in_lines(lse, card);
        if (lines.store.address != lse.store.address) {
            plan_move(lse.sizes, lse, lines, card, commands);
        }
        p.lse = lines.store.address;
        std::vector<std::pair<View, View>> terms;  // the ranges of dq, and their sum
        const HeadPages whole_dq = (
            ranges > 1 ? term_pages(dq, ranges, terms, card) : results.place(dq)
        );
        const HeadPages whole_dk = results.place(dk), whole_dv = results.place(dv);
        const HeadPages whole_mask = p.weights.mask;

        const auto add_command = [&](
            const AttentionBackward& one,
            std::vector<uint32_t> reads,
            std::vector<uint32_t> writes
        ) {
            Command command;
            command.kernel = Kernel::attention_backward;
            const uint32_t down = (one.strips - 1) / card.columns + 1;
            const uint32_t last = down > 1 ? card.columns : one.strips;
            command.cores = (down * one.strip - 1) * card.columns + last;
            command.exclusive = one.strip > 1;
            if (one.weights.masked || one.weights.lengths) {
                reads.push_back(one.weights.mask.address);
            }
            command.reads = reads;
            command.writes = writes;
            command.block = bytes_of(one);
            commands.push_back(command);
        };

        if (p.pass == kGivenMeans) {
            // The pass: all keys, no sums of them, and D's scale 1 with m = g . out:
            // each row's sum of D over all keys, added to m, is the mean of g v^T
            // under P, which the gradients' commands read in place of `out`.
            AttentionBackward one = p;
            one.pass = kMeansPass;
            one.keys = all;
            one.key_first = 0;
            one.rest_keys = rest;
            const float unit = 1.0f;
            std::memcpy(&one.scale, &unit, sizeof(unit));
            one.k = whole_k;
            one.v = whole_v;
            if (!best_blocks(one, card.arena)) {
                throw std::runtime_error("attention's gradient: the pass does not fit");
            }
            Store means{0, kFp32, false, {int64_t(p.runs) * p.rows * 32}};
            means.address = scratch_of(means, card);
            one.dq = HeadPages{};
            one.dq.address = means.address;
            add_command(
                one,
                {
                    one.g.address,
                    one.q.address,
                    one.k.address,
                    one.v.address,
                    one.out.address,
                    one.lse
                },
                {means.address}
            );
            p.out = HeadPages{};
            p.out.address = means.address;
        }

        // Each command takes the range of keys after the one before.
        for (uint32_t n = 0; n < ranges; ++n) {
            AttentionBackward one = p;
            one.key_first = n * range;
            one.keys = std::min(p.keys, all - one.key_first);
            one.rest_keys = n + 1 == ranges ? rest : 0;
            const uint32_t first = one.key_first;
            one.k = keys_on(whole_k, first, whole_k.row);
            one.v = keys_on(whole_v, first, whole_v.row);
            one.dk = keys_on(whole_dk, first, whole_dk.row);
            one.dv = keys_on(whole_dv, first, whole_dv.row);
            if (one.weights.masked) {
                one.weights.mask = keys_on(whole_mask, first, whole_mask.column);
            }
            one.dq = whole_dq;
            if (ranges > 1) {
                one.dq.first += static_cast<int32_t>(n * p.runs) * one.dq.steps[0];
            }
            add_command(
                one,
                {
                    one.g.address,
                    one.q.address,
                    one.k.address,
                    one.v.address,
                    one.out.address,
                    one.lse
                },
                {one.dq.address, one.dk.address, one.dv.address}
            );
        }
        for (const auto& [parts, view] : terms) {
            Program same;
            same.steps.push_back({Op::input, false, 0, 0});
            same.outputs = {0};
            same.integer = {false};
            std::vector<int64_t> sizes = view.sizes, strides = view.strides;
            sizes.insert(sizes.begin(), 1);
            strides.insert(strides.begin(), 0);
            const View sum{view.store, sizes, strides, view.offset};
            plan_reduce(
                {ReduceOp::sum, 1}, same, {parts}, parts.sizes, {sum}, card, commands
            );
        }
        results.move(commands);
        return least;
    }

}  // namespace nn::plan
