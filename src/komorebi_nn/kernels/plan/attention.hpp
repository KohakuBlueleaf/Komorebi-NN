// What an attention becomes: one command, its cores and blocks chosen by time.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../attention/attention.h"
#include "../attention/backward.h"
#include "../attention/long.h"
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

    // `store`, a tile for each tile row of scores [B, H, Sq, Sk], as Weights' rise.
    inline HeadPages rise_pages(
        const Store& store, const std::vector<int64_t>& scores
    ) {
        HeadPages to{};
        const int32_t plane = up(scores[2], 32);
        to.address = store.address;
        to.type = store.type;
        to.row = 1;
        to.loops = 2;
        to.sizes[0] = scores[0];
        to.sizes[1] = scores[1];
        to.steps[0] = plane * scores[1];
        to.steps[1] = plane;
        return to;
    }

    // `mask` in `w`. Each row's largest value is taken from one that is added, so that
    // a row of -1e9 alone keeps its scores' digits; below -1e28 hides. Compute takes it
    // from a mask that has all scores' sizes, each tile of which is met once; one that
    // heads share, or a bool, is laid as the scores take it before.
    inline void take_mask(
        Weights& w,
        View mask,
        const std::vector<int64_t>& scores,
        double scale,
        const Card& card,
        std::vector<Command>& commands
    ) {
        constexpr uint8_t s = kScalarBit;
        const bool keeps = mask.store.type == kU8;
        const bool alike = mask.sizes[2] == 1;  // rows; a tile holds 32 of them
        const bool as_given = (
            (mask.store.type == kBf16 || mask.store.type == kFp32) &&
            mask.sizes == scores
        );
        Pages given{};
        if (as_given && (!whole_pages(mask, given) || given.turned)) {
            mask = View::whole(kept(mask, card, commands));
            whole_pages(mask, given);
        }
        w.masked = 1;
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
            if (as_given) {
                program.scalars = {-1e28, -1, -1e38};
                program.steps.push_back({Op::lt, false, 1, s, 0});
                program.steps.push_back({Op::mul, false, 0, 0, s + 1});
                program.steps.push_back({Op::where, false, 0, 1, 0, s + 2});
                Store rise{0, mask.store.type, true, scores};
                rise.shape[3] = 32;
                rise.address = scratch_of(rise, card);
                plan_map(program, {inputs[1]}, {View::whole(rise)}, {}, card, commands);
                w.mask = head_pages(given);
                w.mask.row = std::max(w.mask.row, 1);  // 0: rows all alike
                w.rise = rise_pages(rise, scores);
                w.per = std::bit_cast<uint32_t>(static_cast<float>(1 / scale));
                return;
            }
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
        w.mask = head_pages(pages);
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
            take_mask(w, *how.mask, scores, scale, card, commands);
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
        p.hands_norms = p.short_limit >= 0 && nn_hands_norms(&p);
        uint64_t at = 0;
        const auto place = [&](uint32_t& where, uint64_t bytes) {
            where = static_cast<uint32_t>(at);
            at += aligned(bytes);
        };
        const uint64_t rows = p.block_rows;
        const bool raw = p.weights.lengths;
        const uint64_t rounds = std::bit_width(uint32_t(p.across) - 1);
        place(p.at_ones, kBf16Tile);
        place(p.at_plain, p.across > 1 ? kSumBytes : 0);
        place(p.at_table, raw ? table_bytes(p) : 0);
        place(p.at_row, raw ? row_bytes(p.weights) : 0);
        place(p.at_p, 4 * uint64_t(p.block_keys) * kBf16Tile);
        place(p.at_kept, p.weights.drops ? 4 * uint64_t(p.block_keys) * kBf16Tile : 0);
        place(p.at_masks, mask_bytes(p));
        place(p.at_state, kStates * rows * kSumBytes);
        place(p.at_sum, rows * (p.value + 1) * kSumBytes);
        place(p.at_come, rounds * rows * state_tiles(p) * kSumBytes);
        place(p.at_out, rows * p.value * kBf16Tile);
        place(p.at_q, p.slots_q * rows * p.head * kBf16Tile);
        place(p.at_k, kKeySlots * uint64_t(slot_bytes(p)));
        place(p.at_lse, p.lse != 0 ? rows * kSumBytes : 0);
        place(p.at_line, p.lse != 0 ? rows * kLineBytes : 0);
        place(p.at_norm, kSumBytes);
        place(p.at_norms, kNormPlaces * sizeof(NormPlace));
        return at <= arena;
    }

    // The cycles a weight's tile takes more, with dropout and a mask; of its products,
    // how much of them a causal attention has.
    inline double weight_cycles(const Weights& w, const Rates& rates) {
        return (
            (w.drops ? 3000 : 0) + (w.masked ? 200 + 2 * rates.issue : 0) +
            (w.per != 0 ? 250 : 0)
        );
    }

    inline double seen_share(const Weights& w, double rows, double keys) {
        const double beside = std::min(rows, keys);
        return w.causal ? 1 - (beside - 1) * beside / 2 / (rows * keys) : 1;
    }

    // The most rows of a piece with which `p`, its blocks and slots chosen, fits the
    // arena where a line has `across` of `cores` cores; 0: none do.
    inline uint32_t rows_that_fit(
        Attention p, uint32_t across, uint32_t cores, uint32_t arena
    ) {
        p.across = across;
        p.lines = cores / across;
        p.full = p.heads;
        p.pairs = p.causal;  // those have the most runs
        uint32_t rows = std::min(p.rows, kTurnRows);
        for (; rows > 0; --rows) {
            p.block_rows = rows;
            p.pieces = p.others = up(p.rows, rows);
            if (lay_out(p, arena)) {
                break;
            }
        }
        return rows;
    }

    // Deals `p` for `cores` cores by the time a deal takes (attention/schedule.h), with
    // blocks that fit the arena; false: none do.
    inline bool deal(Attention& p, uint32_t cores, uint32_t arena) {
        const uint32_t most = std::min(up(p.keys, kStep) * kStep, kBlockSteps * kStep);
        uint64_t least = ~uint64_t{0};
        p.causal = p.weights.causal;
        Attention best = p;
        for (uint32_t keys = most; keys > 0; keys -= kStep) {
            // with one place for queries nothing of a run is read before the last has
            // ended
            for (const uint8_t slots : {2, 1}) {
                p.block_keys = keys;
                p.slots_q = slots;
                nn_shapes shapes{
                    p.heads,
                    p.rows,
                    p.keys,
                    p.share,
                    p.head,
                    p.value,
                    keys,
                    p.weights.causal,
                    cores,
                    {}
                };
                for (uint32_t i = 0; i <= NN_MOST_ROUNDS && 1u << i <= cores; ++i) {
                    shapes.held[i] = rows_that_fit(p, 1u << i, cores, arena);
                }
                uint64_t time;
                static_cast<Flow&>(p) = nn_schedule(&shapes, &time);
                if (time == ~uint64_t{0} || !lay_out(p, arena)) {
                    continue;
                }
                if (slots == 1) {
                    time += (
                        uint64_t(nn_runs(&p, 0) - 1) *
                        (
                            nn_moving(uint64_t(p.block_rows) * p.head, NN_CORE_READS) +
                            nn_late(&shapes, &p, p.chain / 2)
                        )
                    );
                }
                if (time < least) {
                    least = time;
                    best = p;
                }
            }
        }
        p = best;
        return least != ~uint64_t{0};
    }

    // Whether a query tile row of heads of these sizes fits a core, with any weights
    // and any number of keys.
    inline bool fits_attention(int64_t head, int64_t value) {
        Attention p{};
        p.heads = p.share = p.rows = p.lines = p.across = p.chain = 1;
        p.full = p.pieces = p.others = 1;
        p.block_rows = p.slots_q = 1;
        p.keys = p.block_keys = p.first_keys = kStep;
        p.head = std::min<int64_t>(up(head, 32), 255);
        p.value = std::min<int64_t>(up(value, 32), 254);
        p.lse = 1;
        p.weights.causal = p.weights.masked = p.weights.drops = p.weights.per = 1;
        p.weights.mask.type = kFp32;
        p.weights.mask.row = 1;
        return head <= 255 * 32 && value <= 254 * 32 && lay_out(p, kArenaLeast);
    }

    // What the strips of `p` do, by Turns: a turn is some rows of one head, whose keys
    // the strip reads for it.
    struct Dealt {
        uint32_t turns, rows;  // the most of a strip's turns, and of a core's rows
        uint32_t all;          // turns of all strips
    };

    template <typename Shape>
    inline Dealt dealt_of(const Shape& p) {
        Dealt most{};
        const Dealing deals = dealing(p);
        const uint32_t total = deals.heads * deals.rows, each = deals.most * p.strip;
        for (uint32_t strip = 0; strip < p.strips; ++strip) {
            const Band rows = band(total, p.strips, strip);
            const uint32_t end = rows.first + rows.count;
            uint32_t turns = 0, core = 0;
            for (uint32_t at = rows.first; at < end; ++turns) {
                const uint32_t some = std::min({
                    each,
                    deals.rows - at % deals.rows,
                    end - at
                });
                core += up(some, p.strip);
                at += some;
            }
            most.turns = std::max(most.turns, turns);
            most.rows = std::max(most.rows, core);
            most.all += turns;
        }
        return most;
    }

    // out [.., Sq, Dv] = softmax(scale q k^T) v of the same heads, bf16; lse, if given:
    // fp32 [.., Sq, 1], the logarithms of the sums of exponentials.
    inline void plan_attention(
        const View& q,
        const View& k,
        const View& v,
        const View& out,
        const View* lse,
        double scale,
        const Weighing& how,
        Fidelity fidelity,
        const Card& card,
        std::vector<Command>& commands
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
        p.heads = q.sizes[0] * q.sizes[1];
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
            p.keys < NN_SHORT_KEYS
                ? -1
                : static_cast<int32_t>(std::floor((most + 254) * (1 << 15)))
        );
        if (head > 255 || value > 254 || !deal(p, card.cores, card.arena)) {
            throw std::runtime_error(
                "attention: one query tile row of heads " + std::to_string(head * 32) +
                " wide does not fit the arena of " + std::to_string(card.arena) +
                " bytes; make it larger (arena_bytes, kernels/local.py)"
            );
        }
        Command command;
        command.kernel = Kernel::attention;
        command.cores = uint32_t(p.lines) * p.across;
        command.reads = {p.q.address, p.k.address, p.v.address};
        if (p.weights.masked || p.weights.lengths) {
            command.reads.push_back(p.weights.mask.address);
        }
        if (p.weights.per != 0) {
            command.reads.push_back(p.weights.rise.address);
        }
        command.writes = {p.out.address};
        if (p.lse != 0) {
            command.writes.push_back(p.lse);
        }
        command.block = bytes_of(p);
        commands.push_back(command);
        results.move(commands);
    }

    // Places in the arena, one after the other.
    class Places {
    public:
        void operator()(uint32_t& where, uint64_t bytes) {
            where = static_cast<uint32_t>(at_);
            at_ += aligned(bytes);
        }

        // What both ways of the gradients have: `held` and `cast` bytes of a slot,
        // `lines` tile rows of logarithms.
        template <typename Shape>
        void pairs(Shape& p, uint64_t held, uint64_t cast, uint64_t lines) {
            Places& place = *this;
            const uint64_t rows = p.block_rows, tiles = rows * p.block_keys * kBf16Tile;
            place(p.at_mask, hiding_bytes(p));
            place(p.at_table, p.weights.lengths ? table_bytes(p) : 0);
            place(p.at_row, p.weights.lengths ? row_bytes(p.weights) : 0);
            place(p.at_blank, 2 * kSumBytes);  // and a tile of -1
            place(p.at_masks, mask_bytes(p));
            place(p.at_lse, lines * kSumBytes);
            place(p.at_lines, lines * 2 * kLineBytes);
            place(p.at_state, lines != 0 ? rows * kSumBytes : 0);
            place(p.at_held, p.slots_held * held);
            place(p.at_cast, p.slots_cast * cast);
            place(p.at_stage, p.strip > 1 ? p.stages * p.lanes * cast : 0);
            place(p.at_p, tiles);
            place(p.at_d, tiles);
        }

        bool within(uint32_t arena) const {
            return at_ <= arena;
        }

    private:
        uint64_t at_ = 0;
    };

    // Lays `p` out in the arena; false: it does not fit.
    inline bool lay_out(AttentionBackward& p, uint32_t arena) {
        Places place;
        const uint64_t rows = p.block_rows, sums = sum_tiles(p);
        place.pairs(
            p, rows * held_tiles(p) * kBf16Tile, sums * kBf16Tile, p.slots_held * rows
        );
        place(p.at_turned, rows * key_tiles(p) * kBf16Tile);
        place(p.at_dq, rows * (p.head + 1) * kSumBytes);  // and r a row
        place(p.at_sums, sums * kSumBytes);
        place(p.at_came, p.strip > 1 ? uint64_t(p.strip) * p.chunk * kSumBytes : 0);
        place(p.at_out, uint64_t(p.places) * result_bytes(p));
        return place.within(arena);
    }

    // The most rows at once that fit, two slots worth twice as many; false: not one.
    inline bool best_blocks(AttentionBackward& p, uint32_t arena) {
        if (p.keys > 255) {
            return false;  // of a block
        }
        p.block_keys = p.keys;
        p.results = 16;
        p.chunk = 4;
        p.places = 1;
        AttentionBackward best = p;
        uint32_t most = 0;
        for (const uint32_t slots : {2u, 1u}) {
            p.slots_held = p.slots_cast = slots;
            for (uint32_t rows = std::min(up(p.rows, p.strip), 8u); rows; --rows) {
                p.block_rows = rows;
                if (rows * slots > most && lay_out(p, arena)) {
                    most = rows * slots;
                    best = p;
                }
            }
        }
        // A second place for a result where those blocks leave the room for it; not
        // where D, which has one, is a result too: compute waits for all to be written.
        p = best;
        p.places = p.learns ? 1 : 2;
        if (most != 0 && !lay_out(p, arena)) {
            p.places = 1;
            lay_out(p, arena);
        }
        return most != 0;
    }

    inline bool lay_out(LongBackward& p, uint32_t arena) {
        Places place;
        const uint64_t held = p.by_keys ? p.block_keys : p.block_rows;
        const uint64_t cast = p.by_keys ? p.block_rows : p.block_keys;
        const uint64_t tiles = p.by_keys ? key_tiles(p) : 2 * p.head + 1;
        place.pairs(
            p,
            held * held_tiles(p) * kBf16Tile,
            cast * cast_bytes(p),
            p.by_keys ? 0 : p.slots_held * held
        );
        place(p.at_turned, p.by_keys ? cast * key_tiles(p) * kBf16Tile : 0);
        place(p.at_sums, held * tiles * kSumBytes);
        place(p.at_out, result_bytes(p));
        return place.within(arena);
    }

    // One head's sizes: queries and keys, columns of q and k, of v.
    inline bool set_head(
        PairWork& p, int64_t rows, int64_t keys, int64_t head, int64_t value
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

    // Whether the gradients of heads of these widths fit a core of any load, with any
    // mask and any number of queries and keys.
    inline bool fits_backward(int64_t head, int64_t value) {
        LongBackward p{};
        p.strip = p.stages = p.lanes = p.strips = p.share = p.runs = 1;
        p.weights.causal = p.weights.masked = p.weights.per = 1;
        p.weights.mask.type = kFp32;
        p.weights.mask.row = 1;
        p.block_rows = p.block_keys = p.slots_held = p.slots_cast = 1;
        bool fits = set_head(p, 32, 32, head, value);
        for (const uint8_t by_keys : {0, 1}) {
            p.by_keys = by_keys;
            fits = fits && lay_out(p, kArenaLeast);
        }
        return fits;
    }

    // The cycles of a pair of tiles with so many products.
    inline double pair_cycles(
        const PairWork& p, double products, double beside, const Rates& rates
    ) {
        return (
            rates.phases[p.fidelity == kLoFi ? kHiFi2 : p.fidelity] * products +
            beside + weight_cycles(p.weights, rates)
        );
    }

    // The pairs of a head at the last core of its strip, whose rows see the most keys.
    inline double most_pairs(const AttentionBackward& p) {
        double pairs = 0;
        for (uint32_t end = p.strip; end < p.rows + p.strip; end += p.strip) {
            pairs += p.weights.causal ? std::min({end, p.rows, p.keys}) : p.keys;
        }
        return pairs;
    }

    inline double cycles_of(const AttentionBackward& p, const Rates& rates) {
        const uint32_t heads = p.runs / p.share, mine = up(heads, p.strips);
        const double sums = sum_tiles(p);
        const double rows = up(p.rows, p.strip);
        const double share = p.strip > 1 ? rates.share : rates.pair_alone;
        const double pair = pair_cycles(p, 3 * p.head + 2 * p.value, rates.pair, rates);
        return (
            rates.pair_start +
            double(mine) * p.share *
                (
                    most_pairs(p) * pair +
                    rows * (rates.pair_row + p.head * rates.pair_wide)
                ) +
            mine * (sum_rounds(p) * rates.exchange + sums * share) +
            heads * sums * 2 * kBf16Tile / rates.pair_dram
        );
    }

    inline double cycles_of(const LongBackward& p, const Rates& rates) {
        const Dealt dealt = dealt_of(p);
        const double cast = double(p.by_keys ? p.rows : p.keys) *
            (p.by_keys ? p.share : 1);  // rows that a turn meets
        const double blocks = double(dealt.turns) * turn_blocks(p);
        const double tiles = key_tiles(p);
        const double products = p.by_keys ? 2 * tiles : 3 * p.head + p.value + 1;
        const double rows = (
            p.by_keys
                ? dealt.turns * cast * (rates.long_cast + tiles * rates.long_turned) +
                    blocks * rates.long_sums
                : dealt.rows *
                    (turn_blocks(p) * rates.long_sums + p.head * rates.long_row)
        );
        const double compute = (
            dealt.rows * cast * seen_share(p.weights, p.rows, p.keys) *
                pair_cycles(p, products, rates.long_pair, rates) +
            rows
        );
        // At the start every core that makes blocks asks for its first at once.
        const double most = p.by_keys ? p.block_rows : p.block_keys;
        const double first = p.strips * std::min<double>(p.strip, blocks) * most;
        return (
            rates.long_start + dealt.turns * rates.long_turn +
            first * cast_bytes(p) / rates.long_first +
            std::hypot(compute, dealt.all * cast * cast_bytes(p) / rates.long_dram)
        );
    }

    // `p` cut for the least time by one of its sides; 1e30: it fits in no way.
    inline double best_blocks(LongBackward& p, const Card& card, const Rates& rates) {
        const Dealing all = dealing(p);
        const uint32_t high = card.cores / card.columns, total = all.heads * all.rows;
        const uint32_t cast = p.by_keys ? p.rows : p.keys;
        LongBackward now = p;
        double least = 1e30;
        for (uint32_t strip = std::min(high, total); strip > 0; --strip) {
            if (rates.strip != 0 && strip != rates.strip) {
                continue;
            }
            now.strip = strip;
            now.strips = std::min(high / strip * card.columns, up(total, strip));
            const uint32_t mine = up(std::min(all.rows, up(total, now.strips)), strip);
            for (uint32_t held = std::min(mine, 8u); held > 0; --held) {
                for (uint32_t block = std::min(cast, 16u);; block = up(block, 2)) {
                    now.block_rows = now.by_keys ? block : held;
                    now.block_keys = now.by_keys ? held : block;
                    bool fits = false;
                    for (const uint32_t slots : {2u, 1u}) {
                        now.slots_held = slots;
                        now.slots_cast = 2;
                        fits = fits || lay_out(now, card.arena);
                        if (fits) {
                            break;
                        }
                    }
                    const double cycles = fits ? cycles_of(now, rates) : 1e30;
                    if (cycles < least) {
                        least = cycles;
                        p = now;
                    }
                    if (block == 1) {
                        break;
                    }
                }
            }
        }
        return least;
    }

    // The gradients of plan_attention's q, k and v for that of out, g; lse as it gave.
    // dscores, if given: bf16 [B, H, Sq, Sk], that of scale q k^T times scale.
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
        const View* dscores,
        const Card& card,
        std::vector<Command>& commands,
        const Rates& rates = {}
    ) {
        PairWork work{};
        const size_t rank = q.sizes.size();
        const int64_t keys = k.sizes[rank - 2];
        const bool narrow = (
            set_head(
                work, q.sizes[rank - 2], keys, q.sizes[rank - 1], v.sizes[rank - 1]
            )
        );
        const uint32_t runs = q.sizes[0] * q.sizes[1];
        work.share = q.sizes[1] / k.sizes[1];
        const std::vector<int64_t> scores{q.sizes[0], q.sizes[1], q.sizes[2], keys};
        // D is made for every key: of a mask's row too, not only for those it shows
        work.weights = weights_of(how, scores, scale, card, commands, !dscores);
        work.fidelity = fidelity;
        work.learns = dscores != nullptr;
        const auto word = [](double x) {
            return std::bit_cast<uint32_t>(static_cast<float>(x));
        };
        work.scale = word(scale);
        work.factor = word(scale * std::log2(std::exp(1.0)));
        work.grid_x = card.columns;
        work.stages = work.lanes = 1;

        // In one command: heads of k dealt to strips of cores, the strip and its blocks
        // of the least estimate.
        AttentionBackward once{};
        double least = 1e30;
        const uint32_t high = card.cores / card.columns, heads = runs / work.share;
        for (uint32_t strip = std::min(high, work.rows); strip > 0; --strip) {
            AttentionBackward now{};
            static_cast<PairWork&>(now) = work;
            now.runs = runs;
            now.strip = strip;
            now.strips = std::min(high / strip * card.columns, heads);
            if (
                !narrow || (rates.strip != 0 && strip != rates.strip) ||
                !best_blocks(now, card.arena)
            ) {
                continue;
            }
            const double cycles = cycles_of(now, rates);
            if (cycles < least) {
                least = cycles;
                once = now;
            }
        }
        // Or in two, by queries and by keys.
        LongBackward sides[2]{};
        double both = 0;
        for (const uint8_t by_keys : {0, 1}) {
            LongBackward& p = sides[by_keys];
            static_cast<PairWork&>(p) = work;
            p.runs = runs;
            p.by_keys = by_keys;
            p.scale = by_keys ? work.scale : word(1);
            p.learns = by_keys && work.learns;  // whose D sums to 0
            p.by_scale = work.scale;
            both += narrow ? best_blocks(p, card, rates) : 1e30;
        }
        if (std::min(least, both) >= 1e30) {
            throw std::runtime_error(
                "attention's gradient: heads " + std::to_string(q.sizes[rank - 1]) +
                " wide of " + std::to_string(keys) + " keys do not fit the arena of " +
                std::to_string(card.arena) +
                " bytes; make it larger (arena_bytes, kernels/local.py)"
            );
        }

        Results results(card);
        PairPages pages{};
        pages.g = heads_of(g, card, commands);
        pages.q = heads_of(q, card, commands);
        pages.k = heads_of(k, card, commands);
        pages.v = heads_of(v, card, commands);
        pages.out = heads_of(out, card, commands);
        pages.lse = rows_at(lse, pages.lse_first, pages.lse_step, card, commands);
        const HeadPages to_q = results.place(dq);
        const HeadPages to_k = results.place(dk), to_v = results.place(dv);
        if (dscores != nullptr) {
            pages.scores = results.place(*dscores);
        }

        const auto add_command = [&](
            Kernel kernel,
            auto& p,
            std::vector<uint32_t> reads,
            std::vector<uint32_t> writes
        ) {
            static_cast<PairPages&>(p) = pages;
            Command command;
            command.kernel = kernel;
            const uint32_t down = (p.strips - 1) / card.columns + 1;
            const uint32_t last = down > 1 ? card.columns : p.strips;
            command.cores = (down * p.strip - 1) * card.columns + last;
            command.exclusive = p.strip > 1;
            for (const HeadPages& of : {p.g, p.q, p.k, p.v}) {
                reads.push_back(of.address);
            }
            if (p.weights.masked || p.weights.lengths) {
                reads.push_back(p.weights.mask.address);
            }
            if (p.weights.per != 0) {
                reads.push_back(p.weights.rise.address);
            }
            if (p.learns) {
                writes.push_back(p.scores.address);
            }
            command.reads = reads;
            command.writes = writes;
            command.block = bytes_of(p);
            commands.push_back(command);
        };
        // Near the turn the two commands' estimate is the less sure.
        if (least <= 1.05 * both) {
            once.dq = to_q;
            once.dk = to_k;
            once.dv = to_v;
            add_command(
                Kernel::attention_backward,
                once,
                {pages.out.address, pages.lse},
                {to_q.address, to_k.address, to_v.address}
            );
        } else {
            Store store{0, kFp32, true, {int64_t(runs), int64_t(work.rows) * 32, 32}};
            store.address = scratch_of(store, card);
            HeadPages states{};
            states.address = store.address;
            states.type = kFp32;
            states.row = 1;
            states.loops = 1;
            states.sizes[0] = runs;
            states.steps[0] = work.rows;
            sides[0].states = sides[1].states = states;
            sides[0].grads[0] = to_q;
            sides[1].grads[0] = to_k;
            sides[1].grads[1] = to_v;
            const Kernel kernel = Kernel::attention_long_backward;
            add_command(
                kernel,
                sides[0],
                {pages.out.address, pages.lse},
                {to_q.address, states.address}
            );
            add_command(
                kernel, sides[1], {states.address}, {to_k.address, to_v.address}
            );
        }
        results.move(commands);
        return std::min(least, both);
    }

}  // namespace nn::plan
