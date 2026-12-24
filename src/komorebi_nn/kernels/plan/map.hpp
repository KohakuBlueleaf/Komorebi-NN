// Plans a map: a program of steps on the elements of its inputs, lowered to the codes
// math runs (map/codes.h), and how each input reaches the outputs' places.
#pragma once

#include <array>
#include <cmath>

#include "../map/map_abi.h"
#include "move.hpp"

namespace nn::plan {

    // The operations, numbered as the bridge's knn::Op.
    enum class Op : uint8_t {
        input,
        index,
        add,
        sub,
        mul,
        min,
        max,
        rem,
        fmod,
        neg,
        abs,
        sign,
        eq,
        ne,
        lt,
        le,
        where,
        div,
        pow,
        atan2,
        sqrt,
        rsqrt,
        recip,
        exp,
        exp2,
        expm1,
        log,
        log2,
        log10,
        log1p,
        sin,
        cos,
        tan,
        asin,
        acos,
        atan,
        sinh,
        cosh,
        tanh,
        asinh,
        acosh,
        atanh,
        erf,
        erfc,
        erfinv,
        lgamma,
        digamma,
        floor,
        ceil,
        trunc,
        round,
        idiv,
        bit_and,
        bit_or,
        bit_xor,
        shl,
        shr,
        gcd,
        to_f,
        to_i,
        bits_f,
        bits_i,
        count_
    };

    // A step as the bridge gives it: `integer` is its kind i; an operand from
    // kScalarBit on is a scalar's number.
    struct Step {
        Op op;
        bool integer;
        uint8_t dst = 0, a = 0, b = 0, c = 0;
    };

    struct Program {
        std::vector<Step> steps;
        std::vector<uint8_t> outputs;  // operands
        std::vector<bool> integer;     // the outputs' kinds
        std::vector<double> scalars;   // each of the kind of the step that uses it
    };

    // The code of an operation on f or i operands.
    inline uint8_t code_of(Op op, bool integer) {
        const uint8_t n = static_cast<uint8_t>(op);
        if (op >= Op::add && op <= Op::le) {
            return (integer ? kAddI : kAddF) + n - static_cast<uint8_t>(Op::add);
        }
        if (op == Op::where) {
            return kWhere;
        }
        if (op >= Op::div && op <= Op::round) {
            return kDiv + n - static_cast<uint8_t>(Op::div);
        }
        if (op >= Op::idiv && op <= Op::to_i) {
            return kIdiv + n - static_cast<uint8_t>(Op::idiv);
        }
        return kCopy;
    }

    inline int operands_of(uint8_t code) {
        if (code <= kMatrix) {
            return 0;
        }
        if (code == kWhere) {
            return 3;
        }
        const bool two = (
            (code >= kAddF && code <= kFmodF) || (code >= kEqF && code <= kFmodI) ||
            (code >= kEqI && code <= kLeI) || (code >= kDiv && code <= kAtan2) ||
            (code >= kIdiv && code <= kGcd)
        );
        return two ? 2 : 1;
    }

    inline uint32_t bits_of(double value, bool integer) {
        uint32_t bits;
        if (integer) {
            const int32_t whole = static_cast<int32_t>(static_cast<int64_t>(value));
            std::memcpy(&bits, &whole, 4);
        } else {
            const float number = static_cast<float>(value);
            std::memcpy(&bits, &number, 4);
        }
        return bits;
    }

    // The steps math runs, made from a program: leaves of places spelt out, spare
    // registers given, outputs in registers and bf16 ones rounded.
    class Lowering {
    public:
        // `to`: the outputs' geometry, `first`: where this card's part begins in each
        // dimension, `types`: of the inputs and of the outputs.
        Lowering(
            const Program& program,
            const Store& to,
            const std::vector<int64_t>& first,
            const std::vector<uint8_t>& inputs,
            const std::vector<uint8_t>& outputs
        ) :
            program_(program), to_(to), first_(first) {
            std::array<bool, kMapRegisters> short_f{};  // the register holds a bf16
            for (const Step& step : program.steps) {
                const uint8_t code = code_of(step.op, step.integer);
                if (step.op == Op::input) {
                    steps.push_back({kInput, step.dst, step.a, 0, 0});
                    short_f[step.dst] = inputs[step.a] == kBf16;
                    continue;
                }
                if (step.op == Op::index) {
                    index(step.dst, step.a);
                    short_f[step.dst] = false;
                    continue;
                }
                const int count = operands_of(code);
                const uint8_t given[3] = {step.a, step.b, step.c};
                uint8_t made[3] = {0, 0, 0};
                const bool keeps = (
                    code == kMinF || code == kMaxF || code == kNegF || code == kAbsF ||
                    (code == kWhere && !step.integer)
                );
                bool stays = keeps;
                for (int i = 0; i < count; ++i) {
                    const bool i_kind = (
                        code == kWhere
                            ? i == 0 || step.integer
                            : step.integer || code == kToF
                    );
                    made[i] = operand(given[i], i_kind);
                    if (code != kWhere || i != 0) {
                        stays = (
                            stays &&
                            (
                                made[i] & kScalarBit
                                    ? (scalars[made[i] & ~kScalarBit] & 0xFFFF) == 0
                                    : short_f[made[i]]
                            )
                        );
                    }
                }
                steps.push_back({code, step.dst, made[0], made[1], made[2]});
                short_f[step.dst] = stays;
            }
            finish(outputs, short_f);
            spares();
        }

        std::vector<MapStep> steps;
        std::vector<uint32_t> scalars;
        std::vector<uint8_t> from;  // the outputs' registers
        uint32_t registers = 0;
        bool placed = false;

    private:
        uint8_t scalar(uint32_t bits) {
            size_t i = 0;
            while (i < scalars.size() && scalars[i] != bits) {
                ++i;
            }
            if (i == scalars.size()) {
                scalars.push_back(bits);
            }
            return kScalarBit | static_cast<uint8_t>(i);
        }

        uint8_t operand(uint8_t given, bool integer) {
            if (!(given & kScalarBit)) {
                return given;
            }
            return scalar(bits_of(program_.scalars.at(given & ~kScalarBit), integer));
        }

        // The coordinate along dimension `dim` of the outputs.
        void index(uint8_t dst, size_t dim) {
            const size_t rank = to_.shape.size();
            const int64_t base = dim < first_.size() ? first_[dim] : 0;
            placed = true;
            if (to_.tiles && dim + 2 >= rank) {
                const uint8_t code = dim + 1 == rank ? kColumn : kRow;
                steps.push_back({code, dst, 0, 0, 0});
            } else {
                int64_t stride = 1, outer = 1;
                for (size_t i = dim + 1; i < rank - (to_.tiles ? 2 : 0); ++i) {
                    stride *= to_.shape[i];
                }
                for (size_t i = 0; i < dim; ++i) {
                    outer *= to_.shape[i];
                }
                const uint8_t code = to_.tiles ? kMatrix : kItem;
                steps.push_back({code, dst, 0, 0, 0});
                if (stride != 1) {
                    steps.push_back({
                        kIdiv,
                        dst,
                        dst,
                        scalar(bits_of(stride, true)),
                        0
                    });
                }
                if (outer != 1) {
                    const uint32_t size = bits_of(to_.shape[dim], true);
                    steps.push_back({kRemI, dst, dst, scalar(size), 0});
                }
            }
            if (base != 0) {
                steps.push_back({kAddI, dst, dst, scalar(bits_of(base, true)), 0});
            }
        }

        // Each output in a register, a bf16 as the packer takes it; one that another
        // output still needs goes to a free register.
        void finish(
            const std::vector<uint8_t>& types,
            const std::array<bool, kMapRegisters>& short_f
        ) {
            std::array<int, kMapRegisters> used{};
            for (const uint8_t output : program_.outputs) {
                if (!(output & kScalarBit)) {
                    ++used[output];
                }
            }
            const auto free = [&] {
                size_t r = 0;
                while (used.at(r) != 0) {
                    ++r;
                }
                ++used[r];
                return static_cast<uint8_t>(r);
            };
            // the free registers are those no output waits in: scalars and roundings
            // come after every step that reads one
            for (size_t i = 0; i < program_.outputs.size(); ++i) {
                uint8_t r = program_.outputs[i];
                const bool half = types[i] == kBf16;
                if (r & kScalarBit) {
                    const uint8_t value = operand(r, program_.integer[i]);
                    r = free();
                    steps.push_back({half ? kRound16 : kCopy, r, value, 0, 0});
                } else if (half) {
                    const uint8_t whole = r;
                    if (used[whole] > 1) {
                        --used[whole];
                        r = free();
                    }
                    steps.push_back({
                        short_f[whole] ? kHalf16 : kRound16,
                        r,
                        whole,
                        0,
                        0
                    });
                }
                from.push_back(r);
            }
        }

        static bool reads(const MapStep& step, uint8_t r) {
            const int count = step.code == kInput ? 0 : operands_of(step.code);
            return (
                (count > 0 && step.a == r) || (count > 1 && step.b == r) ||
                (count > 2 && step.c == r)
            );
        }

        // A register no value is in for each step that needs one.
        void spares() {
            for (const MapStep& step : steps) {
                registers = std::max<uint32_t>(registers, step.dst + 1);
            }
            for (size_t i = 0; i < steps.size(); ++i) {
                if (!needs_spare(steps[i].code)) {
                    continue;
                }
                uint8_t r = 0;
                while (r < kMapRegisters && taken(i, r)) {
                    ++r;
                }
                if (r == kMapRegisters) {
                    throw std::invalid_argument(
                        "a map holds eight values at a step that needs a register of "
                        "its own: split it before the step"
                    );
                }
                steps[i].c = r;
                registers = std::max<uint32_t>(registers, r + 1);
            }
        }

        // Whether register r is of step i, or holds a value a later step reads.
        bool taken(size_t i, uint8_t r) const {
            if (steps[i].dst == r || reads(steps[i], r)) {
                return true;
            }
            for (size_t j = i + 1; j < steps.size(); ++j) {
                if (reads(steps[j], r)) {
                    return true;
                }
                if (steps[j].dst == r) {
                    return false;
                }
            }
            return std::find(from.begin(), from.end(), r) != from.end();
        }

        const Program& program_;
        const Store& to_;
        const std::vector<int64_t>& first_;
    };

    // Whether the elements of the view lie one after the other.
    inline bool contiguous(const View& view) {
        int64_t step = 1;
        for (size_t i = view.sizes.size(); i-- > 0;) {
            if (view.sizes[i] != 1 && view.strides[i] != step) {
                return false;
            }
            step *= view.sizes[i];
        }
        return true;
    }

    // The page of the view's storage that holds the first page of a storage `to` of
    // the same elements, when every page of it is a page there; else -1.
    inline int64_t pages_from(const View& view, const Store& to, bool written) {
        const Store& store = view.store;
        if (store.tiles != to.tiles || !contiguous(view)) {
            return -1;
        }
        const int64_t end = view.offset + to.count();
        if (!store.tiles) {
            const bool ends = end % kPageItems == 0 || end == store.count();
            const bool whole = view.offset % kPageItems == 0 && (ends || !written);
            return whole ? view.offset / kPageItems : -1;
        }
        const int64_t plane = store.width() * store.height();
        if (
            store.width() != to.width() || store.height() != to.height() ||
            view.offset % plane != 0
        ) {
            return -1;
        }
        return view.offset / plane * side_of(store).matrix;
    }

    template <typename T>
    void append(std::vector<uint8_t>& block, const T* from, size_t count) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(from);
        block.insert(block.end(), bytes, bytes + count * sizeof(T));
    }

    // outputs[k] = program(inputs), elementwise. An input's dimension of size 1 is
    // broadcast. `first`: where this card's part begins in each dimension of the whole
    // output, for the program's index leaves (empty: 0).
    inline void plan_map(
        const Program& program,
        std::vector<View> inputs,
        const std::vector<View>& outputs,
        const std::vector<int64_t>& first,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const std::vector<int64_t>& sizes = outputs.at(0).sizes;
        Store to = outputs[0].store;
        to.shape = sizes;
        if (to.count() == 0) {
            return;
        }
        Command command;
        MapHead head{};
        std::vector<MapInput> reads;
        std::vector<MapOutput> writes;
        std::vector<std::pair<View, View>> after;  // values to move where they belong
        std::vector<uint8_t> in_types, out_types;
        for (const View& input : inputs) {
            in_types.push_back(input.store.type);
        }
        for (const View& output : outputs) {
            out_types.push_back(output.store.type);
        }
        const Lowering lowered(program, to, first, in_types, out_types);
        uint32_t page_bytes = 0;
        const auto count_page = [&](uint8_t type) {
            page_bytes += kPageItems << l1_shift(type);
        };
        for (size_t k = 0; k < outputs.size(); ++k) {
            const uint8_t type = out_types[k];
            const int64_t page = pages_from(outputs[k], to, true);
            MapOutput write{
                outputs[k].store.address,
                static_cast<uint32_t>(page),
                type,
                lowered.from[k],
                0
            };
            if (page < 0) {
                Store part = to;
                part.type = type;
                part.address = (
                    card.scratch(pages_of(part), kPageItems << item_shift(type))
                );
                write.address = part.address;
                write.first = 0;
                after.push_back({View::whole(part), outputs[k]});
            }
            writes.push_back(write);
            command.writes.push_back(write.address);
            count_page(type);
        }
        // a composed input's walk, in the block after the scalars
        std::vector<std::vector<uint8_t>> sources(inputs.size());
        const auto direct = [&](const View& input, int64_t page) {
            return MapInput{
                input.store.address,
                static_cast<uint32_t>(page),
                0,
                kDirect,
                input.store.type
            };
        };
        for (size_t k = 0; k < inputs.size(); ++k) {
            View& input = inputs[k];
            int64_t elements = 1;
            for (size_t i = 0; i < sizes.size(); ++i) {
                elements *= input.sizes[i];
                if (input.sizes[i] == 1) {
                    input.sizes[i] = sizes[i];
                    input.strides[i] = sizes[i] == 1 ? 1 : 0;
                }
            }
            if (elements == 1) {
                const Spot spot = (
                    Source(side_of(input.store))
                    .spot(place_of(input.store, input.offset))
                );
                reads.push_back({
                    input.store.address,
                    spot.page,
                    static_cast<uint16_t>(spot.item),
                    kHeld,
                    input.store.type
                });
                continue;
            }
            count_page(input.store.type);
            const int64_t page = pages_from(input, to, false);
            if (page >= 0) {
                reads.push_back(direct(input, page));
                continue;
            }
            Move move;
            if (shape_move(sizes, input, View::whole(to), {}, move) != Shape::direct) {
                throw std::logic_error("a whole tensor's steps cross one another");
            }
            move.from.line = std::min(line_of(move, 8), kPageShift);
            const MapLoops loops{move.loops_m, move.loops_r, move.loops_c, 0};
            append(sources[k], &move.from, 1);
            append(sources[k], &loops, 1);
            append(sources[k], move.loops, loops.m + loops.r + loops.c);
            reads.push_back({input.store.address, 0, 0, kComposed, input.store.type});
        }
        const size_t fixed = (
            sizeof(MapHead) + reads.size() * sizeof(MapInput) +
            writes.size() * sizeof(MapOutput) + lowered.scalars.size() * 4 +
            lowered.steps.size() * sizeof(MapStep)
        );
        for (;;) {  // the longest walks give way to a move while the block is too long
            size_t bytes = fixed, longest = 0;
            for (size_t k = 0; k < sources.size(); ++k) {
                bytes += sources[k].size();
                longest = sources[k].size() > sources[longest].size() ? k : longest;
            }
            if (bytes <= kBlockBytes) {
                break;
            }
            if (sources.empty() || sources[longest].empty()) {
                throw std::invalid_argument(
                    "a map of " + std::to_string(lowered.steps.size()) + " steps and " +
                    std::to_string(lowered.scalars.size()) +
                    " scalars is longer than a command's block: split it"
                );
            }
            Store spread = to;
            spread.type = inputs[longest].store.type;
            spread.address = (
                card.scratch(pages_of(spread), kPageItems << item_shift(spread.type))
            );
            const View all = View::whole(spread);
            plan_move(sizes, inputs[longest], all, card, commands);
            reads[longest] = direct(all, 0);
            sources[longest].clear();
        }
        for (const MapInput& read : reads) {
            command.reads.push_back(read.address);
        }
        const Side side = side_of(to);
        head.inputs = reads.size();
        head.outputs = writes.size();
        head.steps = lowered.steps.size();
        head.scalars = lowered.scalars.size();
        head.full = lowered.registers > 4;
        head.tiles = to.tiles;
        head.placed = lowered.placed;
        head.pages = side.pages;
        head.wide = side.wide;
        head.high = side.matrix / side.wide;
        head.batch = std::min(kMostBatch, kBatchBytes / page_bytes);
        append(command.block, &head, 1);
        append(command.block, reads.data(), reads.size());
        append(command.block, writes.data(), writes.size());
        append(command.block, lowered.scalars.data(), lowered.scalars.size());
        for (const std::vector<uint8_t>& source : sources) {
            append(command.block, source.data(), source.size());
        }
        append(command.block, lowered.steps.data(), lowered.steps.size());
        command.kernel = Kernel::map;
        command.cores = std::min<uint64_t>(card.cores, head.pages);
        commands.push_back(std::move(command));
        for (const auto& [part, output] : after) {
            plan_move(sizes, part, output, card, commands);
        }
    }

}  // namespace nn::plan
