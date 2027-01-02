// Plans a map: a program of steps on the elements of its inputs, lowered to the codes
// math runs (map/codes.h), and how each input reaches the outputs' places.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <optional>

#include "../map/map_abi.h"
#include "move.hpp"

namespace nn::plan {

    // The operations, numbered as the bridge's knn::Op.
    enum class Op : uint8_t {
        input,
        index,
        draw_bits,
        draw_uniform,
        draw_normal,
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
        silu_grad_short,
        gelu_grad_short,
        gelu_tanh_grad_short,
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
        silu_short,
        gelu_short,
        gelu_tanh_short,
        tanh_short,
        sigmoid_short,
        exp_short,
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
        turn_pairs,
        neg_first,
        count_
    };

    // A step as the bridge gives it: `integer` is its kind i; an operand from
    // kScalarBit on is a scalar's number.
    struct Step {
        Op op;
        bool integer;
        uint8_t dst = 0, a = 0, b = 0, c = 0;
    };

    // As the bridge's knn::Draw: `steps` along each dimension of the output.
    struct Draw {
        uint64_t seed, offset;
        bool halves;
        std::vector<int64_t> steps;
        bool shares = false;
    };

    struct Program {
        std::vector<Step> steps;
        std::vector<uint8_t> outputs;  // operands
        std::vector<bool> integer;     // the outputs' kinds
        std::vector<double> scalars;   // each of the kind of the step that uses it
        std::vector<Draw> draws;

        // The fp32 bits of a scalar that is another at the next call by the same plan.
        struct Changing {
            uint8_t scalar;
            uint32_t bits;
        };

        std::vector<Changing> changing;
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
        if (op == Op::turn_pairs) {
            return kTurnPairs;
        }
        if (op >= Op::div && op <= Op::exp_short) {
            return kDiv + n - static_cast<uint8_t>(Op::div);
        }
        if (op >= Op::idiv && op <= Op::to_i) {
            return kIdiv + n - static_cast<uint8_t>(Op::idiv);
        }
        return kCopy;
    }

    inline int operands_of(uint8_t code) {
        if (code <= kDrawBelow) {
            return 0;
        }
        if (
            code == kWhere || scaled_step(code) || (code >= kMulAdd && code <= kSubMul)
        ) {
            return 3;
        }
        const bool two = (
            (code >= kAddF && code <= kFmodF) || (code >= kEqF && code <= kFmodI) ||
            (code >= kEqI && code <= kLeI) ||
            (code >= kDiv && code <= kGeluTanhGradShort) ||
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

    // The steps of elements of `sizes` as steps along the dimensions of a storage that
    // holds them in order, each of its dimensions one or several of theirs; none where
    // those do not go on from one another.
    inline std::optional<std::vector<int64_t>> steps_on(
        const std::vector<int64_t>& shape,
        const std::vector<int64_t>& sizes,
        const std::vector<int64_t>& steps
    ) {
        std::vector<int64_t> out(shape.size(), 0);
        size_t i = sizes.size();
        for (size_t d = shape.size(); d-- > 0;) {
            int64_t held = 1;
            while (held < shape[d] && i > 0) {
                --i;
                if (sizes[i] == 1) {
                    continue;
                }
                if (held == 1) {
                    out[d] = steps[i];
                } else if (steps[i] != out[d] * held) {
                    return std::nullopt;
                }
                held *= sizes[i];
            }
            if (held != shape[d]) {
                return std::nullopt;
            }
        }
        return out;
    }

    // Runs of (size, step), from the finest, of dimensions [0, end) of a shape.
    inline std::vector<std::pair<int64_t, int64_t>> runs_of(
        const std::vector<int64_t>& shape, const std::vector<int64_t>& steps, size_t end
    ) {
        std::vector<std::pair<int64_t, int64_t>> runs;
        for (size_t i = end; i-- > 0;) {
            if (shape[i] == 1) {
                continue;
            }
            if (!runs.empty() && steps[i] == runs.back().first * runs.back().second) {
                runs.back().first *= shape[i];
            } else {
                runs.push_back({shape[i], steps[i]});
            }
        }
        return runs;
    }

    // Whether the elements' numbers in every draw are a linear form of their places in
    // the storage's pages.
    inline bool draws_on(
        const Program& program, const Store& store, const std::vector<int64_t>& sizes
    ) {
        for (const Draw& draw : program.draws) {
            const auto steps = steps_on(store.shape, sizes, draw.steps);
            if (
                !steps ||
                (
                    !store.tiles &&
                    runs_of(store.shape, *steps, store.shape.size()).size() > 1
                )
            ) {
                return false;
            }
        }
        return true;
    }

    // The steps math runs, made from a program: leaves of places spelt out, spare
    // registers given, outputs in registers and bf16 ones rounded.
    class Lowering {
    public:
        // `to`: the outputs' geometry, of `sizes` elements, `first`: where this card's
        // part begins in each dimension, then the types of the inputs and the outputs.
        Lowering(
            const Program& program,
            const Store& to,
            const std::vector<int64_t>& sizes,
            const std::vector<int64_t>& first,
            const std::vector<uint8_t>& inputs,
            const std::vector<uint8_t>& outputs
        ) :
            program_(program), to_(to), sizes_(sizes), first_(first) {
            for (const Program::Changing& one : program.changing) {
                changing_.push_back(static_cast<uint8_t>(scalars.size()));
                scalars.push_back(one.bits);
            }
            std::array<bool, kMapRegisters> short_f{};  // the register holds a bf16
            std::array<bool, kMapRegisters> bytes{};    // or an integer of 0 to 255
            for (const Step& step : program.steps) {
                const uint8_t code = code_of(step.op, step.integer);
                const auto half = (
                    static_cast<uint8_t>(sizes.empty() ? 0 : sizes.back() / 64)
                );
                if (step.op == Op::neg_first) {
                    const uint8_t from = operand(step.a, false);
                    const bool number = from & kScalarBit;
                    if (from != step.dst) {
                        steps.push_back({kCopy, step.dst, from, 0, 0});
                    }
                    steps.push_back({kNegF, step.dst, step.dst, 0, half});
                    short_f[step.dst] = (
                        number ? is_short(from & ~kScalarBit) : short_f[from]
                    );
                    bytes[step.dst] = false;
                    continue;
                }
                if (step.op == Op::input) {
                    const uint8_t apart = step.b != 0 ? half : uint8_t{0};
                    steps.push_back({kInput, step.dst, step.a, apart, 0});
                    short_f[step.dst] = inputs[step.a] == kBf16;
                    bytes[step.dst] = inputs[step.a] == kU8;
                    continue;
                }
                if (step.op == Op::index) {
                    index(step.dst, step.a);
                    short_f[step.dst] = bytes[step.dst] = false;
                    continue;
                }
                if (step.op >= Op::draw_bits && step.op <= Op::draw_normal) {
                    const Draw& draw = program.draws.at(step.a);
                    const uint8_t kind = (
                        static_cast<uint8_t>(step.op) -
                        static_cast<uint8_t>(Op::draw_bits)
                    );
                    steps.push_back({
                        static_cast<uint8_t>(kDrawBits + kind),
                        step.dst,
                        drawn(draw),
                        0,
                        0
                    });
                    short_f[step.dst] = draw.halves && step.op != Op::draw_normal;
                    bytes[step.dst] = false;
                    continue;
                }
                const int count = scaled_step(code) ? 1 : operands_of(code);
                const uint8_t given[3] = {step.a, step.b, step.c};
                uint8_t made[3] = {0, 0, 0};
                const bool keeps = (
                    code == kMinF || code == kMaxF || code == kNegF || code == kAbsF ||
                    code == kTurnPairs || (code == kWhere && !step.integer)
                );
                bool stays = keeps;
                for (int i = 0; i < count; ++i) {
                    const bool i_kind = (
                        code == kWhere
                            ? i == 0 || step.integer
                            : step.integer || code == kToF
                    );
                    made[i] = operand(given[i], i_kind);
                    if (
                        code >= kSiluGradShort && code <= kGeluTanhGradShort &&
                        (made[i] & kScalarBit)
                    ) {
                        throw std::invalid_argument(
                            "the short gradients of silu and gelu take a gradient and "
                            "a "
                            "value, not a number: use the full functions for that"
                        );
                    }
                    if (code != kWhere || i != 0) {
                        stays = (
                            stays &&
                            (
                                made[i] & kScalarBit
                                    ? is_short(made[i] & ~kScalarBit)
                                    : short_f[made[i]]
                            )
                        );
                    }
                }
                const auto byte = [&](uint8_t from) {
                    return (
                        from & kScalarBit
                            ? scalars[from & ~kScalarBit] < 256
                            : bytes[from]
                    );
                };
                const bool truth = (
                    (code >= kEqF && code <= kLeF) || (code >= kEqI && code <= kLeI)
                );
                const bool some = (
                    code == kAnd || code == kOr || code == kXor || code == kMinI ||
                    code == kMaxI
                );
                const bool made_byte = (
                    truth || (code == kAnd && (byte(made[0]) || byte(made[1]))) ||
                    (some && byte(made[0]) && byte(made[1])) ||
                    (code == kWhere && step.integer && byte(made[1]) && byte(made[2]))
                );
                if (scaled_step(code)) {
                    if (made[0] & kScalarBit) {  // it takes a register
                        steps.push_back({kCopy, step.dst, made[0], 0, 0});
                        made[0] = step.dst;
                    }
                    made[1] = made[2] = scalar(bits_of(1, false));
                }
                steps.push_back({code, step.dst, made[0], made[1], made[2]});
                short_f[step.dst] = stays;
                bytes[step.dst] = made_byte;
            }
            finish(outputs, short_f, bytes);
            belows();
            drops();
            factors();
            fuse();
            flips();
            halved();
            spares();
        }

        std::vector<MapStep> steps;
        std::vector<uint32_t> scalars;
        std::vector<uint8_t> from;  // the outputs' registers
        uint32_t registers = 0;
        bool placed = false;

    private:
        std::vector<uint8_t> constants_;  // the places of plain numbers in `scalars`
        std::vector<uint8_t> changing_;   // and of the program's changing ones

        // Whether the number there is a bf16, at the next call too.
        bool is_short(uint8_t place) const {
            return place >= changing_.size() && (scalars[place] & 0xFFFF) == 0;
        }

        uint8_t scalar(uint32_t bits) {
            // not a draw's or a changing one, others at the next call by the same plan
            for (const uint8_t i : constants_) {
                if (scalars[i] == bits) {
                    return kScalarBit | i;
                }
            }
            constants_.push_back(static_cast<uint8_t>(scalars.size()));
            scalars.push_back(bits);
            return kScalarBit | constants_.back();
        }

        uint8_t operand(uint8_t given, bool integer) {
            if (!(given & kScalarBit)) {
                return given;
            }
            const uint8_t number = given & ~kScalarBit;
            for (size_t i = 0; i < changing_.size(); ++i) {
                if (program_.changing[i].scalar == number) {
                    return kScalarBit | changing_[i];
                }
            }
            return scalar(bits_of(program_.scalars.at(number), integer));
        }

        // The scalars of a draw, side by side: the number of the first.
        uint8_t drawn(const Draw& draw) {
            const std::vector<int64_t> on = *steps_on(to_.shape, sizes_, draw.steps);
            const size_t rank = on.size();
            uint64_t begin = 0;
            for (size_t i = 0; i < first_.size(); ++i) {
                begin += uint64_t(first_[i]) * uint64_t(draw.steps[i]);
            }
            const uint64_t counter = (
                draw.shares
                    ? draw.offset / 2 + begin / 32 * 8
                    : (draw.offset + begin) / 2
            );
            const uint32_t low = uint32_t(draw.seed), high = uint32_t(draw.seed >> 32);
            uint32_t made[kDrawScalars] = {
                uint32_t(counter) + low,
                uint32_t(counter >> 32) + high,
                low,
                high,
                draw.halves,
                draw.shares,
                uint32_t(draw.shares ? begin % 32 : (draw.offset + begin) % 2)
            };
            std::vector<std::pair<int64_t, int64_t>> outer;
            if (to_.tiles) {
                made[kRowStep] = rank > 1 ? on[rank - 2] : 0;
                made[kColumnStep] = rank > 0 ? on[rank - 1] : 0;
                outer = runs_of(to_.shape, on, rank > 2 ? rank - 2 : 0);
            } else {
                const auto run = runs_of(to_.shape, on, rank);
                made[kColumnStep] = run.empty() ? 0 : run[0].second;
                made[kRowStep] = 16 * made[kColumnStep];
            }
            made[kOuter] = outer.size();
            const size_t at = scalars.size();
            scalars.insert(scalars.end(), made, made + kDrawScalars);
            for (const auto& [size, step] : outer) {
                scalars.push_back(uint32_t(size));
                scalars.push_back(uint32_t(step));
            }
            placed = true;
            return static_cast<uint8_t>(at);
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

        // Each output in a register, a bf16 as the packer takes it, of a u8 the low 8
        // bits; one that another output still needs goes to a free register.
        void finish(
            const std::vector<uint8_t>& types,
            const std::array<bool, kMapRegisters>& short_f,
            const std::array<bool, kMapRegisters>& bytes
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
                const bool half = types[i] == kBf16, byte = types[i] == kU8;
                if (r & kScalarBit) {
                    const double given = program_.scalars.at(r & ~kScalarBit);
                    const uint32_t bits = bits_of(given, program_.integer[i]);
                    const uint8_t value = (
                        byte ? scalar(bits & 255) : operand(r, program_.integer[i])
                    );
                    r = free();
                    steps.push_back({half ? kRound16 : kCopy, r, value, 0, 0});
                } else if (
                    (half && !(used[r] == 1 && rounds(r))) || (byte && !bytes[r])
                ) {
                    const uint8_t whole = r;
                    if (used[whole] > 1) {
                        --used[whole];
                        r = free();
                    }
                    const uint8_t code = (
                        byte ? kAnd : short_f[whole] ? kHalf16 : kRound16
                    );
                    steps.push_back({
                        code,
                        r,
                        whole,
                        byte ? scalar(255) : uint8_t{0},
                        0
                    });
                }
                from.push_back(r);
            }
        }

        // Whether the step that made register r writes the bf16 itself: a short one,
        // no later step reading r. It is told to.
        bool rounds(uint8_t r) {
            for (size_t i = steps.size(); i-- > 0;) {
                if (steps[i].dst == r) {
                    const uint8_t code = steps[i].code;
                    if (
                        !(code >= kSiluShort && code <= kExpShort) &&
                        !(code >= kSiluGradShort && code <= kGeluTanhGradShort) &&
                        !(code == kDrawNormal && scalars[steps[i].a + kHalves])
                    ) {
                        return false;
                    }
                    steps[i].halves = 1;
                    return true;
                }
                if (reads(steps[i], r)) {
                    return false;
                }
            }
            return false;
        }

        static bool reads(const MapStep& step, uint8_t r) {
            const int count = step.code == kInput ? 0 : operands_of(step.code);
            return (
                (count > 0 && step.a == r) || (count > 1 && step.b == r) ||
                (count > 2 && step.c == r)
            );
        }

        // A negation or magnitude that only its bf16 output reads writes that itself:
        // the sign of the bits is all that changes.
        void flips() {
            for (size_t i = 0; i + 1 < steps.size(); ++i) {
                const MapStep& next = steps[i + 1];
                const uint8_t made = steps[i].dst;
                if (
                    (steps[i].code == kNegF || steps[i].code == kAbsF) &&
                    steps[i].c == 0 && next.code == kHalf16 && next.a == made &&
                    (next.dst == made || !taken(i + 1, made, false))
                ) {
                    steps[i].dst = next.dst;
                    steps[i].halves = 1;
                    steps.erase(steps.begin() + i + 1);
                }
            }
        }

        // The step before i that makes what it reads of register r; none: i.
        size_t maker(size_t i, uint8_t r) const {
            size_t j = i;
            while (j-- > 0) {
                if (steps[j].dst == r) {
                    return j;
                }
            }
            return i;
        }

        // Whether step i alone reads what step j before it makes, and finds in register
        // `kept` what step j does.
        bool only(size_t j, size_t i, uint8_t kept) const {
            const uint8_t r = steps[j].dst;
            for (size_t k = j + 1; k < i; ++k) {
                if (reads(steps[k], r) || steps[k].dst == kept) {
                    return false;
                }
            }
            return steps[i].dst == r || !taken(i, r, false);
        }

        // Whether an operand is a number that is the same at the next call.
        bool constant(uint8_t operand) const {
            return (
                (operand & kScalarBit) &&
                size_t(operand & ~kScalarBit) >= changing_.size()
            );
        }

        float number(uint8_t operand) const {
            float value;
            std::memcpy(&value, &scalars[operand & ~kScalarBit], 4);
            return value;
        }

        // A uniform draw that only a comparison with a number reads is one step with
        // it.
        void belows() {
            for (size_t i = 0; i < steps.size(); ++i) {
                const MapStep less = steps[i];
                if (less.code != kLtF || (less.a & kScalarBit) || !constant(less.b)) {
                    continue;
                }
                const size_t drawn = maker(i, less.a);
                if (
                    drawn == i || steps[drawn].code != kDrawUniform ||
                    scalars[steps[drawn].a + kHalves] || !only(drawn, i, less.a)
                ) {
                    continue;
                }
                const auto at = static_cast<uint8_t>(scalars.size());
                scalars.push_back(bound_of(number(less.b)));
                steps[i] = {kDrawBelow, less.dst, steps[drawn].a, at, 0, 0};
                steps.erase(steps.begin() + drawn);
                --i;
            }
        }

        // where(draw < p, x s, 0), the draw's words shared, is one step.
        void drops() {
            for (size_t i = 0; i < steps.size(); ++i) {
                const MapStep choice = steps[i];
                if (
                    choice.code != kWhere || ((choice.a | choice.b) & kScalarBit) ||
                    !constant(choice.c) || scalars[choice.c & ~kScalarBit] != 0
                ) {
                    continue;
                }
                const size_t below = maker(i, choice.a), times = maker(i, choice.b);
                if (
                    below == i || times == i || steps[below].code != kDrawBelow ||
                    !scalars[steps[below].a + kWordsShared] ||
                    steps[times].code != kMulF || (steps[times].a & kScalarBit) ||
                    !constant(steps[times].b)
                ) {
                    continue;
                }
                const uint8_t x = steps[times].a;
                if (
                    !only(below, i, choice.a) || !only(times, i, x) ||
                    (x == choice.a && below > times)
                ) {
                    continue;
                }
                const uint32_t numbers[] = {
                    scalars[steps[below].b], scalars[steps[times].b & ~kScalarBit]
                };
                steps[i] = {
                    kDropout, choice.dst, x, steps[below].a, uint8_t(scalars.size()), 0
                };
                scalars.insert(scalars.end(), numbers, numbers + 2);
                steps.erase(steps.begin() + std::max(below, times));
                steps.erase(steps.begin() + std::min(below, times));
                i -= 2;
                if (i + 1 == steps.size() || steps[i + 1].code != kRound16) {
                    continue;
                }
                const MapStep round = steps[i + 1];
                if (round.a == choice.dst && only(i, i + 1, choice.dst)) {
                    steps[i].dst = round.dst;
                    steps[i].halves = 1;
                    steps.erase(steps.begin() + i + 1);
                }
            }
        }

        // A number that a scaled step's value alone is multiplied by, and what alone
        // its result is, become factors of the step.
        void factors() {
            if (std::ranges::none_of(steps, scaled_step, &MapStep::code)) {
                return;
            }
            const uint8_t one = scalar(bits_of(1, false));
            for (size_t i = 0; i < steps.size(); ++i) {
                if (!scaled_step(steps[i].code)) {
                    continue;
                }
                double by = 1;
                const size_t times = maker(i, steps[i].a);
                if (times < i && steps[times].code == kMulF) {
                    const bool first = constant(steps[times].a);
                    const uint8_t from = first ? steps[times].b : steps[times].a;
                    const uint8_t factor = first ? steps[times].a : steps[times].b;
                    if (
                        constant(factor) && !(from & kScalarBit) && only(times, i, from)
                    ) {
                        by = number(factor);
                        steps[i].a = from;
                        steps.erase(steps.begin() + times);
                        --i;
                    }
                }
                if (steps[i].code != kTanhShort) {
                    by *= steps[i].code == kExpShort ? M_LOG2E : -M_LOG2E;
                }
                steps[i].b = scalar(bits_of(by, false));
            }
            for (size_t i = 0; i < steps.size(); ++i) {
                const MapStep made = steps[i];
                if (!scaled_step(made.code) || made.c != one || made.halves) {
                    continue;
                }
                size_t j = i + 1;
                while (j < steps.size() && !reads(steps[j], made.dst)) {
                    ++j;
                }
                if (
                    j == steps.size() || steps[j].code != kMulF ||
                    steps[j].a == steps[j].b || maker(j, made.dst) != i ||
                    !only(i, j, made.a)
                ) {
                    continue;
                }
                const uint8_t by = steps[j].a == made.dst ? steps[j].b : steps[j].a;
                steps[j] = {made.code, steps[j].dst, made.a, made.b, by, 0};
                steps.erase(steps.begin() + i);
                --i;
            }
        }

        // A scaled step, or a short one's product or that and a sum, writes the bf16
        // itself where only the rounding reads it.
        void halved() {
            const auto is_short = [&](size_t i, uint8_t r) {
                const size_t j = r & kScalarBit ? i : maker(i, r);
                const uint8_t code = steps[j].code;
                return j < i && code >= kSiluShort && code <= kExpShort;
            };
            const auto may = [&](size_t i) {
                const auto [code, dst, a, b, c, halves] = steps[i];
                const bool product = (
                    code == kMulF || (code >= kMulAdd && code <= kSubMul)
                );
                return (
                    scaled_step(code) || (product && (is_short(i, a) || is_short(i, b)))
                );
            };
            for (size_t i = 0; i < steps.size(); ++i) {
                const MapStep round = steps[i];
                const size_t j = maker(i, round.a);
                if (
                    round.code == kRound16 && round.a == round.dst && j < i && may(j) &&
                    only(j, i, round.a)
                ) {
                    steps[j].halves = 1;
                    steps.erase(steps.begin() + i);
                    --i;
                }
            }
        }

        // A product and the sum or difference that alone reads it become one step.
        void fuse() {
            for (size_t i = 0; i < steps.size(); ++i) {
                const MapStep times = steps[i];
                if (times.code != kMulF) {
                    continue;
                }
                size_t j = i + 1;
                while (
                    j < steps.size() && !reads(steps[j], times.dst) &&
                    steps[j].dst != times.dst && steps[j].dst != times.a &&
                    steps[j].dst != times.b
                ) {
                    ++j;
                }
                if (j == steps.size() || !reads(steps[j], times.dst)) {
                    continue;
                }
                const MapStep plus = steps[j];
                const bool first = plus.a == times.dst;
                if (
                    (plus.code != kAddF && plus.code != kSubF) || plus.a == plus.b ||
                    (plus.dst != times.dst && taken(j, times.dst, false))
                ) {
                    continue;
                }
                const uint8_t code = (
                    plus.code == kAddF ? kMulAdd : first        ? kMulSub : kSubMul
                );
                steps[j] = {code, plus.dst, times.a, times.b, first ? plus.b : plus.a};
                steps.erase(steps.begin() + i);
            }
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
                // a short gelu keeps its power in dst where that is no operand of it
                const MapStep& made = steps[i];
                const bool apart = (
                    !(made.a & kScalarBit) && made.a != made.dst &&
                    (made.code == kGeluShort || made.b != made.dst)
                );
                if ((made.code == kGeluShort || made.code == kGeluGradShort) && apart) {
                    steps[i].c = made.dst;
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

        // Whether register r is of step i (`with_it`), or holds a value a later step
        // reads.
        bool taken(size_t i, uint8_t r, bool with_it = true) const {
            if (with_it && (steps[i].dst == r || reads(steps[i], r))) {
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
        const std::vector<int64_t>&sizes_, &first_;
    };

    // The view's page that is the first page of `place`'s storage, when its pages are
    // that one's, their elements where `place` has them; else -1.
    inline int64_t pages_from(const View& view, const View& place, bool written) {
        const Store &store = view.store, &to = place.store;
        bool alike = store.tiles == to.tiles;
        for (size_t i = 0; i < view.sizes.size(); ++i) {
            alike = (
                alike && (view.sizes[i] == 1 || view.strides[i] == place.strides[i])
            );
        }
        if (!alike) {
            return -1;
        }
        const int64_t end = view.offset + to.count();
        if (!store.tiles) {
            const bool ends = end % kPageItems == 0 || end == store.count();
            const bool whole = view.offset % kPageItems == 0 && (ends || !written);
            return whole ? view.offset / kPageItems : -1;
        }
        // whole tile rows go on from one matrix into the next, however high they are
        const bool tall = store.height() % 32 == 0 && to.height() % 32 == 0;
        const int64_t grain = store.width() * (tall ? 32 : store.height());
        if (
            store.width() != to.width() || (!tall && store.height() != to.height()) ||
            view.offset % grain != 0
        ) {
            return -1;
        }
        const Side side = side_of(store);
        return view.offset / grain * (tall ? side.wide : side.matrix);
    }

    // The jumps of a view whose tiles (in rows: pages of elements) are whole ones of
    // its storage: its first page, and how the pages of `place` go through them.
    struct Jumped {
        int64_t first;
        Jumps jumps;
        bool straight;  // no jumps after all
        // pages of `place` after which the storage's come again (a broadcast)
        int64_t again = INT64_MAX;
    };

    inline std::optional<Jumped> jumped(const View& view, const View& place) {
        const Store &store = view.store, &to = place.store;
        const size_t rank = view.sizes.size();
        // the pages of `place` are numbered as its elements lie
        if (store.tiles != to.tiles || rank == 0 || !in_order(place)) {
            return std::nullopt;
        }
        Levels levels;
        Jumped found{};
        size_t dims = rank;  // the dimensions not yet taken: of matrices, of elements
        const int64_t width = store.width(), height = store.height();
        // tile rows go on from one matrix of the storage into the next
        const bool tall = height % 32 == 0;
        const Side from = to.tiles ? side_of(store) : Side{};
        // the elements the view reaches beside and below its first
        int64_t column = 0, row = 0;
        if (to.tiles) {
            const int64_t wide = to.width(), high = rank > 1 ? to.height() : 1;
            column = view.offset % width;
            row = view.offset / width % height;
            if (
                view.sizes[rank - 1] != wide || column % 32 != 0 || row % 32 != 0 ||
                (wide > 1 && view.strides[rank - 1] != 1) ||
                (
                    rank > 1 &&
                    (
                        view.sizes[rank - 2] != high ||
                        (high > 1 && view.strides[rank - 2] != width)
                    )
                )
            ) {
                return std::nullopt;
            }
            found.first = (
                view.offset / (width * height) * from.matrix + row / 32 * from.wide +
                column / 32
            );
            levels.add((wide + 31) / 32, 1);
            levels.add((high + 31) / 32, from.wide);
            dims = rank > 1 ? rank - 2 : 0;
            column += wide;
            row += high;
        } else {
            int64_t run = 1;  // elements side by side in the storage and the view
            while (
                dims > 0 && (view.sizes[dims - 1] == 1 || view.strides[dims - 1] == run)
            ) {
                run *= view.sizes[--dims];
            }
            if (view.offset % kPageItems != 0 || run % kPageItems != 0) {
                return std::nullopt;
            }
            found.first = view.offset / kPageItems;
            levels.add(run / kPageItems, 1);
        }
        while (dims > 0) {
            --dims;
            const int64_t size = view.sizes[dims], step = view.strides[dims];
            if (size == 1) {
                continue;
            }
            if (step < 0) {
                return std::nullopt;
            }
            if (step == 0 && found.again == INT64_MAX) {
                found.again = levels.pages();
            }
            if (!to.tiles) {
                if (step % kPageItems != 0) {
                    return std::nullopt;
                }
                levels.add(size, step / kPageItems);
                continue;
            }
            // a step of matrices, rows and columns, each of whole tiles
            const int64_t rows = step / width, across = step % width;
            const int64_t matrices = tall ? 0 : rows / height;
            const int64_t down = rows - matrices * height;
            if (down % 32 != 0 || across % 32 != 0) {
                return std::nullopt;
            }
            column += (size - 1) * across;
            row += (size - 1) * down;
            levels.add(
                size, matrices * from.matrix + down / 32 * from.wide + across / 32
            );
        }
        // no step may run off the end of a row or a matrix into the next
        if (to.tiles && (column > width || (!tall && row > height))) {
            return std::nullopt;
        }
        const std::optional<Jumps> jumps = levels.jumps();
        if (!jumps) {
            return std::nullopt;
        }
        found.straight = levels.straight();
        found.jumps = *jumps;
        return found;
    }

    // Whether every line of a matrix of `place` is one line of the input, whose tiles'
    // 32 elements lie together: math spreads it. The input's sizes are `place`'s.
    inline bool is_row(const View& input, const View& place) {
        const Store &from = input.store, &to = place.store;
        if (!to.tiles || to.height() < 2) {
            return false;
        }
        const int64_t width = to.width(), matrix = width * to.height();
        const int64_t across = from.tiles ? from.width() : 32;
        const int64_t column = input.offset % across;
        if (column % 32 != 0 || (from.tiles && column + width > from.width())) {
            return false;
        }
        int64_t covered = 1;
        for (size_t i = 0; i < input.sizes.size(); ++i) {
            const int64_t size = input.sizes[i], step = input.strides[i];
            if (size == 1) {
                continue;
            }
            const int64_t at = place.strides[i];
            if (at < width) {
                covered *= size;
                if (step != at || at * size > width) {
                    return false;
                }
            } else if (at < matrix ? step != 0 : step < 0 || step % across != 0) {
                return false;
            }
        }
        return covered == width;
    }

    template <typename T>
    void append(std::vector<uint8_t>& block, const T* from, size_t count) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(from);
        block.insert(block.end(), bytes, bytes + count * sizeof(T));
    }

    // How a composed input's pages come again, from the loops of its walk that stay on
    // one element; turn 0: they do not. Such a loop then covers its last page whole. Of
    // several the one that saves most of the `share` pages side by side of a core.
    inline Repeat repeat_of(Move& move, int64_t pages, int64_t share) {
        struct Span {
            int64_t step, size;
        };

        const auto stays = [](const Loop& loop) {
            return loop.from.m == 0 && loop.from.r == 0 && loop.from.c == 0;
        };
        std::vector<Span> spans;  // of target places, from the finest
        Loop *const r = move.loops + move.loops_m, *const c = r + move.loops_r;
        if (!move.to.tiles) {
            for (uint32_t i = move.loops_c; i-- > 0;) {
                if (stays(c[i])) {
                    const uint32_t whole = pages * kPageItems;
                    if (i == 0 && c[i].to > 0) {
                        c[i].size = (whole + c[i].to - 1) / c[i].to;
                    } else if (c[i].to > 0 && c[i - 1].to % c[i].to == 0) {
                        // up to the next turn, where that begins a page of its own
                        c[i].size = (
                            std::max<uint32_t>(c[i].size, c[i - 1].to / c[i].to)
                        );
                    }
                    spans.push_back({c[i].to, c[i].size});
                }
            }
        } else {
            const auto axis = [&](Loop* loops, uint32_t count, int64_t step) {
                if (count == 1 && loops->to == 1 && stays(*loops)) {
                    loops->size = (loops->size + 31) / 32 * 32;
                    spans.push_back({step, loops->size / 32});
                }
            };
            axis(c, move.loops_c, 1);
            for (uint32_t i = move.loops_c; i-- > 0;) {  // heads side by side
                const int64_t to = c[i].to;
                if (stays(c[i]) && to > 0 && to % 32 == 0) {
                    spans.push_back({to / 32, c[i].size});
                }
            }
            axis(r, move.loops_r, move.to.wide);
            for (uint32_t i = move.loops_m; i-- > 0;) {
                if (stays(move.loops[i])) {
                    const int64_t step = int64_t(move.loops[i].to) * move.to.matrix;
                    spans.push_back({step, move.loops[i].size});
                }
            }
        }
        Repeat best{};
        double most = 1.5;  // pages for each distinct one
        double near = 1.5;  // of a core's
        for (size_t i = 0; i < spans.size(); ++i) {
            Span span = spans[i];
            while (i + 1 < spans.size() && spans[i + 1].step == span.step * span.size) {
                span.size *= spans[++i].size;
            }
            // pages are numbered by turns that follow each other with nothing between
            const auto apart = [&](const Loop& loop) {
                const int64_t turn = span.step * span.size;
                return loop.to >= turn && loop.to % turn != 0;
            };
            if (!move.to.tiles && std::any_of(c, c + move.loops_c, apart)) {
                continue;
            }
            const int64_t part = (
                move.to.tiles ? 1 : std::gcd(span.step, int64_t(kPageItems))
            );
            const int64_t units = move.to.tiles ? 1 : kPageItems / part;
            const int64_t period = span.step / part, turn = period * span.size;
            const uint32_t wraps = turn % units != 0;
            const double again = double(turn) / units / (period + wraps);
            const double held = (
                double(std::min(turn / units, share)) / (period + wraps)
            );
            const bool gains = held > near || (near == 1.5 && again > most);
            if (gains && period < UINT16_MAX && turn <= UINT32_MAX) {
                near = std::max(near, held);
                most = again;
                best = {
                    static_cast<uint32_t>(turn),
                    static_cast<uint16_t>(period),
                    static_cast<uint16_t>(units),
                    wraps,
                    0
                };
            }
        }
        return best;
    }

    // How a program's inputs come to the pages it makes, and the walks of those that
    // are composed, which the block has after the scalars.
    struct Feed {
        std::vector<MapInput> reads;
        std::vector<std::vector<uint8_t>> sources;
        std::vector<Jumps> jumps;  // of the paged inputs, after the program's scalars
        uint32_t page_bytes = 0;   // of all inputs that come page by page, in L1

        // The pages a batch has, of `bytes` more each, with three batches in `room`,
        // and `least` where they fit; the rest of the room is given to the pages that
        // come again.
        uint32_t batch(uint32_t bytes, uint32_t room, uint32_t least = 4) {
            bytes += page_bytes;
            std::stable_sort(
                again_.begin(), again_.end(), [](const auto& a, const auto& b) {
                    return a.slots * a.bytes < b.slots * b.bytes;
                }
            );
            uint32_t want = again_.empty() ? 0 : kKeptBytes;
            for (const Again& some : again_) {
                want += some.slots * some.bytes + 4096;
            }
            const uint32_t most = room / kBatches / std::max(bytes, 1u);
            const uint32_t left = want < room ? (room - want) / kBatches / bytes : 0;
            const uint32_t pages = std::min({
                std::max(left, std::min(most, least)),
                most,
                kMostBatch
            });
            uint32_t free = room - kBatches * pages * bytes;
            free -= std::min<uint32_t>(free, again_.empty() ? 0 : kKeptBytes);
            uint32_t slots = 0;
            for (const Again& some : again_) {
                const uint32_t takes = some.slots * some.bytes + 4096;
                if (takes > free || slots + some.slots > kMostKept) {
                    continue;
                }
                free -= takes;
                slots += some.slots;
                std::vector<uint8_t>& source = sources[some.input];
                const size_t at = source.size() - sizeof(uint32_t);
                std::memcpy(source.data() + at, &some.slots, sizeof(uint32_t));
            }
            return pages;
        }

        // `sizes` elements of each input at `place`, a size of 1 broadcast. While the
        // block, `fixed` bytes more, is too long, the longest walk becomes a move.
        Feed(
            const std::vector<int64_t>& sizes,
            std::vector<View> inputs,
            const View& place,
            size_t fixed,
            const Card& card,
            std::vector<Command>& commands,
            uint32_t band = 0
        ) :
            sources(inputs.size()),
            band_(band),
            share_((pages_of(place.store) + card.cores - 1) / card.cores) {
            for (size_t k = 0; k < inputs.size(); ++k) {
                add(sizes, inputs[k], place, k);
            }
            fixed += reads.size() * sizeof(MapInput);
            for (;;) {
                size_t bytes = fixed + jumps.size() * sizeof(Jumps), longest = 0;
                for (size_t k = 0; k < sources.size(); ++k) {
                    bytes += sources[k].size();
                    longest = sources[k].size() > sources[longest].size() ? k : longest;
                }
                if (bytes <= kBlockBytes) {
                    return;
                }
                if (sources.empty() || sources[longest].empty()) {
                    throw std::invalid_argument(
                        "a program's steps and scalars take " + std::to_string(bytes) +
                        " of a block's " + std::to_string(kBlockBytes) +
                        " bytes: split it"
                    );
                }
                View spread = place;
                spread.store.type = inputs[longest].store.type;
                spread.store.address = scratch_of(spread.store, card);
                plan_move(sizes, inputs[longest], spread, card, commands);
                reads[longest] = direct(spread, 0);
                sources[longest].clear();
                std::erase_if(again_, [&](const Again& some) {
                    return some.input == longest;
                });
            }
        }

    private:
        // An input with pages to keep: how many, and the bytes of one.
        struct Again {
            size_t input;
            uint32_t slots, bytes;
        };

        std::vector<Again> again_;
        const uint32_t band_;  // MapHead::band
        const int64_t share_;  // pages of a core's part

        static MapInput direct(const View& input, int64_t page) {
            return {
                input.store.address,
                static_cast<uint32_t>(page),
                0,
                kDirect,
                input.store.type
            };
        }

        void add(
            const std::vector<int64_t>& sizes, View& input, const View& place, size_t k
        ) {
            int64_t elements = 1;
            for (size_t i = 0; i < sizes.size(); ++i) {
                elements *= input.sizes[i];
                if (input.sizes[i] == 1) {
                    input.sizes[i] = sizes[i];
                    input.strides[i] = 0;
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
                return;
            }
            page_bytes += kPageItems << item_shift(input.store.type);
            const int64_t page = pages_from(input, place, false);
            if (page >= 0) {
                reads.push_back(direct(input, page));
                return;
            }
            // pages that come again within a core's share are composed once and kept
            const auto whole = jumped(input, place);
            if (whole && whole->again >= share_) {
                reads.push_back(direct(input, whole->first));
                if (!whole->straight) {
                    reads.back().reading = kPaged;
                    reads.back().item = jumps.size() * sizeof(Jumps) / 4;
                    jumps.push_back(whole->jumps);
                }
                return;
            }
            Move move;
            if (shape_move(sizes, input, place, {}, move) != Shape::direct) {
                throw std::logic_error("the pages a program makes cross one another");
            }
            if (is_row(input, place) && !move.from.divided) {
                add_row(input, place, move, k);
                return;
            }
            move.from.line = std::min(line_of(move, 8), kPageShift);
            const int64_t pages = pages_of(place.store);
            const Repeat repeat = repeat_of(move, pages, band_ == 0 ? share_ : 1);
            const MapLoops loops{
                static_cast<uint8_t>(move.loops_m),
                static_cast<uint8_t>(move.loops_r),
                static_cast<uint8_t>(move.loops_c),
                repeat.turn != 0
            };
            append(sources[k], &move.from, 1);
            append(sources[k], &loops, 1);
            append(sources[k], move.loops, loops.m + loops.r + loops.c);
            if (repeat.turn != 0) {
                append(sources[k], &repeat, 1);
                // the turns that the pages in the batches of a core lie in
                const int64_t turns = (
                    (pages * repeat.units + repeat.turn - 1) / repeat.turn
                );
                // each batch in one of its own, where a core takes a band of each row
                const int64_t near = (
                    band_ != 0
                        ? kBatches + 1
                        : 4 * kMostBatch * repeat.units / repeat.turn + 2
                );
                const uint32_t slots = (
                    band_ != 0 && turns == 1 && repeat.period == move.to.wide
                        ? band_
                        : (repeat.period + repeat.wraps) * std::min(turns, near)
                );
                again_.push_back({
                    k,
                    slots,
                    uint32_t(kPageItems) << item_shift(input.store.type)
                });
            }
            reads.push_back({input.store.address, 0, 0, kComposed, input.store.type});
        }

        // A row for math to spread: the walk over the matrices alone, and how many of
        // the source's pages are kept.
        void add_row(const View& input, const View& place, const Move& move, size_t k) {
            const Store& from = input.store;
            const Side to = side_of(place.store);
            const MapLoops loops{static_cast<uint8_t>(move.loops_m), 0, 0, 1};
            Repeat repeat{};
            append(sources[k], &move.from, 1);
            append(sources[k], &loops, 1);
            append(sources[k], move.loops, loops.m);
            append(sources[k], &repeat, 1);
            // the pages that the matrices of the batches in L1 have their lines in
            const int64_t matrices = 4 * kMostBatch / to.matrix + 2;
            const int64_t each = from.tiles ? to.wide : to.wide / 32 + 2;
            again_.push_back({
                k,
                uint32_t(std::min(pages_of(from), matrices * each)),
                uint32_t(kPageItems) << item_shift(from.type)
            });
            const uint8_t reading = from.tiles ? kRowFaces : kRowBeside;
            reads.push_back({from.address, 0, 0, reading, from.type});
        }
    };

    // A program's block: `to` the storage of the pages it makes.
    inline void append_program(
        Command& command,
        const Store& to,
        Feed& feed,
        const std::vector<MapOutput>& writes,
        const Lowering& lowered,
        uint32_t batch_bytes,
        uint32_t page_bytes,
        uint32_t band = 0,
        uint32_t made = 0,
        uint32_t most = kMostBatch,
        uint32_t row = 1  // pages that go together in a batch
    ) {
        const Side side = side_of(to);
        MapHead head{};
        head.inputs = feed.reads.size();
        head.outputs = writes.size();
        head.steps = lowered.steps.size();
        head.scalars = lowered.scalars.size() + feed.jumps.size() * sizeof(Jumps) / 4;
        for (MapInput& read : feed.reads) {
            if (read.reading == kPaged) {
                read.item += lowered.scalars.size();
            }
        }
        head.asks = lowered.registers > 4 ? kOneBank : 0;
        for (const MapStep& step : lowered.steps) {
            if (!rare_step(step.code)) {
                continue;
            }
            const uint8_t which = (
                kRareCode | (special_step(step.code) ? kSpecialCode : 0)
            );
            if ((head.asks & kRareCode) && (head.asks & ~kOneBank) != which) {
                throw std::invalid_argument(
                    "a map has erfinv, lgamma or digamma beside another function whose "
                    "code is an overlay: make them two maps"
                );
            }
            head.asks |= which;
        }
        head.asks |= lowered.placed ? kPlaces : 0;
        head.tiles = to.tiles;
        head.row = row;
        head.pages = side.pages;
        head.wide = side.wide;
        head.high = side.matrix / side.wide;
        head.band = band;
        head.made = made;
        head.batch = (
            std::min(
                feed.batch(page_bytes, kBatches * batch_bytes, std::max(row, 4u)),
                std::max(row, most)
            )
        );
        head.batch -= head.batch % row;
        append(command.block, &head, 1);
        append(command.block, feed.reads.data(), feed.reads.size());
        append(command.block, writes.data(), writes.size());
        append(command.block, lowered.scalars.data(), lowered.scalars.size());
        append(command.block, feed.jumps.data(), feed.jumps.size());
        for (const std::vector<uint8_t>& source : feed.sources) {
            append(command.block, source.data(), source.size());
        }
        append(command.block, lowered.steps.data(), lowered.steps.size());
        for (const MapInput& read : feed.reads) {
            command.reads.push_back(read.address);
        }
        for (const MapOutput& write : writes) {
            command.writes.push_back(write.address);
        }
    }

    // Bytes of a map's batches, whole 4096; 0 where it lists pieces to copy too, whose
    // room lies at the arena's end. made: of its outputs' pages, one of each.
    inline uint32_t batches_of(
        const MapHead& head, const std::vector<MapInput>& reads, uint32_t made
    ) {
        uint32_t bytes = made;
        for (const MapInput& read : reads) {
            if (walked(read.reading)) {
                return 0;
            }
            if (read.reading != kHeld) {
                bytes += kPageItems << item_shift(read.type);
            }
        }
        return (kBatches * head.batch * bytes + 4095) / 4096 * 4096;
    }

    inline int64_t parts_of(int64_t count, int64_t part) {
        return (count + part - 1) / part;
    }

    // An input over all of `sizes`, its sizes of 1 broadcast.
    inline View spread(View input, const std::vector<int64_t>& sizes) {
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (input.sizes[i] == 1) {
                input.sizes[i] = sizes[i];
                input.strides[i] = 0;
            }
        }
        return input;
    }

    // A step that takes many instructions of the vector unit: a function or a quotient.
    inline bool long_step(uint8_t code) {
        return (
            (code >= kDiv && code < kFloor) || (code >= kSiluShort && code <= kIdiv) ||
            code == kGcd || code == kDropout
        );
    }

    // What a page of an input costs, in pages read as they lie: all `most` pages of a
    // core, or those of them that differ.
    struct PageCost {
        double each = 1;    // a page read or composed
        double period = 0;  // the pages come again after so many; 0: they do not
        double turn = 1;    // the pages the same ones serve
        double reads = 0;   // pages of the source one is composed of
        bool near = false;  // the next page is composed of the same ones
    };

    // The source pages that `count` steps of `step` elements reach.
    inline double reached(const Store& store, int64_t step, double count) {
        int64_t side = kPageItems;
        if (store.tiles) {
            const int64_t width = store.width(), matrix = width * store.height();
            side = step < width ? 32 : step < matrix ? 32 * width : 1;
        }
        return std::min(std::max(count * step / side, 1.0), count);
    }

    inline PageCost cost_of(const View& input, const View& place) {
        PageCost cost;
        const auto whole = jumped(input, place);
        if (
            pages_from(input, place, false) >= 0 || (whole && whole->again == INT64_MAX)
        ) {
            return cost;
        }
        if (is_row(input, place)) {
            cost.each = 0.3;  // a page of the source serves many
            return cost;
        }
        View from = input, to = place;
        Pick none;
        std::vector<Turn> turns;
        if (!turns_of(place.sizes, from, to, none, turns) || turns.empty()) {
            return cost;
        }
        const bool tiles = place.store.tiles;
        const Turn& near = turns.back();
        const bool beside = near.to == 1 && (near.from == 0 || near.from == 1);
        const int64_t most = tiles || input.store.tiles ? 16 : kPageItems;
        const double run = beside ? std::min(near.size, most) : 1;
        cost.each = 1 + kPageItems / run / 45;
        const int64_t width = tiles ? place.store.width() : 1;
        const int64_t matrix = tiles ? width * place.store.height() : 1;
        cost.reads = 1;
        double lanes = tiles ? 32 : kPageItems, lines = tiles ? 32 : 1;  // of a page
        for (size_t i = turns.size(); i-- > 0;) {
            const Turn& turn = turns[i];
            double& left = !tiles || turn.to < width ? lanes : lines;
            if (left <= 1 || (tiles && turn.to >= matrix)) {
                continue;
            }
            const double count = std::min(left, double(turn.size));
            const int64_t step = std::llabs(turn.from);
            cost.reads *= reached(input.store, step, count);
            // what follows the page in this loop, or in the next one
            const bool more = turn.size > count || i == 0;
            const int64_t after = more ? step * count : std::llabs(turns[i - 1].from);
            cost.near = cost.near || reached(input.store, after, 8) < 8;
            left = std::ceil(left / count);
        }
        for (const Turn& turn : turns) {
            if (turn.from != 0) {
                continue;
            }
            double period, again;  // pages from one to the next like it; how many
            if (!tiles) {
                period = std::max(double(turn.to) / kPageItems, 1.0);
                again = double(turn.to) * turn.size / kPageItems / period;
            } else if (turn.to < width) {
                period = std::max(double(turn.to) / 32, 1.0);
                again = double(turn.to) * turn.size / 32 / period;
            } else if (turn.to < matrix) {
                period = double(parts_of(width, 32));
                again = double(turn.to / width) * turn.size / 32;
            } else {
                period = double(turn.to / matrix) * side_of(place.store).matrix;
                again = turn.size;
            }
            if (again > 1.5 && again * period > cost.turn) {
                cost.period = period;
                cost.turn = again * period;
            }
        }
        return cost;
    }

    // About what the pages of the busiest core cost.
    inline double cost_of(const std::vector<PageCost>& inputs, double most) {
        double sum = 0;
        for (const PageCost& input : inputs) {
            const double made = (
                input.period == 0
                    ? most
                    : std::min(most, std::ceil(most / input.turn) * input.period)
            );
            const double fetched = input.near ? std::max(made / 8, 1.0) : made;
            sum += made * input.each + fetched * input.reads * 0.35;
        }
        return sum;
    }

    // The pages side by side that a core takes of each tile row, where that is quicker
    // than whole rows (0): fewer of a broadcast row's pages are composed on each core.
    inline uint32_t band_of(
        const std::vector<PageCost>& inputs, const Side& to, int64_t cores
    ) {
        const int64_t wide = to.wide, rows = to.pages / wide;
        const double page = 1;  // what the program and an output cost, about
        const int64_t most = parts_of(to.pages, cores);
        const auto batches = [](double pages) {  // each goes round all CPUs of a core
            return 3 * std::ceil(pages / 10);
        };
        double best = cost_of(inputs, double(most)) + most * page + batches(most);
        uint32_t band = 0;
        const bool row = std::any_of(
            inputs.begin(), inputs.end(), [&](const PageCost& input) {
                return input.period == wide;
            }
        );
        for (int64_t bands = row ? 2 : cores + 1; bands <= cores; ++bands) {
            const int64_t some = parts_of(wide, bands), parts = cores / bands;
            if (bands > wide) {
                break;
            }
            const double down = double(parts_of(rows, parts));
            double cost = down * (some * page + batches(some));
            for (const PageCost& input : inputs) {
                double made = down * some;
                if (input.period == wide) {  // one tile row for all
                    made = some * std::ceil(down * wide / input.turn);
                } else if (input.period == 1) {  // one tile column for all
                    made = std::ceil(down * wide / std::max<double>(input.turn, wide));
                }
                const double fetched = input.near ? std::max(made / 8, 1.0) : made;
                cost += made * input.each + fetched * input.reads * 0.35;
            }
            if (cost < 0.9 * best) {
                best = cost / 0.9;
                band = some;
            }
        }
        return band;
    }

    // Whether a batch holds a row of `width` whole tiles, its halves whole ones too,
    // where a page of each input and output takes `bytes`.
    inline bool halves_together(int64_t width, int64_t bytes) {
        const int64_t tiles = width / 32;
        return width % 64 == 0 && tiles <= kMostBatch && tiles * bytes <= kBatchBytes;
    }

    // An input whose elements are those of `to` in their order, but in tiles where `to`
    // has rows or the other way round, laid as `to` by blocks: quicker than composed.
    inline View laid_as(
        const Store& to,
        const View& input,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const Store& from = input.store;
        if (
            from.tiles == to.tiles || from.count() != to.count() || !in_order(input) ||
            pages_of(to) < 2
        ) {
            return input;
        }
        // a block is a line of tiles on one core; composing gives each page its own
        const bool wide = to.width() > 512 || to.height() < 32;
        if (to.tiles && wide && pages_of(to) <= card.cores) {
            return input;
        }
        // dense rows are the same elements in any shape
        const std::vector<int64_t>& shape = (from.tiles ? from : to).shape;
        View source = View::whole({from.address, from.type, from.tiles, shape});
        View made = View::whole({0, from.type, to.tiles, shape});
        made.store.address = scratch_of(made.store, card);
        plan_move(shape, source, made, card, commands);
        made.store.shape = to.shape;
        return {made.store, input.sizes, input.strides, 0};
    }

    // An input whose page is composed of more source pages than a core holds (a dense
    // matrix turned): laid in order first, by blocks. A dim it repeats stays one.
    inline View turned_as(
        const View& place,
        const View& input,
        const std::vector<int64_t>& sizes,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const PageCost cost = cost_of(spread(input, sizes), place);
        const double bytes = double(kPageItems << item_shift(input.store.type));
        if (cost.reads * bytes < 0.5 * kArenaLeast) {
            return input;
        }
        View source = input;
        for (size_t i = 0; i < source.sizes.size(); ++i) {
            source.sizes[i] = source.strides[i] == 0 ? 1 : source.sizes[i];
        }
        View made = (
            View::whole({0, input.store.type, place.store.tiles, source.sizes})
        );
        if (pages_of(made.store) <= 1) {
            return input;
        }
        made.store.address = scratch_of(made.store, card);
        plan_move(source.sizes, source, made, card, commands);
        return made;
    }

    // outputs[k] = program(inputs), an input's size of 1 broadcast. `first`: where this
    // card's part begins in the whole output, for index leaves (empty: 0).
    inline void plan_map(
        const Program& program,
        const std::vector<View>& inputs,
        const std::vector<View>& outputs,
        const std::vector<int64_t>& first,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const std::vector<int64_t>& sizes = outputs.at(0).sizes;
        // the pages it makes are the first output's own, where that is a whole storage
        View place = outputs[0];
        const bool placed = std::any_of(
            program.steps.begin(), program.steps.end(), [](const Step& step) {
                return step.op == Op::index;
            }
        );
        if (placed || !in_order(place)) {
            place.store.shape = sizes;
            place = View::whole(place.store);
        }
        if (!draws_on(program, place.store, sizes)) {
            place.store.shape = sizes;
            place.store.tiles = true;
            place = View::whole(place.store);
        }
        if (place.store.count() == 0) {
            return;
        }
        // the halves of a row turned: a row's pages lie side by side, in one batch
        const bool halves = std::any_of(
            program.steps.begin(), program.steps.end(), [](const Step& step) {
                return (
                    step.op == Op::neg_first || (step.op == Op::input && step.b != 0)
                );
            }
        );
        if (
            halves &&
            (
                !place.store.tiles || !in_order(place) ||
                place.store.width() % sizes.back()
            )
        ) {
            place.store.shape = sizes;
            place.store.tiles = true;
            place = View::whole(place.store);
        }
        const uint32_t row = halves ? sizes.back() / 32 : 1;
        const Store to = place.store;
        std::vector<View> laid;
        for (const View& input : inputs) {
            laid.push_back(
                turned_as(
                    place, laid_as(to, input, card, commands), sizes, card, commands
                )
            );
        }
        Command command;
        std::vector<MapOutput> writes;
        std::vector<std::pair<View, View>> after;  // values to move where they belong
        std::vector<uint8_t> in_types, out_types;
        for (const View& input : inputs) {
            in_types.push_back(input.store.type);
        }
        for (const View& output : outputs) {
            out_types.push_back(output.store.type);
        }
        const Lowering lowered(program, to, sizes, first, in_types, out_types);
        uint32_t page_bytes = 0;
        for (size_t k = 0; k < outputs.size(); ++k) {
            const uint8_t type = out_types[k];
            const int64_t page = pages_from(outputs[k], place, true);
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
                part.address = scratch_of(part, card);
                write.address = part.address;
                write.first = 0;
                View made = place;
                made.store = part;
                after.push_back({made, outputs[k]});
            }
            writes.push_back(write);
            page_bytes += kPageItems << item_shift(type);
        }
        const size_t fixed = (
            sizeof(MapHead) + writes.size() * sizeof(MapOutput) +
            lowered.scalars.size() * 4 + lowered.steps.size() * sizeof(MapStep)
        );
        const Side side = side_of(to);
        uint32_t band = 0;
        if (!halves && to.tiles && side.pages > card.cores) {
            std::vector<PageCost> costs;
            for (const View& input : laid) {
                costs.push_back(cost_of(spread(input, sizes), place));
            }
            band = band_of(costs, side, card.cores);
        }
        Feed feed(sizes, laid, place, fixed, card, commands, band);
        // Few pages a batch where a core has few, so that it writes the first while
        // it still reads; and where a step is long, so that compute starts sooner.
        // Not with many pages a core: a core whose writes are served slowly falls
        // behind with fewer of them under way.
        const bool slow = std::any_of(
            lowered.steps.begin(), lowered.steps.end(), [](const MapStep& step) {
                return long_step(step.code);
            }
        );
        const bool few = side.pages <= int64_t{slow ? 64 : 12} * card.cores;
        append_program(
            command,
            to,
            feed,
            writes,
            lowered,
            kBatchBytes,
            page_bytes,
            band,
            0,
            few ? kFewBatch : kMostBatch,
            row
        );
        command.kernel = Kernel::map;
        const uint32_t bands = band == 0 ? 1 : parts_of(side.wide, band);
        const uint32_t each = band == 0 ? side.pages / row : side.pages / side.wide;
        command.cores = bands * std::min(card.cores / bands, each);
        MapHead head;
        std::memcpy(&head, command.block.data(), sizeof(head));
        command.room = batches_of(head, feed.reads, page_bytes);
        command.anywhere = true;
        commands.push_back(std::move(command));
        for (const auto& [part, output] : after) {
            plan_move(sizes, part, output, card, commands);
        }
    }

}  // namespace nn::plan
