// The operation of a map: a small expression over the elements of its inputs, built
// with ordinary operators and handed to a device as steps on registers.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "bridge/tensor.hpp"

namespace knn {

    // f: an fp32 value. i: a 32-bit integer, two's complement, wrapping. An input is an
    // f or an i by its dtype; only to_f, to_i, bits_f and bits_i go between them.
    enum class Kind : uint8_t { f, i };

    // bits: a random word, an i. uniform: (word >> 8) 2^-24, in [0, 1). normal: of mean
    // 0 and deviation 1.
    enum class RandomKind : uint8_t { bits, uniform, normal };

    enum class Op : uint8_t {
        // Leaves: element of input a; the coordinate of the element along dim a of the
        // whole output (an i, the same whichever card holds the element).
        input,
        index,
        // Leaves: draw a of the program at the element's place, one for each kind.
        draw_bits,
        draw_uniform,
        draw_normal,
        // f or i. rem has the divisor's sign, fmod the dividend's. min and max give NaN
        // when an operand is NaN. sign(NaN) is NaN.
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
        // f or i operands, an i result of 0 or 1. NaN is unequal to everything.
        eq,
        ne,
        lt,
        le,
        // a (an i) not 0: b, else c.
        where,
        // f.
        div,
        pow,
        atan2,
        // a gradient and a value: a times silu's or gelu's derivative at b, to a
        // bf16's accuracy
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
        round,  // half to even
        // To a bf16's accuracy, 2^-11 relative; silu (and its gradient) below -87,
        // -inf too, give what they are there, under 2e-36.
        silu_short,
        gelu_short,
        gelu_tanh_short,
        tanh_short,  // these three 2^-12
        sigmoid_short,
        exp_short,
        // i. idiv drops the fraction; shr keeps the sign; gcd is not negative.
        idiv,
        bit_and,
        bit_or,
        bit_xor,
        shl,
        shr,
        gcd,
        // Between the kinds. to_i drops the fraction, saturates, and takes NaN to 0;
        // bits_f and bits_i keep the 32 bits.
        to_f,
        to_i,
        bits_f,
        bits_i,
        // Each pair of columns (re, im) of the output's last dim turned a quarter,
        // to (-im, re): column 2k takes -a's column 2k+1, column 2k+1 takes a's 2k. The
        // last dim is even.
        turn_pairs,
        // -a in the first half of the output's last dim, a in the second.
        neg_first,
        count_
    };

    const char* name(Op op);
    // How many operands `op` reads (a leaf: 0).
    int arity(Op op);

    // One step on registers. An operand below kScalar is a register; from kScalar on it
    // is scalar number (operand - kScalar). input and index: `a` is the number itself;
    // of an input `b` 1: not the element's own but the one half the last dim on or
    // back.
    constexpr uint8_t kScalar = 0x80;

    struct Step {
        Op op;
        Kind kind;  // of the operands (where: of b and c); a leaf: of its value
        uint8_t dst = 0, a = 0, b = 0, c = 0;

        bool operator==(const Step&) const = default;
    };

    constexpr int kMapInputs = 8;
    constexpr int kMapOutputs = 4;
    constexpr int kMapRegisters = 8;
    constexpr int kMapSteps = 96;
    constexpr int kMapScalars = 48;

    // Element e of the whole output, counted from the even `offset` with the last dim's
    // size rounded up to even, is word e & 1 of Threefry-2x32 (13 rounds) of counter
    // e >> 1 (low word, high word) under key `seed` (low, high). normal is Box-Muller
    // of the pair: r = sqrt(-2 log(((w0 >> 8) + 1) 2^-24)), t = 2 pi (w1 >> 8) 2^-24,
    // r cos t where e is even and r sin t where it is odd. The low word of the counter
    // does not wrap within a draw.
    //
    // shares (uniform): four elements to a counter, a word for two. Element n of the
    // whole output, the last dim's size rounded up to a multiple of 32, has the counter
    // offset / 2 + 8 (n >> 5) + (n >> 1 & 7) and its word n & 1, whose halves change
    // places where n & 16. A dropout of p keeps n where (word >> 8) 2^-24 < 1 - p.
    struct Draw {
        uint64_t seed, offset;
        // uniform: rounded down to a bf16; normal: to a bf16's accuracy
        bool halves = false;
        bool shares = false;
        Dims steps = {};      // e's along each dim of the output; the bridge's to set
    };

    // An expression as a device runs it. Two calls that differ in their scalars only
    // have equal steps and outputs, so what a device prepares for one serves the other.
    struct Program {
        std::vector<Step> steps;
        std::vector<uint8_t> outputs;  // operands, one per output
        std::vector<Kind> output_kinds;
        std::vector<double> scalars;  // each of the kind of the step that uses it
        std::vector<Draw> draws;

        // A scalar that is another at the next call: the lower or the higher half of
        // pair `pair`, whose bits go as the seed of a draw after the program's own do.
        struct Changing {
            uint8_t scalar, pair;
            bool high;
        };

        std::vector<Changing> changing;
        std::vector<uint64_t> pairs;  // each of two fp32
        int inputs = 0, registers = 0;

        // The draws, then the pairs as such.
        std::vector<Draw> drawn() const;
        // Whether an element's value is made of others' of its row, half a row away.
        bool halves() const;
    };

    class Expr;

    // A value of an expression; combine values with operators and the functions below.
    struct Value {
        Expr* expr = nullptr;
        int id = 0;
        Kind kind = Kind::f;
        bool truth = false;  // an i that is 0 or 1
    };

    class Expr {
    public:
        // The next input (its dtype gives its kind).
        Value input(DType dtype);
        // The coordinate along dim `dim` of the output, an i.
        Value index(int dim);
        // A random number for each element, of Draw's definition.
        Value draw(RandomKind kind, const Draw& how);
        // A constant for every element; an i outside the int32 range raises, naming it.
        Value scalar(double v, Kind kind = Kind::f);
        // The same of an fp32 that is another at the next call: a half of `pair`, which
        // the caller has as `of`. Two that are equal now are two all the same.
        Value changing(const void* of, uint64_t pair, bool high);

        // The value `op` gives; raises when the operands' kinds do not suit it.
        Value apply(Op op, Value a, Value b = {}, Value c = {});
        // What `v` is half the last dim on, or back: the same of its inputs' elements
        // there. Raises where it is made of places or of random numbers.
        Value swapped(Value v);

        // The outputs of a program over the values `in`. With `others`, what its
        // inputs are half the last dim on, they stand for those, and the first `half`
        // along dim `last` are found by their places.
        std::vector<Value> continued(
            const Program& program,
            std::span<const Value> in,
            std::span<const Value> others = {},
            int64_t half = 0,
            int last = 0
        );

        // Makes `v` the next output.
        void output(Value v);

        int inputs() const {
            return inputs_;
        }

        // The steps with registers given: each input is read at its first use, and a
        // register is free after the last use of its value. Where the registers do not
        // suffice, an input is read again later instead of kept. Raises past the
        // limits.
        Program lower() const;

    private:
        struct Node {
            Op op;
            Kind kind;
            bool is_scalar = false;
            int a = -1, b = -1, c = -1;  // of a changing scalar: its pair, its half
            double value = 0;
        };

        Value add(Node n);
        // lower() on so many registers, inputs read `again` or not; none: too few.
        std::optional<Program> lowered(int registers, bool again) const;

        std::vector<Node> nodes_;
        std::vector<int> outputs_;
        std::vector<Draw> draws_;
        std::vector<uint64_t> pairs_;
        std::vector<const void*> pairs_of_;
        int inputs_ = 0;
    };

#define KNN_BINARY(NAME, OP)                                        \
    inline Value NAME(Value a, Value b) {                           \
        return a.expr->apply(Op::OP, a, b);                         \
    }                                                               \
    inline Value NAME(Value a, double b) {                          \
        return a.expr->apply(Op::OP, a, a.expr->scalar(b, a.kind)); \
    }                                                               \
    inline Value NAME(double a, Value b) {                          \
        return b.expr->apply(Op::OP, b.expr->scalar(a, b.kind), b); \
    }
    KNN_BINARY(operator+, add)
    KNN_BINARY(operator-, sub)
    KNN_BINARY(operator*, mul)
    KNN_BINARY(operator/, div)
    KNN_BINARY(min, min)
    KNN_BINARY(max, max)
    KNN_BINARY(rem, rem)
    KNN_BINARY(fmod, fmod)
    KNN_BINARY(pow, pow)
    KNN_BINARY(atan2, atan2)
    KNN_BINARY(silu_grad_short, silu_grad_short)
    KNN_BINARY(gelu_grad_short, gelu_grad_short)
    KNN_BINARY(gelu_tanh_grad_short, gelu_tanh_grad_short)
    KNN_BINARY(idiv, idiv)
    KNN_BINARY(operator==, eq)
    KNN_BINARY(operator!=, ne)
    KNN_BINARY(operator<, lt)
    KNN_BINARY(operator<=, le)
    KNN_BINARY(operator&, bit_and)
    KNN_BINARY(operator|, bit_or)
    KNN_BINARY(operator^, bit_xor)
    KNN_BINARY(operator<<, shl)
    KNN_BINARY(operator>>, shr)
    KNN_BINARY(gcd, gcd)
#undef KNN_BINARY

    inline Value operator>(Value a, Value b) {
        return b < a;
    }

    inline Value operator>(Value a, double b) {
        return b < a;
    }

    inline Value operator>=(Value a, Value b) {
        return b <= a;
    }

    inline Value operator>=(Value a, double b) {
        return b <= a;
    }

#define KNN_UNARY(NAME, OP)              \
    inline Value NAME(Value a) {         \
        return a.expr->apply(Op::OP, a); \
    }
    KNN_UNARY(operator-, neg)
    KNN_UNARY(abs, abs)
    KNN_UNARY(sign, sign)
    KNN_UNARY(sqrt, sqrt)
    KNN_UNARY(rsqrt, rsqrt)
    KNN_UNARY(recip, recip)
    KNN_UNARY(exp, exp)
    KNN_UNARY(exp2, exp2)
    KNN_UNARY(expm1, expm1)
    KNN_UNARY(log, log)
    KNN_UNARY(log2, log2)
    KNN_UNARY(log10, log10)
    KNN_UNARY(log1p, log1p)
    KNN_UNARY(sin, sin)
    KNN_UNARY(cos, cos)
    KNN_UNARY(tan, tan)
    KNN_UNARY(asin, asin)
    KNN_UNARY(acos, acos)
    KNN_UNARY(atan, atan)
    KNN_UNARY(sinh, sinh)
    KNN_UNARY(cosh, cosh)
    KNN_UNARY(tanh, tanh)
    KNN_UNARY(asinh, asinh)
    KNN_UNARY(acosh, acosh)
    KNN_UNARY(atanh, atanh)
    KNN_UNARY(erf, erf)
    KNN_UNARY(erfc, erfc)
    KNN_UNARY(erfinv, erfinv)
    KNN_UNARY(lgamma, lgamma)
    KNN_UNARY(digamma, digamma)
    KNN_UNARY(floor, floor)
    KNN_UNARY(ceil, ceil)
    KNN_UNARY(trunc, trunc)
    KNN_UNARY(round, round)
    KNN_UNARY(silu_short, silu_short)
    KNN_UNARY(gelu_short, gelu_short)
    KNN_UNARY(gelu_tanh_short, gelu_tanh_short)
    KNN_UNARY(tanh_short, tanh_short)
    KNN_UNARY(sigmoid_short, sigmoid_short)
    KNN_UNARY(exp_short, exp_short)
    KNN_UNARY(bits_f, bits_f)
    KNN_UNARY(bits_i, bits_i)
    KNN_UNARY(turn_pairs, turn_pairs)
#undef KNN_UNARY

    // (-b, a) of the halves (a, b) of the output's last dim, which is even.
    inline Value turn_halves(Value v) {
        return v.expr->apply(Op::neg_first, v.expr->swapped(v));
    }

    // The value as an f or an i; itself when it is one.
    inline Value to_f(Value a) {
        return a.kind == Kind::f ? a : a.expr->apply(Op::to_f, a);
    }

    inline Value to_i(Value a) {
        return a.kind == Kind::i ? a : a.expr->apply(Op::to_i, a);
    }

    inline Value where(Value cond, Value a, Value b) {
        return cond.expr->apply(Op::where, cond, a, b);
    }

    inline Value where(Value cond, Value a, double b) {
        return where(cond, a, cond.expr->scalar(b, a.kind));
    }

    inline Value where(Value cond, double a, Value b) {
        return where(cond, cond.expr->scalar(a, b.kind), b);
    }

}  // namespace knn
