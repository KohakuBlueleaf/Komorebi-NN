// The steps a map's math runs, one byte each: the bridge's operations with the kind of
// their operands settled (f: fp32, i: 32-bit integer).
#pragma once

#include <stdint.h>

namespace nn {

    enum Code : uint8_t {
        // leaves: input a; the element's place in its page (dense rows: in the
        // storage), and a tile's row, column and matrix, as an i
        kInput,
        kItem,
        kRow,
        kColumn,
        kMatrix,
        // a random number of the element's own: a word, uniform, normal (c: a register
        // of
        // its own); a: the number of the draw's first scalar (DrawScalar)
        kDrawBits,
        kDrawUniform,
        kDrawNormal,
        // an i, 1 where a uniform draw a is below a number: its bound is scalar b
        kDrawBelow,
        // the bits of a; a as the packer takes a bf16: rounded to nearest even, or one
        // already
        kCopy,
        kRound16,
        kHalf16,
        // f
        kAddF,
        kSubF,
        kMulF,
        kMinF,
        kMaxF,
        kRemF,
        kFmodF,
        kNegF,
        kAbsF,
        kSignF,
        kEqF,
        kNeF,
        kLtF,
        kLeF,
        // i
        kAddI,
        kSubI,
        kMulI,
        kMinI,
        kMaxI,
        kRemI,
        kFmodI,
        kNegI,
        kAbsI,
        kSignI,
        kEqI,
        kNeI,
        kLtI,
        kLeI,
        kWhere,
        // f, one operand after the first three
        kDiv,
        kPow,
        kAtan2,
        // a gradient and a value: a times silu's or gelu's derivative at b, to
        // a bf16's accuracy
        kSiluGradShort,
        kGeluGradShort,
        kGeluTanhGradShort,
        kSqrt,
        kRsqrt,
        kRecip,
        kExp,
        kExp2,
        kExpm1,
        kLog,
        kLog2,
        kLog10,
        kLog1p,
        kSin,
        kCos,
        kTan,
        kAsin,
        kAcos,
        kAtan,
        kSinh,
        kCosh,
        kTanh,
        kAsinh,
        kAcosh,
        kAtanh,
        kErf,
        kErfc,
        kErfinv,
        kLgamma,
        kDigamma,
        kFloor,
        kCeil,
        kTrunc,
        kRound,
        // these to a bf16's accuracy
        kSiluShort,
        kGeluShort,
        kGeluTanhShort,
        // c f(b x), b a number: of the last two what the exponential takes, 1 / log 2
        // times the factor, less than 0 for sigmoid
        kTanhShort,
        kSigmoidShort,
        kExpShort,
        // i
        kIdiv,
        kAnd,
        kOr,
        kXor,
        kShl,
        kShr,
        kGcd,
        kToF,
        kToI,
        kNotI,
        // f: a b + c, a b - c, c - a b, rounded once
        kMulAdd,
        kMulSub,
        kSubMul,
        // f: each pair of columns (re, im) of a tile, to (-im, re)
        kTurnPairs,
        // f: a times a number where its draw, of shared words, is below another, else
        // 0; b: the draw's first scalar, c: that of the bound and the number
        kDropout,
        kCodes
    };

    // The steps that take a factor of the value and one of the result.
    constexpr bool scaled_step(uint8_t code) {
        return code >= kTanhShort && code <= kExpShort;
    }

    constexpr uint8_t kScalarBit = 0x80;  // an operand from here on is a scalar's number

    // The bound of `draw < limit`: what is added to a word's upper 24 bits, the sum
    // below 0 where the draw is below the limit.
    inline uint32_t bound_of(double limit) {
        const double all = 1 << 24, scaled = limit * all;
        const double most = scaled > all ? all : scaled > 0 ? scaled : 0;
        const int32_t whole = static_cast<int32_t>(most);
        return static_cast<uint32_t>(-(whole + (whole < most)));
    }

    // One step on the registers dst, a, b, c.
    // Halves of a row turned, `n` pages each: kInput's b is n where it takes the other
    // half's page, kNegF's c where it is only of the first halves; else 0.
    struct MapStep {
        uint8_t code, dst, a, b, c;
        uint8_t halves;  // 1: a short step, a sign change, a product writes the bf16
    };

    // A draw's scalars. An element's number within the draw is kFirst, its row times
    // kRowStep, its column times kColumnStep and what its matrix adds: for each of
    // kOuter sizes from the finest a (size, step). Dense rows: the element's place for
    // a column. kWordsShared: as Draw::shares in the bridge's expr.hpp.
    enum DrawScalar : uint8_t {
        kCounterLow,  // the first counter's words, each with its key's word added
        kCounterHigh,
        kKeyLow,
        kKeyHigh,
        kHalves,
        kWordsShared,
        kFirst,
        kRowStep,
        kColumnStep,
        kOuter,
        kDrawScalars
    };

    // The steps a reduction's program may have (reduce/compute.hpp): a program with
    // others is a map before it.
    constexpr bool basic_step(uint8_t code) {
        return (
            (code >= kCopy && code <= kMaxF) || code == kNegF || code == kAbsF ||
            (code >= kEqF && code <= kMaxI) || code == kAbsI ||
            (code >= kEqI && code <= kDiv) || (code >= kSqrt && code <= kExp) ||
            code == kLog || code == kAnd || code == kOr ||
            (code >= kToF && code <= kSubMul) || scaled_step(code)
        );
    }

    // The steps whose code is not always in a core's memory (functions.hpp): functions
    // that hardly a model or a training step calls, counted over some twenty of them.
    constexpr bool rare_step(uint8_t code) {
        return (
            code == kDrawNormal || code == kRemF || code == kFmodF || code == kRemI ||
            code == kFmodI || code == kPow || code == kAtan2 || code == kExp2 ||
            (code >= kLog2 && code <= kLog1p) || (code >= kTan && code <= kCosh) ||
            (code >= kAsinh && code <= kErf) || (code >= kErfinv && code <= kRound) ||
            code == kIdiv || (code >= kShl && code <= kGcd)
        );
    }

    // Those of them in an overlay of their own (special.hpp): a program has steps of
    // one of the two overlays.
    constexpr bool special_step(uint8_t code) {
        return code >= kErfinv && code <= kDigamma;
    }

    // The steps that keep a value of their own in register c.
    constexpr bool needs_spare(uint8_t code) {
        return (
            code == kDrawNormal || code == kErf || code == kErfc || code == kErfinv ||
            code == kLgamma || code == kDigamma || code == kPow || code == kAsinh ||
            code == kAcosh || code == kAtanh || code == kIdiv || code == kGcd ||
            code == kGeluShort || code == kGeluGradShort
        );
    }

}  // namespace nn
