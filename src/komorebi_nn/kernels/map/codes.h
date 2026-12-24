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
        kSiluShort,  // these three to a bf16's accuracy
        kGeluShort,
        kGeluTanhShort,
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
        kCodes
    };

    constexpr uint8_t kScalarBit = 0x80;  // an operand from here on is a scalar's number

    // One step on the registers dst, a, b, c.
    struct MapStep {
        uint8_t code, dst, a, b, c;
    };

    // The steps that keep a value of their own in register c.
    constexpr bool needs_spare(uint8_t code) {
        return (
            code == kErf || code == kErfc || code == kErfinv || code == kLgamma ||
            code == kDigamma || code == kPow || code == kAsinh || code == kAcosh ||
            code == kAtanh || code == kIdiv || code == kGcd
        );
    }

}  // namespace nn
