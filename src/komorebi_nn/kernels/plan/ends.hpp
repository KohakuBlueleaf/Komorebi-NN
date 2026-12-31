// A map's program as the formula that a product ends with (contract/ends.h).
#pragma once

#include <map>
#include <optional>

#include "../contract/ends.h"
#include "contract.hpp"
#include "map.hpp"

namespace nn::plan {

    // What pack takes for a step, in cycles a tile: fitted to products that end so.
    inline uint32_t cycles_of(uint8_t code) {
        return (
            scaled_step(code)    ? 1100
            : code == kSiluShort ? 1300
            : code == kGeluShort ? 1500
            : code == kTimesGelu ? 1750
                                 : 200
        );
    }

    // `program`, of one fp32 output, on Dst's tiles; null where a product cannot end
    // with it. Its input k is sum k of a result, `turned`: the other one of a pair.
    inline std::optional<Formula> formula_of(const Program& program, bool turned) {
        size_t inputs = 0;
        for (const Step& step : program.steps) {
            inputs += step.op == Op::input;
        }
        if (inputs == 0 || inputs > 2 || program.outputs.size() != 1) {
            return std::nullopt;
        }
        const Store any{0, kFp32, true, {32, 32}};
        const std::vector<uint8_t> types(inputs, kFp32);
        const Lowering lowered(program, any, {32, 32}, {}, types, {kFp32});
        std::map<uint8_t, uint8_t> at;     // the lowering's registers: ours
        std::array<bool, 4> lost{};        // of an input that a step wrote over
        uint32_t most = inputs;
        const auto placed = [&](uint8_t r) -> uint8_t {
            if (r & kScalarBit) {
                return r;
            }
            if (at.contains(r)) {
                return at[r];
            }
            uint8_t free = inputs;
            while (std::ranges::any_of(at, [&](const auto& one) {
                return one.second == free;
            })) {
                ++free;
            }
            most = std::max<uint32_t>(most, free + 1);
            return at[r] = free;
        };
        const auto zero = [&](uint8_t r) {
            return r & kScalarBit && lowered.scalars.at(r & ~kScalarBit) << 1 == 0;
        };
        std::vector<MapStep> made;
        for (size_t i = 0; i < lowered.steps.size(); ++i) {
            MapStep step = lowered.steps[i];
            const bool last = i + 1 == lowered.steps.size();
            if (step.code == kInput) {
                const uint8_t sum = step.a ^ uint8_t(turned);
                if (step.b != 0 || sum >= inputs || lost[sum]) {
                    return std::nullopt;
                }
                at[step.dst] = sum;
                continue;
            }
            const bool relu = step.code == kMaxF && zero(step.b);
            if (!ends_step(step.code) && !relu) {
                return std::nullopt;
            }
            const uint8_t to = step.dst;
            if (last && to != lowered.from.at(0)) {
                return std::nullopt;
            }
            step.a = placed(step.a);
            // h gelu(x) of the two sums, the last of all, in h's place
            if (last && inputs == 2 && made.size() == 1 && step.code == kMulF) {
                const MapStep gelu = made[0];
                const uint8_t b = placed(step.b);
                const bool pair = (
                    (step.a == 0 && b == gelu.dst) || (b == 0 && step.a == gelu.dst)
                );
                if (gelu.code == kGeluShort && gelu.a == 1 && gelu.dst != 0 && pair) {
                    made[0] = {kTimesGelu, 0, 1, 0, 0, 0};
                    most = inputs;
                    continue;
                }
            }
            const uint8_t code = step.code;
            const bool two = !relu && code != kSiluShort && code != kGeluShort;
            const bool three = (
                scaled_step(code) || code == kGeluShort ||
                (code >= kMulAdd && code <= kSubMul)
            );
            step.b = two ? placed(step.b) : 0;
            step.c = three ? placed(step.c) : 0;
            step.halves = 0;
            step.dst = last ? 0 : placed(to);
            if (relu) {
                if (step.a != step.dst) {
                    return std::nullopt;
                }
                step.code = kReluHere;
            }
            if (step.dst < lost.size()) {
                lost[step.dst] = true;
            }
            made.push_back(step);
        }
        constexpr uint32_t kDst = kDstRegisters;
        if (made.empty() || most > kDst || lowered.scalars.size() > 100) {
            return std::nullopt;
        }
        const uint32_t spares = most - inputs, results = (kDst - spares) / inputs;
        Formula formula;
        uint32_t cycles = 0;
        for (const MapStep& step : made) {
            cycles += cycles_of(step.code);
        }
        formula.cost = std::min(up(cycles, kEndsUnit), 255u);
        formula.spares = spares;
        formula.block = bytes_of(Ends{
            uint8_t(made.size()), uint8_t(lowered.scalars.size()), {}
        });
        const auto add = [&](const void* from, size_t count) {
            const auto* first = static_cast<const uint8_t*>(from);
            formula.block.insert(formula.block.end(), first, first + count);
        };
        add(lowered.scalars.data(), lowered.scalars.size() * 4);
        for (uint32_t i = 0; i < results; ++i) {
            for (MapStep step : made) {
                for (uint8_t* const r : {&step.dst, &step.a, &step.b, &step.c}) {
                    if (!(*r & kScalarBit)) {
                        *r += *r < inputs ? i * inputs : kDst - spares - inputs;
                    }
                }
                add(&step, sizeof(step));
            }
        }
        formula.block.resize((formula.block.size() + 3) / 4 * 4);
        return formula;
    }

}  // namespace nn::plan
