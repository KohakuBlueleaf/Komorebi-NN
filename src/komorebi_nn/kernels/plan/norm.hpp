// Plans softmax, a normalisation and its gradient: reductions of programs, then maps of
// their results.
#pragma once

#include "group_norm.hpp"
#include "reduce.hpp"
#include "row_grad.hpp"
#include "row_norm.hpp"

namespace nn::plan {

    // A program written step by step with its registers.
    struct Steps {
        Program program;
        std::vector<View> inputs;

        void read(uint8_t dst, const View& input) {
            const uint8_t number = inputs.size();
            inputs.push_back(input);
            program.steps.push_back({Op::input, false, dst, number});
        }

        void step(Op op, uint8_t dst, uint8_t a, uint8_t b = 0) {
            program.steps.push_back({op, false, dst, a, b});
        }

        uint8_t scalar(double value) {
            program.scalars.push_back(value);
            return kScalarBit | (program.scalars.size() - 1);
        }

        // dst = dst op input, by way of the register `by`.
        void with(Op op, uint8_t dst, const View* input, uint8_t by) {
            if (input != nullptr) {
                read(by, *input);
                step(op, dst, dst, by);
            }
        }

        const Program& give(uint8_t output) {
            program.outputs = {output};
            program.integer = {false};
            return program;
        }
    };

    // fp32 values between two commands, over `sizes` with those in `dims` 1, laid out
    // as `like`.
    inline View between(
        std::vector<int64_t> sizes, uint32_t dims, const View& like, const Card& card
    ) {
        for (size_t i = 0; i < sizes.size(); ++i) {
            sizes[i] = dims >> i & 1 ? 1 : sizes[i];
        }
        Store store{0, kFp32, like.store.tiles, sizes};
        store.address = scratch_of(store, card);
        return View::whole(store);
    }

    // out = exp(x) / sum of exp(x) along `dim`, or its logarithm.
    inline void plan_softmax(
        const View& x,
        size_t dim,
        bool log,
        const View& out,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const uint32_t dims = 1u << dim;
        const View most = between(x.sizes, dims, out, card);
        const View sum = between(x.sizes, dims, out, card);
        const View over = between(x.sizes, dims, out, card);
        Steps all;
        all.read(0, x);
        plan_reduce(
            {ReduceOp::max, dims}, all.give(0), {x}, x.sizes, {most}, card, commands
        );
        Steps terms;
        terms.read(0, x);
        terms.with(Op::sub, 0, &most, 1);
        Steps last = terms;
        terms.step(Op::exp, 0, 0);
        plan_reduce(
            {ReduceOp::sum, dims},
            terms.give(0),
            terms.inputs,
            x.sizes,
            {sum},
            card,
            commands
        );
        Steps total;  // the sum's logarithm or reciprocal
        total.read(0, sum);
        total.step(log ? Op::log : Op::recip, 0, 0);
        plan_map(total.give(0), total.inputs, {over}, {}, card, commands);
        if (log) {
            last.with(Op::sub, 0, &over, 1);
        } else {
            last.step(Op::exp, 0, 0);
            last.with(Op::mul, 0, &over, 1);
        }
        plan_map(last.give(0), last.inputs, {out}, {}, card, commands);
    }

    // y = (x - mean) rstd weight + bias over `dims`, rstd = 1 / sqrt(var + eps); null:
    // no weight, no bias, a mean of 0.
    inline void plan_normalize(
        const View& x,
        const View* weight,
        const View* bias,
        uint32_t dims,
        double eps,
        const View& y,
        const View* mean,
        const View& rstd,
        const Card& card,
        std::vector<Command>& commands
    ) {
        if (
            dims == 1u << (x.sizes.size() - 1) &&
            plan_rows(x, weight, bias, eps, y, mean, rstd, card, commands)
        ) {
            return;
        }
        if (plan_groups(x, weight, bias, dims, eps, y, mean, rstd, card, commands)) {
            return;
        }
        const View var = between(x.sizes, dims, rstd, card);
        Steps values;
        values.read(0, x);
        std::vector<View> results{var};
        if (mean != nullptr) {
            results.push_back(*mean);
        } else {
            values.step(Op::mul, 0, 0, 0);
        }
        plan_reduce(
            {mean != nullptr ? ReduceOp::var : ReduceOp::mean, dims},
            values.give(0),
            values.inputs,
            x.sizes,
            results,
            card,
            commands
        );
        // y = x times + plus of the factors' sizes, where they are few; else of the
        // statistics' alone, the weight and the bias after
        std::vector<int64_t> sizes = var.sizes;
        int64_t factors = 1;
        for (size_t i = 0; i < sizes.size(); ++i) {
            for (const View* affine : {weight, bias}) {
                sizes[i] = affine ? std::max(sizes[i], affine->sizes[i]) : sizes[i];
            }
            factors *= sizes[i];
        }
        const bool few = factors * 8 <=
            View::whole({0, 0, false, x.sizes}).store.count();
        if (!few) {
            sizes = var.sizes;
        }
        const View times = few ? between(sizes, 0, rstd, card) : rstd;
        const View plus = between(sizes, 0, rstd, card);
        const auto root = [&](Steps& steps) {
            steps.read(0, var);
            steps.step(Op::add, 0, 0, steps.scalar(eps));
            steps.step(Op::rsqrt, 0, 0);
        };
        Steps roots;
        root(roots);
        if (few) {
            roots.with(Op::mul, 0, weight, 1);
        }
        roots.program.outputs = {0};
        std::vector<View> made{times};
        const View* shift = few ? bias : nullptr;
        if (mean != nullptr) {
            roots.read(1, *mean);
            roots.step(Op::mul, 1, 1, 0);
            if (shift != nullptr) {
                roots.read(2, *shift);
                roots.step(Op::sub, 1, 2, 1);
            } else {
                roots.step(Op::neg, 1, 1);
            }
            made.push_back(plus);
            shift = &plus;
            roots.program.outputs.push_back(1);
        }
        roots.program.integer.assign(made.size(), false);
        plan_map(roots.program, roots.inputs, made, {}, card, commands);
        Steps scaled;
        scaled.read(0, x);
        scaled.with(Op::mul, 0, &times, 1);
        scaled.with(Op::add, 0, shift, 1);
        if (!few) {
            scaled.with(Op::mul, 0, weight, 1);
            scaled.with(Op::add, 0, bias, 1);
        }
        plan_map(scaled.give(0), scaled.inputs, {y}, {}, card, commands);
        if (few) {
            Steps alone;
            root(alone);
            plan_map(alone.give(0), alone.inputs, {rstd}, {}, card, commands);
        }
    }

    // With n = (x - mean) rstd and g = grad weight: dx = rstd (g - mean of g - n mean
    // of g n) over `dims`; dweight and dbias, grad n and grad summed to their sizes.
    inline void plan_normalize_backward(
        const View& grad,
        const View& x,
        const View* mean,
        const View& rstd,
        const View* weight,
        uint32_t dims,
        const View* dx,
        const View* dweight,
        const View* dbias,
        const Card& card,
        std::vector<Command>& commands
    ) {
        if (
            dims == 1u << (x.sizes.size() - 1) &&
            plan_row_gradients(
                grad, x, mean, rstd, weight, dx, dweight, dbias, card, commands
            )
        ) {
            return;
        }
        Steps normal;  // n in register 0
        normal.read(0, x);
        normal.with(Op::sub, 0, mean, 1);
        normal.with(Op::mul, 0, &rstd, 1);
        const auto fold = [&](
            ReduceOp op, uint32_t over, Steps& steps, const View& to
        ) {
            plan_reduce(
                {op, over}, steps.give(0), steps.inputs, x.sizes, {to}, card, commands
            );
        };
        const auto summed = [&](const View& to) {
            uint32_t over = 0;
            for (size_t i = 0; i < x.sizes.size(); ++i) {
                over |= to.sizes[i] != x.sizes[i] ? 1u << i : 0;
            }
            return over;
        };
        if (dweight != nullptr) {
            Steps terms = normal;
            terms.with(Op::mul, 0, &grad, 1);
            fold(ReduceOp::sum, summed(*dweight), terms, *dweight);
        }
        if (dbias != nullptr) {
            Steps terms;
            terms.read(0, grad);
            fold(ReduceOp::sum, summed(*dbias), terms, *dbias);
        }
        if (dx == nullptr) {
            return;
        }
        Steps products = normal;
        products.with(Op::mul, 0, &grad, 1);
        products.with(Op::mul, 0, weight, 1);
        const View along = between(x.sizes, dims, rstd, card);
        fold(ReduceOp::mean, dims, products, along);
        Steps rest;
        rest.read(0, grad);
        rest.with(Op::mul, 0, weight, 1);
        Steps parts = rest;
        if (mean != nullptr) {
            const View level = between(x.sizes, dims, rstd, card);
            fold(ReduceOp::mean, dims, rest, level);
            parts.with(Op::sub, 0, &level, 1);
        }
        parts.read(1, x);
        parts.with(Op::sub, 1, mean, 2);
        parts.read(2, rstd);
        parts.step(Op::mul, 1, 1, 2);
        parts.with(Op::mul, 1, &along, 3);
        parts.step(Op::sub, 0, 0, 1);
        parts.step(Op::mul, 0, 0, 2);
        plan_map(parts.give(0), parts.inputs, {*dx}, {}, card, commands);
    }

}  // namespace nn::plan
