// Plans softmax, a normalisation and its gradient: reductions of programs, then maps of
// their results.
#pragma once

#include "group_grad.hpp"
#include "group_norm.hpp"
#include "reduce.hpp"
#include "row_grad.hpp"
#include "row_norm.hpp"

namespace nn::plan {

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
        if (
            dim + 1 == x.sizes.size() && plan_softmax_rows(x, log, out, card, commands)
        ) {
            return;
        }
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

    // The gradient of plan_softmax's x from g, that of its result y: y (g - sum(g y)),
    // of a logarithm g - exp(y) sum(g).
    inline void plan_softmax_backward(
        const View& g,
        const View& y,
        size_t dim,
        bool log,
        const View& dx,
        const Card& card,
        std::vector<Command>& commands
    ) {
        if (
            dim + 1 == y.sizes.size() &&
            plan_softmax_grad_rows(g, y, log, dx, card, commands)
        ) {
            return;
        }
        const uint32_t dims = 1u << dim;
        const View sum = between(y.sizes, dims, dx, card);
        Steps terms;
        terms.read(0, g);
        if (!log) {
            terms.with(Op::mul, 0, &y, 1);
        }
        plan_reduce(
            {ReduceOp::sum, dims},
            terms.give(0),
            terms.inputs,
            y.sizes,
            {sum},
            card,
            commands
        );
        Steps last;
        if (log) {
            last.read(0, y);
            last.step(Op::exp, 0, 0);
            last.with(Op::mul, 0, &sum, 1);
            last.read(1, g);
            last.step(Op::sub, 0, 1, 0);
        } else {
            last.read(0, g);
            last.with(Op::sub, 0, &sum, 1);
            last.with(Op::mul, 0, &y, 1);
        }
        plan_map(last.give(0), last.inputs, {dx}, {}, card, commands);
    }

    // The steps of a tail on register 0, to a bf16's accuracy for `half`, as the map
    // of an activation alone has them.
    inline void add_tail(Steps& steps, Tail tail, bool half) {
        switch (tail) {
            case Tail::None:
                break;
            case Tail::Relu:
                steps.step(Op::max, 0, 0, steps.scalar(0));
                break;
            case Tail::Silu:
                if (half) {
                    steps.step(Op::silu_short, 0, 0);
                } else {  // y / (exp(-y) + 1)
                    steps.step(Op::neg, 1, 0);
                    steps.step(Op::exp, 1, 1);
                    steps.step(Op::add, 1, 1, steps.scalar(1));
                    steps.step(Op::div, 0, 0, 1);
                }
                break;
            case Tail::Gelu:
                if (half) {
                    steps.step(Op::gelu_short, 0, 0);
                } else {  // y erfc(-y / sqrt(2)) / 2
                    steps.step(Op::mul, 1, 0, steps.scalar(-0.70710678118654752));
                    steps.step(Op::erfc, 1, 1);
                    steps.step(Op::mul, 0, 0, 1);
                    steps.step(Op::mul, 0, 0, steps.scalar(0.5));
                }
                break;
        }
    }

    // y = (x - mean) rstd weight + bias over `dims`, rstd = 1 / sqrt(var + eps); null:
    // no weight, no bias, a statistic that nobody wants. Not `centred`: a mean of 0.
    // `tail`: y is that of it.
    inline void plan_normalize(
        const View& x,
        const View* weight,
        const View* bias,
        uint32_t dims,
        bool centred,
        double eps,
        const View& y,
        const View* mean,
        const View* rstd,
        Tail tail,
        bool ones,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const bool half = y.store.type == kBf16;
        const Tail within = (
            half && (tail == Tail::Silu || tail == Tail::Gelu) ? tail : Tail::None
        );
        const bool rows = (
            dims == 1u << (x.sizes.size() - 1) &&
            plan_rows(
                x, weight, bias, ones, centred, eps, y, mean, rstd, card, commands
            )
        );
        const bool wanted = rstd != nullptr;
        View own_rstd, own_mean;  // the other ways need both
        if (!rows && !wanted) {
            own_rstd = between(x.sizes, dims, View{}, card);
            rstd = &own_rstd;
        }
        if (!rows && centred && mean == nullptr) {
            own_mean = between(x.sizes, dims, View{}, card);
            mean = &own_mean;
        }
        if (
            rows ||
            (
                !ones && y.store.type == x.store.type &&
                plan_groups(
                    x, weight, bias, dims, eps, &y, mean, *rstd, within, card, commands
                )
            )
        ) {
            if (tail != (rows ? Tail::None : within)) {
                Steps last;
                last.read(0, y);
                add_tail(last, tail, half);
                plan_map(last.give(0), last.inputs, {y}, {}, card, commands);
            }
            return;
        }
        View whole;  // the weight, 1 and what is given
        if (weight != nullptr && ones) {
            whole = between(weight->sizes, 0, *rstd, card);
            Steps sum;
            sum.read(0, *weight);
            sum.step(Op::add, 0, 0, sum.scalar(1));
            plan_map(sum.give(0), sum.inputs, {whole}, {}, card, commands);
            weight = &whole;
        }
        const View var = between(x.sizes, dims, *rstd, card);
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
        const View times = few ? between(sizes, 0, *rstd, card) : *rstd;
        const View plus = between(sizes, 0, *rstd, card);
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
        add_tail(scaled, tail, half);
        plan_map(scaled.give(0), scaled.inputs, {y}, {}, card, commands);
        if (few && wanted) {
            Steps alone;
            root(alone);
            plan_map(alone.give(0), alone.inputs, {*rstd}, {}, card, commands);
        }
    }

    // The mean and the variance of x over `dims`.
    inline void plan_statistics(
        const View& x,
        uint32_t dims,
        const View& mean,
        const View& var,
        const Card& card,
        std::vector<Command>& commands
    ) {
        if (plan_groups(
            x,
            nullptr,
            nullptr,
            dims,
            0,
            nullptr,
            &mean,
            var,
            Tail::None,
            card,
            commands
        )) {
            return;
        }
        Steps values;
        values.read(0, x);
        plan_reduce(
            {ReduceOp::var, dims},
            values.give(0),
            values.inputs,
            x.sizes,
            {var, mean},
            card,
            commands
        );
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
        if (plan_group_gradients(
            grad, x, mean, rstd, weight, dims, dx, dweight, dbias, card, commands
        )) {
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
