// Plans a scatter: the index and the source in dense rows, the target in windows of
// pages where its layout has an update's elements side by side, else in rows of its
// own.
#pragma once

#include <algorithm>
#include <tuple>

#include "../scatter/scatter.h"
#include "move.hpp"

namespace nn::plan {

    // The first element of a view that is dense rows in order; -1: it is not.
    inline int64_t dense_from(const View& view) {
        int64_t step = 1;
        for (size_t i = view.sizes.size(); i-- > 0;) {
            if (view.sizes[i] != 1 && view.strides[i] != step) {
                return -1;
            }
            step *= view.sizes[i];
        }
        return view.store.tiles ? -1 : view.offset;
    }

    // The view with dimension `dim` after the others.
    inline View last_of(View view, size_t dim) {
        for (size_t i = dim; i + 1 < view.sizes.size(); ++i) {
            std::swap(view.sizes[i], view.sizes[i + 1]);
            std::swap(view.strides[i], view.strides[i + 1]);
        }
        return view;
    }

    // The view's elements in dense rows, in order: where they lie so already, there.
    inline std::pair<uint32_t, uint32_t> in_rows(
        const View& view, const Card& card, std::vector<Command>& commands
    ) {
        const int64_t first = dense_from(view);
        refuse_far(view, view.sizes, "source");
        if (first >= 0) {
            return {view.store.address, uint32_t(first)};
        }
        Store rows{0, view.store.type, false, view.sizes};
        rows.address = scratch_of(rows, card);
        plan_move(view.sizes, view, View::whole(rows), card, commands);
        return {rows.address, 0};
    }

    // Where a kernel writes `to` as dense rows from a page's start: there, or in rows
    // of their own that `after` takes with where they go.
    inline uint32_t made_in_rows(
        const View& to, const Card& card, std::vector<std::pair<View, View>>& after
    ) {
        if (dense_from(to) == 0) {
            return to.store.address;
        }
        Store rows{0, to.store.type, false, to.sizes};
        rows.address = scratch_of(rows, card);
        after.push_back({View::whole(rows), to});
        return rows.address;
    }

    // target[.., index[.., i, ..], ..] op= source[.., i, ..] along `dim`; the index has
    // the target's rank, its other sizes the target's or 1.
    inline void plan_scatter(
        ScatterOp op,
        const Store& target,
        size_t dim,
        const View& index,
        const View& source,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const size_t rank = target.shape.size();
        int64_t before = 1, after = 1, broad_before = 1, broad_after = 1;
        for (size_t i = 0; i < rank; ++i) {
            if (i != dim) {
                (i < dim ? before : after) *= target.shape[i];
                (i < dim ? broad_before : broad_after) *= index.sizes[i];
            }
        }
        const int64_t size = target.shape[dim], per = index.sizes[dim];
        if (before * after * size == 0 || per == 0) {
            return;
        }
        View by = index;
        for (size_t i = 0; i < rank; ++i) {
            by.strides[i] = index.sizes[i] == 1 ? 0 : index.strides[i];
        }
        const bool rows = after > 1 && broad_after == 1;  // whole rows by one index
        const bool within = target.tiles && !rows;
        // in tiles: columns of the last dim, or rows of the one before it
        const bool lies = (
            rows || after == 1
                ? !target.tiles || (rows ? dim + 2 == rank : dim + 1 == rank)
                : false
        );
        if (!lies) {
            // `dim` last where each element has an index of its own
            std::vector<size_t> order;
            for (size_t i = 0; i < rank; ++i) {
                if (rows || after == 1 || i != dim) {
                    order.push_back(i);
                }
            }
            if (order.size() < rank) {
                order.push_back(dim);
            }
            const auto turned = [&](const View& view) {
                View out = view;
                for (size_t i = 0; i < rank; ++i) {
                    out.sizes[i] = view.sizes[order[i]];
                    out.strides[i] = view.strides[order[i]];
                }
                return out;
            };
            const View all = turned(View::whole(target));
            Store made{0, target.type, false, all.sizes};
            made.address = scratch_of(made, card);
            const View whole = View::whole(made);
            const size_t along = (
                std::find(order.begin(), order.end(), dim) - order.begin()
            );
            plan_move(all.sizes, all, whole, card, commands);
            plan_scatter(op, made, along, turned(by), turned(source), card, commands);
            plan_move(all.sizes, whole, all, card, commands);
            return;
        }
        Scatter call{};
        call.shared = broad_before == 1;
        for (size_t i = 0; i < dim && !call.shared; ++i) {
            by.sizes[i] = target.shape[i];  // an index a line, where some share one too
        }
        call.constant = !rows;
        for (size_t i = 0; i < rank; ++i) {
            call.constant = (
                call.constant && (source.sizes[i] == 1 || source.strides[i] == 0)
            );
        }
        View from = source;
        if (call.constant) {
            from.sizes.assign(rank, 1);
        }
        std::tie(call.index, call.index_first) = in_rows(by, card, commands);
        std::tie(call.source, call.source_first) = in_rows(from, card, commands);
        const Side side = side_of(target);
        call.target = target.address;
        call.type = target.type;
        call.op = op;
        call.tiles = target.tiles;
        call.within = within;
        call.lines = before;
        call.per = per;
        call.size = size;
        call.run = rows ? after : 1;
        call.height = target.height();
        const uint32_t share = (
            std::clamp<uint32_t>(
                (side.pages + card.cores - 1) / card.cores, 1, kWindowPages
            )
        );
        if (target.tiles) {
            const uint32_t high = side.pages / side.wide;
            call.wide = side.wide;
            call.columns = std::min(share, side.wide);
            call.rows = call.columns < side.wide ? 1 : share / side.wide;
            call.windows = (
                (high + call.rows - 1) / call.rows *
                ((side.wide + call.columns - 1) / call.columns)
            );
        } else {
            call.wide = call.columns = share;
            call.rows = 1;
            call.windows = (side.pages + share - 1) / share;
        }
        Command command;
        command.kernel = Kernel::scatter;
        command.cores = std::min(card.cores, call.windows);
        command.reads = {call.index, call.source, call.target};
        command.writes = {call.target};
        command.block = bytes_of(call);
        command.indexed = true;
        commands.push_back(std::move(command));
    }

}  // namespace nn::plan
