// Plans a sort: runs of each line on a core each, then merges of two runs until a line
// is one; of a topk every run is cut at the elements asked for.
#pragma once

#include <algorithm>

#include "../sort/sort.h"
#include "scatter.hpp"

namespace nn::plan {

    // The first out.sizes[dim] elements of `in` along `dim` in order, and their places;
    // equal ones stay in order, NaN is the largest.
    inline void plan_sort(
        const View& in,
        size_t dim,
        bool descending,
        const View& out,
        const View& places,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const size_t rank = in.sizes.size();
        const auto last = [&](const View& view) {  // `dim` after the others
            View turned = view;
            for (size_t i = dim; i + 1 < rank; ++i) {
                std::swap(turned.sizes[i], turned.sizes[i + 1]);
                std::swap(turned.strides[i], turned.strides[i + 1]);
            }
            return turned;
        };
        const View from = last(in), to = last(out);
        const int64_t n = from.sizes.back(), keep = to.sizes.back();
        int64_t lines = 1;
        for (size_t i = 0; i + 1 < rank; ++i) {
            lines *= from.sizes[i];
        }
        if (lines == 0 || keep == 0) {
            return;
        }
        const auto paged = [](int64_t items) {
            return (items + kPageItems - 1) / kPageItems;
        };
        Sort call{};
        call.type = in.store.type;
        call.descending = descending;
        call.lines = lines;
        call.n = n;
        call.keep = keep;
        std::tie(call.source, call.first) = in_rows(from, card, commands);
        const int64_t share = paged((lines * n + card.cores - 1) / card.cores);
        call.span = std::clamp<int64_t>(share * kPageItems, kPageItems, kRunItems);
        call.span = n <= kPageItems ? kPageItems : call.span;
        // several short lines in a page where there are more lines than cores want
        call.group = 1;
        const bool one = n <= call.span;
        while (
            one && 2 * call.group * keep <= kPageItems &&
            2 * call.group * n <= kRunItems && lines / call.group > 4 * card.cores
        ) {
            call.group *= 2;
        }
        int64_t runs = paged(n) <= call.span / kPageItems ? 1 : (n - 1) / call.span + 1;
        const auto pages_kept = [&] {  // of a run, or a group
            const int64_t held = std::min<int64_t>({call.span, n, keep});
            return paged(held);
        };
        call.stride = kPageItems / call.group;
        call.to_pages = pages_kept();
        Store values{0, in.store.type, false, {}}, order{0, kI32, false, {}};
        for (;;) {
            call.last = runs == 1;
            const int64_t units = (
                call.group > 1 ? (lines - 1) / call.group + 1 : lines * runs
            );
            const int64_t pages = units * call.to_pages;
            values.type = call.last ? in.store.type : uint8_t(kI32);
            values.shape = order.shape = {pages * kPageItems};
            call.values = values.address = scratch_of(values, card);
            call.places = order.address = scratch_of(order, card);
            Command command;
            command.kernel = Kernel::sort;
            command.cores = std::min<int64_t>(card.cores, call.merge ? pages : units);
            command.reads = {call.source};
            if (call.merge) {
                command.reads.push_back(call.source_places);
            }
            command.writes = {call.values, call.places};
            command.block = bytes_of(call);
            commands.push_back(std::move(command));
            if (call.last) {
                break;
            }
            if (call.merge) {
                call.span *= 2;
            }
            call.merge = 1;
            call.first = 0;
            call.source = call.values;
            call.source_places = call.places;
            call.from_pages = call.to_pages;
            const int64_t held = std::min<int64_t>({2 * int64_t(call.span), n, keep});
            call.to_pages = paged(held);
            runs = (runs + 1) / 2;
        }
        // the lines from their pages to where they belong
        const int64_t step = (
            call.group > 1 ? call.stride : int64_t(call.to_pages) * kPageItems
        );
        const auto lay = [&](const Store& store, const View& target) {
            View made{store, target.sizes, target.sizes, 0};
            int64_t stride = step;
            made.strides.back() = 1;
            for (size_t i = rank - 1; i-- > 0;) {
                made.strides[i] = stride;
                stride *= target.sizes[i];
            }
            plan_move(target.sizes, made, target, card, commands);
        };
        lay(values, to);
        lay(order, last(places));
    }

}  // namespace nn::plan
