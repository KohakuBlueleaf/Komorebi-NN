// Plans a normalisation over the last dimension as one command (norm/row_norm.h), where
// its tile rows are whole pages, fit L1, and are enough to busy the cores.
#pragma once

#include "../common/place.h"
#include "../norm/row_norm.h"
#include "move.hpp"

namespace nn::plan {

    // The first page of a dense value a column, the same for all rows; -1: not so.
    inline int64_t affine_page(const View& view) {
        const size_t last = view.sizes.size() - 1;
        for (size_t i = 0; i < last; ++i) {
            if (view.sizes[i] != 1 && view.strides[i] != 0) {
                return -1;
            }
        }
        const uint8_t type = view.store.type;
        const bool fits = (
            !view.store.tiles && view.strides[last] == 1 &&
            view.offset % kPageItems == 0 && (type == kBf16 || type == kFp32)
        );
        return fits ? view.offset / kPageItems : -1;
    }

    // Whether it planned y = (x - mean) rstd weight + bias over the last dimension.
    inline bool plan_rows(
        const View& x,
        const View* weight,
        const View* bias,
        double eps,
        const View& y,
        const View* mean,
        const View& rstd,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const uint8_t type = x.store.type;
        const size_t rank = x.sizes.size();
        if (
            rank < 2 || !x.store.tiles || !y.store.tiles || y.store.type != type ||
            (type != kBf16 && type != kFp32) || x.sizes[rank - 1] < 32
        ) {
            return false;
        }
        const View place = View::whole({0, type, true, x.sizes});
        const int64_t x_page = pages_from(x, place, false);
        const int64_t y_page = pages_from(y, place, true);
        RowNorm p{};
        const auto affine = [&](
            const View* view, uint32_t& at, uint32_t& page, uint8_t& kind, uint8_t flag
        ) {
            if (view == nullptr) {
                return true;
            }
            const int64_t first = (
                view->sizes[rank - 1] == x.sizes[rank - 1] ? affine_page(*view) : -1
            );
            at = view->store.address;
            page = first;
            kind = view->store.type;
            p.flags |= flag;
            return first >= 0;
        };
        if (
            x_page < 0 || y_page < 0 ||
            !affine(weight, p.weight, p.weight_page, p.weight_type, kWeighted) ||
            !affine(bias, p.bias, p.bias_page, p.bias_type, kBiased)
        ) {
            return false;
        }
        const Side side = side_of(place.store);
        p.x = x.store.address;
        p.x_page = x_page;
        p.y = y.store.address;
        p.y_page = y_page;
        p.type = type;
        p.wide = side.wide;
        p.rows = side.pages / side.wide;
        p.width = x.sizes[rank - 1];
        const float over = 1.0 / double(p.width), least = eps;
        std::memcpy(&p.over, &over, 4);
        std::memcpy(&p.eps, &least, 4);
        // a row is one core's, 10 us and 0.46 a page: few long ones are quicker as
        // reductions and maps on all cores, 83 us and 2.8 a page of an even share
        const double most = double((p.rows + card.cores - 1) / card.cores) * p.wide;
        const double even = double(p.rows) * p.wide / card.cores;
        if (0.46 * most > 73 + 2.8 * even) {
            return false;
        }
        p.flags |= kKeepRstd | (mean != nullptr ? kKeepMean | kCentred : 0);
        uint32_t at = kNormHeadBytes;
        const auto room = [&](uint32_t& place, uint64_t bytes) {
            place = at;
            at += std::min<uint64_t>((bytes + 63) / 64 * 64, kArenaBytes);
        };
        room(p.at_slots, uint64_t(kMostHeld) * p.writes() * 64);
        room(p.at_lines, kMostHeld * 256);
        room(p.at_page, 4096);
        room(p.at_affine, p.scaled() ? 2 * 4096 * uint64_t(p.affine_pages()) : 0);
        p.at_rows = at;
        const uint64_t row = uint64_t(p.wide) * p.page_bytes();
        if (at + row > kArenaBytes) {
            return false;
        }
        p.held = std::min<uint64_t>((kArenaBytes - at) / row, kMostHeld);

        // statistics a tile row at a time: where they lie so already, there
        std::vector<std::pair<View, View>> after;
        const auto kept = [&](const View* view, uint32_t& address) {
            if (view == nullptr) {
                return;
            }
            const View made = in_lines(*view, card);
            address = made.store.address;
            if (address != view->store.address) {
                after.push_back({made, *view});
            }
        };
        kept(mean, p.mean);
        kept(&rstd, p.rstd);
        Command command;
        command.kernel = Kernel::normalize;
        p.ahead = 2;  // batches: with 8 the last core has its tiles 3 us later
        command.cores = card.cores;  // which has which rows: common/place.h
        command.reads = {p.x};
        if (weight != nullptr) {
            command.reads.push_back(p.weight);
        }
        if (bias != nullptr) {
            command.reads.push_back(p.bias);
        }
        command.writes = {p.y, p.rstd};
        if (mean != nullptr) {
            command.writes.push_back(p.mean);
        }
        append(command.block, &p, 1);
        command.cuts = {[p, size = command.cores](uint32_t rank, Patches& made) {
            const Band rows = dealt(p.rows, rank, size);
            made.add(p.y_page + rows.first * p.wide, rows.count * p.wide);
        }};
        commands.push_back(std::move(command));
        for (const auto& [made, view] : after) {
            plan_move(view.sizes, made, view, card, commands);
        }
        return true;
    }

}  // namespace nn::plan
