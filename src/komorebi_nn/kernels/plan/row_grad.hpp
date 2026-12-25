// Plans the gradients of a normalisation over the last dimension as one command
// (norm/row_grad.h), under the conditions of row_norm.hpp.
#pragma once

#include "../norm/row_grad.h"
#include "row_norm.hpp"

namespace nn::plan {

    // The sums of `p` over `cores` cores of a card in lines of `columns`, the places in
    // L1 after `at`, which moves on. `free`: the cores that DRAM serves first are done
    // before the others' values are whole, so four lines of them add up (of 64 tile
    // rows on 120 cores the last four have none); else all cores do.
    inline void lay_sums(
        Sums& p, uint32_t cores, uint32_t columns, bool free, uint32_t& at
    ) {
        const uint32_t lines = (
            columns != 0 && cores % columns == 0 ? cores / columns : 0
        );
        p.cores = cores;
        p.columns = free && lines >= 2 && lines <= 32 ? columns : 0;
        p.across = (
            p.columns != 0
                ? std::min(lines, 4u)
                : std::min(cores, columns != 0 ? columns : 12)
        );
        p.stride = p.stride != 0 ? p.stride : p.each;
        const auto room = [&](uint32_t& place, uint32_t units) {
            place = at;
            at += units * kUnitBytes;
        };
        room(p.at_own, p.stride * p.results);
        room(p.at_came, p.members() * p.part_room());
        room(p.at_piece, p.groups() * p.piece_room());
    }

    // A dense fp32 value a row as the kernel finds it: element first + matrix step +
    // row; false: it lies otherwise.
    inline bool rows_of(const View& view, uint32_t& first, uint32_t& step) {
        const size_t rank = view.sizes.size();
        if (view.store.tiles || view.store.type != kFp32) {
            return false;
        }
        const int64_t rows = view.sizes[rank - 2];
        if (rows != 1 && view.strides[rank - 2] != 1) {
            return false;
        }
        int64_t next = 0, matrices = 1;
        for (size_t i = rank - 2; i-- > 0;) {
            if (view.sizes[i] == 1) {
                continue;
            }
            if (matrices == 1) {
                next = view.strides[i];
            } else if (view.strides[i] != next * matrices) {
                return false;
            }
            matrices *= view.sizes[i];
        }
        first = view.offset;
        step = next;
        return next >= 0;
    }

    // Whether it planned dx, dweight and dbias (null: not asked) of g, y's gradient.
    inline bool plan_row_gradients(
        const View& g,
        const View& x,
        const View* mean,
        const View& rstd,
        const View* weight,
        const View* dx,
        const View* dweight,
        const View* dbias,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const uint8_t type = x.store.type;
        const size_t rank = x.sizes.size();
        if (
            rank < 2 || !x.store.tiles || g.store.type != type ||
            (type != kBf16 && type != kFp32) || x.sizes[rank - 1] < 32 ||
            (dx != nullptr && dx->store.type != type) ||
            (dx == nullptr && dweight == nullptr && dbias == nullptr)
        ) {
            return false;
        }
        const int64_t width = x.sizes[rank - 1];
        const View place = View::whole({0, type, true, x.sizes});
        RowGrad p{};
        Command command;
        const auto pages = [&](
            const View& view, uint32_t& at, uint32_t& page, bool to
        ) {
            const int64_t first = pages_from(view, place, to);
            at = view.store.address;
            page = first;
            (to ? command.writes : command.reads).push_back(at);
            return first >= 0;
        };
        if (
            !pages(g, p.g, p.g_page, false) || !pages(x, p.x, p.x_page, false) ||
            (dx != nullptr && !pages(*dx, p.dx, p.dx_page, true))
        ) {
            return false;
        }
        p.flags = (
            (mean != nullptr ? kGradCentred : 0) |
            (weight != nullptr ? kGradWeighted : 0) | (dx != nullptr ? kGradX : 0) |
            (dweight != nullptr ? kGradWeight : 0) | (dbias != nullptr ? kGradBias : 0)
        );
        if (weight != nullptr) {
            const int64_t first = (
                weight->sizes[rank - 1] == width ? affine_page(*weight) : -1
            );
            if (first < 0) {
                return false;
            }
            p.weight = weight->store.address;
            p.weight_page = first;
            p.weight_type = weight->store.type;
            command.reads.push_back(p.weight);
        }
        const Side side = side_of(place.store);
        p.type = type;
        p.wide = side.wide;
        p.rows = side.pages / side.wide;
        p.high = side.matrix / side.wide;
        p.lines = (x.sizes[rank - 2] - 1) % 32 + 1;
        p.width = width;
        const float over = 1.0 / double(width);
        std::memcpy(&p.over, &over, 4);
        for (const View* sum : {dweight, dbias}) {
            if (sum == nullptr) {
                continue;
            }
            const int64_t first = affine_page(*sum);
            if (
                first < 0 || sum->sizes.back() != width || sum->store.count() != width
            ) {
                return false;
            }
            p.sums.result[p.sums.results++] = {
                sum->store.address, uint32_t(first), sum->store.type, {}
            };
            command.writes.push_back(sum->store.address);
        }
        p.sums.each = p.wide;
        p.sums.stride = (p.wide + 31) / 32 * 32;  // pack writes pages of 32 units

        uint32_t at = kGradHeadBytes;
        const auto room = [&](uint32_t& place, uint64_t bytes) {
            place = at;
            at += std::min<uint64_t>((bytes + 63) / 64 * 64, kArenaBytes);
        };
        room(p.at_slots, uint64_t(kMostPieces) * p.writes() * 64);
        room(p.at_lines, kMostPieces * 2 * kGradLineBytes);
        room(p.at_weight, weight != nullptr ? 4096 * uint64_t(p.weight_pages()) : 0);
        room(p.at_state, kMostPieces * kStateBytes);
        room(p.at_strips, uint64_t(p.pairs()) * kStripBytes);
        if (p.summed() && at < kArenaBytes) {
            lay_sums(p.sums, card.cores, card.columns, true, at);
        }
        p.at_rows = at;
        const uint64_t row = 2 * uint64_t(p.wide) * p.page_bytes();
        if (at + row > kArenaBytes) {
            return false;
        }
        p.held = std::min<uint64_t>((kArenaBytes - at) / row, kMostPieces);
        p.ahead = 2;  // with 4 the last core is 3 us later, with 8 it is 6

        const auto lines = [&](
            const View& view, uint32_t& address, uint32_t& first, uint32_t& step
        ) {
            View made = view;
            if (!rows_of(view, first, step)) {
                made = in_lines(view, card);
                plan_move(view.sizes, view, made, card, commands);
                rows_of(made, first, step);
            }
            address = made.store.address;
            command.reads.push_back(address);
        };
        if (mean != nullptr) {
            lines(*mean, p.mean, p.mean_first, p.mean_step);
        }
        lines(rstd, p.rstd, p.rstd_first, p.rstd_step);
        command.kernel = Kernel::normalize_backward;
        command.cores = p.summed() ? card.cores : std::min(card.cores, p.rows);
        command.exclusive = p.summed();  // its cores write to one another
        append(command.block, &p, 1);
        commands.push_back(std::move(command));
        return true;
    }

}  // namespace nn::plan
