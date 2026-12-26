// Plans the gradients of a normalisation over the rows of an image and groups of its
// columns as one command (norm/group_grad.h), under the conditions of group_norm.hpp.
#pragma once

#include "../norm/group_grad.h"
#include "group_norm.hpp"
#include "row_grad.hpp"

namespace nn::plan {

    inline bool lay_group_gradients(GroupGrad& p, const Card& card, bool& alone) {
        const GroupMost most(p);
        const uint32_t groups = p.cell_groups();
        p.share = (sizeof(GroupLevel) * groups + 15) / 16 * 16;
        p.stat_bytes = (4 * groups + 63) / 64 * 64 + 64;
        GroupRoom room{kGroupGradHeadBytes, card.arena};
        room(p.at_teams, sizeof(GroupTeams) * p.turns);
        room(p.at_affine, p.weighted ? kAffineBytes * uint64_t(p.columns) : 0);
        room(p.at_stats, 2 * uint64_t(p.stat_bytes) * p.cells);
        room(p.at_page, 4096);
        room(p.at_factors, 4096 * uint64_t(p.columns));
        room(p.at_parts, uint64_t(p.share) * p.cells);
        room(p.at_came, 2 * p.turns * uint64_t(p.share) * p.senders);
        if (room.at > card.arena) {
            return false;
        }
        if (p.sums.results != 0) {
            uint32_t at = room.at;
            lay_sums(p.sums, p.grid.cores, card.columns, false, at);
            room.at = (uint64_t(at) + 63) / 64 * 64;
        }
        alone = most.alone && p.sums.cores == 0;
        return room.at <= card.arena && room.tiles(p, most, 0);
    }

    // Whether it planned dx, dweight and dbias (null: not asked) of g, y's gradient.
    inline bool plan_group_gradients(
        const View& g,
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
        const GroupShape shape(x, dims);
        if (!shape.fits || mean == nullptr) {
            return false;
        }
        GroupGrad p{};
        p.y = kNoResult;
        Command command;
        const auto pages = [&](
            const View& view, uint32_t& at, uint32_t& page, bool to
        ) {
            const int64_t first = shape.page(view, to);
            at = view.store.address;
            page = first;
            (to ? command.writes : command.reads).push_back(at);
            return first >= 0;
        };
        const auto stats = [&](
            const View& whole, uint32_t& at, uint32_t& first, uint32_t& step
        ) {
            const View view = shape.found.pick(whole);
            at = view.store.address;
            first = view.offset;
            step = shape.images == 1 ? 0 : view.strides[0];
            command.reads.push_back(at);
            return (
                view.offset >= 0 && !view.store.tiles && view.store.type == kFp32 &&
                view.sizes[0] == shape.images && view.sizes[2] == shape.groups &&
                (shape.groups == 1 || view.strides[2] == 1)
            );
        };
        if (
            !pages(x, p.x, p.x_page, false) || !pages(g, p.g, p.g_page, false) ||
            (dx != nullptr && !pages(*dx, p.y, p.y_page, true)) ||
            !stats(*mean, p.mean, p.mean_first, p.mean_step) ||
            !stats(rstd, p.rstd, p.rstd_first, p.rstd_step)
        ) {
            return false;
        }
        if (weight != nullptr) {
            const int64_t first = shape.line(*weight);
            if (first < 0) {
                return false;
            }
            p.weight = weight->store.address;
            p.weight_page = first;
            p.weight_type = weight->store.type;
            p.weighted = 1;
            command.reads.push_back(p.weight);
        }
        const auto sum = [&](const View* view, uint8_t& which) {
            if (view == nullptr) {
                return true;
            }
            const int64_t first = shape.line(*view);
            if (first < 0 || view->store.count() != shape.channels) {
                return false;
            }
            p.sums.result[p.sums.results++] = {
                view->store.address, uint32_t(first), view->store.type, {}
            };
            which = p.sums.results;
            command.writes.push_back(view->store.address);
            return true;
        };
        if (!sum(dweight, p.weight_sum) || !sum(dbias, p.bias_sum)) {
            return false;
        }
        shape.give(p, x.store.type, card);
        p.sums.each = p.grid.wide;
        p.tensors = 2;
        p.batch = kGradBatch;
        bool alone = true;
        if (!lay_turns(p, card, [&] {
            return lay_group_gradients(p, card, alone);
        })) {
            return false;
        }
        choose_writers(p, card);
        command.kernel = Kernel::normalize_groups_backward;
        command.cores = p.grid.cores;
        command.exclusive = !alone;  // its cores write to one another
        append(command.block, &p, 1);
        commands.push_back(std::move(command));
        return true;
    }

}  // namespace nn::plan
