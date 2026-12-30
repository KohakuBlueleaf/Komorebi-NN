// Plans a move of whole pages, which go from storage to storage as they are: a way of
// the map's movers (PagePart in map/map_abi.h).
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "../map/map_abi.h"
#include "plan.hpp"

namespace nn::plan {

    // The steps in which a view's pages go through a storage, the finest added first.
    class Levels {
    public:
        void add(int64_t count, int64_t step) {
            auto& [size, apart] = levels_.back();
            if (step == size * apart) {
                size *= count;
            } else if (count != 1) {
                levels_.push_back({count, step});
            }
        }

        // Pages of all steps so far.
        int64_t pages() const {
            int64_t all = 1;
            for (const auto& [size, apart] : levels_) {
                all *= size;
            }
            return all;
        }

        bool straight() const {
            return levels_.size() == 1;
        }

        // None: more steps than a kernel goes through.
        std::optional<Jumps> jumps() const {
            if (levels_.size() > kJumpLevels + 1) {
                return std::nullopt;
            }
            Jumps made{static_cast<uint32_t>(levels_[0].first), {}};
            for (uint32_t i = 0; i < kJumpLevels; ++i) {
                made.levels[i] = {INT32_MAX, 0};
                if (i + 1 < levels_.size()) {
                    const auto& [size, apart] = levels_[i + 1];
                    made.levels[i] = {
                        static_cast<uint32_t>(size), static_cast<uint32_t>(apart)
                    };
                }
            }
            return made;
        }

    private:
        std::vector<std::pair<int64_t, int64_t>> levels_{{1, 1}};
    };

    // The number of the storage's page that a place begins.
    inline uint32_t page_at(const Side& side) {
        const Place& at = side.at;
        return (
            side.tiles
                ? at.m * side.matrix + at.r / 32 * side.wide + at.c / 32
                : at.c / kPageItems
        );
    }

    // `move`, of which whole_pages() holds, as its pages; none: too many steps.
    inline std::optional<PagePart> part_of(const Move& move) {
        const Side &from = move.from, &to = move.to;
        const int32_t across = to.tiles ? 32 : kPageItems;

        struct Step {
            int64_t count, from, to;
        };

        std::vector<Step> steps;  // the target's outermost first
        const uint32_t rows = move.loops_m + move.loops_r, all = rows + move.loops_c;
        for (uint32_t i = 0; i < all; ++i) {
            const Loop& loop = move.loops[i];
            const bool on_m = i < move.loops_m, on_r = !on_m && i < rows;
            const int64_t side = on_r ? 32 : across;
            const int64_t line = on_m ? to.matrix : on_r ? to.wide : 1;
            if (!on_m && loop.to == 1) {  // elements side by side on both sides
                steps.push_back({
                    (loop.size + side - 1) / side,
                    on_r ? int64_t{from.wide} : 1,
                    line
                });
                continue;
            }
            const Place& step = loop.from;
            steps.push_back(
                {loop.size,
                 int64_t{step.m} * from.matrix + step.r / 32 * int64_t{from.wide} +
                     step.c / across,
                 on_m ? loop.to * line : loop.to / side * line}
            );
        }
        // a page that is repeated comes in a row: it is read once
        std::stable_partition(steps.begin(), steps.end(), [](const Step& step) {
            return step.from != 0;
        });
        Levels source, target;
        for (size_t i = steps.size(); i-- > 0;) {
            source.add(steps[i].count, steps[i].from);
            target.add(steps[i].count, steps[i].to);
        }
        const std::optional<Jumps> read = source.jumps(), written = target.jumps();
        if (!read || !written || source.pages() * kCoresAtMost > UINT32_MAX) {
            return std::nullopt;
        }
        return PagePart{
            from.address,
            to.address,
            page_at(from),
            page_at(to),
            static_cast<uint32_t>(source.pages()),
            *read,
            *written
        };
    }

    // Calls visit(page, count) for the runs of a part's target from its page `at` on.
    template <typename Visit>
    void each_written(const PagePart& part, uint32_t at, uint32_t count, Visit visit) {
        PageWalk walk;
        walk.begin(part.target, part.first_to, at);
        while (count != 0) {
            const uint32_t n = std::min(count, walk.side_by_side);
            visit(walk.page, n);
            walk.go(n);
            count -= n;
        }
    }

    // The command of such parts, their pages of `bytes` each; all of one target.
    inline Command pages_command(
        const std::vector<PagePart>& parts, uint32_t bytes, const Card& card
    ) {
        constexpr uint32_t kFewPages = 12;  // of a core: small batches (plan_map)
        MapHead head{};
        head.inputs = parts.size();
        head.made = bytes;
        Command command;
        command.kernel = Kernel::move_pages;
        command.writes = {parts[0].to};
        for (const PagePart& part : parts) {
            head.pages += part.pages;
            if (part.first_from != kValuePage) {
                command.reads.push_back(part.from);
            }
        }
        head.batch = head.pages <= kFewPages * card.cores ? kFewBatch : kMostBatch;
        command.cores = std::min(card.cores, head.pages);
        command.room = (kBatches * head.batch * bytes + 4095) / 4096 * 4096;
        command.block = bytes_of(head);
        const auto* const all = reinterpret_cast<const uint8_t*>(parts.data());
        command.block.insert(
            command.block.end(), all, all + parts.size() * sizeof(PagePart)
        );
        command.cuts = {
            [head, parts, size = command.cores](uint32_t rank, Patches& made) {
                const MapShare share = share_of(head, rank, size);
                uint32_t at = share.first, left = share.count;
                for (const PagePart& part : parts) {
                    if (at < part.pages && left != 0) {
                        const uint32_t count = std::min(left, part.pages - at);
                        each_written(part, at, count, [&](uint32_t page, uint32_t n) {
                            made.add(page, n);
                        });
                        left -= count;
                        at = 0;
                    } else {
                        at -= std::min(at, part.pages);
                    }
                }
            }
        };
        return command;
    }

    // `next`, another such command into the same storage, done by `command` as well;
    // false: it is not.
    inline bool join_pages(Command& command, const Command& next, const Card& card) {
        MapHead head, more;
        std::memcpy(&head, command.block.data(), sizeof(head));
        std::memcpy(&more, next.block.data(), sizeof(more));
        std::vector<PagePart> parts(head.inputs + more.inputs);
        const uint64_t pages = uint64_t(head.pages) + more.pages;
        if (
            command.kernel != Kernel::move_pages || next.kernel != command.kernel ||
            parts.size() > kMostMoveParts || head.made != more.made ||
            command.writes != next.writes || pages * kCoresAtMost > UINT32_MAX
        ) {
            return false;
        }
        const size_t first = head.inputs * sizeof(PagePart);
        auto* const to = reinterpret_cast<uint8_t*>(parts.data());
        std::memcpy(to, command.block.data() + sizeof(head), first);
        std::memcpy(
            to + first,
            next.block.data() + sizeof(more),
            next.block.size() - sizeof(more)
        );
        command = pages_command(parts, head.made, card);
        return true;
    }

}  // namespace nn::plan
