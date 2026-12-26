// Plans a normalisation over the rows of an image and groups of its columns as one
// command (norm/group_norm.h), where its tiles are whole pages.
#pragma once

#include <numeric>
#include <optional>

#include "../norm/group_norm.h"
#include "map.hpp"
#include "row_norm.hpp"

namespace nn::plan {

    // The most that a core has of each thing, and sends about; what L1 is laid out for.
    struct GroupMost {
        uint32_t tiles = 0;
        bool alone = true;  // no core tells another of anything

        explicit GroupMost(GroupWork& p) {
            uint32_t lines = 0, senders = 0;
            p.columns = p.cells = 0;
            for (uint32_t run = 0; run < p.grid.cores; ++run) {
                std::optional<GroupTeams> before;
                for (uint32_t t = 0; t < p.turns; ++t) {
                    const GroupTeams now(p, t, run, before ? &before->here : nullptr);
                    const GroupSeat& here = now.here;
                    p.columns = std::max(p.columns, here.place(here.ends) + 1);
                    p.cells = std::max(p.cells, here.held(here.last_cell) + 1);
                    tiles = std::max(tiles, here.held_tiles());
                    for (const GroupTeams::Side& side : now.sides) {
                        if (side.shared) {
                            const Team& team = side.team;
                            const uint32_t last = team.length_of(team.lines() - 1);
                            alone = false;
                            lines = std::max(lines, team.lines());
                            senders = std::max(senders, last);
                        }
                    }
                    before = now;
                }
            }
            p.senders = senders + lines;
        }
    };

    // Places in the arena, one after the other.
    struct GroupRoom {
        uint64_t at, arena;

        void operator()(uint32_t& place, uint64_t bytes) {
            place = std::min<uint64_t>(at, arena);
            at += (bytes + 63) / 64 * 64;
        }

        // The rest for tiles, with `notes` after theirs: each batch has a descriptor
        // and a note, each tile that stays its pages. False: they do not fit.
        bool tiles(GroupWork& p, const GroupMost& most, uint32_t notes) {
            const uint64_t set = p.set_bytes();
            const uint64_t each = sizeof(GroupBatch) + sizeof(GroupNote);
            const uint64_t fixed = at + sizeof(GroupNote) * uint64_t(notes) + 3 * 64;
            const auto taken = [&](uint64_t kept, uint64_t places) {
                return fixed + (kept + places) * each + (kept + places * p.batch) * set;
            };
            p.kept = most.tiles;
            p.places = 0;
            p.helps = 1;
            if (taken(p.kept, 0) > arena) {
                p.places = 8;
                p.helps = 0;  // its writes are on the NoC of cores that still read
                if (taken(0, p.places) > arena) {
                    return false;
                }
                p.kept = (arena - taken(0, p.places)) / (set + each);
                p.kept = p.kept / p.batch * p.batch;
            }
            (*this)(p.at_batches, sizeof(GroupBatch) * uint64_t(p.kept + p.places));
            (*this)(
                p.at_notes, sizeof(GroupNote) * uint64_t(notes + p.kept + p.places)
            );
            p.at_tiles = at;
            return true;
        }
    };

    // Where the normalisation's things lie; false: they do not fit.
    inline bool lay_groups(GroupNorm& p, bool& alone, uint32_t arena) {
        const GroupMost most(p);
        alone = most.alone;
        uint32_t notes = 0;
        for (uint32_t run = 0; run < p.grid.cores; ++run) {
            uint32_t own = 0;
            for (uint32_t t = 0; t < p.turns; ++t) {
                own += GroupSeat(p, t, run, nullptr).notes(p);
            }
            notes = std::max(notes, own);
        }
        const uint32_t groups = p.cell_groups(), told = (groups + 3) / 4 * 4;
        p.share = sizeof(GroupPart) * groups;
        GroupRoom room{kGroupHeadBytes, arena};
        room(p.at_teams, sizeof(GroupTeams) * p.turns);
        room(p.at_affine, p.weighted ? 2 * kAffineBytes * uint64_t(p.columns) : 0);
        room(p.at_page, 4096);
        room(p.at_factors, 4096 * uint64_t(p.columns));
        room(p.at_parts, uint64_t(p.share) * p.cells);
        room(p.at_lines, 2 * 4 * uint64_t(p.cells) * told);
        room(p.at_came, 2 * p.turns * uint64_t(p.share) * p.senders);
        return room.tiles(p, most, notes);
    }

    // The tiles a core reads in a turn that is worth its exchange: of 1 x 512 x 128 x
    // 128 (68 a core) two turns take 108 us, one 127 and four 133; of 2 x 1,280 x 32 x
    // 32 (21 a core) one 39, two 45 and four 56. The gradients read x and g, in two
    // turns at most: of 2 x 640 x 64 x 64 (43 of each) two take 100 us and one 112, of
    // 2 x 1,280 x 64 x 64 (85) two 173 and four 195.
    constexpr uint32_t kLeastOfTurn = 30;

    // The cells in so many turns: y of one is written while the next is read. Where not
    // all tiles stay in L1 there is one turn.
    template <typename Lay>
    inline bool lay_turns(GroupWork& p, const Card& card, Lay lay) {
        const uint32_t cells = p.grid.images * p.grid.cells();
        const bool whole = card.columns != 0 && p.grid.cores % card.columns == 0;
        p.grid.down = whole ? p.grid.cores / card.columns : 0;
        // A tile column lies in banks / apart of the banks. A turn is of so many that
        // they lie in all: 1 x 512 x 256 x 256 took 535 us in turns of half the banks,
        // 454 in one.
        const uint32_t apart = std::gcd(p.grid.wide, card.banks);
        for (
            p.turns = std::min(cells, kMostTurns / p.tensors); p.turns > 1; --p.turns
        ) {
            uint32_t least = p.grid.tiles();
            for (uint32_t t = 0; t < p.turns; ++t) {
                least = std::min(least, p.turn(t).count);
            }
            if (
                least * p.tensors >= kLeastOfTurn * p.grid.cores &&
                least >= apart * p.grid.rows && lay() && p.places == 0
            ) {
                return true;
            }
        }
        // Of one turn that stays in L1 a cell's cores are of one line or two, if a
        // line's tiles lie in all banks: those that DRAM serves first write while the
        // others read (2 x 1,280 x 32 x 32: 31.7 us, and 36.7 with cells of all lines).
        // Else a cell is of all lines, so that none is late, and no bank only the last
        // line's: 1 x 256 x 256 x 256, a tile column a bank, takes 204 us so and 342
        // along.
        const uint32_t down = p.grid.down;
        if (card.columns * p.grid.tiles() >= apart * p.grid.rows * p.grid.cores) {
            p.grid.down = 0;
            const bool laid = lay();
            if (laid && p.places == 0) {
                return true;
            }
        }
        p.grid.down = down;
        return lay();
    }

    // Mover A's writes, once it has nothing to read, save up to 14 %, but not where a
    // cell lies in few banks, one or two of eight, and all banks are busy with many
    // tiles: 1 x 256 x 256 x 256 takes 165 us without them and 207 with them, 1 x 512 x
    // 128 x 128 83 and 99. Why was not measured; a guess is that both NoCs then fill
    // the same bank's queue.
    inline void choose_writers(GroupWork& p, const Card& card) {
        const bool few = p.grid.wide % card.banks == 0 && 4 * p.grid.cell <= card.banks;
        if (few && p.grid.tiles() >= 60 * p.grid.cores) {
            p.helps = 0;
        }
    }

    // Which dims of x are the images, their rows, the groups and a group's columns, one
    // or several neighbours each; none: there is one. `dims` are normalised over.
    struct GroupDims {
        std::vector<int> of[4];
        bool found = false;

        GroupDims(const std::vector<int64_t>& sizes, uint32_t dims) {
            size_t at = 0;
            const auto more = [&](bool over) {
                while (at < sizes.size() && sizes[at] == 1) {
                    ++at;
                }
                return at < sizes.size() && (dims >> at & 1) == over;
            };
            for (uint32_t i = 0; i < 4; ++i) {
                while (more(i % 2 == 1)) {
                    of[i].push_back(at++);
                    if (i == 2 || i == 0) {
                        break;
                    }
                }
            }
            more(false);
            found = at == sizes.size() && !of[1].empty();
        }

        // A view by these four; offset -1: neighbours do not follow one another.
        View pick(const View& view) const {
            View made{view.store, {}, {}, view.offset};
            for (const std::vector<int>& run : of) {
                int64_t size = 1, stride = 0;
                for (size_t k = run.size(); k-- > 0;) {
                    const int64_t more = view.sizes[run[k]];
                    const int64_t step = view.strides[run[k]];
                    if (more == 1) {
                        continue;
                    }
                    if (size != 1 && step != stride * size) {
                        made.offset = -1;
                    }
                    stride = size == 1 ? step : stride;
                    size *= more;
                }
                made.sizes.push_back(size);
                made.strides.push_back(stride);
            }
            return made;
        }
    };

    // x as the command sees it: images of `rows` rows and `groups` groups of `group`
    // columns, an image one matrix of the storage or several of `height` rows each.
    class GroupShape {
    public:
        const GroupDims found;
        bool fits = false;
        int64_t images = 0, rows = 0, groups = 0, group = 0, channels = 0, height = 0;

        GroupShape(const View& whole, uint32_t dims) : found(whole.sizes, dims) {
            const uint8_t type = whole.store.type;
            if (
                !found.found || !whole.store.tiles || (type != kBf16 && type != kFp32)
            ) {
                return;
            }
            const View x = found.pick(whole);
            images = x.sizes[0];
            rows = x.sizes[1];
            groups = x.sizes[2];
            group = x.sizes[3];
            channels = groups * group;
            height = x.store.height();
            if (height == 0 || rows % height != 0) {
                return;
            }
            place_ = {
                {0, type, true, {images * (rows / height), height, channels}},
                {images, rows, channels},
                {rows * channels, channels, 1},
                0
            };
            fits = true;
        }

        // The first page of a view of x's shape whose tiles lie as the runs take them;
        // -1: they do not.
        int64_t page(const View& whole, bool to) const {
            if (!whole.store.tiles || whole.store.type != place_.store.type) {
                return -1;
            }
            const View view = flat(whole);
            return view.offset < 0 ? -1 : pages_from(view, place_, to);
        }

        // The first page of dense values, one a column; -1: they lie otherwise.
        int64_t line(const View& whole) const {
            const View by = found.pick(whole);
            if (by.sizes[2] != groups || by.sizes[3] != group) {
                return -1;
            }
            const View view = flat(whole);
            return view.offset < 0 ? -1 : affine_page(view);
        }

        // The part of the block that x's shape gives.
        void give(GroupWork& p, uint8_t type, const Card& card) const {
            p.type = type;
            p.channels = channels;
            p.group = group;
            p.high = (height + 31) / 32;
            p.lines = (height - 1) % 32 + 1;
            const float over = 1.0 / (double(rows) * group);
            std::memcpy(&p.over, &over, 4);
            const uint32_t wide = (channels + 31) / 32;
            // whole groups, and statistics in fours: 16 bytes are the least DRAM takes
            uint32_t cell = std::lcm<int64_t>(32, group) / 32;
            while (cell < wide && cell * 32 / group % 4 != 0) {
                cell *= 2;
            }
            p.grid = {
                0,
                uint32_t(images),
                uint32_t(rows / height) * p.high,
                wide,
                std::min(cell, wide),
                0,
                0,
                0
            };
            p.grid.count = p.grid.tiles();
            p.ahead = 2;
            p.grid.cores = std::min(card.cores, p.grid.tiles());
        }

    private:
        // The groups' columns side by side are an image's; offset -1: they are not.
        View flat(const View& whole) const {
            const View view = found.pick(whole);
            const bool side = (
                (group == 1 || view.strides[3] == 1) &&
                (groups == 1 || view.strides[2] == group)
            );
            return {
                view.store,
                {view.sizes[0], view.sizes[1], channels},
                {view.strides[0], view.strides[1], 1},
                side && view.offset >= 0 ? view.offset : -1
            };
        }

        View place_;
    };

    // Whether it planned y = (x - mean) rstd weight + bias over the rows of images and
    // groups of their columns, or `tail` of that where p can (GroupNorm::tail). y null:
    // the mean, and the variance in rstd's place.
    inline bool plan_groups(
        const View& x,
        const View* weight,
        const View* bias,
        uint32_t dims,
        double eps,
        const View* y,
        const View* mean,
        const View& rstd,
        Tail tail,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const GroupShape shape(x, dims);
        if (!shape.fits || mean == nullptr) {
            return false;
        }
        GroupNorm p{};
        p.tail = tail;
        const auto affine = [&](
            const View* view, uint32_t& at, uint32_t& page, uint8_t& kind, uint8_t flag
        ) {
            if (view == nullptr) {
                return true;
            }
            const int64_t first = shape.line(*view);
            at = view->store.address;
            page = first;
            kind = view->store.type;
            p.weighted |= flag;
            return first >= 0;
        };
        const int64_t x_page = shape.page(x, false);
        const int64_t y_page = y != nullptr ? shape.page(*y, true) : 0;
        if (
            x_page < 0 || y_page < 0 || shape.found.pick(*mean).offset < 0 ||
            shape.found.pick(rstd).offset < 0 ||
            !affine(weight, p.weight, p.weight_page, p.weight_type, 1) ||
            !affine(bias, p.bias, p.bias_page, p.bias_type, 2)
        ) {
            return false;
        }
        shape.give(p, x.store.type, card);
        p.x = x.store.address;
        p.x_page = x_page;
        p.y = y != nullptr ? y->store.address : kNoResult;
        p.y_page = y_page;
        p.tensors = 1;
        p.batch = kBatch;
        p.stats = (shape.groups + 3) / 4 * 4;
        const float least = eps;
        std::memcpy(&p.eps, &least, 4);
        bool alone = true;
        if (!lay_turns(p, card, [&] {
            return lay_groups(p, alone, card.arena);
        })) {
            return false;
        }
        choose_writers(p, card);

        std::vector<std::pair<View, View>> after;
        const auto kept = [&](const View& whole, uint32_t& address) {
            const View view = shape.found.pick(whole);
            View made{
                {0, kFp32, false, {shape.images * int64_t(p.stats)}},
                view.sizes,
                {int64_t(p.stats), 0, 1, 0},
                0
            };
            const Store& store = view.store;
            const bool same = (
                !store.tiles && store.type == kFp32 && view.offset == 0 &&
                (shape.images == 1 || view.strides[0] == made.strides[0]) &&
                (shape.groups == 1 || view.strides[2] == 1) &&
                store.count() == made.store.count()
            );
            address = same ? store.address : scratch_of(made.store, card);
            if (!same) {
                made.store.address = address;
                after.push_back({made, view});
            }
        };
        kept(*mean, p.mean);
        kept(rstd, p.rstd);
        Command command;
        command.kernel = Kernel::normalize_groups;
        command.cores = p.grid.cores;
        command.exclusive = !alone;  // its cores write to one another
        command.reads = {p.x};
        if (weight != nullptr) {
            command.reads.push_back(p.weight);
        }
        if (bias != nullptr) {
            command.reads.push_back(p.bias);
        }
        command.writes = {p.mean, p.rstd};
        if (y != nullptr) {
            command.writes.push_back(p.y);
        }
        append(command.block, &p, 1);
        commands.push_back(std::move(command));
        for (const auto& [made, view] : after) {
            plan_move(view.sizes, made, view, card, commands);
        }
        return true;
    }

}  // namespace nn::plan
