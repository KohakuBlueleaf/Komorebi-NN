// Plans a move by blocks (move/blocks.h): the turns of each loop that together read
// whole source pages and make whole target pages, and where both lie in L1.
#pragma once

#include <algorithm>
#include <numeric>
#include <optional>

#include "../move/blocks.h"
#include "plan.hpp"

namespace nn::plan {

    // The first page of a view as one of the storage's, taken out of the side.
    inline uint32_t take_page(Side& side) {
        Place& at = side.at;
        const uint32_t page = (
            side.tiles
                ? at.m * side.matrix + at.r / 32 * side.wide + at.c / 32
                : at.c / kPageItems
        );
        const int32_t across = side.tiles ? 32 : kPageItems;
        at = {0, at.r % 32, at.c % across};
        return page;
    }

    // Whether each core has blocks enough to ask for its last ones.
    inline bool given_out(uint32_t count, uint32_t cores) {
        return cores > 1 && count / cores >= 2;
    }

    // Which blocks the cores have for their own, and how the others are given out: one
    // half of an even share, for the slowest core makes two thirds of it.
    inline void share_out(Blocks& p, uint32_t cores) {
        constexpr uint32_t kBatches = 16;  // of an even share
        const uint32_t even = p.count / cores;
        const bool shared = given_out(p.count, cores);
        p.own = shared ? std::min<uint32_t>(even / 2, UINT16_MAX) : 0;
        p.batch = shared ? std::clamp<uint32_t>(even / kBatches, 1, kMostGiven) : 0;
    }

    // `next` as a part of `all`, where they are alike but for the storage read and the
    // pages; false: they are not.
    inline bool add_part(Blocks& all, Blocks next, const Card& card) {
        const uint32_t page_bytes = kPageItems << all.from.side.item;
        const uint32_t was = all.from.side.address, is = next.from.side.address;
        const uint32_t least = std::min(was, is), apart = std::max(was, is) - least;
        const uint64_t count = uint64_t(all.count) + next.count;
        if (
            next.parts != 1 || all.parts == kMostParts || apart % page_bytes != 0 ||
            next.count != all.count / all.parts || count * card.cores > UINT32_MAX
        ) {
            return false;
        }
        Blocks made = all;
        for (Blocks* p : {&made, &next}) {
            const BlockPart first{take_page(p->from.side), take_page(p->to.side)};
            const uint32_t further = (
                (p->from.side.address - least) / page_bytes * card.banks
            );
            for (uint32_t i = 0; i < p->parts; ++i) {
                p->part[i].from += first.from + further;
                p->part[i].to += first.to;
            }
            p->from.side.address = least;
            p->from.side.pages = p->to.side.pages = 0;  // not the kernel's
        }
        const BlockPart last = next.part[0];
        next.part[0] = {};
        next.count = made.count;
        next.parts = made.parts;
        std::copy_n(made.part, kMostParts, next.part);
        if (std::memcmp(&made, &next, sizeof(made)) != 0) {
            return false;
        }
        made.part[made.parts++] = last;
        made.count = count;
        all = made;
        return true;
    }

    class BlockPlanner {
    public:
        // whole: every target page is one of the source.
        BlockPlanner(const Move& move, const Card& card, bool whole) :
            move_(move), card_(card), whole_(whole) {
        }

        // The command's descriptor; none: the move is not one of blocks, or a block
        // does not fit a core.
        std::optional<Blocks> plan() {
            if (!read_loops() || !choose_way()) {
                return std::nullopt;
            }
            std::optional<Blocks> best;
            double least = 0;
            const Side& from = move_.from;
            // a slot holds a whole page, or less: rows of a tile, elements of a row
            const bool cuts = !whole_ && !(from.tiles && turns_source());
            const int64_t whole = from.tiles ? 32 : kPageItems;
            for (int64_t part = whole; part >= whole / 4; part /= 2) {
                if (
                    part != whole &&
                    (!cuts || (from.tiles ? from.at.r : from.at.c) % part)
                ) {
                    break;
                }
                const std::optional<Blocks> made = with(part);
                if (made && (!best || time(*made, card_) < least)) {
                    best = made;
                    least = time(*made, card_);
                }
            }
            return best;
        }

        // Cycles, about: of the core that ends last, and half of what a bank needs, for
        // the two overlap in part.
        static double time(const Blocks& p, const Card& card) {
            constexpr double kAsk = 40;          // of a core for a read
            constexpr double kBankBytes = 45.5;  // a cycle of a bank
            constexpr double kUneven = 1.25;     // the slowest core to the mean one
            const uint32_t cores = std::min(card.cores, p.count);
            // and the first block's way through the core, which nothing overlaps
            const double turns = (
                given_out(p.count, cores)
                    ? double(p.count) / cores + 1.5
                    : (p.count + cores - 1) / cores * kUneven + 1
            );
            const bool halves = p.from.side.tiles && p.from.part < 16;
            const double reads = p.from.slots * (halves ? 2 : 1);
            const double apart = halves ? 36 : 24;  // of a bank for the shortest read
            const double read = (
                std::max(apart, p.from.slots * p.from.bytes / reads / kBankBytes)
            );
            const double written = double(p.to.slots) * p.to.bytes * (p.keep ? 2 : 1);
            const double byte = p.nests != 0 ? 0.75
                                             : 1.5;  // of a core: loops or tables
            const double core = turns * (written * byte + reads * kAsk);
            const double bank = (
                p.count * (reads * read + written / kBankBytes) / card.banks
            );
            return std::max(core, bank) + std::min(core, bank) / 2;
        }

    private:
        // A loop's step on a side: places along one axis.
        struct Along {
            uint32_t axis = 0;
            int64_t step = 0;
        };

        struct Turns {
            int64_t turns = 0;
            Along from, to;
            int64_t each = 1;
            bool shares = false, whole = false;  // find_shared()
        };

        static constexpr int kNone = -1;

        // Of runs worth a vector instruction each.
        static constexpr int64_t kMostRunsAPage = 128;

        bool read_loops() {
            const Side &from = move_.from, &to = move_.to;
            if (
                move_.gather || from.divided || from.item != to.item ||
                (whole_ && move_.keep)
            ) {
                return false;
            }
            const uint32_t count = move_.loops_m + move_.loops_r + move_.loops_c;
            for (uint32_t i = 0; i < count; ++i) {
                const Loop& loop = move_.loops[i];
                const int32_t steps[3] = {loop.from.m, loop.from.r, loop.from.c};
                Turns turns{loop.size, {}, {}, 1};
                for (uint32_t axis = 0; axis < 3; ++axis) {
                    if (steps[axis] != 0) {
                        if (turns.from.step != 0) {
                            return false;
                        }
                        turns.from = {axis, steps[axis]};
                    }
                }
                const bool on_m = i < move_.loops_m;
                const bool on_r = !on_m && i < move_.loops_m + move_.loops_r;
                turns.to = {uint32_t(on_m ? kAxisM : on_r ? kAxisR : kAxisC), loop.to};
                if (turns.from.step < 0 && !whole_) {
                    if (!on_m) {
                        return false;
                    }
                    const int32_t last = loop.size - 1;
                    Place& at = move_.from.at;
                    int32_t* const places[3] = {&at.m, &at.r, &at.c};
                    *places[turns.from.axis] += last * turns.from.step;
                    move_.to.at.m += last * turns.to.step;
                    turns.from.step *= -1;
                    turns.to.step *= -1;
                }
                loops_.push_back(turns);
            }
            if (loops_.empty() && !whole_) {  // one element, a run of its own
                loops_.push_back({1, {kAxisC, 1}, {kAxisC, 1}, 1});
            }
            return true;
        }

        // The loop whose turns are neighbours along an axis of a side.
        int neighbours(bool from, uint32_t axis) const {
            for (size_t i = 0; i < loops_.size(); ++i) {
                const Along& along = from ? loops_[i].from : loops_[i].to;
                if (along.axis == axis && along.step == 1) {
                    return i;
                }
            }
            return kNone;
        }

        bool choose_way() {
            find_shared();
            if (whole_) {
                way_ = kWholePages;
                return true;
            }
            const bool turns = move_.from.item == 1 || move_.from.item == 2;
            const int along_from = neighbours(true, kAxisC);
            const int along_to = neighbours(false, kAxisC);
            const int down_from = (
                turns && move_.from.tiles ? neighbours(true, kAxisR) : kNone
            );
            const int down_to = (
                turns && move_.to.tiles ? neighbours(false, kAxisR) : kNone
            );
            if (along_from != kNone && along_from == along_to) {
                way_ = kCopyRuns;
                run_ = along_from;
            } else if (along_from != kNone && along_from == down_to && !move_.keep) {
                const bool alone = down_from != kNone && down_from == along_to;
                way_ = alone && turned_pages() ? kTurnTiles : kCopyThenTurn;
                run_ = along_from;
            } else if (along_to != kNone && along_to == down_from) {
                way_ = kTurnThenCopy;
                run_ = along_to;
            } else {
                return false;
            }
            const int64_t pages = (
                int64_t(move_.count_m) * move_.count_tr * move_.count_tc
            );
            int64_t runs = 1;
            for (size_t i = 0; i < loops_.size(); ++i) {
                runs *= int(i) == run_ ? 1 : loops_[i].turns;
            }
            return runs <= pages * kMostRunsAPage;
        }

        // Whether each target page is one source page turned, the inner two loops alone
        // inside pages.
        bool turned_pages() const {
            if (move_.from.at.r % 32 || move_.from.at.c % 32) {
                return false;
            }
            for (const Turns& loop : loops_) {
                const auto fine = [](const Along& along) {
                    return along.axis != kAxisM && along.step % 32 != 0;
                };
                if (
                    (fine(loop.from) && loop.from.step != 1) ||
                    (fine(loop.to) && loop.to.step != 1)
                ) {
                    return false;
                }
            }
            return true;
        }

        bool turns_source() const {
            return way_ == kTurnTiles || way_ == kTurnThenCopy;
        }

        // Places of an axis in a page of a side.
        int64_t page_of(bool from, uint32_t axis) const {
            const Side& side = from ? move_.from : move_.to;
            return (
                axis == kAxisM
                    ? 1
                    : !side.tiles
                        ? (from ? part_ : kPageItems)
                        : from && axis == kAxisR
                            ? part_
                            : 32
            );
        }

        bool fine(bool from, const Turns& loop) const {
            const Along& along = from ? loop.from : loop.to;
            return (
                (!from && loop.shares) || along.step % page_of(from, along.axis) != 0
            );
        }

        // Finds the loops of the target of which two turns, or two of a shorter one,
        // meet in a page: `shares`, and `whole` where no number of turns ends a page.
        void find_shared() {
            for (const uint32_t axis : {kAxisR, kAxisC}) {
                const int64_t page = page_of(false, axis);
                std::vector<Turns*> found;
                for (Turns& loop : loops_) {
                    if (loop.to.axis == axis) {
                        found.push_back(&loop);
                    }
                }
                std::sort(found.begin(), found.end(), [](Turns* a, Turns* b) {
                    return a->to.step < b->to.step;
                });
                // the places from the first page's beginning to the last one reached
                int64_t reach = (axis == kAxisR ? move_.to.at.r : move_.to.at.c) % page;
                ++reach;
                for (size_t i = 0; i < found.size(); ++i) {
                    const int64_t step = found[i]->to.step;
                    const bool whole = reach > step;
                    if (whole || step % page != 0) {
                        for (size_t k = 0; k <= i; ++k) {
                            found[k]->shares = true;
                            found[k]->whole = k < i || whole;
                        }
                    }
                    reach += (found[i]->turns - 1) * step;
                }
            }
        }

        // The loops that move inside the pages of an axis, the shortest step first.
        std::vector<int> fine_loops(bool from, uint32_t axis) const {
            std::vector<int> found;
            for (size_t i = 0; i < loops_.size(); ++i) {
                const Along& along = from ? loops_[i].from : loops_[i].to;
                if (along.axis == axis && fine(from, loops_[i])) {
                    found.push_back(i);
                }
            }
            std::sort(found.begin(), found.end(), [&](int a, int b) {
                return (
                    (from ? loops_[a].from : loops_[a].to).step <
                    (from ? loops_[b].from : loops_[b].to).step
                );
            });
            return found;
        }

        // The least turns of each loop so that a block shares no page with another.
        void close() {
            for (Turns& loop : loops_) {
                loop.each = 1;
            }
            for (bool changed = true; changed;) {
                changed = false;
                const auto raise = [&](Turns& loop, int64_t to) {
                    to = std::min(loop.turns, std::lcm(loop.each, to));
                    changed = changed || to != loop.each;
                    loop.each = to;
                };
                for (const bool from : {true, false}) {
                    for (const uint32_t axis : {kAxisR, kAxisC}) {
                        const std::vector<int> found = fine_loops(from, axis);
                        const int64_t page = page_of(from, axis);
                        for (size_t i = 0; i < found.size(); ++i) {
                            Turns& loop = loops_[found[i]];
                            const int64_t step = (from ? loop.from : loop.to).step;
                            raise(loop, page / std::gcd(step, page));
                            if (from ? i + 1 < found.size() : loop.whole) {
                                raise(loop, loop.turns);
                            }
                        }
                    }
                }
            }
        }

        // Whether every block is full: a copy takes no less than a block's all.
        bool filled() const {
            return std::all_of(loops_.begin(), loops_.end(), [](const Turns& loop) {
                return loop.turns % loop.each == 0;
            });
        }

        uint64_t blocks() const {
            uint64_t count = 1;
            for (const Turns& loop : loops_) {
                count *= (loop.turns + loop.each - 1) / loop.each;
            }
            return count;
        }

        // Small blocks joined where every core still gets several.
        void join() {
            constexpr int64_t kPages = 4;
            constexpr uint64_t kBlocksACore = 32;
            for (size_t i = loops_.size(); i-- > 0;) {
                Turns& loop = loops_[i];
                while (
                    loop.each * 2 <= loop.turns && slots(false) < kPages &&
                    blocks() >= 2 * kBlocksACore * card_.cores
                ) {
                    loop.each *= 2;
                    if (!in_part() || (move_.keep && !filled())) {
                        loop.each /= 2;
                        break;
                    }
                }
            }
        }

        // The pages of `turns` turns along an axis' fine loops, the last one's alone
        // cut short.
        int64_t extent(bool from, uint32_t axis, bool last) const {
            const Side& side = from ? move_.from : move_.to;
            const int64_t page = page_of(from, axis);
            const int64_t at = axis == kAxisR ? side.at.r : side.at.c;
            int64_t end = at % page;
            const std::vector<int> found = fine_loops(from, axis);
            for (const int i : found) {
                const Turns& loop = loops_[i];
                const int64_t rest = (loop.turns - 1) % loop.each + 1;
                const bool cut = last && i == found.back();
                end += (
                    ((cut ? rest : loop.each) - 1) * (from ? loop.from : loop.to).step
                );
            }
            return end / page + 1;
        }

        int64_t slots(bool from) const {
            int64_t count = 1;
            for (const uint32_t axis : {kAxisR, kAxisC}) {
                count *= extent(from, axis, false);
            }
            for (const Turns& loop : loops_) {
                const Along& along = from ? loop.from : loop.to;
                count *= along.step == 0 || fine(from, loop) ? 1 : loop.each;
            }
            return count;
        }

        // Whether a block takes one part of a page alone, or whole pages.
        bool in_part() const {
            const bool tiles = move_.from.tiles;
            return (
                part_ == (tiles ? 32 : kPageItems) ||
                extent(true, tiles ? kAxisR : kAxisC, false) == 1
            );
        }

        std::optional<Blocks> with(int64_t part) {
            part_ = part;
            close();
            if (move_.keep && !filled()) {
                return std::nullopt;
            }
            if (!in_part()) {
                return std::nullopt;
            }
            join();
            Blocks p{};
            if (
                blocks() > UINT32_MAX / card_.cores || !lay(true, p.from) ||
                !lay(false, p.to)
            ) {
                return std::nullopt;
            }
            p.count = blocks();
            p.parts = 1;
            p.keep = move_.keep;
            p.way = way_;
            p.loops = loops_.size();
            p.run_loop = run_;
            for (size_t i = 0; i < loops_.size(); ++i) {
                const Turns& loop = loops_[i];
                if (loop.each > UINT16_MAX) {
                    return std::nullopt;
                }
                BlockLoop& made = p.loop[i];
                made.turns = loop.turns;
                made.blocks = (loop.turns + loop.each - 1) / loop.each;
                made.each = loop.each;
                made.from = {
                    uint32_t(loop.from.step), slots_[1][i], uint8_t(loop.from.axis), 0
                };
                made.to = {
                    uint32_t(loop.to.step), slots_[0][i], uint8_t(loop.to.axis), 0
                };
            }
            const bool copies = way_ != kWholePages && way_ != kTurnTiles;
            if (copies) {
                group(p);
                nest(p);
                if (p.nests == 0 && !tables_fit(p)) {
                    return std::nullopt;
                }
            }
            return place(p, copies) ? std::optional(p) : std::nullopt;
        }

        // Bytes from a block's start to the place `turn` turns of a loop on.
        int64_t turn_place(
            const BlockSide& s, const BlockStep& step, bool turned, int64_t turn
        ) const {
            const int64_t place = turn * step.step, page = s.bytes;
            if (step.slots != 0) {
                return turn * step.slots * page;
            }
            if (!s.side.tiles) {
                return place << s.side.item;
            }
            const bool row = (step.axis == kAxisR) != turned;
            const int64_t inside = (
                (place & 15) * (row ? 16 : 1) +
                (place >> 4 & 1) * (row ? 512 : std::min<int64_t>(s.part, 16) * 16)
            );
            const int64_t slot = step.axis == kAxisR ? s.slots_r : s.slots_c;
            return (place >> 5) * slot * page + (inside << s.side.item);
        }

        // The copies as loops around a run, where every loop goes even steps between
        // the ends of faces and tiles; p.nests stays 0 where one does not.
        void nest(Blocks& p) const {
            const bool turned[2] = {way_ == kTurnThenCopy, way_ == kCopyThenTurn};
            const BlockSide* sides[2] = {&p.from, &p.to};
            for (int k = 0; k < 2; ++k) {  // no loop carries into another's places
                const Place& at = sides[k]->side.at;
                for (const uint32_t axis : {kAxisR, kAxisC}) {
                    const std::vector<int> found = fine_loops(k == 0, axis);
                    int64_t reach = 0;
                    for (const int i : found) {
                        const BlockLoop& loop = p.loop[i];
                        const int64_t step = (k == 0 ? loop.from : loop.to).step;
                        if (reach >= step) {
                            return;
                        }
                        reach += (loop.each - 1) * step;
                    }
                    const int32_t start = axis == kAxisR ? at.r : at.c;
                    if (!sides[k]->side.tiles || start % 32 == 0) {
                        continue;
                    }
                    if (k == 1 || !found.empty()) {
                        return;
                    }
                    // one place of the axis, the same for every run
                    const BlockStep there{
                        uint32_t(start % page_of(true, axis)), 0, uint8_t(axis), 0
                    };
                    p.run_from += turn_place(p.from, there, turned[0], 1);
                }
            }
            if (!p.from.side.tiles) {
                p.run_from = p.from.side.at.c % p.from.part << p.from.side.item;
            }
            if (!p.to.side.tiles && p.to.side.at.c % kPageItems != 0) {
                return;
            }
            std::vector<Nest> nests;
            for (uint32_t i = 0; i < p.loops; ++i) {
                const BlockLoop& loop = p.loop[i];
                std::vector<int64_t> ends{1, loop.each};
                for (int k = 0; k < 2; ++k) {
                    const BlockStep& step = k == 0 ? loop.from : loop.to;
                    if (
                        sides[k]->side.tiles && step.slots == 0 && step.step % 32 != 0
                    ) {
                        if (step.step & (step.step - 1)) {
                            return;
                        }
                        ends.push_back(std::max<int64_t>(16 / step.step, 1));
                        ends.push_back(32 / step.step);
                    }
                }
                std::sort(ends.begin(), ends.end());
                for (size_t e = 1; e < ends.size() && ends[e] <= loop.each; ++e) {
                    if (ends[e] % ends[e - 1] != 0) {
                        return;
                    }
                    if (ends[e] != ends[e - 1]) {
                        nests.push_back(
                            {int32_t(
                                turn_place(p.from, loop.from, turned[0], ends[e - 1])
                            ),
                             int32_t(turn_place(p.to, loop.to, turned[1], ends[e - 1])),
                             uint32_t(ends[e] / ends[e - 1])}
                        );
                    }
                }
            }
            std::sort(nests.begin(), nests.end(), [](const Nest& a, const Nest& b) {
                return a.to < b.to;
            });
            const int32_t item = 1 << p.from.side.item;
            Nest run{item, item, 1};
            const auto grow = [](Nest& inner, const Nest& outer) {
                const int32_t n = inner.n;
                const bool next = (
                    outer.from == inner.from * n && outer.to == inner.to * n
                );
                inner.n *= next ? outer.n : 1;
                return next;
            };
            std::vector<Nest> kept;
            for (const Nest& nest : nests) {
                if (!grow(run, nest) && (kept.empty() || !grow(kept.back(), nest))) {
                    kept.push_back(nest);
                }
            }
            constexpr uint32_t kGroup = 64;  // bytes of the longest run
            uint32_t bytes = run.n * item;
            if (bytes > kGroup) {
                if (bytes % kGroup != 0) {
                    return;
                }
                kept.push_back({kGroup, kGroup, bytes / kGroup});
                bytes = kGroup;
            }
            if (kept.empty()) {
                kept.push_back({0, 0, 1});
            }
            if (kept.size() > kMostNests) {
                return;
            }
            // the rows copied together are the longest loop
            std::stable_sort(
                kept.begin(), kept.end(), [](const Nest& a, const Nest& b) {
                    return a.n > b.n;
                }
            );
            std::copy(kept.begin(), kept.end(), p.nest);
            p.nests = kept.size();
            p.run_bytes = bytes;
        }

        // A side's pages: along the columns, down the rows (turned tiles, which keep
        // their slots, the other way), then the loops whose turns have their own.
        bool lay(bool from, BlockSide& s) {
            s.side = from ? move_.from : move_.to;
            const uint32_t page = kPageItems << s.side.item;
            s.part = from ? part_ : s.side.tiles ? 32 : kPageItems;
            s.bytes = s.side.tiles ? page / 32 * s.part : page / kPageItems * s.part;
            const int64_t count = slots(from);
            if (count > kArenaBytes / s.bytes) {
                return false;
            }
            s.slots = count;
            uint32_t slot = 1;
            bool fits = true;
            const auto add = [&](int64_t pages, int64_t all, int64_t last, int loop) {
                if (all == 1) {
                    return;
                }
                fits = fits && s.spans < kMostSpans;
                if (fits) {
                    s.span[s.spans++] = {
                        uint32_t(pages),
                        uint16_t(all),
                        uint16_t(last),
                        uint16_t(slot),
                        uint8_t(loop),
                        0
                    };
                }
                slot *= all;
            };
            const uint32_t order[2] = {kAxisC, kAxisR};
            for (int k = 0; k < 2; ++k) {
                const uint32_t axis = order[!from && way_ == kTurnTiles ? 1 - k : k];
                (axis == kAxisR ? s.slots_r : s.slots_c) = slot;
                const std::vector<int> found = fine_loops(from, axis);
                add(
                    axis == kAxisR ? s.side.wide : 1,
                    extent(from, axis, false),
                    extent(from, axis, true),
                    found.empty() ? 0 : found.back()
                );
            }
            for (size_t i = loops_.size(); i-- > 0;) {
                const Turns& loop = loops_[i];
                const Along& along = from ? loop.from : loop.to;
                slots_[from][i] = 0;
                if (along.step == 0 || fine(from, loop) || loop.each == 1) {
                    continue;
                }
                slots_[from][i] = slot;
                const int64_t columns = s.side.tiles ? 32 : kPageItems;
                if (
                    along.axis != kAxisM &&
                    along.step % (along.axis == kAxisR ? 32 : columns)
                ) {
                    return false;  // parts of one page
                }
                const int64_t pages = (
                    along.axis == kAxisM
                        ? along.step * s.side.matrix
                        : along.axis == kAxisR
                            ? along.step / 32 * s.side.wide
                            : along.step / columns
                );
                add(pages, loop.each, (loop.turns - 1) % loop.each + 1, i);
            }
            return fits;
        }

        // Loops that share an axis inside a side's tiles are one group: elsewhere the
        // places in L1 of two loops add up.
        void group(Blocks& p) const {
            std::vector<int> of(loops_.size());
            std::iota(of.begin(), of.end(), 0);
            const auto join = [&](int a, int b) {
                const int was = of[b], is = of[a];
                std::replace(of.begin(), of.end(), was, is);
            };
            for (const bool from : {true, false}) {
                for (const uint32_t axis : {kAxisR, kAxisC}) {
                    if (!(from ? move_.from : move_.to).tiles) {
                        continue;
                    }
                    const std::vector<int> found = fine_loops(from, axis);
                    for (size_t i = 1; i < found.size(); ++i) {
                        join(found[0], found[i]);
                    }
                }
            }
            std::vector<int> names{of[run_]};
            for (size_t i = 0; i < loops_.size(); ++i) {
                if (loops_[i].each == 1) {
                    continue;
                }
                auto name = std::find(names.begin(), names.end(), of[i]);
                if (name == names.end()) {
                    names.push_back(of[i]);
                    name = names.end() - 1;
                }
                p.loop[i].group = name - names.begin();
            }
            p.groups = names.size();
        }

        bool tables_fit(const Blocks& p) const {
            uint64_t offsets = 1, runs = 1;
            for (uint32_t group = 0; group < p.groups; ++group) {
                uint64_t turns = 1;
                for (uint32_t i = 0; i < p.loops; ++i) {
                    const bool one = p.loop[i].group == group && i != p.run_loop;
                    turns *= one ? p.loop[i].each : 1;
                }
                if (group == 0) {
                    runs = turns * (p.loop[p.run_loop].each / kFaceItems + 2);
                } else if (turns > kMostRows) {
                    return false;
                } else {
                    offsets *= turns;
                }
            }
            return runs <= kMostRuns && offsets <= kMostOffsets;
        }

        // The arena: the descriptor, the tables, the stage, the blocks of both sides.
        bool place(Blocks& p, bool copies) const {
            // bytes of a side on their way: more bring nothing sooner, and what one
            // core holds no other can take
            constexpr uint32_t kAhead = 32768;
            const uint32_t from = p.from.slots * p.from.bytes;
            const uint32_t to = p.to.slots * p.to.bytes;
            uint32_t at = kBlocksRoomAt;
            p.at_tables = at;
            at += copies && p.nests == 0 ? (kTableBytes + 63) / 64 * 64 : 0;
            p.at_stage = at;
            p.stage_bytes = (
                way_ == kTurnThenCopy       ? from : way_ == kCopyThenTurn ? to : 0
            );
            p.stages = way_ == kCopyThenTurn ? 2 : 1;
            p.from.rings = p.to.rings = 1;
            if (whole_) {  // one place for both
                p.from.at = p.to.at = at;
                const uint32_t most = std::min(kAhead, kArenaBytes - at) / from;
                p.from.rings = p.to.rings = std::min(most, kMostRings);
                return most != 0;
            }
            const auto all = [&] {
                return (
                    at + uint64_t(p.stages) * p.stage_bytes +
                    uint64_t(p.from.rings) * from + uint64_t(p.to.rings) * to
                );
            };
            if (all() > kArenaBytes) {
                p.stages = 1;
            }
            if (all() > kArenaBytes) {
                return false;
            }
            for (bool grew = true; grew;) {
                grew = false;
                for (BlockSide* s : {&p.from, &p.to}) {
                    const uint64_t bytes = uint64_t(s->slots) * s->bytes;
                    const bool wants = (
                        s->rings < 2 ||
                        (s->rings < kMostRings && s->rings * bytes < kAhead)
                    );
                    if (wants && all() + bytes <= kArenaBytes) {
                        ++s->rings;
                        grew = true;
                    }
                }
            }
            p.from.at = at + p.stages * p.stage_bytes;
            p.to.at = p.from.at + p.from.rings * from;
            return true;
        }

        Move move_;  // its reversed loops the other way round on both sides
        const Card& card_;
        const bool whole_;
        std::vector<Turns> loops_;
        BlockWay way_ = kCopyRuns;
        int run_ = 0;
        int64_t part_ = 32;  // a source slot's, BlockSide's
        uint16_t slots_[2][kMostLoops] =
            {};  // of a turn, the target's and the source's
    };

}  // namespace nn::plan
