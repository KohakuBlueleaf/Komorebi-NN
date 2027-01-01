// Plans a scatter: the index and the source in dense rows, the target where it lies if
// its layout has an update's elements side by side, else in rows of its own.
#pragma once

#include <algorithm>
#include <tuple>

#include "../scatter/image.h"
#include "../scatter/scatter.h"
#include "move.hpp"
#include "sums.hpp"

namespace nn::plan {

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

    // The tiles of a section of a row of tiles: 32, or fewer where an owner then has at
    // most two groups and the busiest the fewest tiles; each section is work to send.
    inline uint32_t section_of(const Side& side, int64_t updates, uint32_t cores) {
        const int64_t high = side.pages / side.wide;
        constexpr uint32_t kLeastTiles = 3;
        uint32_t best = 32;
        int64_t least = 0;
        for (uint32_t tiles = 32; tiles >= kLeastTiles; --tiles) {
            const int64_t parts = (side.wide + tiles - 1) / tiles;
            const int64_t groups = high * parts;
            const int64_t owners = (
                std::clamp<int64_t>(
                    updates * parts / 8, 1, std::min<int64_t>(cores, groups)
                )
            );
            const int64_t each = (groups + owners - 1) / owners;
            const int64_t most = each * std::min(tiles, side.wide);
            if (least == 0 || (each <= 2 && most < least)) {
                best = tiles;
                least = most;
            }
        }
        return best;
    }

    inline uint32_t to_64(uint32_t bytes) {
        return (bytes + 63) / 64 * 64;
    }

    // Who sends and who owns, what each core holds in the arena, and the commands: more
    // than one where the owners have more groups than their tables.
    inline void share_scatter(
        Scatter call,
        const Side& side,
        int64_t units,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const bool element = is_element(call.place);
        const uint32_t item = item_shift(call.type);
        const uint32_t longest = std::min<uint32_t>(call.run, call.piece);
        call.parts = element ? call.run : (call.run + call.piece - 1) / call.piece;
        // a run that does not begin where a page's piece of it does lies in two
        const bool aligned = (
            call.run < kPageItems
                ? kPageItems % call.run == 0
                : call.run % kPageItems == 0
        );
        call.pieces = call.place == kAtRun && !aligned ? 2 : 1;
        if (units * call.pieces > int64_t(1) << 31) {
            throw std::invalid_argument("scatter: more updates than 2^31");
        }
        call.units = units;
        uint32_t senders = std::clamp<int64_t>(units / 64, 1, card.cores);
        call.block = (
            std::min<int64_t>((units + senders - 1) / senders, kMostBlock / call.pieces)
        );
        call.blocks = (units + call.block - 1) / call.block;
        call.senders = std::min(senders, call.blocks);

        const uint32_t per_pages = (call.per + kPageItems - 1) / kPageItems + 1;
        const uint32_t of_block = (
            ((call.block + call.parts - 1) / call.parts + kPageItems - 1) / kPageItems +
            1
        );
        call.window = std::min(call.shared ? per_pages : of_block, kMostWindow);

        const uint32_t tiles = (
            call.place == kAtRow ? std::min<uint32_t>(call.wide, call.piece / 32) : 0
        );
        const int64_t groups = (
            call.place == kAtRow ? side.pages / side.wide * call.parts : side.pages
        );
        // as few as the updates ask, as many as the groups' tables need
        const uint32_t most_buckets = call.place == kAtRow ? 4096 : 8192;
        const uint32_t owners = (
            std::clamp<int64_t>(
                std::max<int64_t>(
                    units / 8, (groups + most_buckets - 1) / most_buckets
                ),
                1,
                std::min<int64_t>(card.cores, groups)
            )
        );

        // the arena: a sender's pages, keys, values and notices, its hot rows, its two
        // blocks, then an owner's entries, chains, sums, slots and rows of the source
        const bool order_free = (
            call.op == kSum || call.op == kLargest || call.op == kSmallest
        );
        const bool sums_rows = (
            order_free &&
            (call.place == kAtRow || (call.place == kAtRun && call.pieces == 1))
        );
        const uint32_t page_row = std::min<uint32_t>(call.run, kPageItems);
        call.hot = (
            sums_rows
                ? std::min(kHotRows * ((page_row + longest - 1) / longest), kMostHot)
                : 0
        );
        const uint32_t made = call.block * call.pieces;
        call.at_read = kReadAt;
        if (!element) {
            call.window = std::min<uint32_t>(call.window, 3);
        }
        uint32_t at = (
            kReadAt + call.window * 4096 * (element ? 2 : 1) + to_64(made * 9) +
            kMostCores * sizeof(Notice)
        );
        call.at_hot = to_64(at);
        at = call.at_hot;
        if (call.hot) {
            at += to_64(kHotTable * 8) + to_64(2 * sizeof(RowSumJob)) + kStageBytes;
        }
        call.at_outbox = at;
        call.sums_at = to_64(made * 8 + kMostCores * 8);
        call.partial_bytes = element ? kPartialBytes : to_64(longest * 4);
        call.outbox_bytes = (call.sums_at + call.hot * call.partial_bytes);
        if (element) {
            call.outbox_bytes = std::max(call.outbox_bytes, kMostSpan * kPartialBytes);
        }
        call.at_store = call.at_outbox + kBlocksHeld * call.outbox_bytes;
        call.store = (
            std::max<uint32_t>(
                made + kMostCores,
                element
                    ? 32768
                    : call.place == kAtRow
                        ? 8192
                        : 12288
            )
        );
        call.buckets = std::min<int64_t>((groups + owners - 1) / owners, most_buckets);
        call.at_buckets = to_64(call.at_store + call.store * (sizeof(Entry) + 2));
        call.at_partials = to_64(call.at_buckets + call.buckets * (sizeof(Bucket) + 2));
        call.partials = element || call.hot ? kPartials : 0;
        call.at_slots = call.at_partials + call.partials * call.partial_bytes;
        uint32_t room = kOutsideMade - call.at_slots;
        if (call.place == kAtRow) {
            // rows of 32 bits are added where they lie
            const uint32_t native = tiles * (kPageItems << item);
            call.acc_at = native;
            call.slot_bytes = native + (item == 2 ? 0 : to_64(32 * longest * 4));
            call.slots = 2;
        } else {
            call.slot_bytes = 4096;
            const uint32_t most = element ? room : room / 2;
            call.slots = std::min<uint32_t>(most / 4096, kMostJobs) & ~1u;
        }
        call.at_rows = call.at_slots + call.slots * call.slot_bytes;
        call.rows_bytes = element ? 0 : (kOutsideMade - call.at_rows) / 64 * 64;
        if (
            call.at_rows > kOutsideMade || call.slots < 2 ||
            (!element && call.rows_bytes < 2 * to_64((longest << item) + 64))
        ) {
            throw std::logic_error("scatter: a core's memory does not hold the call");
        }
        // Groups that fit an owner's slots stay there through several rounds: a sum in
        // bf16 is rounded once, and pack begins while entries still come.
        const bool rounds = (
            made + units * call.pieces > call.store ||
            int64_t(call.blocks) * (element ? kMostSpan : call.hot) > call.partials
        );
        const bool early = (
            call.buckets <= 4 &&
            units * call.pieces / owners >= (element ? kElementsToBegin : kRunsToBegin)
        );
        call.resident = (
            (call.type == kBf16 || (call.type == kFp32 && early)) &&
            (call.op == kSum || call.op == kProduct) && rounds &&
            call.buckets <= call.slots
        );

        const int64_t at_once = int64_t(owners) * call.buckets;
        for (int64_t first = 0; first < groups; first += at_once) {
            call.first_group = first;
            call.groups = std::min<int64_t>(groups - first, at_once);
            call.owners = std::min<int64_t>(owners, call.groups);
            // every write of an owner lands in the output's pages, on a core of its own
            const int64_t last = first + call.groups;
            const int64_t last_page = (
                call.place == kAtRow
                    ? (last - 1) / call.parts * side.wide + side.wide - 1
                    : last - 1
            );
            if (
                call.owners > card.cores || call.senders > card.cores ||
                last_page >= side.pages
            ) {
                throw std::logic_error("scatter: a write outside its cores or pages");
            }
            Command command;
            command.kernel = Kernel::scatter;
            command.cores = std::max(call.owners, call.senders);
            command.reads = {call.index, call.source, call.target};
            command.writes = {call.target};
            command.block = bytes_of(call);
            command.exclusive = command.cores > 1;
            command.indexed = true;
            commands.push_back(std::move(command));
        }
    }

    // A sum of reals into a target small against its updates: each core sums its share
    // into an image of the whole target, and the images are summed. False: the cores'
    // memory does not hold it.
    inline bool plan_images(
        const Scatter& call,
        const Side& side,
        int64_t updates,
        const Card& card,
        std::vector<Command>& commands
    ) {
        ScatterImage image{};
        image.target = call.target;
        image.index = call.index;
        image.source = call.source;
        image.index_first = call.index_first;
        image.source_first = call.source_first;
        image.lines = call.lines;
        image.per = call.per;
        image.size = call.size;
        image.run = call.run;
        image.wide = call.wide;
        image.height = call.height;
        image.updates = updates;
        image.pages = side.pages;
        image.type = call.type;
        image.place = call.place;
        image.shared = call.shared;
        image.constant = call.constant;
        image.steps = call.steps;
        const bool element = is_element(call.place);
        // a list holds whole rows of the source: a longer one goes to the owners
        const uint32_t row_bytes = (
            ((call.run << item_shift(call.type)) + 127) / 64 * 64
        );
        if (!element && row_bytes > kImageStage) {
            return false;
        }
        const uint32_t cores = std::min<int64_t>(card.cores, updates);
        image.window = 2;
        uint32_t at = kImageLists + 2 * kImageItems * sizeof(ImageItem);
        at += element ? 0 : 2 * kImageStage;
        image.at_window = at;
        at += image.window * 4096 * (element ? 2 : 1);
        image.sums.each = side.pages * (kPageItems * 4 / kUnitBytes);
        image.sums.results = 1;
        image.sums.result[0] = {call.target, 0, call.type, {}};
        lay_sums(image.sums, cores, card.columns, false, at);
        if (at > kOutsideMade) {
            return false;
        }
        Command command;
        command.kernel = Kernel::scatter_images;
        command.cores = cores;
        command.reads = {call.index, call.source, call.target};
        command.writes = {call.target};
        command.block = bytes_of(image);
        command.exclusive = cores > 1;
        command.indexed = true;
        commands.push_back(std::move(command));
        return true;
    }

    // Seconds an update takes less: of whole rows than of an element of its own; and of
    // an owner's elements, where they come along the last dim: sums, and others.
    constexpr double kRowsGain = 7e-10, kSumsGain = 3.5e-8, kPutsGain = 1.2e-8;

    // Whether each core adds into its own image of the target, where the updates are
    // many to a page of it: nothing crosses between cores but the images' sums.
    inline bool by_images(
        ScatterOp op, const Store& target, int64_t pages, double elements
    ) {
        constexpr int64_t kFewPages = 8;  // an image's sum costs by its pages
        return (
            op == kSum && (target.type == kBf16 || target.type == kFp32) &&
            pages <= kImagePages &&
            elements >= (pages <= kFewPages ? 1.0 : 4.0) * target.count()
        );
    }

    // target[.., index[.., i, ..], ..] op= source[.., i, ..] along `dim`. The index's
    // other sizes are the target's or 1; stride 0 over a dim is one for all of it.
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
        View by = index;
        for (size_t i = 0; i < rank; ++i) {
            by.strides[i] = index.sizes[i] == 1 ? 0 : index.strides[i];
            by.sizes[i] = i != dim && by.strides[i] == 0 ? 1 : index.sizes[i];
        }
        int64_t before = 1, after = 1, broad_before = 1, broad_after = 1;
        for (size_t i = 0; i < rank; ++i) {
            if (i != dim) {
                (i < dim ? before : after) *= target.shape[i];
                (i < dim ? broad_before : broad_after) *= by.sizes[i];
            }
        }
        const int64_t size = target.shape[dim], per = by.sizes[dim];
        if (before * after * size == 0 || per == 0) {
            return;
        }
        const Side side = side_of(target);
        if (int64_t(side.pages) * kPageItems > UINT32_MAX) {
            throw std::invalid_argument("scatter: a target of over 2^32 elements");
        }
        const bool rows = after > 1 && broad_after == 1;  // whole rows by one index
        // where the target turned, there and back, costs less than its updates gain
        const double updates = double(before) * per * (rows ? 1 : after);
        const double turning = 2 * laying(target, card);
        const auto turned = [&](const auto& turn, size_t along, bool tiles) {
            const View all = turn(View::whole(target));
            Store made{0, target.type, tiles, all.sizes};
            made.address = scratch_of(made, card);
            const View whole = View::whole(made);
            plan_move(all.sizes, all, whole, card, commands);
            plan_scatter(op, made, along, turn(by), turn(source), card, commands);
            plan_move(all.sizes, whole, all, card, commands);
        };
        // one index for all rows of a matrix: whole rows by one index
        if (
            target.tiles && rank >= 2 && dim + 1 == rank && by.sizes[dim - 1] == 1 &&
            target.shape[dim - 1] >= 16 && updates * kRowsGain > turning
        ) {
            turned(across, dim - 1, true);
            return;
        }
        // updates as dense as the target: along the last dim a block's lie in few
        // pages, fewest in rows, and a turn of a dim further out is two moves
        const double owners = std::min<int64_t>(card.cores, side.pages);
        const bool sums = (
            op == ScatterOp::kSum || op == ScatterOp::kLargest ||
            op == ScatterOp::kSmallest
        );
        if (
            target.tiles && !rows && after > 1 && size <= 2 * per &&
            !by_images(op, target, side.pages, updates) &&
            updates / owners * (sums ? kSumsGain : kPutsGain) >
                (dim + 2 == rank ? 1 : 2) * turning
        ) {
            turned(
                [&](const View& view) {
                    return last_of(view, dim);
                },
                rank - 1,
                size <= (dim + 2 == rank ? 32 : 64)
            );
            return;
        }
        Scatter call{};
        call.shared = broad_before == 1;
        for (size_t i = 0; i < rank; ++i) {
            // an index a line, or an element, where some share one too
            if (i != dim && (i < dim ? !call.shared : !rows)) {
                by.sizes[i] = target.shape[i];
            }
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
        // whole matrices of tiles by one index are runs of pages, as they are stored
        const bool pages = target.tiles && rows && dim + 2 < rank;
        if (pages) {
            if (!whole_tiles(from)) {
                Store tiles{0, target.type, true, from.sizes};
                tiles.address = scratch_of(tiles, card);
                plan_move(from.sizes, from, View::whole(tiles), card, commands);
                from = View::whole(tiles);
            }
            call.source = from.store.address;
        } else {
            std::tie(call.source, call.source_first) = in_rows(from, card, commands);
        }
        call.target = target.address;
        call.type = target.type;
        call.op = op;
        call.lines = before;
        call.per = per;
        call.size = size;
        call.run = rows ? after : 1;
        call.wide = side.wide;
        call.height = target.height();
        if (pages) {
            call.place = kAtRun;
            call.run = side.pages / (before * size) * kPageItems;
        } else if (rows) {
            call.place = target.tiles ? kAtRow : kAtRun;
        } else if (dim + 1 == rank || (after == 1 && !target.tiles)) {
            call.place = target.tiles ? kAtColumn : kAtElement;
        } else {
            call.place = kAtPlace;
            call.per = per * after;
            call.steps.after = after;
            call.steps.across = target.width();
            call.steps.tiles = target.tiles;
            call.steps.by_rows = target.tiles && dim + 2 == rank;
            call.steps.line = (
                target.tiles ? side.pages / before * kPageItems : size * after
            );
            call.steps.step = (
                call.steps.by_rows
                    ? side.wide * kPageItems
                    : target.tiles
                        ? call.steps.line / size
                        : after
            );
        }
        const double elements = double(before) * call.per * call.run;
        if (
            by_images(op, target, side.pages, elements) &&
            (target.type == kFp32 || !call.constant) &&
            plan_images(call, side, before * call.per, card, commands)
        ) {
            return;
        }
        // a short run of dense rows goes element by element, its values with it
        if (call.place == kAtRun && call.run <= kShortRun) {
            call.place = kAtElement;
        }
        call.piece = kPageItems;
        if (call.place == kAtRow) {
            call.piece = 32 * section_of(side, before * per, card.cores);
        }
        const int64_t units = (
            before * call.per *
            (
                call.place == kAtElement
                    ? call.run
                    : rows
                        ? (call.run + call.piece - 1) / call.piece
                        : 1
            )
        );
        share_scatter(call, side, units, card, commands);
    }

}  // namespace nn::plan
