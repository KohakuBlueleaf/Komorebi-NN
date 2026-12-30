#include "bridge/card/memory.hpp"

#include <algorithm>
#include <numeric>
#include <string_view>

#include "bridge/bridge.hpp"
#include "bridge/card/pages.hpp"
#include "bridge/expr.hpp"
#include "bridge/recorder.hpp"
#include "kernels/exchange/exchange.h"

namespace knn {

    namespace {

        constexpr int64_t kTileSide = 32;
        constexpr int64_t kCopyCores = 64;  // of a copy on one card
        // A line across the links takes the time of this many bytes besides its own:
        // many short runs are packed into one.
        constexpr int64_t kLineBytes = 600 << 10;
        // Terms of fewer pages are packed side by side and cross as one tensor.
        constexpr int64_t kPackedPages = 512;
        // Terms of fewer pages go whole to the other card: what adding all of them
        // takes longer than adding half is less than what a second crossing costs.
        constexpr int64_t kWholePages = 2048;
        // So many tensors at most cross in one stretch in which nothing else runs.
        constexpr size_t kTogether = 16;
        constexpr size_t kStretches = KNQ_BLOCK_WORDS * 4 / sizeof(nn::Stretch);

        // Where a box lies in a grid stored in row-major order: `runs` runs of `run`
        // places side by side; null when it is not such.
        struct Span {
            int64_t first = 0, run = 1, runs = 1, step = 0;
        };

        std::optional<Span> span_of(
            const Dims& grid, const Dims& start, const Dims& size
        ) {
            Span span;
            int64_t stride = 1;
            bool cut = false;  // a dim inside is taken in part: the box is runs
            for (int d = grid.size() - 1; d >= 0; stride *= grid[d--]) {
                span.first += start[d] * stride;
                if (size[d] == 1) {
                    cut = cut || grid[d] != 1;
                    continue;
                }
                if (!cut) {
                    span.run *= size[d];
                } else if (span.runs == 1) {
                    span.runs = size[d];
                    span.step = stride;
                } else if (span.runs * span.step == stride) {
                    span.runs *= size[d];
                } else {
                    return std::nullopt;
                }
                cut = cut || size[d] != grid[d];
            }
            return span;
        }

    }  // namespace

    CardMemory::CardMemory(std::shared_ptr<Queue> queue, uint32_t send) :
        queue_(std::move(queue)), send_(send) {
    }

    // ---- tensors ----

    Layout CardMemory::layout_of(DType dtype, const Dims& shape) const {
        const int rank = shape.size();
        // one row too: products and attention read tiles, and a decode is such calls
        const bool matrix = rank > 1 && shape[rank - 1] > 1 && shape[rank - 2] > 0;
        const bool block = dtype == DType::bfp8 || dtype == DType::bfp4;
        if (block || !matrix || dtype == DType::i32) {  // an index is read by row
            return block ? Layout::tile : Layout::row;
        }
        // many small matrices that would leave most of their tiles empty lie in rows
        const auto pages = [&](Layout layout) {
            const Tensor made{dtype, layout, Placement::same(), shape, nullptr};
            return Pages(made, 1, 0).count();
        };
        const bool sparse = pages(Layout::tile) > 2 * pages(Layout::row) + 64;
        return sparse ? Layout::row : Layout::tile;
    }

    Tensor CardMemory::make(
        DType dtype, Layout layout, const Dims& shape, Placement placement
    ) {
        Tensor made{dtype, layout, placement, shape, nullptr};
        const int64_t banks = queue_->banks();
        std::vector<uint64_t> bytes;
        for (int c = 0; c < cards(); ++c) {
            const int64_t pages = Pages(made, cards(), c).count();
            bytes.push_back(
                (pages + banks - 1) / banks * bytes_of(dtype, kPageElements)
            );
        }
        made.storage = queue_->allocate(bytes);
        return made;
    }

    Tensor CardMemory::empty(
        DType dtype, const Dims& shape, Placement placement, bool rows
    ) {
        const Layout layout = rows ? Layout::row : layout_of(dtype, shape);
        return make(dtype, layout, shape, placement);
    }

    Tensor CardMemory::relabel(
        const Tensor& in, const Dims& shape, Placement placement
    ) {
        Tensor out = in;
        out.shape = shape;
        out.placement = placement;
        for (int c = 0; c < cards(); ++c) {
            const Dims was = in.local(cards(), c), is = out.local(cards(), c);
            const int a = was.size(), b = is.size();
            const bool same = (
                was.count() == is.count() &&
                (
                    in.layout == Layout::row || was.count() == 0 ||
                    (
                        a > 1 && b > 1 && was[a - 1] == is[b - 1] &&
                        was[a - 2] == is[b - 2]
                    )
                )
            );
            if (!same) {
                return {};
            }
        }
        return out;
    }

    void CardMemory::upload(const void* data, const Tensor& out) {
        Recorder::breaks("values from the host");
        const auto* whole = static_cast<const uint8_t*>(data);
        for (int c = 0; c < cards(); ++c) {
            const Pages pages(out, cards(), c);
            queue_->pull(
                out,
                c,
                pages.count(),
                [&](uint8_t* to, uint64_t first, uint64_t count) {
                    pages.fill(to, first, count, whole);
                }
            );
        }
    }

    void CardMemory::before_reading(std::span<const Tensor> tensors) {
        Recorder* const recorder = Recorder::current();
        for (const Tensor& tensor : tensors) {
            if (recorder != nullptr && recorder->held != nullptr) {
                recorder->held->give_maker(tensor);
            }
        }
    }

    void CardMemory::download(const Tensor& in, void* data) {
        before_reading({&in, 1});
        Recorder::breaks("values read by the host");
        auto* whole = static_cast<uint8_t*>(data);
        for (int c = 0; c < cards(); ++c) {
            const Pages pages(in, cards(), c);
            queue_->push(
                in,
                c,
                pages.count(),
                [&](const uint8_t* from, uint64_t first, uint64_t count) {
                    pages.read(from, first, count, whole);
                }
            );
            if (in.placement == Placement::same()) {
                return;
            }
        }
    }

    // ---- between the cards ----

    std::optional<CardMemory::Runs> CardMemory::runs_of(
        const Tensor& tensor, int card, const Box& box
    ) const {
        const Dims part = tensor.local(cards(), card);
        const Dims origin = tensor.start(cards(), card);
        const int rank = part.size();
        Dims grid = part, start = box.start, size = box.size;
        for (int d = 0; d < rank; ++d) {
            start[d] -= origin[d];
        }
        if (tensor.layout == Layout::tile) {
            for (int d = std::max(rank - 2, 0); d < rank; ++d) {  // in tiles
                const int64_t end = start[d] + size[d];
                if (
                    start[d] % kTileSide != 0 ||
                    (end % kTileSide != 0 && end != part[d])
                ) {
                    return std::nullopt;
                }
                grid[d] = (grid[d] + kTileSide - 1) / kTileSide;
                start[d] /= kTileSide;
                size[d] = (size[d] + kTileSide - 1) / kTileSide;
            }
            const auto span = span_of(grid, start, size);
            if (!span) {
                return std::nullopt;
            }
            return Runs{span->first, span->run, span->runs, span->step};
        }
        const auto span = span_of(grid, start, size);
        if (!span) {
            return std::nullopt;
        }
        const bool to_the_end = (
            span->runs == 1 && span->first + span->run == part.count()
        );
        if (
            span->first % kPageElements != 0 || span->step % kPageElements != 0 ||
            (span->run % kPageElements != 0 && !to_the_end)
        ) {
            return std::nullopt;
        }
        return Runs{
            span->first / kPageElements,
            (span->run + kPageElements - 1) / kPageElements,
            span->runs,
            span->step / kPageElements
        };
    }

    std::optional<Command> CardMemory::sent(const Crossing& one, int card) const {
        const std::optional<Send>& part = one.parts[card];
        if (!part) {
            return std::nullopt;
        }
        const int64_t pages = part->here.pages * part->here.runs;
        // one run on one side takes the other side's cut
        const int64_t run = std::min(part->here.pages, part->there.pages);
        const auto step = [&](const Runs& side) {
            return static_cast<uint32_t>(side.runs == 1 ? run : side.step);
        };
        const bool across = part->to != card;
        Command command;
        command.handler = send_ & 0xFF;
        command.program = send_ >> 8;
        command.first = across ? workers(card) : 0;
        command.cores = static_cast<uint32_t>(
            across ? 1 : std::min<int64_t>({pages, kCopyCores, workers(card)})
        );
        command.args = {
            address(one.in, card),
            static_cast<uint32_t>(pages),
            address(one.out, part->to),
            static_cast<uint32_t>(part->to),
            static_cast<uint32_t>(bytes_of(one.in.dtype, kPageElements)),
            static_cast<uint32_t>(part->here.first),
            static_cast<uint32_t>(part->there.first),
            static_cast<uint32_t>(run),
            step(part->here),
            step(part->there),
        };
        return command;
    }

    void CardMemory::cross(std::span<const Crossing> all) {
        Recorder::breaks("a call across cards");
        using Calls = std::vector<std::vector<std::optional<Command>>>;
        for (size_t k = 0; k < all.size(); k += kTogether) {
            const auto some = all.subspan(k, std::min(kTogether, all.size() - k));
            std::vector<Tensor> from, to;
            Calls across;
            for (const Crossing& one : some) {
                std::vector<std::optional<Command>> commands(cards());
                bool any = false;
                for (int c = 0; c < cards(); ++c) {
                    if (one.parts[c] && one.parts[c]->to != c) {
                        commands[c] = sent(one, c);
                        any = true;
                    }
                }
                if (any) {
                    from.push_back(one.in);
                    to.push_back(one.out);
                    across.push_back(std::move(commands));
                }
            }
            // Pages crossing beside calls that load the DRAM can stop the NoC for good
            // (Komorebi, docs/reference/hazards.md): nothing runs beside them.
            if (!across.empty()) {
                queue_->alone("exchange", from, to, across);
            }
        }
        for (const Crossing& one : all) {  // what stays on its card runs beside others
            std::vector<std::optional<Command>> commands(cards());
            bool any = false;
            for (int c = 0; c < cards(); ++c) {
                if (one.parts[c] && one.parts[c]->to == c) {
                    commands[c] = sent(one, c);
                    any = true;
                }
            }
            if (any) {
                const Calls calls{std::move(commands)};
                queue_->together("exchange", {&one.in, 1}, {&one.out, 1}, calls, false);
            }
        }
    }

    // `boxes[c]` of `tensor` as card c holds it; a card whose box is empty has none.
    Operand CardMemory::part_of(
        const Tensor& tensor, const std::vector<Box>& boxes
    ) const {
        Operand part(tensor, cards());
        for (int c = 0; c < cards(); ++c) {
            View& view = part.views[c];
            const Dims origin = tensor.start(cards(), c);
            view.sizes = boxes[c].size;
            view.offset = 0;
            for (int d = 0; d < origin.size() && view.sizes.count() != 0; ++d) {
                view.offset += (boxes[c].start[d] - origin[d]) * view.strides[d];
            }
        }
        return part;
    }

    // Each card c takes what card c + `turn` holds of its part of `out`.
    void CardMemory::round(
        const Tensor& in, const Tensor& out, int turn, Rounds& made
    ) {
        const int rank = in.shape.size(), n = cards();
        std::vector<Box> wanted(n);
        Dims most = Dims::filled(rank, 0);
        bool any = false, direct = in.layout == out.layout;
        Sends parts(n);
        for (int c = 0; c < n; ++c) {
            const int from = (c + turn) % n;
            Box& box = wanted[c];
            box.start = out.start(n, c);
            box.size = out.local(n, c);
            const Dims start = in.start(n, from), size = in.local(n, from);
            for (int d = 0; d < rank; ++d) {
                const int64_t end = (
                    std::min(box.start[d] + box.size[d], start[d] + size[d])
                );
                box.start[d] = std::max(box.start[d], start[d]);
                box.size[d] = std::max<int64_t>(end - box.start[d], 0);
            }
            if (box.size.count() == 0 || size.count() == 0) {
                box.size = Dims::filled(rank, 0);
                continue;
            }
            any = true;
            for (int d = 0; d < rank; ++d) {
                most[d] = std::max(most[d], box.size[d]);
            }
            const auto here = runs_of(in, from, box), there = runs_of(out, c, box);
            direct = (
                direct && there && here &&
                (there->runs == here->runs || there->runs == 1 || here->runs == 1)
            );
            if (direct) {
                const int64_t runs = std::max(there->runs, here->runs);
                const int64_t bytes = (
                    here->pages * here->runs * bytes_of(in.dtype, kPageElements)
                );
                direct = turn == 0 || (runs - 1) * kLineBytes <= bytes;
                parts[from] = Send{c, *here, *there};
            }
        }
        if (!any) {
            return;
        }
        if (direct) {
            made.crossings.push_back({in, out, std::move(parts)});
            return;
        }
        if (turn == 0) {
            made.placed.emplace_back(part_of(out, wanted), part_of(in, wanted));
            return;
        }
        // the holder makes the box contiguous, its pages cross, the taker places it
        const Tensor packed = make(in.dtype, in.layout, most, Placement::same());
        const Tensor got = make(in.dtype, in.layout, most, Placement::same());
        std::vector<Box> given(n), packs(n), gots(n);
        const Dims zero = Dims::filled(rank, 0);
        const int64_t pages = Pages(packed, n, 0).count();
        for (int c = 0; c < n; ++c) {
            const int from = (c + turn) % n;
            given[from] = wanted[c];
            packs[from] = {zero, wanted[c].size};
            gots[c] = {zero, wanted[c].size};
            parts[from].reset();
            if (wanted[c].size.count() != 0) {
                parts[from] = Send{c, {0, pages}, {0, pages}};
            }
        }
        write(WriteOp::put, part_of(packed, packs), part_of(in, given));
        made.crossings.push_back({packed, got, std::move(parts)});
        made.placed.emplace_back(part_of(out, wanted), part_of(got, gots));
    }

    void CardMemory::exchange(std::span<const Tensor> in, std::span<const Tensor> out) {
        before_reading(in);
        Rounds made;
        for (size_t k = 0; k < in.size(); ++k) {
            exchange_in(in[k], out[k], made);
        }
        if (!made.crossings.empty()) {
            cross(made.crossings);
        }
        for (const auto& [to, from] : made.placed) {
            write(WriteOp::put, to, from);
        }
    }

    // What takes `in` to `out`, added to `made`.
    void CardMemory::exchange_in(const Tensor& in, const Tensor& out, Rounds& made) {
        if (in.shape.empty()) {  // one element: a dim of 1, for the boxes
            Tensor from = in, to = out;
            from.shape = to.shape = {1};
            exchange_in(from, to, made);
            return;
        }
        const int n = cards();
        if (in.placement.kind == Placement::kPartial && n > 1) {
            const bool whole = (
                out.placement == Placement::same() && out.layout == in.layout
            );
            const Tensor sum = (
                whole ? out : make(out.dtype, in.layout, in.shape, Placement::same())
            );
            combine({&in, 1}, {&sum, 1});
            if (!whole) {
                exchange_in(sum, out, made);
            }
            return;
        }
        count("exchange");
        if (in.dtype != out.dtype) {
            const Tensor cast = make(out.dtype, out.layout, in.shape, in.placement);
            Expr same;
            same.output(same.input(in.dtype));
            const Operand from(in, n), to(cast, n);
            map(same.lower(), {&from, 1}, {&to, 1});
            exchange_in(cast, out, made);
            return;
        }
        if (
            in.placement.kind == Placement::kOne &&
            out.placement == Placement::same() && in.layout == out.layout
        ) {
            const Runs all{0, Pages(out, n, 0).count()};
            for (int c = 0; c < n; ++c) {
                Sends parts(n);
                parts[in.placement.at] = Send{c, all, all};
                made.crossings.push_back({in, out, std::move(parts)});
            }
            return;
        }
        // what every card holds each has at home
        const bool home = (
            in.placement.kind == Placement::kSame ||
            in.placement.kind == Placement::kPartial
        );
        for (int turn = 0; turn < (home ? 1 : n); ++turn) {
            round(in, out, turn, made);
        }
    }

    void CardMemory::listed(
        std::span<const Tensor> parts, const Tensor& whole, bool packs
    ) {
        Recorder::breaks("a call across cards");
        const auto bytes = static_cast<uint32_t>(bytes_of(whole.dtype, kPageElements));
        std::vector<int64_t> pages;
        for (const Tensor& part : parts) {
            pages.push_back(Pages(part, cards(), 0).count());
        }
        int64_t first = 0;
        for (size_t k = 0; k < parts.size();) {  // as many commands as the list takes
            const size_t end = std::min(parts.size(), k + kStretches);
            const int64_t count = (
                std::accumulate(pages.begin() + k, pages.begin() + end, int64_t(0))
            );
            std::vector<std::optional<Command>> commands(cards());
            std::vector<std::vector<nn::Stretch>> lists(cards());
            for (int c = 0; c < cards() && count != 0; ++c) {
                for (size_t i = k; i < end; ++i) {
                    if (pages[i] != 0) {
                        lists[c].push_back({
                            address(parts[i], c),
                            static_cast<uint32_t>(pages[i])
                        });
                    }
                }
                Command command;
                command.handler = send_ & 0xFF;
                command.program = send_ >> 8;
                command.cores = static_cast<uint32_t>(
                    std::min<int64_t>({count, kCopyCores, workers(c)})
                );
                command.args = {
                    packs ? 0 : address(whole, c),
                    static_cast<uint32_t>(count),
                    packs ? address(whole, c) : 0,
                    static_cast<uint32_t>(c),
                    bytes,
                    static_cast<uint32_t>(packs ? 0 : first),
                    static_cast<uint32_t>(packs ? first : 0),
                    0,
                    0,
                    packs ? nn::kListedHere : nn::kListedThere,
                };
                command.block = {
                    reinterpret_cast<const uint32_t*>(lists[c].data()),
                    lists[c].size() * sizeof(nn::Stretch) / 4
                };
                commands[c] = command;
            }
            if (count != 0) {
                const std::span<const Tensor> some = parts.subspan(k, end - k);
                const std::span<const Tensor> all{&whole, 1};
                queue_->call(
                    "exchange", packs ? some : all, packs ? all : some, commands
                );
            }
            first += count;
            k = end;
        }
    }

    // Each card adds up an equal share of the pages, padding and all, and sends it to
    // the others: every card has the same sum. Small terms of two cards go whole to the
    // other instead and cross once: a + b is b + a. What crosses for all of them does
    // so together.
    void CardMemory::add_up(
        std::span<const Tensor> terms, std::span<const Tensor> sums
    ) {
        const int n = cards();

        struct Sum {
            Tensor terms, sums;  // the pages in order, whatever the shape and layout
            int64_t pages;
            bool whole;
            std::vector<Box> share;
            std::vector<Operand> given;
        };

        std::vector<Sum> all;
        std::vector<Crossing> there, back;
        // each card's part to the one `turn` before it: that card's share, or its own
        const auto shares = [&](const Sum& of, int turn, bool own, bool packed) {
            Sends parts(n);
            for (int c = 0; c < n; ++c) {
                const int to = (c + n - turn) % n;
                const Range range = of.whole ? Range{0, of.pages}
                                             : extent(of.pages, n, own ? c : to);
                if (range.size != 0) {
                    parts[c] = Send{
                        to,
                        {range.begin, range.size},
                        {packed ? 0 : range.begin, range.size}
                    };
                }
            }
            return parts;
        };
        for (size_t k = 0; k < terms.size(); ++k) {
            const int64_t pages = Pages(terms[k], n, 0).count();
            const bool alike = terms[k].layout == sums[k].layout;
            if (!alike || Pages(sums[k], n, 0).count() != pages) {
                throw Error("the cards' terms and their sum lie in different pages");
            }
            const auto paged = [&](Tensor t) {
                t.layout = Layout::tile;
                t.shape = {pages, kTileSide, kTileSide};
                t.placement = Placement::same();
                return t;
            };
            Sum one{
                paged(terms[k]), paged(sums[k]), pages, n == 2 && pages < kWholePages
            };
            for (int c = 0; c < n; ++c) {
                const Range range = one.whole ? Range{0, pages} : extent(pages, n, c);
                one.share.push_back({
                    {range.begin, 0, 0},
                    {range.size, kTileSide, kTileSide}
                });
            }
            one.given.push_back(part_of(one.terms, one.share));
            for (int turn = 1; turn < n; ++turn) {
                const Tensor got = (
                    make(
                        one.terms.dtype,
                        Layout::tile,
                        one.terms.shape,
                        one.whole ? Placement::same() : Placement::split(0)
                    )
                );
                there.push_back({one.terms, got, shares(one, turn, false, true)});
                one.given.emplace_back(got, n);
            }
            all.push_back(std::move(one));
        }
        cross(there);
        for (size_t k = 0; k < all.size(); ++k) {
            Sum& one = all[k];
            sum_of(one.given, part_of(one.sums, one.share), terms[k].placement.combine);
            for (int turn = 1; turn < n && !one.whole; ++turn) {
                back.push_back({one.sums, one.sums, shares(one, turn, true, false)});
            }
        }
        if (!back.empty()) {
            cross(back);
        }
    }

    // `to` = the sum, or the largest or smallest, of `given`.
    void CardMemory::sum_of(
        std::vector<Operand> given, const Operand& to, Placement::Combine how
    ) {
        while (given.size() > 1) {
            const size_t taken = std::min<size_t>(given.size(), kMapInputs);
            const DType dtype = given[0].dtype();
            Expr all;
            Value value = all.input(dtype);
            for (size_t i = 1; i < taken; ++i) {
                const Value next = all.input(dtype);
                switch (how) {
                    case Placement::kSum:
                        value = value + next;
                        break;
                    case Placement::kMax:
                        value = max(value, next);
                        break;
                    default: value = min(value, next);
                }
            }
            all.output(value);
            Operand out = to;
            if (taken < given.size()) {
                out = given[0];
                const Dims& shape = given[1].base.shape;
                out = (
                    Operand(
                        make(dtype, Layout::tile, shape, given[1].base.placement), cards()
                    )
                );
            }
            map(all.lower(), {given.data(), taken}, {&out, 1});
            given.erase(given.begin(), given.begin() + taken);
            given.insert(given.begin(), out);
        }
    }

    // The small ones side by side, as one; all in the same crossings.
    void CardMemory::combine(
        std::span<const Tensor> terms, std::span<const Tensor> sums
    ) {
        before_reading(terms);
        count("exchange");
        std::vector<Tensor> small, results, from, to;
        int64_t pages = 0;
        for (size_t k = 0; k < terms.size(); ++k) {
            const int64_t own = Pages(terms[k], cards(), 0).count();
            if (own >= kPackedPages) {
                from.push_back(terms[k]);
                to.push_back(sums[k]);
            } else if (own != 0) {
                small.push_back(terms[k]);
                results.push_back(sums[k]);
                pages += own;
            }
        }
        const bool packs = small.size() >= 3;  // of fewer, packing takes as long
        Tensor sum;
        if (packs) {
            const Dims shape{pages, kTileSide, kTileSide};
            const Tensor packed = (
                make(terms[0].dtype, Layout::tile, shape, terms[0].placement)
            );
            sum = make(sums[0].dtype, Layout::tile, shape, Placement::same());
            listed(small, packed, true);
            from.push_back(packed);
            to.push_back(sum);
        } else {
            from.insert(from.end(), small.begin(), small.end());
            to.insert(to.end(), results.begin(), results.end());
        }
        if (!from.empty()) {
            add_up(from, to);
        }
        if (packs) {
            listed(results, sum, false);
        }
    }

    // ---- the calls' ends, memory, counts ----

    void CardMemory::close() {
        queue_->close();
    }

    void CardMemory::wait() {
        queue_->wait(queue_->last());
    }

    void CardMemory::synchronize() {
        queue_->synchronize();
    }

    uint64_t CardMemory::event() {
        return queue_->last();
    }

    bool CardMemory::done(uint64_t event) {
        return queue_->done(event);
    }

    void CardMemory::hold(bool on) {
        queue_->hold(on);
    }

    void CardMemory::wait(uint64_t event) {
        queue_->wait(event);
    }

    Memory CardMemory::memory() {
        return queue_->memory();
    }

    void CardMemory::reset_peak() {
        queue_->reset_peak();
    }

    void CardMemory::count(const char* what, int64_t n) {
        std::lock_guard<std::mutex> hold(mutex_);
        const auto found = counts_.find(std::string_view(what));
        if (found != counts_.end()) {
            found->second += n;
        } else {
            counts_.emplace(what, n);
        }
    }

    std::vector<Timed> CardMemory::time(bool on) {
        return queue_->time(on);
    }

    std::vector<std::pair<std::string, int64_t>> CardMemory::counts() const {
        std::lock_guard<std::mutex> hold(mutex_);
        return {counts_.begin(), counts_.end()};
    }

}  // namespace knn
