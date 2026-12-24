#include "bridge/card/memory.hpp"

#include <algorithm>

#include "bridge/bridge.hpp"
#include "bridge/card/pages.hpp"
#include "bridge/expr.hpp"
#include "kernels/exchange/exchange.h"

namespace knn {

    namespace {

        constexpr int64_t kTileSide = 32;
        constexpr int64_t kFetchCores = 32;  // more ask faster than the links bring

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

    CardMemory::CardMemory(std::shared_ptr<Queue> queue, uint32_t exchange) :
        queue_(std::move(queue)), exchange_(exchange) {
    }

    // ---- tensors ----

    Layout CardMemory::layout_of(DType dtype, const Dims& shape) const {
        const int rank = shape.size();
        const bool matrix = rank > 1 && shape[rank - 1] > 1 && shape[rank - 2] > 1;
        const bool block = dtype == DType::bfp8 || dtype == DType::bfp4;
        if (block || !matrix || !is_float(dtype)) {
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

    void CardMemory::download(const Tensor& in, void* data) {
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

    void CardMemory::fetch(
        const Tensor& in,
        const Tensor& out,
        const std::vector<std::optional<Fetch>>& parts
    ) {
        const auto bytes = static_cast<uint32_t>(bytes_of(in.dtype, kPageElements));
        std::vector<std::optional<Command>> commands(cards());
        bool crosses = false;
        for (int c = 0; c < cards(); ++c) {
            if (!parts[c]) {
                continue;
            }
            const Fetch& part = *parts[c];
            const int64_t pages = part.here.pages * part.here.runs;
            // one run on one side takes the other side's cut
            const int64_t run = std::min(part.here.pages, part.there.pages);
            const auto step = [&](const Runs& side) {
                return static_cast<uint32_t>(side.runs == 1 ? run : side.step);
            };
            Command command;
            command.handler = EXCHANGE_FETCH;
            command.program = exchange_;
            command.cores = static_cast<uint32_t>(
                std::min<int64_t>({pages, kFetchCores, queue_->cores(c)})
            );
            command.args = {
                address(out, c),
                static_cast<uint32_t>(pages),
                address(in, part.from),
                static_cast<uint32_t>(part.from),
                bytes,
                static_cast<uint32_t>(part.here.first),
                static_cast<uint32_t>(part.there.first),
                static_cast<uint32_t>(run),
                step(part.here),
                step(part.there),
            };
            crosses = crosses || part.from != c;
            commands[c] = command;
        }
        queue_->call("exchange", {&in, 1}, {&out, 1}, commands, crosses);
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
    void CardMemory::round(const Tensor& in, const Tensor& out, int turn) {
        const int rank = in.shape.size(), n = cards();
        std::vector<Box> wanted(n);
        Dims most = Dims::filled(rank, 0);
        bool any = false, direct = in.layout == out.layout;
        std::vector<std::optional<Fetch>> parts(n);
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
            const auto there = runs_of(in, from, box), here = runs_of(out, c, box);
            direct = (
                direct && there && here &&
                (there->runs == here->runs || there->runs == 1 || here->runs == 1)
            );
            if (direct) {
                parts[c] = Fetch{from, *there, *here};
            }
        }
        if (!any) {
            return;
        }
        if (direct) {
            fetch(in, out, parts);
            return;
        }
        if (turn == 0) {
            write(WriteOp::put, part_of(out, wanted), part_of(in, wanted));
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
            parts[c].reset();
            if (wanted[c].size.count() != 0) {
                parts[c] = Fetch{from, {0, pages}, {0, pages}};
            }
        }
        write(WriteOp::put, part_of(packed, packs), part_of(in, given));
        fetch(packed, got, parts);
        write(WriteOp::put, part_of(out, wanted), part_of(got, gots));
    }

    void CardMemory::exchange(const Tensor& in, const Tensor& out) {
        if (in.shape.empty()) {  // one element: a dim of 1, for the boxes
            Tensor from = in, to = out;
            from.shape = to.shape = {1};
            exchange(from, to);
            return;
        }
        count("exchange");
        const int n = cards();
        if (in.placement.kind == Placement::kPartial && n > 1) {
            combine(in, out);
            return;
        }
        if (in.dtype != out.dtype) {
            const Tensor cast = make(out.dtype, out.layout, in.shape, in.placement);
            Expr same;
            same.output(same.input(in.dtype));
            const Operand from(in, n), to(cast, n);
            map(same.lower(), {&from, 1}, {&to, 1});
            exchange(cast, out);
            return;
        }
        if (
            in.placement.kind == Placement::kOne &&
            out.placement == Placement::same() && in.layout == out.layout
        ) {
            const Runs all{0, Pages(out, n, 0).count()};
            fetch(in, out, {static_cast<size_t>(n), Fetch{in.placement.at, all, all}});
            return;
        }
        // what every card holds each has at home
        const bool home = (
            in.placement.kind == Placement::kSame ||
            in.placement.kind == Placement::kPartial
        );
        for (int turn = 0; turn < (home ? 1 : n); ++turn) {
            round(in, out, turn);
        }
    }

    // Each card adds up an equal share of the pages, then the shares are gathered: no
    // element crosses twice more than it has to, and every card has the same sum.
    void CardMemory::combine(const Tensor& in, const Tensor& out) {
        const int n = cards();
        const int64_t pages = Pages(in, n, 0).count();
        const Dims flat{
            pages, kTileSide, kTileSide
        };  // the pages as tiles, padding and all
        const Tensor terms{in.dtype, Layout::tile, Placement::same(), flat, in.storage};
        std::vector<Operand> given;
        given.emplace_back(terms, n);
        given[0].placement = Placement::split(0);
        for (int c = 0; c < n; ++c) {
            const Range share = extent(pages, n, c);
            given[0].views[c].sizes[0] = share.size;
            given[0].views[c].offset = share.begin * kPageElements;
        }
        for (int turn = 1; turn < n; ++turn) {
            const Tensor term = make(in.dtype, Layout::tile, flat, Placement::split(0));
            std::vector<std::optional<Fetch>> parts(n);
            for (int c = 0; c < n; ++c) {
                const Range share = extent(pages, n, c);
                if (share.size != 0) {
                    parts[c] = Fetch{
                        (c + turn) % n, {share.begin, share.size}, {0, share.size}
                    };
                }
            }
            fetch(terms, term, parts);
            given.emplace_back(term, n);
        }
        while (given.size() > 1) {
            const size_t taken = std::min<size_t>(given.size(), kMapInputs);
            const bool last = taken == given.size();
            Expr sum;
            Value value = sum.input(in.dtype);
            for (size_t i = 1; i < taken; ++i) {
                const Value next = sum.input(in.dtype);
                value = (
                    in.placement.combine == Placement::kSum
                        ? value + next
                        : in.placement.combine == Placement::kMax
                            ? max(value, next)
                            : min(value, next)
                );
            }
            sum.output(value);
            const Operand to(
                make(
                    last ? out.dtype : in.dtype, Layout::tile, flat, Placement::split(0)
                ),
                n
            );
            map(sum.lower(), {given.data(), taken}, {&to, 1});
            given.erase(given.begin(), given.begin() + taken);
            given.insert(given.begin(), to);
        }
        const bool whole = (
            out.placement.kind != Placement::kSplit && out.layout == in.layout
        );
        const Tensor gathered = (
            whole ? out : make(out.dtype, in.layout, in.shape, Placement::same())
        );
        exchange(
            given[0].base,
            Tensor{
                out.dtype,
                Layout::tile,
                gathered.placement,
                flat,
                gathered.storage,
                gathered.offset
            }
        );
        if (!whole) {
            exchange(gathered, out);
        }
    }

    // ---- the calls' ends, memory, counts ----

    void CardMemory::close() {
        queue_->close();
    }

    void CardMemory::wait() {
        queue_->wait(queue_->last());
    }

    uint64_t CardMemory::event() {
        return queue_->last();
    }

    bool CardMemory::done(uint64_t event) {
        return queue_->done(event);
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
        counts_[what] += n;
    }

    std::vector<std::pair<std::string, int64_t>> CardMemory::counts() const {
        std::lock_guard<std::mutex> hold(mutex_);
        return {counts_.begin(), counts_.end()};
    }

}  // namespace knn
