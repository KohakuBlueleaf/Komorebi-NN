#include "bridge/placing.hpp"

#include <algorithm>
#include <cstdlib>

#include "kernels/plan/contract.hpp"
#include "kernels/plan/map.hpp"
#include "kernels/plan/row_norm.hpp"

namespace knn {
    namespace {

        // The lowest and highest place a view reads, with the dims `skip` marks left
        // out.
        struct Reach {
            int64_t low, high;
        };

        Reach reach(const View& v, int64_t from, uint32_t dims) {
            Reach r{from, from};
            for (int i = 0; i < v.sizes.size(); ++i) {
                if (dims >> i & 1) {
                    const int64_t span = (v.sizes[i] - 1) * v.strides[i];
                    (span > 0 ? r.high : r.low) += span;
                }
            }
            return r;
        }

        View restricted(const View& v, int dim, Range range) {
            View part = v;
            part.sizes[dim] = range.size;
            part.offset += range.begin * v.strides[dim];
            return part;
        }

    }  // namespace

    std::vector<View> parts_of(const View& view, Placement at, int cards) {
        std::vector<View> parts(cards, view);
        for (int c = 0; c < cards; ++c) {
            if (at.kind == Placement::kSplit) {
                parts[c] = restricted(view, at.at, extent(view.sizes[at.at], cards, c));
            } else if (at.kind == Placement::kOne && at.at != c) {
                parts[c].sizes = view.sizes.empty()
                    ? Dims{0}
                    : Dims::filled(view.sizes.size(), 0);
                parts[c].strides = Dims::filled(parts[c].sizes.size(), 0);
            }
        }
        return parts;
    }

    Lies lies(const Input& in, int cards) {
        const View& v = in.view;
        const Placement base = in.base.placement;
        if (base.kind == Placement::kSame || v.sizes.count() == 0) {
            return {Placement::same(), std::vector<View>(cards, v)};
        }
        if (base.kind == Placement::kOne) {
            return {base, parts_of(v, base, cards)};
        }

        // Split along dim d: card c's part is the slab [c k, c k + size) of that dim.
        // In places of the base, `inner` steps along d, `period` over it. A dim of the
        // view may do both, as a diagonal's does: `along` is what it moves within a
        // period, `over` how many periods.
        const int d = base.at;
        const Dims steps = in.base.shape.strides();
        const int64_t inner = steps[d], n = in.base.shape[d], period = inner * n;
        View along{v.sizes, v.strides, v.offset % period};
        View over{v.sizes, v.strides, v.offset / period};
        uint32_t across = 0;  // the view's dims that move along d or inside it
        for (int i = 0; i < v.sizes.size(); ++i) {
            along.strides[i] = v.sizes[i] > 1 ? v.strides[i] % period : 0;
            over.strides[i] = v.strides[i] / period;
            if (along.strides[i] != 0) {
                across |= 1u << i;
            }
        }
        const Reach all = reach(along, along.offset, across);
        const Lies nowhere{Placement::same(), {}, false};
        if (all.low < 0 || all.high >= period) {
            return nowhere;
        }

        // Card c's view: the places of the slabs before its own are not there.
        auto local = [&](const View& part, const View& periods, int c) {
            const Range slab = extent(n, cards, c);
            const int64_t wide = inner * slab.size;
            View out = part;
            out.offset += periods.offset * wide - slab.begin * inner;
            for (int i = 0; i < v.sizes.size(); ++i) {
                out.strides[i] += periods.strides[i] * wide;
            }
            return out;
        };
        auto holds = [&](const View& part, int c) {
            const Range slab = extent(n, cards, c);
            const Reach r = reach(part, part.offset, across);
            return (
                r.low >= slab.begin * inner && r.high < (slab.begin + slab.size) * inner
            );
        };

        for (int i = 0; i < v.sizes.size(); ++i) {
            if (!(across >> i & 1)) {
                continue;
            }
            const auto parts = parts_of(along, Placement::split(i), cards);
            const auto periods = parts_of(over, Placement::split(i), cards);
            bool fits = true;
            for (int c = 0; c < cards && fits; ++c) {
                fits = parts[c].sizes[i] == 0 || holds(parts[c], c);
            }
            if (fits) {
                Lies out{Placement::split(i), {}};
                for (int c = 0; c < cards; ++c) {
                    out.views.push_back(
                        parts[c].sizes[i] ? local(parts[c], periods[c], c) : parts[c]
                    );
                }
                return out;
            }
        }
        for (int c = 0; c < cards; ++c) {
            if (holds(along, c)) {
                auto views = parts_of(v, Placement::one(c), cards);
                views[c] = local(along, over, c);
                return {Placement::one(c), std::move(views)};
            }
        }
        return nowhere;
    }

    std::optional<Seam> seam_of(const Input& in, int cards) {
        const Placement base = in.base.placement;
        if (
            base.kind != Placement::kSplit || in.shape().count() == 0 ||
            in.shape().size() == kMaxRank
        ) {
            return std::nullopt;
        }
        const int64_t inner = in.base.shape.strides()[base.at];
        const int64_t period = inner * in.base.shape[base.at];
        for (int i = 0; i < in.shape().size(); ++i) {
            const int64_t size = in.shape()[i], step = in.view.strides[i];
            if (step <= 0 || period % step != 0 || size <= period / step) {
                continue;
            }
            const Seam seam{i, period / step};
            if (seam.inner > 1 && size % seam.inner == 0) {
                const Lies now = lies(unfolded(in, seam), cards);
                if (now.kept && now.at == Placement::split(i + 1)) {
                    return seam;
                }
            }
        }
        return std::nullopt;
    }

    Dims unfolded(const Dims& shape, Seam seam) {
        Dims out = shape;
        const int64_t size = shape[seam.dim];
        out[seam.dim] = size == 1 ? 1 : size / seam.inner;
        out.insert(seam.dim + 1, size == 1 ? 1 : seam.inner);
        return out;
    }

    Input unfolded(const Input& in, Seam seam) {
        Input out = in;
        const int64_t step = in.view.strides[seam.dim];
        out.view.sizes = unfolded(in.view.sizes, seam);
        out.view.strides[seam.dim] = step * seam.inner;
        out.view.strides.insert(seam.dim + 1, step);
        return out;
    }

    std::optional<Input> folded(const Input& in, Seam seam) {
        Input out = in;
        const int at = seam.dim;
        const int64_t outer = in.view.sizes[at], inner = in.view.sizes[at + 1];
        const int64_t step = in.view.strides[at + 1];
        if (outer != 1 && inner != 1 && in.view.strides[at] != inner * step) {
            return std::nullopt;
        }
        out.view.sizes[at] = outer * inner;
        out.view.strides[at] = inner == 1 ? in.view.strides[at] : step;
        out.view.sizes.erase(at + 1);
        out.view.strides.erase(at + 1);
        return out;
    }

    Dims broadcast(const Dims& a, const Dims& b) {
        const Dims& longer = a.size() >= b.size() ? a : b;
        const Dims& shorter = a.size() >= b.size() ? b : a;
        Dims out = longer;
        const int lead = longer.size() - shorter.size();
        for (int i = 0; i < shorter.size(); ++i) {
            int64_t& n = out[lead + i];
            if (n == 1) {
                n = shorter[i];
            } else if (shorter[i] != 1 && shorter[i] != n) {
                throw Error(
                    "the shapes " + a.str() + " and " + b.str() + " do not broadcast"
                );
            }
        }
        return out;
    }

    Dims plain_order(int rank) {
        Dims order;
        for (int i = 0; i < rank; ++i) {
            order.push_back(i);
        }
        return order;
    }

    Dims image_order(int rank) {
        Dims order{0};
        for (int i = 2; i < rank; ++i) {
            order.push_back(i);
        }
        order.push_back(1);
        return order;
    }

    Dims taps_order(int rank) {
        Dims order;
        for (int i = 2; i < rank; ++i) {
            order.push_back(i);
        }
        order.push_back(0);
        order.push_back(1);
        return order;
    }

    bool by_taps(const Input& in) {
        const int rank = in.view.sizes.size();
        if (rank < 3 || in.base.layout != Layout::tile) {
            return false;
        }
        const View lie = permuted(in, taps_order(rank)).view;
        return lie.sizes == in.base.shape && in_order(lie, in.base.shape);
    }

    Input of_patches(const Tensor& t, const Dims& shape) {
        const Dims order = image_order(shape.size());
        return permuted(Input(t, View::whole(permuted(shape, order))), inverse(order));
    }

    bool by_patches(const Input& in) {
        const Dims& shape = in.view.sizes;
        const int rank = shape.size();
        if (rank < 3 || in.base.layout != Layout::tile || shape.count() == 0 ||
            shape.count() == shape[0] * shape[1] ||
            !(in.base.shape == Dims{shape[0], shape.count() / shape[0]})) {
            return false;
        }
        return in_order(permuted(in, image_order(rank)).view, in.base.shape);
    }

    bool channels_last(const View& view) {
        const Dims &shape = view.sizes, order = order_of(view);
        const int rank = shape.size();
        if (rank < 4 || shape[1] == 1 || shape.count() == shape[0] * shape[1]) {
            return false;
        }
        const Dims last = image_order(rank);
        int k = 0;
        for (int d : last) {
            if (shape[d] == 1) {
                continue;
            }
            while (shape[static_cast<int>(order[k])] == 1) {
                ++k;
            }
            if (order[k++] != d) {
                return false;
            }
        }
        return true;
    }

    Dims pixel_rows(const Dims& shape) {
        const int64_t channels = shape.back(), images = shape[0];
        const int64_t all = shape.count(), one = images * channels;
        return {images, one ? all / one : 0, channels};
    }

    std::optional<Placement> pixel_rows(Placement at, int rank) {
        if (at.kind != Placement::kSplit || at.at == 0) {
            return at;
        }
        return at.at == rank - 1 ? std::optional(Placement::split(2)) : std::nullopt;
    }

    bool in_pixel_rows(const Input& in) {
        const Dims &sizes = in.view.sizes, &steps = in.view.strides;
        const Dims& base = in.base.shape;
        const int rank = sizes.size(), n = base.size();
        if (n < 2 || !channels_last(in.view) || steps[1] != 1) {
            return false;
        }
        int64_t pixels = 1;
        for (int d = rank - 1; d > 1; --d) {
            if (sizes[d] != 1 && steps[d] != pixels * base.back()) {
                return false;
            }
            pixels *= sizes[d];
        }
        return base[n - 2] % pixels == 0;
    }

    bool over_pixels(std::span<const Input> inputs, const Dims& shape) {
        const int rank = shape.size();
        if (rank < 4 || shape[1] == 1 || shape.count() == shape[0] * shape[1]) {
            return false;
        }
        const auto same = [&](const Input& in, int d) {
            return in.view.sizes[d] == 1 || in.view.strides[d] == 0;
        };
        bool found = false;
        for (const Input& in : inputs) {
            if (!in || in.view.sizes.size() != rank) {
                continue;
            }
            bool covers = true, pixels = true;
            for (int d = 0; d < rank; ++d) {
                covers = covers && (shape[d] == 1 || !same(in, d));
                pixels = pixels && (d < 2 || same(in, d));
            }
            if (covers) {
                return false;
            }
            found = found || (pixels && !same(in, 1) && in.view.strides[1] == 1);
        }
        return found;
    }

    bool in_pixel_tiles(const Input& in) {
        const Dims &sizes = in.view.sizes, &steps = in.view.strides;
        const Dims& base = in.base.shape;
        const int rank = sizes.size(), n = base.size();
        if (
            rank < 3 || n < 2 || in.base.layout != Layout::tile || sizes.count() == 0 ||
            base.back() != sizes[1] || (sizes[1] != 1 && steps[1] != 1)
        ) {
            return false;
        }
        int64_t step = base.back();
        for (int d = rank - 1; d > 1; --d) {
            if (sizes[d] != 1 && steps[d] != step) {
                return false;
            }
            step *= sizes[d];
        }
        const int64_t matrix = base[n - 2] * base.back();
        return (
            (sizes[0] == 1 || steps[0] == step) && step % matrix == 0 &&
            in.view.offset % matrix == 0
        );
    }

    bool in_tile_rows(const Input& in) {
        const Dims& base = in.base.shape;
        const int rank = in.view.sizes.size(), n = base.size();
        if (
            rank < 2 || n < 2 || in.base.layout != Layout::tile ||
            in.view.sizes.count() == 0 || in.view.sizes.back() != base.back()
        ) {
            return false;
        }
        const Input seen = permuted(in, order_of(in.view));
        const Dims &sizes = seen.view.sizes, &steps = seen.view.strides;
        int64_t step = 1;
        for (int d = rank - 1; d >= 0; --d) {
            if (sizes[d] != 1 && steps[d] != step) {
                return false;
            }
            step *= sizes[d];
        }
        const int64_t high = sizes[rank - 2], whole = base[n - 2];
        const bool tall = high % 32 == 0 && whole % 32 == 0;
        return (
            (tall || high == whole) &&
            in.view.offset % (base.back() * (tall ? 32 : whole)) == 0
        );
    }

    std::pair<Dims, Placement> stored_at(
        const Input& like, const Dims& shape, Placement at
    ) {
        const Dims stored = stored_as(like, shape);
        if (at.kind != Placement::kSplit) {
            return {stored, at};
        }
        const Dims steps = stored.strides(), own = shape.strides();
        for (int i = 0; i < stored.size(); ++i) {  // the stored dim that `at` splits
            if (stored[i] == shape[at.at] && steps[i] == own[at.at]) {
                return {stored, Placement::split(i)};
            }
        }
        return {shape, at};
    }

    bool heads_in_rows(const Input& in, Placement at, int cards) {
        const Dims& shape = in.view.sizes;
        if (shape.size() < 3 || in.base.layout != Layout::tile || !shape.count()) {
            return false;
        }
        const Lies now = lies(in, cards);
        const bool same = now.at == at;
        if (!now.kept || !(same || now.at.kind == Placement::kSame)) {
            return false;
        }
        const auto [stored, there] = stored_at(in, shape, at);
        if (cards > 1 && part_empty(stored, there, cards)) {
            return false;  // it would lie in rows
        }
        const auto type = static_cast<uint8_t>(in.base.dtype);
        const auto list = [](const Dims& d) {
            return std::vector<int64_t>(d.begin(), d.end());
        };
        const std::vector<View> from = same ? now.views : parts_of(in.view, at, cards);
        const Tensor made{in.base.dtype, Layout::tile, there, stored, nullptr};
        const std::vector<View> to = lies({made, View::whole(shape)}, cards).views;
        for (int c = 0; c < cards; ++c) {
            if (to.empty() || from[c].sizes.count() == 0) {
                return false;
            }
            const auto seen = [&](const Tensor& t, const View& v) {
                return nn::plan::View{
                    {0, type, true, list(t.local(cards, c))},
                    list(v.sizes),
                    list(v.strides),
                    v.offset
                };
            };
            if (!nn::plan::heads_as(seen(in.base, from[c]), seen(made, to[c]))) {
                return false;
            }
        }
        return true;
    }

    bool halves_together(std::span<const DType> dtypes, int64_t width) {
        int64_t bytes = 0;  // of L1 for a page of each
        for (const DType dtype : dtypes) {
            bytes += bytes_of(dtype, kPageElements);
        }
        return nn::plan::halves_together(width, bytes);
    }

    bool rows_apart(const Input& in) {
        constexpr int64_t kSide = 32;
        constexpr int64_t kNear = 8;  // tiles; measured: a copy is no quicker up to here
        const Dims &sizes = in.view.sizes, &base = in.base.shape;
        const int rank = sizes.size(), n = base.size();
        if (rank < 2 || n < 2 || in.base.layout != Layout::tile || !sizes.count()) {
            return false;
        }
        const int64_t rows = std::min(sizes[rank - 2], kSide), width = base.back();
        const int64_t stride = in.view.strides[rank - 2];
        if (
            stride <= 0 || stride % width != 0 ||
            (sizes.back() != 1 && in.view.strides.back() != 1)
        ) {
            return false;  // its columns are no base's: the device copies it itself
        }
        const bool matrices = stride % (width * base[n - 2]) == 0;
        const int64_t reach = (rows - 1) * (stride / width);
        return (matrices ? rows : reach / kSide + 1) > kNear;
    }

    bool in_whole_tiles(const Operand& in, int cards) {
        const auto list = [](const Dims& d) {
            return std::vector<int64_t>(d.begin(), d.end());
        };
        for (int c = 0; c < cards; ++c) {
            const View& v = in.views[c];
            nn::Pages pages{};
            const nn::plan::View seen{
                {
                    0,
                    static_cast<uint8_t>(in.dtype()),
                    in.base.layout == Layout::tile,
                    list(in.base.local(cards, c))
                },
                list(v.sizes),
                list(v.strides),
                v.offset
            };
            const bool there = v.sizes.count() != 0;
            if (v.sizes.size() < 2 || (there && !nn::plan::whole_pages(seen, pages))) {
                return false;
            }
        }
        return true;
    }

    bool part_empty(const Dims& shape, Placement at, int cards) {
        constexpr int64_t kSide = 32;
        const int row = shape.size() - 2;
        if (row < 1 || !(at == Placement::split(row)) || shape.count() == 0) {
            return false;
        }
        const auto taken = [](int64_t rows) {  // places in tiles for a number
            const int64_t tiles = (rows + kSide - 1) / kSide;
            return static_cast<double>(tiles * kSide) / static_cast<double>(rows);
        };
        const int64_t part = (shape[row] + cards - 1) / cards;
        return taken(part) > 1.25 * taken(shape[row]);
    }

    Dims outermost(int dim, int rank) {
        Dims order = plain_order(rank);
        for (int k = dim; k > 0; --k) {
            order[k] = k - 1;
        }
        order[0] = dim;
        return order;
    }

    Dims inverse(const Dims& order) {
        Dims back = order;
        for (int k = 0; k < order.size(); ++k) {
            back[static_cast<int>(order[k])] = k;
        }
        return back;
    }

    Dims order_of(const View& view) {
        const int rank = view.sizes.size();
        std::vector<int> moving;
        for (int i = 0; i < rank; ++i) {
            if (view.sizes[i] != 1) {
                if (view.strides[i] <= 0) {
                    return plain_order(rank);
                }
                moving.push_back(i);
            }
        }
        std::vector<int> sorted = moving;
        std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) {
            return view.strides[a] > view.strides[b];
        });
        Dims order = plain_order(rank);
        for (size_t k = 0; k < moving.size(); ++k) {
            order[moving[k]] = sorted[k];
        }
        return order;
    }

    namespace {

        // None of the dims of `shape` is broadcast in it.
        bool full(const Input& in, const Dims& shape) {
            bool all = in && in.view.sizes == shape;
            for (int i = 0; all && i < shape.size(); ++i) {
                all = shape[i] == 1 || in.view.strides[i] != 0;
            }
            return all;
        }

    }  // namespace

    const Input* leading(std::span<const Input> inputs, const Dims& shape) {
        const Dims plain = plain_order(shape.size());
        for (const Input& in : inputs) {
            if (full(in, shape) && !(order_of(in.view) == plain)) {
                return &in;
            }
        }
        return nullptr;
    }

    const Input* laying(std::span<const Input> inputs, const Dims& shape, DType dtype) {
        const Input* found = nullptr;
        for (const Input& in : inputs) {
            if (!full(in, shape) || !(is_float(in.dtype()) || dtype == DType::u8)) {
                continue;
            }
            if (in.base.layout != Layout::row) {
                return &in;
            }
            found = found ? found : &in;
        }
        return found;
    }

    Dims common_order(std::span<const Input> inputs, const Dims& shape) {
        const Input* lead = leading(inputs, shape);
        return lead ? order_of(lead->view) : plain_order(shape.size());
    }

    Dims largest_order(std::span<const Input> inputs, int rank) {
        Dims order = plain_order(rank);
        int64_t most = 1;
        for (const Input& in : inputs) {
            View own = in.view;
            for (int d = 0; d < rank; ++d) {  // where it is broadcast it says nothing
                own.sizes[d] = own.strides[d] == 0 ? 1 : own.sizes[d];
            }
            if (own.sizes.count() > most) {
                most = own.sizes.count();
                order = order_of(own);
            }
        }
        return order;
    }

    Dims permuted(const Dims& d, const Dims& order) {
        Dims out = d;
        for (int k = 0; k < order.size(); ++k) {
            out[k] = d[static_cast<int>(order[k])];
        }
        return out;
    }

    uint32_t permuted(uint32_t dims, const Dims& order) {
        uint32_t out = 0;
        for (int k = 0; k < order.size(); ++k) {
            out |= (dims >> order[k] & 1) << k;
        }
        return out;
    }

    Placement permuted(Placement at, const Dims& order) {
        for (int k = 0; at.kind == Placement::kSplit && k < order.size(); ++k) {
            if (order[k] == at.at) {
                return Placement::split(k);
            }
        }
        return at;
    }

    Input permuted(const Input& in, const Dims& order) {
        if (!in) {
            return in;
        }
        return {
            in.base,
            View{
                permuted(in.view.sizes, order),
                permuted(in.view.strides, order),
                in.view.offset
            }
        };
    }

    Operand permuted(const Operand& o, const Dims& order) {
        Operand out = o;
        out.shape = permuted(o.shape, order);
        out.placement = permuted(o.placement, order);
        for (View& v : out.views) {
            v.sizes = permuted(v.sizes, order);
            v.strides = permuted(v.strides, order);
        }
        return out;
    }

    Input seen(const Tensor& t, const Dims& order) {
        return permuted(Input(t), inverse(order));
    }

    Input with_rank(const Input& in, int rank) {
        Input out = in;
        while (out.view.sizes.size() < rank) {
            out.view.sizes.insert(0, 1);
            out.view.strides.insert(0, 0);
        }
        return out;
    }

    Input expanded(const Input& in, const Dims& shape) {
        Input out = with_rank(in, shape.size());
        for (int i = 0; i < shape.size(); ++i) {
            if (out.view.sizes[i] != shape[i]) {
                if (out.view.sizes[i] != 1) {
                    throw Error(
                        "the shape " + in.shape().str() + " does not expand to " +
                        shape.str()
                    );
                }
                out.view.sizes[i] = shape[i];
                out.view.strides[i] = 0;
            }
        }
        return out;
    }

    bool in_order(const View& view, const Dims& base) {
        if (view.offset != 0 || view.sizes.count() != base.count()) {
            return false;
        }
        const Dims steps = view.sizes.strides();
        for (int i = 0; i < view.sizes.size(); ++i) {
            if (view.sizes[i] != 1 && view.strides[i] != steps[i]) {
                return false;
            }
        }
        return true;
    }

    bool overlap(const View& a, const View& b) {
        const Reach x = reach(a, a.offset, ~0u), y = reach(b, b.offset, ~0u);
        return x.low <= y.high && y.low <= x.high;
    }

    bool same_places(const View& a, const View& b) {
        if (!(a.sizes == b.sizes) || a.offset != b.offset) {
            return false;
        }
        for (int i = 0; i < a.sizes.size(); ++i) {
            if (a.sizes[i] != 1 && a.strides[i] != b.strides[i]) {
                return false;
            }
        }
        return true;
    }

    Rounds rounds_of(const View& view) {
        std::vector<int> dims;
        for (int i = 0; i < view.sizes.size(); ++i) {
            if (view.sizes[i] > 1) {
                dims.push_back(i);
            }
        }
        const auto step = [&](int i) {
            return std::abs(view.strides[i]);
        };
        std::sort(dims.begin(), dims.end(), [&](int a, int b) {
            return step(a) < step(b);
        });
        int64_t reach = 0;  // from the first to the last element of the dims before
        for (const int i : dims) {
            if (step(i) == 0) {
                return {i, view.sizes[i]};
            }
            if (step(i) <= reach) {
                return {i, std::min(reach / step(i) + 1, view.sizes[i])};
            }
            reach += (view.sizes[i] - 1) * step(i);
        }
        return {};
    }

    View every(const View& view, int dim, int64_t first, int64_t step) {
        View out = view;
        out.sizes[dim] = (view.sizes[dim] - first + step - 1) / step;
        out.strides[dim] *= step;
        out.offset += first * view.strides[dim];
        return out;
    }

    bool is_whole(const Input& in) {
        return in.view.sizes == in.base.shape && in_order(in.view, in.base.shape);
    }

    std::optional<Dims> whole_axes(const Input& in) {
        const Dims &sizes = in.view.sizes, &whole = in.base.shape;
        const Dims steps = whole.strides();
        const int rank = sizes.size();
        if (rank != whole.size()) {
            return {};
        }
        Dims axes = Dims::filled(rank, -1);
        uint32_t taken = 0;
        int64_t first = 0;
        for (const bool moves : {true, false}) {  // a dim of size 1 has any step
            for (int d = 0; d < rank; ++d) {
                if ((sizes[d] != 1) != moves) {
                    continue;
                }
                const int64_t step = in.view.strides[d];
                for (int a = 0; a < rank && axes[d] < 0; ++a) {
                    if (
                        !(taken >> a & 1) && sizes[d] == whole[a] &&
                        (!moves || std::abs(step) == steps[a])
                    ) {
                        axes[d] = a;
                        taken |= 1u << a;
                    }
                }
                if (axes[d] < 0) {
                    return {};
                }
                first += moves && step < 0 ? -step * (sizes[d] - 1) : 0;
            }
        }
        return in.view.offset == first ? std::optional(axes) : std::nullopt;
    }

    bool whole_tiles(const Input& in) {
        const Dims &sizes = in.view.sizes, &steps = in.view.strides;
        if (in.base.layout != Layout::tile || sizes.size() < 2 || sizes.count() == 0) {
            return false;
        }
        const auto list = [](const Dims& d) {
            return std::vector<int64_t>(d.begin(), d.end());
        };
        const auto type = static_cast<uint8_t>(in.base.dtype);
        const nn::plan::View view{
            {0, type, true, list(in.base.shape)},
            list(sizes),
            list(steps),
            in.view.offset
        };
        const auto place = nn::plan::View::whole({0, type, true, list(sizes)});
        return (
            nn::plan::pages_from(view, place, false) >= 0 ||
            nn::plan::jumped(view, place).has_value()
        );
    }

    Dims stored_as(const Input& like, const Dims& shape) {
        const Dims &sizes = like.view.sizes, &steps = like.view.strides;
        const Dims& base = like.base.shape;
        if (sizes == shape && in_order(like.view, base)) {
            int ones = 0;  // that the result does not have
            while (base.size() - ones > shape.size() && base[ones] == 1) {
                ++ones;
            }
            return Dims(base.begin() + ones, base.end());
        }
        const Dims rows = base.strides();
        std::vector<int64_t> out;  // from the last
        int64_t behind = 1;        // elements of `like` in one step of the dim before
        for (int d = shape.size() - 1; d >= 0; --d) {
            const bool joined = (
                !out.empty() &&
                (
                    sizes[d] == 1
                        ? d > 0 && (shape[d] == 1 || out.size() == 1)
                        : steps[d] == behind &&
                            std::find(rows.begin(), rows.end(), behind) == rows.end()
                )
            );
            if (joined) {
                out.back() *= shape[d];
            } else {
                out.push_back(shape[d]);
            }
            behind = sizes[d] == 1 ? behind : steps[d] * sizes[d];
        }
        return Dims(out.rbegin(), out.rend());
    }

    Dims heads_first(const Input& like, const Dims& other) {
        const Dims &sizes = like.view.sizes, &steps = like.view.strides;
        const int n = sizes.size();
        const Dims plain = plain_order(n);
        if (
            n < 3 || other.size() != n || other.back() != 1 || !like.base.shape.size()
        ) {
            return plain;
        }
        int first = n - 1;  // of the dims that are one line
        int64_t line = sizes.back();
        bool parts = false;
        while (first > 1 && line < like.base.shape.back() && steps[first - 1] == line) {
            line *= sizes[--first];
            parts = parts || other[first] != 1;
        }
        if (!parts) {
            return plain;
        }
        Dims order = plain;
        for (int k = first - 1; k < n - 2; ++k) {
            order[k] = k + 1;
        }
        order[n - 2] = first - 1;
        return whole_tiles(permuted(like, order)) ? order : plain;
    }

    bool read_by_row(DType dtype, const Dims& shape) {
        const int rank = shape.size();
        return dtype == DType::u8 && rank > 1 && shape[rank - 2] < 32;
    }

}  // namespace knn
