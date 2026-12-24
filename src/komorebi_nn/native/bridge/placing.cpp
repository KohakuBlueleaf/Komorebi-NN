#include "bridge/placing.hpp"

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
        // In places of the base, `inner` steps along d, `period` over it.
        const int d = base.at;
        const Dims steps = in.base.shape.strides();
        const int64_t inner = steps[d], n = in.base.shape[d], period = inner * n;
        uint32_t across = 0;  // the view's dims that move along d or inside it
        for (int i = 0; i < v.sizes.size(); ++i) {
            if (v.sizes[i] > 1 && v.strides[i] % period != 0) {
                across |= 1u << i;
            }
        }
        const int64_t from = v.offset % period;
        const Reach all = reach(v, from, across);
        const Lies nowhere{Placement::same(), {}, false};
        if (all.low < 0 || all.high >= period) {
            return nowhere;
        }

        // Card c's view: the places of the slabs before its own are not there.
        auto local = [&](const View& part, int c) {
            const Range slab = extent(n, cards, c);
            View out = part;
            const int64_t moved = part.offset - v.offset;  // along `across` dims
            out.offset = (
                v.offset / period * inner * slab.size + from + moved -
                slab.begin * inner
            );
            for (int i = 0; i < v.sizes.size(); ++i) {
                if (!(across >> i & 1)) {
                    out.strides[i] = v.strides[i] / period * inner * slab.size;
                }
            }
            return out;
        };
        auto holds = [&](const View& part, int c) {
            const Range slab = extent(n, cards, c);
            const Reach r = reach(part, from + part.offset - v.offset, across);
            return (
                r.low >= slab.begin * inner && r.high < (slab.begin + slab.size) * inner
            );
        };

        for (int i = 0; i < v.sizes.size(); ++i) {
            if (!(across >> i & 1)) {
                continue;
            }
            const auto parts = parts_of(v, Placement::split(i), cards);
            bool fits = true;
            for (int c = 0; c < cards && fits; ++c) {
                fits = parts[c].sizes[i] == 0 || holds(parts[c], c);
            }
            if (fits) {
                Lies out{Placement::split(i), {}};
                for (int c = 0; c < cards; ++c) {
                    out.views.push_back(
                        parts[c].sizes[i] ? local(parts[c], c) : parts[c]
                    );
                }
                return out;
            }
        }
        for (int c = 0; c < cards; ++c) {
            if (holds(v, c)) {
                auto views = parts_of(v, Placement::one(c), cards);
                views[c] = local(v, c);
                return {Placement::one(c), std::move(views)};
            }
        }
        return nowhere;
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

    bool is_whole(const Input& in) {
        return in.view.sizes == in.base.shape && in_order(in.view, in.base.shape);
    }

}  // namespace knn
