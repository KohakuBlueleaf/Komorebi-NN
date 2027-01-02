#include "face/pooling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>

#include "bridge/placing.hpp"
#include "kernels/plan/recent.hpp"
#include "queue/recording.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Axis = Weighing::Axis;

        constexpr int64_t kPicked = 4;     // taps whose rows are picked, not multiplied
        constexpr int64_t kFolded = 255;   // the most that the kernel of windows moves
        constexpr int64_t kChannels = 16;  // fewer leave most of an image's tiles empty
        constexpr int64_t kAlone = 16;     // windows that are each reduced alone
        constexpr int64_t kLong = 4096;    // places that no core holds the tiles of

        int64_t up(int64_t a, int64_t b) {
            return (a + b - 1) / b;
        }

        // Whether each place is its own.
        bool same(const Axis& a) {
            if (a.in != a.out || a.taps != 1) {
                return false;
            }
            for (int64_t i = 0; i < a.out; ++i) {
                if (a.from[i] != i || (!a.weight.empty() && a.weight[i] != 1)) {
                    return false;
                }
            }
            return true;
        }

        // Whether all dims at once are fewer steps than one after the other, for an
        // image whose channels fill tiles.
        bool together(const T& x, int64_t n, const std::vector<int64_t>& taps) {
            int64_t all = 1, sum = 0;
            for (const int64_t k : taps) {
                all *= k;
                sum += k > 1 ? k : 0;
            }
            return (
                x.size(x.dim() - n - 1) >= kChannels &&
                all <= std::max<int64_t>(3 * sum, 1)
            );
        }

        T batched(const T& x, int64_t n) {
            return x.dim() == n + 1 ? x.unsqueeze(0) : x;
        }

        T unbatched(const T& made, const T& like) {
            return made.dim() > like.dim() ? made.squeeze(0) : made;
        }

        bool plain(const T& x) {
            const Dims order = order_of(input(x).view);
            for (int d = 0; d < order.size(); ++d) {
                if (order[d] != d) {
                    return false;
                }
            }
            return true;
        }

        // x in a storage of its own that lies as its sizes say.
        T laid(const T& x) {
            return (
                make(
                    Input(bridge().move(input(x)), View::whole(dims(x.sizes()))),
                    x.scalar_type()
                )
            );
        }

        template <typename Number>
        T sent(const std::vector<Number>& v, at::IntArrayRef sizes, const T& like) {
            const T host = at::empty(sizes, c10::CppTypeToScalarType<Number>::value);
            std::copy(v.begin(), v.end(), host.template data_ptr<Number>());
            return host.to(like.device());
        }

        // The dims in the order a stage may take first: what shrinks most, so that the
        // rest has less to do, and the outer of two alike where they shrink.
        std::vector<size_t> order_by(
            const std::vector<std::pair<int64_t, int64_t>>& sizes
        ) {
            std::vector<size_t> order(sizes.size());
            std::iota(order.begin(), order.end(), 0);
            const auto ratio = [&](size_t k) {
                return double(sizes[k].second) / double(sizes[k].first);
            };
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                const double x = ratio(a), y = ratio(b);
                return x != y ? x < y : x < 1 ? a < b : a > b;
            });
            return order;
        }

        // ---- a dim as the rows of tiles ----

        // x as [A, its dim d, C]: the places of d are the rows of matrices, whole tiles
        // where x is matrices that d is a side of. back(): what was made of it.
        class Lines {
        public:
            Lines(const T& x, int64_t d) {
                int64_t beside = d == x.dim() - 1 ? d - 1 : x.dim() - 1;
                for (int64_t k = x.dim(); k-- > 0;) {
                    if (k != d && x.size(k) > 1) {
                        beside = k;
                        break;
                    }
                }
                int64_t lead = 1;
                for (int64_t k = 0; k < x.dim(); ++k) {
                    if (k != d && k != beside) {
                        order_.push_back(k);
                        rest_.push_back(x.size(k));
                        lead *= x.size(k);
                    }
                }
                order_.insert(order_.end(), {d, beside});
                rows = x.permute(order_).reshape({lead, x.size(d), x.size(beside)});
            }

            T back(const T& made) const {
                Sizes sizes = rest_, inverse(order_.size());
                sizes.insert(sizes.end(), {made.size(1), made.size(2)});
                for (size_t k = 0; k < order_.size(); ++k) {
                    inverse[order_[k]] = static_cast<int64_t>(k);
                }
                return made.reshape(sizes).permute(inverse);
            }

            T rows;

        private:
            Sizes order_, rest_;
        };

        // By the kernel of windows, bf16; none: no core holds what it needs.
        T folded(const T& x, int64_t d, const Weighing& how) {
            const Lines lines(x, d);
            const Input made = (bridge().weigh(input(lines.rows.transpose(1, 2)), how));
            return made ? lines.back(make(made, x.scalar_type()).transpose(1, 2)) : T();
        }

        // ---- rows picked ----

        // Tensors of one shape in the order the first lies in, but dim d never the last
        // of it: for picks of whole rows.
        class Order {
        public:
            Order(const T& x, int64_t d) {
                const Dims lies = order_of(input(x).view);
                order_.assign(lies.begin(), lies.end());
                place = std::find(order_.begin(), order_.end(), d) - order_.begin();
                const auto last = static_cast<int64_t>(order_.size()) - 1;
                if (place == last) {
                    place = last - 1;
                    while (place > 0 && x.size(order_[place]) == 1) {
                        --place;
                    }
                    std::swap(order_[place], order_[last]);
                    turns_ = true;
                }
            }

            T operator()(const T& x) const {
                const T t = x.permute(order_);
                return turns_ ? laid(t) : t;
            }

            T back(const T& made) const {
                Sizes inverse(order_.size());
                for (size_t k = 0; k < order_.size(); ++k) {
                    inverse[order_[k]] = static_cast<int64_t>(k);
                }
                return made.permute(inverse);
            }

            int64_t place = 0;  // of d

        private:
            Sizes order_;
            bool turns_ = false;
        };

        // The taps of an axis as rows to pick, [taps, out]. A tap that is not there is
        // one that is, with a part of its weight, so that no value is made of 0 times
        // an infinity.
        struct Picks {
            std::vector<int32_t> from;
            std::vector<float> weight;
            std::vector<int32_t> none;  // of out, 1: takes nothing; empty: none does

            explicit Picks(const Axis& by) :
                from(by.taps * by.out), weight(by.taps * by.out, 0) {
                for (int64_t i = 0; i < by.out; ++i) {
                    int64_t some = -1, missing = 0;
                    for (int64_t t = by.taps; t-- > 0;) {
                        const bool there = by.from[i * by.taps + t] >= 0;
                        some = there ? t : some;
                        missing += !there;
                    }
                    if (some < 0) {
                        none.resize(by.out);
                        none[i] = 1;
                        continue;
                    }
                    const auto weighs = [&](int64_t t) {
                        return by.weight.empty() ? 1 : by.weight[i * by.taps + t];
                    };
                    const float part = weighs(some) / static_cast<float>(missing + 1);
                    for (int64_t t = 0; t < by.taps; ++t) {
                        const int32_t at = by.from[i * by.taps + t];
                        from
                            [
                                t * by.out + i
                            ] = (at >= 0 ? at : by.from[i * by.taps + some]);
                        weight
                            [
                                t * by.out + i
                            ] = (at >= 0 && t != some ? weighs(t) : part);
                    }
                }
            }
        };

        // A vector over dim `place` of `rank`, of a [taps, out].
        T along(const T& all, int64_t tap, int64_t place, int64_t rank) {
            Sizes shape(rank, 1);
            shape[place] = all.size(1);
            return all.select(0, tap).view(shape);
        }

        // The sums of an axis of few taps, bf16 of bf16 and else fp32; of one tap
        // without a weight the elements, of any dtype.
        T summed(const T& x, int64_t d, const Axis& by) {
            const Order order(x, d);
            const Picks picks(by);
            const T from = order(x);
            const T at = sent(picks.from, {by.taps, by.out}, x);
            if (by.weight.empty()) {
                return order.back(from.index_select(order.place, at.select(0, 0)));
            }
            const T weight = sent(picks.weight, {by.taps, by.out}, x);
            std::vector<T> rows;
            for (int64_t t = 0; t < by.taps; ++t) {
                rows.push_back(from.index_select(order.place, at.select(0, t)));
            }
            Map m(rows[0].sizes());
            std::optional<Value> sum;
            for (int64_t t = 0; t < by.taps; ++t) {
                const Value v = (
                    m.f(rows[t]) * m.f(along(weight, t, order.place, x.dim()))
                );
                sum = sum ? *sum + v : v;
            }
            const bool half = x.scalar_type() == at::kBFloat16;
            return order.back(m.result(half ? at::kBFloat16 : at::kFloat, *sum));
        }

        // The largest of an axis of few taps and, with `located`, its places: `places`
        // has those of x, where place j of the dim is j * unit more.
        std::pair<T, T> largest(
            const T& x,
            const T& places,
            int64_t d,
            const Axis& by,
            int64_t unit,
            bool located,
            at::ScalarType type  // of places
        ) {
            const Order order(x, d);
            const Picks picks(by);
            const T at = sent(picks.from, {by.taps, by.out}, x), lines = at.to(type);
            const T from = order(x);
            T held = places.defined() ? order(places) : T();
            if (held.defined() && unit != 0) {  // one tensor a tap to read, not two
                Map m(held.sizes());
                const Value line = m.index(order.place) * static_cast<double>(unit);
                const auto common = type == at::kFloat ? Kind::f : Kind::i;
                const auto as = [&](Value v) {
                    return common == Kind::f ? to_f(v) : to_i(v);
                };
                held = m.result(type, as(m(held)) + as(line));
            }
            std::vector<T> rows, were;
            for (int64_t t = 0; t < by.taps; ++t) {
                const T some = at.select(0, t);
                rows.push_back(from.index_select(order.place, some));
                if (held.defined()) {
                    were.push_back(held.index_select(order.place, some));
                }
            }
            Map m(rows[0].sizes());
            const auto place = [&](int64_t t) {
                return (
                    held.defined()
                        ? m(were[t])
                        : m(along(lines, t, order.place, x.dim())) *
                            static_cast<double>(unit)
                );
            };
            Value best = m(rows[0]);
            std::optional<Value> best_at;
            if (located) {
                best_at = place(0);
            }
            for (int64_t t = 1; t < by.taps; ++t) {
                const Value v = m(rows[t]);
                if (located) {
                    const Value wins = (v > best) | (v != v);
                    best = where(wins, v, best);
                    best_at = where(wins, place(t), *best_at);
                } else {
                    best = max(best, v);
                }
            }
            T made = m.make(x.scalar_type(), best);
            T made_at = located ? m.make(type, *best_at) : T();
            m.run();
            if (!picks.none.empty() && x.is_floating_point()) {
                const T none = along(
                    sent(picks.none, {1, by.out}, x),
                    0,
                    order.place,
                    x.dim()
                ).ne(0);
                made = made.masked_fill(none, -std::numeric_limits<double>::infinity());
                made_at = located ? made_at.masked_fill(none, -1) : made_at;
            }
            return {order.back(made), located ? order.back(made_at) : T()};
        }

        // ---- places ----

        // By the kernel of windows, bf16: the largest of each window, and where in the
        // dim it is, int32. None: no core holds what it needs.
        std::pair<T, T> folded_at(const T& x, int64_t d, const Weighing& how) {
            const Lines lines(x, d);
            Input at;
            const Input made = (
                bridge().weigh(input(lines.rows.transpose(1, 2)), how, &at)
            );
            if (!made) {
                return {};
            }
            return {
                lines.back(make(made, x.scalar_type()).transpose(1, 2)),
                lines.back(make(at, at::kInt).transpose(1, 2))
            };
        }

        // Each window on its own, for few of them.
        std::pair<T, T> reduced(const T& x, int64_t d, const Spans& s, bool located) {
            std::vector<T> values, places;
            for (int64_t i = 0; i < s.out(); ++i) {
                const int64_t first = std::max<int64_t>(s.first[i], 0);
                const int64_t end = std::min(s.first[i] + s.count[i], s.in);
                const T part = x.narrow(d, first, end - first);
                if (located) {
                    const auto [v, at] = part.max(d, true);
                    values.push_back(v);
                    places.push_back(at.to(at::kInt) + first);
                } else {
                    values.push_back(part.amax(d, true));
                }
            }
            return {at::cat(values, d), located ? at::cat(places, d) : T()};
        }

        // The places, int32, of what line[i] of dim d has: `places` has those in the
        // dims behind it, and line j is j * unit more. It is one of the taps of `by`:
        // rows are compared, or one gather does where there is little to take.
        T followed(
            const T& places, int64_t d, const T& line, const Axis& by, int64_t unit
        ) {
            const auto further = static_cast<double>(unit);
            constexpr int64_t kCompared = 32, kFew = 1 << 16;
            constexpr int64_t kInMap = 3;  // taps: a row and its number each
            if (by.taps > kCompared || line.numel() <= kFew) {
                const T found = places.gather(d, line.to(at::kLong));
                Map m(line.sizes());
                return m.result(at::kInt, to_i(m(found)) + m(line) * further);
            }
            const Order order(places, d);
            const Picks picks(by);
            const T at = sent(picks.from, {by.taps, by.out}, places);
            const T from = order(places), asked = order(line);
            T found;
            for (int64_t t = 0; t < by.taps; t += kInMap) {
                std::vector<T> rows;
                for (int64_t k = t; k < std::min(t + kInMap, by.taps); ++k) {
                    rows.push_back(from.index_select(order.place, at.select(0, k)));
                }
                Map m(asked.sizes());
                const Value is = m(asked);
                std::optional<Value> v;
                if (found.defined()) {
                    v = m(found);
                }
                for (size_t k = 0; k < rows.size(); ++k) {
                    const Value row = m(rows[k]);
                    const T tap = (
                        along(
                            at, t + static_cast<int64_t>(k), order.place, places.dim()
                        )
                    );
                    v = v ? where(is == m(tap), row, *v) : row;
                }
                if (t + kInMap >= by.taps) {
                    v = to_i(*v) + is * further;
                    found = m.result(at::kInt, *v);
                } else {
                    found = m.result(places.scalar_type(), *v);
                }
            }
            return order.back(found);
        }

        // The sums of few windows of one weight each, every one reduced alone; none:
        // the axis is another.
        T added(const T& x, int64_t d, const Axis& by) {
            if (by.out > kAlone || by.weight.empty()) {
                return {};
            }
            std::vector<T> sums;
            for (int64_t i = 0; i < by.out; ++i) {
                const int32_t* const from = by.from.data() + i * by.taps;
                const float* const weight = by.weight.data() + i * by.taps;
                int64_t count = 0;
                while (count < by.taps && from[count] >= 0) {
                    if (from[count] != from[0] + count || weight[count] != weight[0]) {
                        return {};
                    }
                    ++count;
                }
                if (count == 0 ||
                    std::any_of(from + count, from + by.taps, [](int32_t at) {
                        return at >= 0;
                    })) {
                    return {};
                }
                const T part = x.narrow(d, from[0], count);
                sums.push_back(part.sum(d, true, at::kFloat) * weight[0]);
            }
            return at::cat(sums, d);
        }

        // ---- products ----

        // The sums of an axis of many taps: products with its weights, fp32, some of
        // the result at a time, each with the part of x that it takes.
        T multiplied(const T& x, int64_t d, const Axis& by) {
            const T from = x.transpose(d, -1);
            std::vector<int64_t> low(by.out, by.in), high(by.out, 0);
            for (int64_t i = 0; i < by.out; ++i) {
                for (int64_t t = 0; t < by.taps; ++t) {
                    const int64_t j = by.from[i * by.taps + t];
                    if (j >= 0) {
                        low[i] = std::min(low[i], j);
                        high[i] = std::max(high[i], j + 1);
                    }
                }
            }
            // where each part of `width` places begins, and the places all of them have
            const auto cut = [&](int64_t width) {
                std::vector<int64_t> begin;
                int64_t span = 32;
                for (int64_t a = 0; a < by.out; a += width) {
                    const int64_t b = std::min(a + width, by.out);
                    const int64_t first = (
                        *std::min_element(low.begin() + a, low.begin() + b) / 32 * 32
                    );
                    const int64_t end = (
                        *std::max_element(high.begin() + a, high.begin() + b)
                    );
                    begin.push_back(first >= by.in ? 0 : first);
                    span = std::max(span, up(end - begin.back(), 32) * 32);
                }
                return std::pair(begin, std::min(span, by.in));
            };
            // us: what a tile product of fp32 takes, and a command
            const double rows = double(up(x.numel() / by.in, 32)) / 27;
            constexpr double kCommand = 20;
            int64_t width = by.out;
            double least = INFINITY;
            for (int64_t w = 32;; w *= 2) {
                const int64_t each = std::min(w, by.out);
                const auto [begin, span] = cut(each);
                const double time = (
                    double(begin.size()) *
                    (kCommand + rows * double(up(each, 32) * up(span, 32)))
                );
                if (time < least) {
                    least = time;
                    width = each;
                }
                if (each == by.out) {
                    break;
                }
            }
            const auto [begin, span] = cut(width);
            const auto parts = static_cast<int64_t>(begin.size());
            std::vector<float> all(parts * span * width, 0);
            for (int64_t i = 0; i < by.out; ++i) {
                const int64_t part = i / width;
                for (int64_t t = 0; t < by.taps; ++t) {
                    const int64_t j = by.from[i * by.taps + t];
                    if (j >= 0) {
                        all[
                            (part * span + j - begin[part]) * width + i % width
                        ] += by.weight.empty()
                            ? 1
                            : by.weight[i * by.taps + t];
                    }
                }
            }
            const T weights = sent(all, {parts, span, width}, x);
            std::vector<T> made;
            for (int64_t p = 0; p < parts; ++p) {
                const int64_t taken = std::min(span, by.in - begin[p]);
                const int64_t wide = std::min(width, by.out - p * width);
                const T w = weights.select(0, p).narrow(0, 0, taken).narrow(1, 0, wide);
                made.push_back(make(
                    bridge().matmul(
                        input(from.narrow(-1, begin[p], taken)),
                        input(w),
                        {},
                        DType::fp32
                    ),
                    at::kFloat
                ));
            }
            const T joined = parts == 1 ? made[0] : at::cat(made, -1);
            return joined.transpose(d, -1);
        }

        // ---- the largest, by levels ----

        // The taps that `n` windows of k places take, as many at once as `most`, or in
        // `parts` of a level of their own, and what that costs: a tap read and folded.
        struct Cut {
            double cost = INFINITY;
            int64_t parts = 1;
        };

        Cut cut_of(int64_t n, int64_t k, int64_t in, int64_t most) {
            constexpr int64_t kParts = 16;
            Cut best;
            if (k <= most) {
                best.cost = double(n) * double(k + 2) + 2.0 * double(in);
            }
            for (int64_t p = 2; p <= std::min({kParts, most, k - 1}) && k > 4; ++p) {
                const int64_t each = up(k, p), first = std::min(in, n * p);
                const double inner = (
                    each <= most
                        ? double(first) * double(each + 2) + 2.0 * double(in)
                        : cut_of(first, each, in, most).cost
                );
                const double cost = (
                    inner + double(n) * double(p + 2) + 2.0 * double(first)
                );
                if (cost < best.cost) {
                    best = {cost, p};
                }
            }
            return best;
        }

        // All taps of `s` at once.
        Axis taps_of(const Spans& s) {
            const int64_t out = s.out(), k = s.most();
            Axis axis{s.in, out, k, std::vector<int32_t>(out * k, -1), {}};
            for (int64_t i = 0; i < out; ++i) {
                for (int64_t t = 0; t < s.count[i]; ++t) {
                    const int64_t at = s.first[i] + t * s.step;
                    if (at >= 0 && at < s.in) {
                        axis.from[i * k + t] = static_cast<int32_t>(at);
                    }
                }
            }
            return axis;
        }

        // The axes, one after the other, that fold `s`, none of more than `most` taps.
        // A long window is the largest of shorter ones that reach over each other.
        std::vector<Axis> levels(const Spans& s, int64_t most) {
            const int64_t out = s.out(), k = s.most();
            const int64_t shortest = *std::min_element(s.count.begin(), s.count.end());
            const int64_t cut = cut_of(out, k, s.in, most).parts;
            const int64_t each = std::min(up(k, cut), shortest);
            if (cut == 1 || each < 2) {
                return {taps_of(s)};
            }
            const int64_t parts = up(k, each);
            constexpr int64_t kNone = INT64_MIN;
            std::vector<int64_t> starts;
            Spans inner{s.in, s.step, {}, {}, {}};
            for (int64_t i = 0; i < out; ++i) {
                for (int64_t p = 0; p < parts; ++p) {
                    const int64_t tap = std::min(p * each, s.count[i] - each);
                    const int64_t at = s.first[i] + tap * s.step;
                    const int64_t inside = at < 0 ? at + up(-at, s.step) * s.step : at;
                    const bool any = inside < s.in && inside < at + each * s.step;
                    starts.push_back(any ? at : kNone);
                }
            }
            inner.first = starts;
            std::sort(inner.first.begin(), inner.first.end());
            inner.first.erase(
                std::unique(inner.first.begin(), inner.first.end()), inner.first.end()
            );
            if (inner.first.front() == kNone) {
                inner.first.erase(inner.first.begin());
            }
            inner.count.assign(inner.first.size(), each);
            Axis axis{inner.out(), out, parts, {}, {}};
            for (const int64_t at : starts) {
                const auto found = (
                    std::lower_bound(inner.first.begin(), inner.first.end(), at)
                );
                axis.from.push_back(
                    at == kNone ? -1 : static_cast<int32_t>(found - inner.first.begin())
                );
            }
            std::vector<Axis> all = levels(inner, most);
            all.push_back(std::move(axis));
            return all;
        }

        // levels() as windows, for places: every level's are places side by side. Empty
        // where one's are not.
        std::vector<Spans> levels_at(const Spans& s) {
            if (s.most() <= kFolded) {
                return {s};
            }
            std::vector<Spans> all;
            for (const Axis& axis : levels(s, kFolded)) {
                Spans one{axis.in, all.empty() ? s.step : 1, {}, {}, s.key};
                one.key.push_back(static_cast<int64_t>(all.size()));
                for (int64_t i = 0; i < axis.out; ++i) {
                    for (int64_t t = 0; t < axis.taps; ++t) {
                        const int64_t at = axis.from[i * axis.taps + t];
                        if (at < 0 || at != axis.from[i * axis.taps] + t * one.step) {
                            return {};
                        }
                    }
                    one.first.push_back(axis.from[i * axis.taps]);
                    one.count.push_back(axis.taps);
                }
                all.push_back(std::move(one));
            }
            return all;
        }

        Sizes key_of(const Spans& s, int64_t most) {
            Sizes key{static_cast<int64_t>(Taken::largest), most, s.in, s.step};
            key.insert(key.end(), s.key.begin(), s.key.end());
            return key;
        }

        std::shared_ptr<const Weighings> levels_of(const Spans& s, int64_t most) {
            return weighings(key_of(s, most), [&] {
                std::vector<Axes> all;
                for (Axis& axis : levels(s, most)) {
                    all.push_back({std::move(axis)});
                }
                return all;
            });
        }

        // All taps at once, with what their places are counted from.
        std::shared_ptr<const Weighings> located_of(const Spans& s) {
            Sizes key = key_of(s, 0);
            key[0] = static_cast<int64_t>(Taken::located);
            return weighings(
                key,
                [&] {
                    return std::vector<Axes>{{taps_of(s)}};
                },
                0,
                &s
            );
        }

        // All dims at once, without places; none: see weigh_onto.
        T largest_together(const T& x, const std::vector<Spans>& by) {
            const auto n = static_cast<int64_t>(by.size());
            std::vector<int64_t> taps;
            Sizes key{static_cast<int64_t>(Taken::largest), -n};
            for (const Spans& s : by) {
                taps.push_back(s.most());
                const Sizes one = key_of(s, 0);
                key.insert(key.end(), one.begin(), one.end());
            }
            if (x.scalar_type() != at::kBFloat16 || !together(x, n, taps)) {
                return {};
            }
            const auto how = weighings(key, [&] {
                Axes axes;
                for (const Spans& s : by) {
                    axes.push_back(taps_of(s));
                }
                return std::vector<Axes>{axes};
            });
            const Input made = bridge().weigh(input(batched(x, n)), how->front());
            return made ? unbatched(make(made, x.scalar_type()), x) : T();
        }

    }  // namespace

    int64_t Spans::most() const {
        return *std::max_element(count.begin(), count.end());
    }

    bool Spans::whole() const {
        return out() == 1 && step == 1 && first[0] <= 0 && first[0] + count[0] >= in;
    }

    bool Spans::same() const {
        if (out() != in || most() != 1) {
            return false;
        }
        for (int64_t i = 0; i < in; ++i) {
            if (first[i] != i) {
                return false;
            }
        }
        return true;
    }

    std::shared_ptr<const Weighings> weighings(
        const Sizes& key,
        const std::function<std::vector<Axes>()>& make,
        int64_t each,
        const Spans* located
    ) {
        using Kept = nn::plan::Recent<Sizes, std::shared_ptr<const Weighings>>;
        constexpr size_t kBytes = 32 << 20;  // of a generation
        static std::mutex lock;
        static Kept made({kBytes});
        static int64_t last = 0;
        std::vector<Kept::Generation> dropped;  // freed after the lock is
        const std::lock_guard hold(lock);
        const auto* const found = made.find(key);
        if (found != nullptr) {
            dropped = made.dropped();
            return *found;
        }
        const auto all = std::make_shared<Weighings>();
        size_t bytes = held_by(key);
        for (Axes& axes : make()) {
            bytes += sizeof(Weighing) + held_by(axes);
            for (const Axis& axis : axes) {
                bytes += held_by(axis.from) + held_by(axis.weight);
            }
            Weighing& one = all->emplace_back(Weighing{++last, std::move(axes), each});
            if (located != nullptr) {
                one.first = located->first;
                one.step = located->step;
                bytes += held_by(one.first);
            }
        }
        made.put(key, all, {bytes});
        dropped = made.dropped();
        return all;
    }

    Axis axis_of(
        int64_t in, int64_t out, const std::function<void(int64_t, Row&)>& row
    ) {
        std::vector<Row> rows(out);
        Axis axis{in, out, 1, {}, {}};
        Row given;
        for (int64_t i = 0; i < out; ++i) {
            given.clear();
            row(i, given);
            Row& kept = rows[i];
            for (const auto& [at, weight] : given) {
                // they come in order, so that the same one is the last one
                if (!kept.empty() && kept.back().first == at) {
                    kept.back().second += weight;
                } else {
                    kept.push_back({at, weight});
                }
            }
            std::erase_if(kept, [](const auto& tap) {
                return tap.second == 0;
            });
            axis.taps = std::max(axis.taps, static_cast<int64_t>(kept.size()));
        }
        axis.from.assign(out * axis.taps, -1);
        axis.weight.assign(out * axis.taps, 0);
        for (int64_t i = 0; i < out; ++i) {
            int64_t at = i * axis.taps;
            for (const auto& [place, weight] : rows[i]) {
                axis.from[at] = static_cast<int32_t>(place);
                axis.weight[at++] = weight;
            }
        }
        return axis;
    }

    Axis turned(const Axis& given) {
        std::vector<int64_t> count(given.in);
        for (const int32_t j : given.from) {
            if (j >= 0) {
                ++count[j];
            }
        }
        const int64_t most = *std::max_element(count.begin(), count.end());
        const int64_t taps = std::max<int64_t>(most, 1);
        Axis axis{given.out, given.in, taps, {}, {}};
        axis.from.assign(given.in * taps, -1);
        axis.weight.assign(given.in * taps, 0);
        for (size_t at = given.from.size(); at-- > 0;) {
            const int32_t j = given.from[at];
            if (j >= 0) {
                const int64_t place = j * taps + --count[j];
                axis.from[place] = static_cast<int32_t>(at / given.taps);
                axis.weight[place] = given.weight.empty() ? 1 : given.weight[at];
            }
        }
        return axis;
    }

    void weigh_onto(
        const T& x,
        int64_t n,
        const Sizes& key,
        const std::function<Axes()>& make,
        const T& out
    ) {
        if (out.numel() == 0) {
            return;
        }
        const auto how = weighings(key, [&] {
            std::vector<Axes> all{make()};
            for (int64_t k = 0; k < n; ++k) {
                all.push_back({all[0][k]});
            }
            return all;
        });
        const Axes& axes = how->front().axes;
        std::vector<int64_t> taps;
        std::vector<std::pair<int64_t, int64_t>> sizes;
        for (const Axis& axis : axes) {
            taps.push_back(axis.taps);
            sizes.push_back({axis.in, axis.out});
        }
        const bool half = (
            x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16
        );
        // few single places: of a whole image only the tiles they lie in are read
        const bool single = axes[0].weight.empty() &&
            std::all_of(axes.begin(), axes.end(), [](const Axis& axis) {
                return axis.taps == 1;
            });
        int64_t pixels = 1, source = 1;
        for (const Axis& axis : axes) {
            pixels *= axis.out;
            source *= axis.in;
        }
        // a small image loses nothing by tiles that are mostly empty, and its sums are
        // rounded once, not after each dim
        const bool small = std::max(pixels, source) <= 1024;
        if (half && (small || together(x, n, taps) || (single && pixels <= 4096))) {
            if (const Input made = bridge().weigh(input(batched(x, n)), how->front())) {
                settle(out, input(unbatched(face::make(made, at::kBFloat16), x)));
                return;
            }
        }
        const bool weighs = !axes[0].weight.empty();
        T now = weighs && !half ? x.to(at::kFloat) : x;
        for (const size_t k : order_by(sizes)) {
            const int64_t d = x.dim() - n + static_cast<int64_t>(k);
            const Axis& axis = axes[k];
            if (same(axis)) {
                continue;
            }
            T made;
            const bool side = d >= now.dim() - 2;  // of the tiles
            const bool few = axis.taps <= kPicked;
            if (now.scalar_type() == at::kBFloat16 && (side || !few)) {
                made = folded(now, d, (*how)[1 + k]);
            }
            if (!made.defined() && axis.in > kLong) {
                made = added(now, d, axis);
            }
            if (!made.defined()) {
                // of 32 places each tile of the result is one product
                const bool picked = few && (axis.taps == 1 || axis.in > 32 || !side);
                made = picked ? summed(now, d, axis) : multiplied(now, d, axis);
            }
            now = made;
        }
        if (weighs && !out.is_floating_point()) {  // uint8 images: what they hold
            Map m(out);
            m.to(out, min(max(round(m(now)), 0), 255));
            m.run();
            return;
        }
        settle(out, input(plain(x) && !plain(now) ? laid(now) : now));
    }

    std::pair<T, T> largest_of(const T& x, const std::vector<Spans>& by, bool places) {
        const auto n = static_cast<int64_t>(by.size());
        const int64_t lead = x.dim() - n;
        T now = x, at;
        std::vector<size_t> order;
        if (places) {  // the last dim first: then the first row wins, in it the column
            for (size_t k = by.size(); k-- > 0;) {
                order.push_back(k);
            }
        } else {
            Sizes over;
            std::vector<std::pair<int64_t, int64_t>> sizes;
            for (int64_t k = 0; k < n; ++k) {
                sizes.push_back({by[k].in, by[k].out()});
                if (by[k].whole() && by[k].in > 1) {
                    over.push_back(lead + k);
                }
            }
            if (!over.empty()) {
                now = at::amax(x, over, true);
            } else if (const T made = largest_together(x, by); made.defined()) {
                return {made, T()};
            }
            order = order_by(sizes);
        }
        // Places go through the maps of picked rows as floats where these count them
        // all: that takes half as long.
        int64_t all = 1;
        for (const Spans& s : by) {
            all *= s.in;
        }
        const auto type = all <= 1 << 24 ? at::kFloat : at::kInt;
        for (const size_t k : order) {
            const Spans& s = by[k];
            const int64_t d = lead + static_cast<int64_t>(k);
            if (now.size(d) == 1 || (!places && s.same())) {
                continue;
            }
            int64_t unit = 1;
            for (size_t j = k + 1; j < by.size(); ++j) {
                unit *= by[j].in;
            }
            // what is no side of the tiles is picked in whole ones: rows of it would be
            // laid out anew, and few of them fill a tile
            const bool half = (
                now.scalar_type() == at::kBFloat16 &&
                (d >= now.dim() - 2 || s.most() > kPicked)
            );
            T made, line;
            if (s.same()) {  // with places
                Map m(now.sizes());
                const Value own = m.index(d) * static_cast<double>(unit);
                at = m.result(at::kInt, at.defined() ? to_i(m(at)) + own : own);
                continue;
            }
            if (s.whole()) {  // with places
                std::tie(made, line) = now.max(d, true);
            } else if (half && places) {
                T values = now;
                for (const Spans& level : levels_at(s)) {
                    const auto [v, i] = (
                        folded_at(values, d, located_of(level)->front())
                    );
                    if (!v.defined()) {
                        made = T();
                        break;
                    }
                    line = made.defined() ? followed(line, d, i, taps_of(level), 0) : i;
                    values = made = v;
                }
            } else if (half) {
                made = now;
                for (const Weighing& how : *levels_of(s, kFolded)) {
                    made = made.defined() ? folded(made, d, how) : made;
                }
            }
            if (
                !made.defined() && s.out() <= kAlone && s.in >= 32 * s.out() &&
                s.step == 1
            ) {
                std::tie(made, line) = reduced(now, d, s, places);
            }
            if (made.defined()) {
                now = made;
                if (places && at.defined()) {
                    at = followed(at, d, line, taps_of(s), unit);
                } else if (places) {
                    at = unit == 1 ? line : line * unit;
                }
                continue;
            }
            for (const Weighing& how : *levels_of(s, kPicked)) {
                std::tie(
                    now, at
                ) = (largest(now, at, d, how.axes[0], unit, places, type));
                unit = 0;  // from here on `at` has this dim's place
            }
        }
        if (places && !at.defined()) {
            at = at::zeros(now.sizes(), now.options().dtype(at::kInt));
        }
        at = places ? at.to(at::kInt) : at;
        if (plain(x) && !plain(now)) {
            now = laid(now);
            at = places ? laid(at) : at;
        }
        return {now, at};
    }

}  // namespace knn::face
