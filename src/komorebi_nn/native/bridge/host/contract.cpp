#include "bridge/host/host.hpp"

namespace knn::host {

    void HostDevice::matmul(
        const Operand& a_in,
        const Operand& b_in,
        const Operand& bias,
        const Operand& plus,
        const Ending& end,
        const Tensor& out
    ) {
        count("matmul");
        // a times a second operand, and a bias.
        const auto product = [&](int c, const Operand& b_in, const Operand& bias) {
            const Dims &as = a_in.local(c), &bs = b_in.local(c);
            const Dims shape = out.local(cards_, c);
            const std::vector<double> a = read(a_in, c);
            const std::vector<double> b = read(b_in, c);
            const std::vector<double> add = read(bias, c);
            std::vector<double> y(shape.count(), 0);
            const int rank = as.size(), rb = bs.size();
            const int64_t m = as[rank - 2], n = bs[rb - 1], k = as[rank - 1];
            const bool sums = shape.size() < rank;  // of the matrices' products
            const Dims& all = sums ? as : shape;
            const Dims lead(all.begin(), all.end() - 2);
            multiplied(c, lead.count() * m * n * k);
            const Dims lead_a(as.begin(), as.end() - 2),
                lead_b(bs.begin(), bs.end() - 2);
            const Dims step_a = spread(lead_a, lead);
            const Dims step_b = (
                rb == rank ? spread(lead_b, lead) : Dims::filled(lead.size(), 0)
            );
            each<2>(lead, {step_a, step_b}, [&](int64_t matrix, auto at) {
                const double* pa = a.data() + at[0] * m * k;
                const double* pb = b.data() + at[1] * k * n;
                double* py = y.data() + (sums ? 0 : matrix * m * n);
                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t j = 0; j < k; ++j) {
                        const double v = pa[i * k + j];
                        for (int64_t l = 0; l < n; ++l) {
                            py[i * n + l] += v * pb[j * n + l];
                        }
                    }
                }
            });
            for (size_t e = 0; bias && e < y.size(); ++e) {
                y[e] += add[e % n];
            }
            return y;
        };
        for (int c = 0; c < cards_; ++c) {
            std::vector<double> y = product(c, b_in, bias);
            const std::vector<double> more = read(plus, c);
            if (end.scale) {
                const std::vector<double> scale = read(end.scale, c);
                const int64_t n = end.scale.local(c).back(), all = scale.size();
                const int64_t each = all == 0 ? 1 : y.size() / (all / n);
                for (size_t e = 0; e < y.size(); ++e) {  // a row a matrix, or one
                    y[e] *= scale[e / each * n + e % n];
                }
            }
            for (size_t e = 0; plus && e < y.size(); ++e) {
                y[e] += more[e];
            }
            store(out, cards_, c, y);
            if (end.totals) {  // of all matrices of a
                const Dims& as = a_in.local(c);
                const int64_t m = as[as.size() - 2], k = as.back();
                const std::vector<double> a = read(a_in, c);
                std::vector<double> sums(m, 0);
                for (size_t e = 0; e < a.size(); ++e) {
                    sums[e / k % m] += a[e];
                }
                store(end.totals, cards_, c, sums);
            }
        }
    }

    namespace {

        // A convolution's sizes with three spatial dims, the missing ones in front.
        struct Sizes {
            int64_t n, groups, o, c;  // batch; groups; channels of a group, out and in
            std::array<int64_t, 3> in{1, 1, 1}, out{1, 1, 1}, k{1, 1, 1};
            std::array<int64_t, 3> stride{1, 1, 1}, pad{0, 0, 0}, dilation{1, 1, 1};

            Sizes(const Dims& x, const Dims& w, const Dims& y, const Window& window) :
                n(x[0]),
                groups(w[1] ? x[1] / w[1] : 0),
                o(groups ? w[0] / groups : 0),
                c(w[1]) {
                const int spatial = x.size() - 2;
                for (int i = 0; i < spatial; ++i) {
                    const int to = 3 - spatial + i;
                    in[to] = x[2 + i];
                    out[to] = y[2 + i];
                    k[to] = w[2 + i];
                    stride[to] = window.stride[i];
                    pad[to] = window.pad_low[i];
                    dilation[to] = window.dilation[i];
                }
            }

            int64_t count() const {
                return (
                    n * groups * o * c * out[0] * out[1] * out[2] * k[0] * k[1] * k[2]
                );
            }

            // Calls body(y, x, w) with the places of every product y += x w.
            template <class Body>
            void products(Body body) const {
                const int64_t xs = in[0] * in[1] * in[2];
                const int64_t ys = out[0] * out[1] * out[2];
                const int64_t ws = k[0] * k[1] * k[2];
                each<1>({ys, ws}, {Dims{0, 0}}, [&](int64_t e, auto) {
                    const int64_t yp = e / ws, wp = e % ws;
                    const int64_t y3[] = {
                        yp / (out[1] * out[2]), yp / out[2] % out[1], yp % out[2]
                    };
                    const int64_t w3[] = {
                        wp / (k[1] * k[2]), wp / k[2] % k[1], wp % k[2]
                    };
                    int64_t xp = 0;
                    for (int i = 0; i < 3; ++i) {
                        const int64_t at = (
                            y3[i] * stride[i] + w3[i] * dilation[i] - pad[i]
                        );
                        if (at < 0 || at >= in[i]) {
                            return;
                        }
                        xp = xp * in[i] + at;
                    }
                    for (int64_t b = 0; b < n; ++b) {
                        for (int64_t g = 0; g < groups; ++g) {
                            for (int64_t p = 0; p < o; ++p) {
                                for (int64_t q = 0; q < c; ++q) {
                                    body(
                                        ((b * groups + g) * o + p) * ys + yp,
                                        ((b * groups + g) * c + q) * xs + xp,
                                        ((g * o + p) * c + q) * ws + wp
                                    );
                                }
                            }
                        }
                    }
                });
            }
        };

    }  // namespace

    void HostDevice::conv(
        const Operand& x_in,
        const Operand& w_in,
        const Operand& bias,
        const Operand& plus,
        const Window& window,
        const Operand& out
    ) {
        count("conv");
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = out.local(c);
            const Sizes s(x_in.local(c), w_in.local(c), shape, window);
            const std::vector<double> x = read(x_in, c);
            const std::vector<double> w = read(w_in, c);
            const std::vector<double> b = read(bias, c);
            std::vector<double> y(shape.count(), 0);
            multiplied(c, s.count());
            s.products([&](int64_t yp, int64_t xp, int64_t wp) {
                y[yp] += x[xp] * w[wp];
            });
            if (bias) {
                Dims by = Dims::filled(shape.size(), 0);
                by[1] = 1;
                each<1>(shape, {by}, [&](int64_t e, auto at) {
                    y[e] += b[at[0]];
                });
            }
            const std::vector<double> more = read(plus, c);
            for (size_t e = 0; plus && e < y.size(); ++e) {
                y[e] += more[e];
            }
            store(out, c, y);
        }
    }

    // As the cards' kernel: bf16 alone.
    bool HostDevice::weighs(DType dtype, const Weighing&) {
        return dtype == DType::bf16;
    }

    void HostDevice::weigh(
        const Operand& x_in,
        const Weighing& how,
        const Operand& out,
        const Operand& places
    ) {
        count("weigh");
        // Missing dims are one place that takes itself.
        const Weighing::Axis one{1, 1, 1, {0}, {}};
        std::array<const Weighing::Axis*, 3> axes{&one, &one, &one};
        for (size_t d = 0; d < how.axes.size(); ++d) {
            axes[3 - how.axes.size() + d] = &how.axes[d];
        }
        const auto& [a, b, c] = axes;
        const int64_t planes = how.planes(false), made = how.planes(true);
        const bool moved = how.axes[0].weight.empty();
        const bool largest = (
            moved && (how.located() || a->taps * b->taps * c->taps > 1)
        );
        for (int card = 0; card < cards_; ++card) {
            const std::vector<double> x = read(x_in, card);
            const Dims shape = out.local(card);
            std::vector<double> y(shape.count(), largest ? -INFINITY : 0);
            std::vector<double> found(places.base ? y.size() : 0, -1);
            const int64_t channels = shape[1] / made;
            const int64_t each = how.each ? how.each : channels;
            const auto size = [&](int d, bool result) {
                return (
                    result
                        ? axes[d]->out / axes[d]->out_planes
                        : axes[d]->in / axes[d]->in_planes
                );
            };
            // The element of an image at channel `ch` of a plane.
            const auto at = [&](
                int64_t n, int64_t ch, std::array<int64_t, 3> place, bool result
            ) {
                int64_t plane = 0, pixel = 0, pixels = 1;
                for (int d = 0; d < 3; ++d) {
                    const int64_t side = (
                        result ? axes[d]->out_planes : axes[d]->in_planes
                    );
                    plane = plane * side + place[d] % side;
                    pixel = pixel * size(d, result) + place[d] / side;
                    pixels *= size(d, result);
                }
                const int64_t count = result ? made : planes;
                const int64_t channel = (ch / each * count + plane) * each + ch % each;
                return (n * channels * count + channel) * pixels + pixel;
            };
            const auto weight = [](const Weighing::Axis& axis, int64_t i) {
                return axis.weight.empty() ? 1.0 : axis.weight[i];
            };
            for (int64_t i = 0; i < a->out * b->out * c->out; ++i) {
                const std::array<int64_t, 3> to{
                    i / c->out / b->out, i / c->out % b->out, i % c->out
                };
                for (int64_t t = 0; t < a->taps * b->taps * c->taps; ++t) {
                    const int64_t p = to[0] * a->taps + t / c->taps / b->taps;
                    const int64_t q = to[1] * b->taps + t / c->taps % b->taps;
                    const int64_t r = to[2] * c->taps + t % c->taps;
                    const std::array<int64_t, 3> from{
                        a->from[p], b->from[q], c->from[r]
                    };
                    if (from[0] < 0 || from[1] < 0 || from[2] < 0) {
                        continue;
                    }
                    const double w = weight(*a, p) * weight(*b, q) * weight(*c, r);
                    for (int64_t n = 0; n < shape[0] && w != 0; ++n) {
                        for (int64_t ch = 0; ch < channels; ++ch) {
                            const double v = x[at(n, ch, from, false)];
                            double& sum = y[at(n, ch, to, true)];
                            if (largest) {
                                const bool wins = std::isnan(v) || v > sum;
                                sum = wins ? v : sum;
                                if (!found.empty()) {
                                    double& place = found[at(n, ch, to, true)];
                                    place = wins || place < 0 ? double(from[2]) : place;
                                }
                            } else {  // moved as it is, a -0 too
                                sum = moved ? v : sum + w * v;
                            }
                        }
                    }
                }
            }
            store(out, card, y);
            if (places.base) {
                store(places, card, found);
            }
        }
    }

    void HostDevice::conv_input_grad(
        const Operand& grad,
        const Operand& w_in,
        const Window& window,
        const Operand& dx
    ) {
        count("conv_input_grad");
        tell(Call::conv_input_grad);
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = dx.local(c);
            const Sizes s(shape, w_in.local(c), grad.local(c), window);
            const std::vector<double> g = read(grad, c), w = read(w_in, c);
            std::vector<double> x(shape.count(), 0);
            multiplied(c, s.count());
            s.products([&](int64_t yp, int64_t xp, int64_t wp) {
                x[xp] += g[yp] * w[wp];
            });
            store(dx, c, x);
        }
    }

    void HostDevice::conv_weight_grad(
        const Operand& grad,
        const Operand& x_in,
        const Window& window,
        const Operand& dw
    ) {
        count("conv_weight_grad");
        tell(Call::conv_weight_grad);
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = dw.local(c);
            const Sizes s(x_in.local(c), shape, grad.local(c), window);
            const std::vector<double> g = read(grad, c), x = read(x_in, c);
            std::vector<double> w(shape.count(), 0);
            multiplied(c, s.count());
            s.products([&](int64_t yp, int64_t xp, int64_t wp) {
                w[wp] += g[yp] * x[xp];
            });
            store(dw, c, w);
        }
    }

    namespace {

        // One card's part of an attention: its sizes, and each query's weights.
        struct Scores {
            const Attention& how;
            Dims qs, ks;
            int64_t d;
            std::vector<double> q, k, mask;
            Dims mask_steps;
            bool keeps = false;  // the mask is of keys to keep, not added
            uint64_t first = 0;  // the number of the card's first weight

            Scores(
                const Operand& q_in, const Operand& k_in, const Attention& a, int card
            ) :
                how(a),
                qs(q_in.local(card)),
                ks(k_in.local(card)),
                d(qs[3]),
                q(read(q_in, card)),
                k(read(k_in, card)),
                mask(read(a.mask, card)) {
                if (a.mask) {
                    mask_steps = spread(
                        a.mask.local(card), {qs[0], qs[1], qs[2], ks[2]}
                    );
                    keeps = !is_float(a.mask.dtype());
                }
                for (int i = 0; a.dropout > 0 && i < 3; ++i) {
                    first += q_in.start(card)[i] * a.draw.steps[i];
                }
                first += a.draw.offset;
            }

            int64_t key_head(int64_t h) const {
                return h / (qs[1] / ks[1]);
            }

            bool sees(int64_t r, int64_t key) const {
                const auto &oq = how.offsets_q, &ok = how.offsets_k;
                if (oq.empty()) {
                    return !how.causal || key <= r;
                }
                size_t s = 0;
                while (r >= oq[s + 1]) {
                    ++s;
                }
                const int64_t at = key - ok[s], lk = ok[s + 1] - ok[s];
                return (
                    at >= 0 && at < lk &&
                    (!how.causal || at < r - oq[s] + 1 + lk - (oq[s + 1] - oq[s]))
                );
            }

            // The weights of a query that its values meet, of `p`.
            std::vector<double> kept(
                int64_t b, int64_t h, int64_t r, const std::vector<double>& p
            ) const {
                std::vector<double> out = p;
                const float keep = static_cast<float>(1 - how.dropout);
                const Dims& steps = how.draw.steps;
                for (size_t j = 0; how.dropout > 0 && j < p.size(); ++j) {
                    const uint64_t n = (
                        first + b * steps[0] + h * steps[1] + r * steps[2] + j
                    );
                    const uint32_t word = threefry(n >> 1, how.draw.seed)[n & 1];
                    out[j] = (
                        (word >> 8) * 0x1p-24 < keep ? p[j] / (1 - how.dropout) : 0
                    );
                }
                return out;
            }

            // Fills `p` with the softmax of query (b, h, r); the log of its sum.
            double weights(
                int64_t b, int64_t h, int64_t r, std::vector<double>& p
            ) const {
                const double* pq = q.data() + (((b * qs[1] + h) * qs[2]) + r) * d;
                const double* pk = k.data() + (b * ks[1] + key_head(h)) * ks[2] * d;
                const auto masked = [&](int64_t j) {
                    const double m = (
                        mask
                            [
                                b * mask_steps[0] + h * mask_steps[1] +
                                r * mask_steps[2] + j * mask_steps[3]
                            ]
                    );
                    return keeps ? (m != 0 ? 0 : -INFINITY) : m;
                };
                // The mask's largest is taken from it: a score keeps its digits.
                double most = -std::numeric_limits<double>::max();
                for (int64_t j = 0; !mask.empty() && j < ks[2]; ++j) {
                    most = std::max(most, sees(r, j) ? masked(j) : -INFINITY);
                }
                double top = -INFINITY;
                for (int64_t j = 0; j < ks[2]; ++j) {
                    double s = sees(r, j) ? 0 : -INFINITY;
                    s += mask.empty() ? 0 : masked(j) - most;
                    for (int64_t e = 0; s != -INFINITY && e < d; ++e) {
                        s += pq[e] * pk[j * d + e] * how.scale;
                    }
                    p[j] = s;
                    top = std::max(top, s);
                }
                double sum = 0;
                for (double& v : p) {
                    v = top == -INFINITY ? 0 : std::exp(v - top);
                    sum += v;
                }
                for (double& v : p) {
                    v = sum > 0 ? v / sum : v;
                }
                return top == -INFINITY ? top : top + std::log(sum);
            }
        };

    }  // namespace

    void HostDevice::attention(
        const Operand& q_in,
        const Operand& k_in,
        const Operand& v_in,
        const Attention& how,
        const Operand& out,
        const Tensor& lse
    ) {
        count("attention");
        if (!how.offsets_q.empty() && card_raises_) {  // no card takes packed ones
            card_raises_();
        }
        for (int c = 0; c < cards_; ++c) {
            const Scores s(q_in, k_in, how, c);
            const std::vector<double> v = read(v_in, c);
            const int64_t dv = v_in.shape[3], sk = s.ks[2];
            std::vector<double> y(out.local(c).count(), 0), p(sk);
            std::vector<double> rows(s.qs[0] * s.qs[1] * s.qs[2]);
            multiplied(c, static_cast<int64_t>(rows.size()) * sk * (s.d + dv));
            each<1>(
                {s.qs[0], s.qs[1], s.qs[2]}, {Dims{0, 0, 0}}, [&](int64_t row, auto) {
                    const int64_t r = row % s.qs[2], h = row / s.qs[2] % s.qs[1];
                    const int64_t b = row / (s.qs[1] * s.qs[2]);
                    rows[row] = s.weights(b, h, r, p);
                    p = s.kept(b, h, r, p);
                    const double* pv = (
                        v.data() + (b * s.ks[1] + s.key_head(h)) * sk * dv
                    );
                    for (int64_t j = 0; j < sk; ++j) {
                        for (int64_t e = 0; e < dv; ++e) {
                            y[row * dv + e] += p[j] * pv[j * dv + e];
                        }
                    }
                }
            );
            store(out, c, y);
            if (lse) {
                store(lse, cards_, c, rows);
            }
        }
    }

    void HostDevice::attention_backward(
        const Operand& grad,
        const Operand& q_in,
        const Operand& k_in,
        const Operand& v_in,
        const Operand&,
        const Operand&,
        const Attention& how,
        const Operand& dq,
        const Operand& dk,
        const Operand& dv,
        const Operand& dscores
    ) {
        count("attention_backward");
        tell(Call::attention_backward);
        for (int c = 0; c < cards_; ++c) {
            const Scores s(q_in, k_in, how, c);
            const std::vector<double> v = read(v_in, c), g = read(grad, c);
            const int64_t wide = v_in.shape[3], sk = s.ks[2], d = s.d;
            std::vector<double> gq(s.q.size(), 0), gk(s.k.size(), 0), gv(v.size(), 0);
            std::vector<double> p(sk), gs(sk);
            std::vector<double> ds(
                dscores ? s.qs[0] * s.qs[1] * s.qs[2] * sk : sk
            );  // all rows' or one's
            multiplied(c, 2 * s.qs[0] * s.qs[1] * s.qs[2] * sk * (d + wide));
            each<1>(
                {s.qs[0], s.qs[1], s.qs[2]}, {Dims{0, 0, 0}}, [&](int64_t row, auto) {
                    const int64_t r = row % s.qs[2], h = row / s.qs[2] % s.qs[1];
                    const int64_t b = row / (s.qs[1] * s.qs[2]);
                    s.weights(b, h, r, p);
                    const int64_t keys = (b * s.ks[1] + s.key_head(h)) * sk;
                    const double* pg = g.data() + row * wide;
                    // With t = g . v_j over what dropout keeps: dscore_j = p_j (t_j -
                    // sum of p t).
                    const std::vector<double> kept = s.kept(b, h, r, p);
                    double mean = 0;
                    for (int64_t j = 0; j < sk; ++j) {
                        gs[j] = 0;
                        for (int64_t e = 0; e < wide; ++e) {
                            gs[j] += pg[e] * v[(keys + j) * wide + e];
                            gv[(keys + j) * wide + e] += kept[j] * pg[e];
                        }
                        gs[j] = p[j] > 0 ? gs[j] * kept[j] / p[j] : 0;
                        mean += p[j] * gs[j];
                    }
                    double* const pds = ds.data() + (dscores ? row * sk : 0);
                    for (int64_t j = 0; j < sk; ++j) {
                        pds[j] = p[j] * (gs[j] - mean) * how.scale;
                        for (int64_t e = 0; e < d; ++e) {
                            gq[row * d + e] += pds[j] * s.k[(keys + j) * d + e];
                            gk[(keys + j) * d + e] += pds[j] * s.q[row * d + e];
                        }
                    }
                }
            );
            store(dq, c, gq);
            store(dk, c, gk);
            store(dv, c, gv);
            if (dscores) {
                store(dscores, c, ds);
            }
        }
    }

    void HostDevice::max_pool(
        const Operand& x_in,
        const Dims& kernel,
        const Window& window,
        const Operand& out,
        const Operand& indices
    ) {
        count("max_pool");
        tell(Call::max_pool);
        for (int c = 0; c < cards_; ++c) {
            const Dims& xs = x_in.local(c);
            const Dims& shape = out.local(c);
            const std::vector<double> x = read(x_in, c);
            Dims flat{xs[0] * xs[1], 1}, w{1, 1}, ys{xs[0] * xs[1], 1};
            for (int i = 0; i < kernel.size(); ++i) {
                flat.push_back(xs[2 + i]);
                w.push_back(kernel[i]);
                ys.push_back(shape[2 + i]);
            }
            const Sizes s(flat, w, ys, window);
            const int64_t plane = s.in[0] * s.in[1] * s.in[2];
            std::vector<double> y(shape.count(), -INFINITY), places(y.size(), -1);
            s.products([&](int64_t yp, int64_t xp, int64_t) {
                const double v = x[xp];
                if (places[yp] < 0 || std::isnan(v) || v > y[yp]) {
                    y[yp] = v;
                    places[yp] = static_cast<double>(xp % plane);
                }
            });
            store(out, c, y);
            store(indices, c, places);
        }
    }

}  // namespace knn::host
