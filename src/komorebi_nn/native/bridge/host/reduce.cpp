#include <algorithm>
#include <numeric>

#include "bridge/host/host.hpp"

namespace knn::host {
    namespace {

        // Of every element of `shape`, the place in a tensor without the dims of `dims`
        // (or with them of size 1).
        Dims kept_strides(const Dims& shape, uint32_t dims) {
            Dims kept = shape;
            for (int i = 0; i < shape.size(); ++i) {
                kept[i] = dims >> i & 1 ? 1 : shape[i];
            }
            return spread(kept, shape);
        }

        int64_t kept_count(const Dims& shape, uint32_t dims) {
            int64_t n = 1;
            for (int i = 0; i < shape.size(); ++i) {
                n *= dims >> i & 1 ? 1 : shape[i];
            }
            return n;
        }

        // Whether v takes the place of `best`: NaN before every number.
        bool beats(double v, double best, bool larger) {
            return (
                !std::isnan(best) && (std::isnan(v) || (larger ? v > best : v < best))
            );
        }

        // Runs body(first, step) for every line along `dim`: places of `shape`.
        template <class Body>
        void lines(const Dims& shape, int dim, Body body) {
            Dims others = shape;
            others[dim] = shape[dim] ? 1 : 0;
            const Dims steps = shape.strides();
            each<1>(others, {steps}, [&](int64_t, auto at) {
                body(at[0], steps[dim]);
            });
        }

    }  // namespace

    void HostDevice::reduce(
        ReduceOp op,
        const Operand& in,
        uint32_t dims,
        double correction,
        const Tensor& out
    ) {
        count("reduce");
        const bool integer = !is_float(in.dtype());
        const bool larger = op == ReduceOp::max || op == ReduceOp::argmax;
        const bool extreme = larger || op == ReduceOp::min || op == ReduceOp::argmin;
        const double all = (
            static_cast<double>(in.shape.count()) /
            static_cast<double>(kept_count(in.shape, dims))
        );
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = in.local(c);
            const std::vector<double> x = read(in, c);
            const Dims to = kept_strides(shape, dims);
            const Dims within = kept_strides(
                shape, ~dims
            );  // place in the reduced dims
            const size_t n = kept_count(shape, dims);
            if (x.empty() && n && extreme) {
                // A card with none of a split dim: a term that never wins.
                store(
                    out,
                    cards_,
                    c,
                    std::vector<double>(n, larger ? -INFINITY : INFINITY)
                );
                continue;
            }
            std::vector<double> r(n, op == ReduceOp::prod ? 1 : 0), first(n, -1);
            each<2>(shape, {to, within}, [&](int64_t e, auto at) {
                double& v = r[at[0]];
                if (extreme) {
                    if (first[at[0]] < 0 || beats(x[e], v, larger)) {
                        v = x[e];
                        first[at[0]] = static_cast<double>(at[1]);
                    }
                } else if (op == ReduceOp::prod) {
                    v = times(v, x[e], integer);
                } else {
                    v = plus(v, x[e], integer && op == ReduceOp::sum);
                }
            });
            if (op == ReduceOp::argmax || op == ReduceOp::argmin) {
                r = first;
            } else if (op == ReduceOp::mean) {
                for (double& v : r) {
                    v /= all;
                }
            } else if (op == ReduceOp::var) {
                std::vector<double> squares(n, 0);
                each<1>(shape, {to}, [&](int64_t e, auto at) {
                    const double d = x[e] - r[at[0]] / all;
                    squares[at[0]] += d * d;
                });
                for (size_t k = 0; k < n; ++k) {
                    r[k] = squares[k] / std::max(0.0, all - correction);
                }
            }
            store(out, cards_, c, r);
        }
    }

    void HostDevice::own(
        std::span<const OwnCall>, std::span<const Tensor>, std::span<const Tensor>
    ) {
        throw Unsupported("a class of your own runs on a card, not on the host");
    }

    void HostDevice::norms(NormTerm term, Operands inputs, const Tensor& out) {
        count("reduce");
        for (int c = 0; c < cards_; ++c) {
            std::vector<double> terms;
            for (const Operand& in : inputs) {
                double sum = 0;
                for (const double x : read(in, c)) {
                    const double size = std::abs(x);
                    if (term == NormTerm::largest) {
                        sum = beats(size, sum, true) ? size : sum;
                    } else {
                        sum += term == NormTerm::square ? x * x : size;
                    }
                }
                terms.push_back(sum);
            }
            store(out, cards_, c, terms);
        }
    }

    void HostDevice::softmax(const Operand& in, int dim, bool log, const Tensor& out) {
        count("softmax");
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = in.local(c);
            std::vector<double> x = read(in, c);
            lines(shape, dim, [&](int64_t first, int64_t step) {
                const int64_t end = first + shape[dim] * step;
                double top = -INFINITY, sum = 0;
                for (int64_t e = first; e < end; e += step) {
                    top = std::isnan(x[e]) ? x[e] : std::max(top, x[e]);
                }
                for (int64_t e = first; e < end; e += step) {
                    sum += std::exp(x[e] - top);
                }
                for (int64_t e = first; e < end; e += step) {
                    x[e] = (
                        log ? x[e] - top - std::log(sum) : std::exp(x[e] - top) / sum
                    );
                }
            });
            store(out, cards_, c, x);
        }
    }

    void HostDevice::softmax_backward(
        const Operand& g, const Operand& y, int dim, bool log, const Tensor& dx
    ) {
        count("softmax_backward");
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = y.local(c);
            std::vector<double> grad = read(g, c);
            const std::vector<double> made = read(y, c);
            lines(shape, dim, [&](int64_t first, int64_t step) {
                const int64_t end = first + shape[dim] * step;
                double sum = 0;
                for (int64_t e = first; e < end; e += step) {
                    sum += log ? grad[e] : grad[e] * made[e];
                }
                for (int64_t e = first; e < end; e += step) {
                    grad[e] = (
                        log
                            ? grad[e] - std::exp(made[e]) * sum
                            : made[e] * (grad[e] - sum)
                    );
                }
            });
            store(dx, cards_, c, grad);
        }
    }

    void HostDevice::normalize(
        const Operand& x_in,
        const Operand& weight,
        const Operand& bias,
        uint32_t dims,
        bool centred,
        double eps,
        const Operand& y,
        const Operand& mean,
        const Operand& rstd,
        nn::Tail tail,
        bool ones
    ) {
        count("normalize");
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = x_in.local(c);
            std::vector<double> x = read(x_in, c);
            const std::vector<double> w = read(weight, c), b = read(bias, c);
            const Dims stat = kept_strides(shape, dims);
            const size_t groups = kept_count(shape, dims);
            const double n = (
                static_cast<double>(x.size()) / std::max<size_t>(1, groups)
            );
            std::vector<double> m(groups, 0), v(groups, 0);
            if (centred) {
                each<1>(shape, {stat}, [&](int64_t e, auto at) {
                    m[at[0]] += x[e] / n;
                });
            }
            each<1>(shape, {stat}, [&](int64_t e, auto at) {
                const double d = x[e] - m[at[0]];
                v[at[0]] += d * d / n;
            });
            for (double& r : v) {
                r = 1 / std::sqrt(r + eps);
            }
            const Dims none = Dims::filled(shape.size(), 0);
            const Dims by = weight ? spread(weight.local(c), shape) : none;
            const Dims add = bias ? spread(bias.local(c), shape) : none;
            each<3>(shape, {stat, by, add}, [&](int64_t e, auto at) {
                x[e] = (
                    (x[e] - m[at[0]]) * v[at[0]] * (weight ? w[at[1]] + ones : 1) +
                    (bias ? b[at[2]] : 0)
                );
                x[e] = ended(tail, x[e]);
            });
            store(y, c, x);
            if (rstd) {
                store(rstd, c, v);
            }
            if (mean) {
                store(mean, c, m);
            }
        }
    }

    void HostDevice::statistics(
        const Operand& x_in, uint32_t dims, const Operand& mean, const Operand& var
    ) {
        count("statistics");
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = x_in.local(c);
            const std::vector<double> x = read(x_in, c);
            const Dims stat = kept_strides(shape, dims);
            const size_t groups = kept_count(shape, dims);
            const double n = (
                static_cast<double>(x.size()) / std::max<size_t>(1, groups)
            );
            std::vector<double> m(groups, 0), v(groups, 0);
            each<1>(shape, {stat}, [&](int64_t e, auto at) {
                m[at[0]] += x[e] / n;
            });
            each<1>(shape, {stat}, [&](int64_t e, auto at) {
                const double d = x[e] - m[at[0]];
                v[at[0]] += d * d / n;
            });
            store(mean, c, m);
            store(var, c, v);
        }
    }

    void HostDevice::normalize_backward(
        const Operand& grad,
        const Operand& x_in,
        const Operand& mean,
        const Operand& rstd,
        const Operand& weight,
        uint32_t dims,
        const Operand& dx,
        const Tensor& dweight,
        const Tensor& dbias
    ) {
        count("normalize_backward");
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = x_in.local(c);
            std::vector<double> x = read(x_in, c), g = read(grad, c);
            const std::vector<double> m = read(mean, c);
            const std::vector<double> r = read(rstd, c);
            const std::vector<double> w = read(weight, c);
            const Dims stat = kept_strides(shape, dims);
            // x becomes (x - mean) rstd.
            each<1>(shape, {stat}, [&](int64_t e, auto at) {
                x[e] = (x[e] - (mean ? m[at[0]] : 0)) * r[at[0]];
            });
            for (const Tensor* out : {&dweight, &dbias}) {
                if (*out) {
                    const Dims part = out->local(cards_, c);
                    std::vector<double> sum(part.count(), 0);
                    each<1>(shape, {spread(part, shape)}, [&](int64_t e, auto at) {
                        sum[at[0]] += out == &dweight ? g[e] * x[e] : g[e];
                    });
                    store(*out, cards_, c, sum);
                }
            }
            if (!dx) {
                continue;
            }
            if (weight) {
                each<1>(
                    shape, {spread(weight.local(c), shape)}, [&](int64_t e, auto at) {
                        g[e] *= w[at[0]];
                    }
                );
            }
            const double n = (
                static_cast<double>(x.size()) / std::max<size_t>(1, r.size())
            );
            std::vector<double> mg(r.size(), 0), mgx(r.size(), 0);
            each<1>(shape, {stat}, [&](int64_t e, auto at) {
                mg[at[0]] += mean ? g[e] / n : 0;
                mgx[at[0]] += g[e] * x[e] / n;
            });
            each<1>(shape, {stat}, [&](int64_t e, auto at) {
                g[e] = ((g[e] - mg[at[0]] - x[e] * mgx[at[0]]) * r[at[0]]);
            });
            store(dx, c, g);
        }
    }

    void HostDevice::scan(
        ScanOp op, const Operand& in, int dim, const Tensor& out, const Tensor& indices
    ) {
        count("scan");
        tell(Call::scan);
        const bool integer = !is_float(in.dtype());
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = in.local(c);
            std::vector<double> x = read(in, c), places(indices ? x.size() : 0);
            lines(shape, dim, [&](int64_t first, int64_t step) {
                int64_t best = 0;
                for (int64_t k = 1; k < shape[dim]; ++k) {
                    double& v = x[first + k * step];
                    const double last = x[first + (k - 1) * step];
                    if (op == ScanOp::sum) {
                        v = plus(last, v, integer);
                    } else if (op == ScanOp::prod) {
                        v = times(last, v, integer);
                    } else if (
                        v == last || beats(v, last, op == ScanOp::max) ||
                        (std::isnan(v) && std::isnan(last))
                    ) {
                        best = k;
                    } else {
                        v = last;
                    }
                    if (indices) {
                        places[first + k * step] = static_cast<double>(best);
                    }
                }
            });
            store(out, cards_, c, x);
            if (indices) {
                store(indices, cards_, c, places);
            }
        }
    }

    void HostDevice::sort(
        const Operand& in,
        int dim,
        bool descending,
        const Tensor& out,
        const Tensor& indices
    ) {
        count("sort");
        tell(Call::sort);
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = in.local(c);
            const std::vector<double> x = read(in, c);
            const Dims to = out.local(cards_, c);
            std::vector<double> values(to.count()), places(values.size());
            std::vector<int64_t> firsts;
            if (!values.empty()) {
                lines(to, dim, [&](int64_t first, int64_t) {
                    firsts.push_back(first);
                });
            }
            size_t line = 0;
            lines(
                values.empty() ? Dims::filled(shape.size(), 0) : shape,
                dim,
                [&](int64_t first, int64_t step) {
                    std::vector<int64_t> order(shape[dim]);
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(
                        order.begin(), order.end(), [&](int64_t a, int64_t b) {
                            const double p = x[first + a * step];
                            const double q = x[first + b * step];
                            const double less = descending ? q : p;
                            const double more = descending ? p : q;
                            return (
                                !std::isnan(less) && (std::isnan(more) || less < more)
                            );
                        }
                    );
                    const int64_t base = firsts[line++], by = to.strides()[dim];
                    for (int64_t k = 0; k < to[dim]; ++k) {
                        values[base + k * by] = x[first + order[k] * step];
                        places[base + k * by] = static_cast<double>(order[k]);
                    }
                }
            );
            store(out, cards_, c, values);
            store(indices, cards_, c, places);
        }
    }

    void HostDevice::search(
        const Operand& sorted,
        const Operand& in,
        bool right,
        bool hits,
        const Tensor& out
    ) {
        count("search");
        tell(Call::search);
        for (int c = 0; c < cards_; ++c) {
            const Dims line = sorted.local(c), shape = in.local(c);
            const std::vector<double> keys = read(sorted, c), x = read(in, c);
            std::vector<double> found(x.size());
            const int64_t n = line[line.size() - 1];
            const int64_t m = line.size() == 1 ? x.size() : shape[shape.size() - 1];
            const auto less = [](double a, double b) {
                return !std::isnan(a) && (std::isnan(b) || a < b);
            };
            for (size_t e = 0; e < x.size(); ++e) {
                const auto from = keys.begin() + static_cast<int64_t>(e) / m * n;
                const auto at = (
                    right ? std::upper_bound(from, from + n, x[e], less)
                          : std::lower_bound(from, from + n, x[e], less)
                );
                found[e] = (
                    hits ? at != from + n && *at == x[e]
                         : std::isnan(x[e]) ? n : at - from
                );
            }
            store(out, cards_, c, found);
        }
    }

    Tensor HostDevice::nonzero(const Operand& in) {
        count("nonzero");
        tell(Call::nonzero);
        const std::vector<double> x = read(in, 0);
        const int64_t n = std::count_if(x.begin(), x.end(), [](double v) {
            return v != 0;
        });
        const Dims steps = in.shape.strides();
        const int rank = in.shape.size();
        std::vector<int32_t> places;
        for (int64_t e = 0; e < static_cast<int64_t>(x.size()); ++e) {
            for (int i = 0; i < rank && x[e] != 0; ++i) {
                places.push_back(static_cast<int32_t>(e / steps[i] % in.shape[i]));
            }
        }
        const Tensor out = empty(DType::i32, {n, rank}, Placement::same());
        upload(places.data(), out);
        return out;
    }

    void HostDevice::nms(const Operand& boxes, double threshold, const Tensor& flags) {
        count("nms");
        tell(Call::nms);
        const std::vector<double> wide = read(boxes, 0);
        const std::vector<float> x(wide.begin(), wide.end());
        const int64_t n = boxes.shape[1];
        const float *x1 = x.data(), *y1 = x1 + n, *x2 = y1 + n, *y2 = x2 + n;
        const auto area = [&](int64_t i) -> float {
            const float across = x2[i] - x1[i], down = y2[i] - y1[i];
            return across * down;
        };
        std::vector<int32_t> stays(n, 1);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = i + 1; stays[i] && j < n; ++j) {
                const float across = std::min(x2[i], x2[j]) - std::max(x1[i], x1[j]);
                const float down = std::min(y2[i], y2[j]) - std::max(y1[i], y1[j]);
                const float inter = std::max(across, 0.0f) * std::max(down, 0.0f);
                const float both = area(i) + area(j);
                const float all = both - inter;
                stays[j] = stays[j] && !(inter / all > threshold);
            }
        }
        upload(stays.data(), flags);
    }

    void HostDevice::solve(
        const Operand& a, const Operand& b, bool upper, bool unit, const Tensor& out
    ) {
        count("solve");
        tell(Call::solve);
        const int rank = b.shape.size();
        for (int c = 0; c < cards_; ++c) {
            const Dims& shape = b.local(c);
            const int64_t n = shape[rank - 2], m = shape[rank - 1];
            const std::vector<double> A = read(a, c);
            std::vector<double> x = read(b, c);
            const Dims steps = spread(a.local(c), [&] {
                Dims all = shape;
                all[rank - 1] = n;
                return all;
            }());
            Dims systems = shape;
            systems[rank - 2] = systems[rank - 1] = n && m ? 1 : 0;
            each<2>(systems, {steps, shape.strides()}, [&](int64_t, auto at) {
                const double* const f = A.data() + at[0];
                double* const v = x.data() + at[1];
                for (int64_t turn = 0; turn < n; ++turn) {
                    const int64_t i = upper ? n - 1 - turn : turn;
                    for (int64_t j = 0; j < m; ++j) {
                        double& to = v[i * m + j];
                        for (int64_t k = upper ? i + 1 : 0; k < (upper ? n : i); ++k) {
                            to -= f[i * n + k] * v[k * m + j];
                        }
                        to = unit ? to : to / f[i * n + i];
                    }
                }
            });
            store(out, cards_, c, x);
        }
    }

}  // namespace knn::host
