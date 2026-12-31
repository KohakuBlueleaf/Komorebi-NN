#include "bridge/card/pages.hpp"
#include "bridge/host/host.hpp"

namespace knn {

    std::unique_ptr<Device> host_device(
        int cards, int64_t bytes, std::function<void()> card_raises
    ) {
        return std::make_unique<host::HostDevice>(cards, bytes, std::move(card_raises));
    }

}  // namespace knn

namespace knn::host {
    namespace {

        // `v` rounded to a block float: 16 values in a row share the largest exponent.
        // Those without one of their own (under 2^-126) are 0.
        void quantize(float* v, int64_t count, int bits) {
            float top = 0;
            for (int64_t e = 0; e < count; ++e) {
                v[e] = std::fpclassify(v[e]) == FP_SUBNORMAL ? 0 : v[e];
                top = std::max(top, std::abs(v[e]));
            }
            if (top == 0) {
                return;
            }
            const float unit = std::ldexp(1.0f, std::ilogb(top) - (bits - 1));
            const float most = static_cast<float>((1 << bits) - 1);
            for (int64_t e = 0; e < count; ++e) {
                const float m = std::nearbyint(v[e] / unit);
                v[e] = std::clamp(m, -most, most) * unit;
            }
        }

        // Rows of the last dim of `part` made representable, when it is a block float.
        void settle(const Part& part) {
            if (!is_block_float(part.dtype)) {
                return;
            }
            const int64_t row = part.shape.empty() ? 1 : part.shape.back();
            auto* v = reinterpret_cast<float*>(part.data);
            for (int64_t e = 0; e < part.shape.count(); e += row) {
                for (int64_t k = 0; k < row; k += 16) {
                    quantize(
                        v + e + k,
                        std::min<int64_t>(16, row - k),
                        part.dtype == DType::bfp8 ? 7 : 3
                    );
                }
            }
        }

    }  // namespace

    HostStorage::~HostStorage() {
        std::lock_guard<std::mutex> hold(device->lock_);
        for (size_t c = 0; c < counted.size(); ++c) {
            device->used_[c] -= counted[c];
        }
    }

    Tensor HostDevice::empty(
        DType dtype, const Dims& shape, Placement placement, bool rows
    ) {
        // Kept by element, but told to lie as on a card: the bridge goes by that, and
        // its calls and crossings are then those of the cards.
        const Layout layout = rows ? Layout::row : layout_on_cards(dtype, shape);
        Tensor t{dtype, layout, placement, shape, nullptr};
        std::vector<int64_t> bytes;
        {
            std::lock_guard<std::mutex> hold(lock_);
            for (int c = 0; c < cards_; ++c) {
                const int64_t pages = (
                    (t.local(cards_, c).count() + kPageElements - 1) / kPageElements
                );
                bytes.push_back(pages * bytes_of(dtype, kPageElements));
                if (used_[c] + bytes[c] > memory_.total) {
                    throw OutOfMemory(
                        "out of memory on card " + std::to_string(c) + ": " +
                        std::to_string(bytes[c]) + " bytes asked for " + name(dtype) +
                        " " + shape.str() + ", " +
                        std::to_string(memory_.total - used_[c]) + " free of " +
                        std::to_string(memory_.total)
                    );
                }
            }
            for (int c = 0; c < cards_; ++c) {
                used_[c] += bytes[c];
                memory_.peak = std::max(memory_.peak, used_[c]);
            }
        }
        auto storage = std::make_shared<HostStorage>();
        storage->device = this;
        storage->counted = std::move(bytes);
        for (int c = 0; c < cards_; ++c) {
            // Never null, so that a part with no elements is still a part.
            storage->parts.emplace_back(t.local(cards_, c).count() * width(dtype) + 1);
        }
        t.storage = std::move(storage);
        return t;
    }

    Tensor HostDevice::empty_sum(const Tensor& terms, DType dtype) {
        const bool rows = terms.layout == Layout::row;
        return empty(dtype, terms.shape, Placement::same(), rows);
    }

    void HostDevice::upload(const void* data, const Tensor& out) {
        const Dims steps = out.shape.strides();
        const int64_t w = width(out.dtype);
        const char* from = static_cast<const char*>(data);
        for (int c = 0; c < cards_; ++c) {
            const Part part(out, cards_, c);
            const Dims start = out.start(cards_, c);
            int64_t first = 0;
            for (int i = 0; i < start.size(); ++i) {
                first += start[i] * steps[i];
            }
            each<1>(part.shape, {steps}, [&](int64_t e, auto at) {
                std::memcpy(part.data + e * w, from + (first + at[0]) * w, w);
            });
            settle(part);
        }
    }

    void HostDevice::download(const Tensor& in, void* data) {
        const Dims steps = in.shape.strides();
        const int64_t w = width(in.dtype);
        char* to = static_cast<char*>(data);
        for (int c = 0; c < cards_; ++c) {
            const Part part(in, cards_, c);
            const Dims start = in.start(cards_, c);
            int64_t first = 0;
            for (int i = 0; i < start.size(); ++i) {
                first += start[i] * steps[i];
            }
            each<1>(part.shape, {steps}, [&](int64_t e, auto at) {
                std::memcpy(to + (first + at[0]) * w, part.data + e * w, w);
            });
            if (in.placement == Placement::same()) {
                return;
            }
        }
    }

    void HostDevice::recode(const Tensor& in, const Tensor& out) {
        count("recode");
        for (int c = 0; c < cards_; ++c) {
            const Part from(in, cards_, c), to(out, cards_, c);
            for (int64_t e = 0; e < from.shape.count(); ++e) {
                to.put_f(e, from.f(e));
            }
            settle(to);
        }
    }

    void HostDevice::exchange(std::span<const Tensor> in, std::span<const Tensor> out) {
        require_same_shape(in, out);
        for (size_t k = 0; k < in.size(); ++k) {
            exchange_one(in[k], out[k]);
        }
    }

    void HostDevice::combine(
        std::span<const Tensor> terms, std::span<const Tensor> sums
    ) {
        require_same_pages(terms, sums, cards_);
        exchange(terms, sums);
    }

    void HostDevice::exchange_one(const Tensor& in, const Tensor& out) {
        count("exchange");
        const int64_t count = in.count();
        std::vector<char> whole(count * 4);
        if (in.placement.kind != Placement::kPartial) {
            download(in, whole.data());
            upload(whole.data(), out);
            return;
        }
        std::vector<double> total(count);
        for (int c = 0; c < cards_; ++c) {
            const Part term(in, cards_, c);
            for (int64_t e = 0; e < count; ++e) {
                const double v = term.get(e);
                const auto how = in.placement.combine;
                double& t = total[e];
                if (c == 0) {
                    t = v;
                } else if (how == Placement::kSum) {
                    t += v;
                } else if (std::isnan(v) || (how == Placement::kMax ? v > t : v < t)) {
                    t = v;
                }
            }
        }
        Part rounded;
        rounded.data = whole.data();
        rounded.dtype = out.dtype;
        for (int64_t e = 0; e < count; ++e) {
            rounded.put(e, total[e]);
        }
        upload(whole.data(), out);
    }

    Memory HostDevice::memory() {
        std::lock_guard<std::mutex> hold(lock_);
        Memory m = memory_;
        m.allocated = *std::max_element(used_.begin(), used_.end());
        return m;
    }

    void HostDevice::reset_peak() {
        std::lock_guard<std::mutex> hold(lock_);
        memory_.peak = *std::max_element(used_.begin(), used_.end());
    }

    Tensor HostDevice::relabel(
        const Tensor& in, const Dims& shape, Placement placement
    ) {
        return relabeled_on_cards(in, shape, placement, cards_);
    }

    std::vector<double> read(const Operand& o, int card) {
        if (!o) {
            return {};
        }
        const Part part(o, card);
        std::vector<double> v(part.shape.count());
        each<1>(part.shape, {part.strides}, [&](int64_t e, auto at) {
            v[e] = part.get(part.first + at[0]);
        });
        return v;
    }

    void store(const Tensor& t, int cards, int card, const std::vector<double>& v) {
        const Part part(t, cards, card);
        for (size_t e = 0; e < v.size(); ++e) {
            part.put(static_cast<int64_t>(e), v[e]);
        }
    }

    void store(const Operand& o, int card, const std::vector<double>& v) {
        const Part part(o, card);
        each<1>(part.shape, {part.strides}, [&](int64_t e, auto at) {
            part.put(part.first + at[0], v[e]);
        });
    }

    void HostDevice::move(const Operand& in, const Tensor& out) {
        count("move");
        const int64_t w = width(in.dtype());
        for (int c = 0; c < cards_; ++c) {
            const Part from(in, c), to(out, cards_, c);
            each<1>(from.shape, {from.strides}, [&](int64_t e, auto at) {
                std::memcpy(to.data + e * w, from.data + (from.first + at[0]) * w, w);
            });
            settle(to);
        }
    }

    void HostDevice::write(WriteOp op, const Operand& target, const Operand& value) {
        count("write");
        const int64_t w = width(target.dtype());
        for (int c = 0; c < cards_; ++c) {
            const Part to(target, c), from(value, c);
            if (op == WriteOp::put) {
                each<2>(to.shape, {to.strides, from.strides}, [&](int64_t, auto at) {
                    std::memcpy(
                        to.data + (to.first + at[0]) * w,
                        from.data + (from.first + at[1]) * w,
                        w
                    );
                });
                continue;
            }
            std::map<int64_t, double> sums;
            const bool integer = !is_float(target.dtype());
            each<2>(to.shape, {to.strides, from.strides}, [&](int64_t, auto at) {
                const int64_t place = to.first + at[0];
                double& sum = sums.try_emplace(place, to.get(place)).first->second;
                sum = plus(sum, from.get(from.first + at[1]), integer);
            });
            for (const auto& [place, sum] : sums) {
                to.put(place, sum);
            }
        }
    }

    void HostDevice::concat(Operands inputs, int dim, const Operand& out) {
        count("concat");
        const int64_t w = width(out.dtype());
        for (int c = 0; c < cards_; ++c) {
            const Part to(out, c);
            int64_t first = to.first;
            for (const Operand& in : inputs) {
                const Part from(in, c);
                each<2>(from.shape, {to.strides, from.strides}, [&](int64_t, auto at) {
                    std::memcpy(
                        to.data + (first + at[0]) * w,
                        from.data + (from.first + at[1]) * w,
                        w
                    );
                });
                first += from.shape[dim] * to.strides[dim];
            }
        }
    }

    void HostDevice::pad(
        const Operand& in, const Dims& before, double value, const Tensor& out
    ) {
        count("pad");
        const int64_t w = width(out.dtype);
        for (int c = 0; c < cards_; ++c) {
            const Part to(out, cards_, c), from(in, c);
            each<1>(to.shape, {to.strides}, [&](int64_t, auto at) {
                to.put(to.first + at[0], value);
            });
            int64_t first = to.first;
            for (int d = 0; d < before.size(); ++d) {
                first += before[d] * to.strides[d];
            }
            each<2>(from.shape, {to.strides, from.strides}, [&](int64_t, auto at) {
                std::memcpy(
                    to.data + (first + at[0]) * w,
                    from.data + (from.first + at[1]) * w,
                    w
                );
            });
        }
    }

    namespace {

        int64_t checked(double index, int64_t n) {
            if (index < 0 || index >= static_cast<double>(n)) {
                throw Error(outside(static_cast<int64_t>(index), n));
            }
            return static_cast<int64_t>(index);
        }

    }  // namespace

    void HostDevice::gather(
        const Operand& in, const Operand& index, int dim, const Tensor& out
    ) {
        count("gather");
        const int64_t w = width(out.dtype);
        for (int c = 0; c < cards_; ++c) {
            const Part from(in, c), by(index, c), to(out, cards_, c);
            Dims across = from.strides;
            across[dim] = 0;
            const Dims steps = spread(by.shape, to.shape, by.strides);
            each<2>(to.shape, {across, steps}, [&](int64_t e, auto at) {
                const int64_t i = checked(by.i(by.first + at[1]), from.shape[dim]);
                const int64_t place = from.first + at[0] + i * from.strides[dim];
                std::memcpy(to.data + e * w, from.data + place * w, w);
            });
        }
    }

    void HostDevice::scatter(
        ScatterOp op,
        const Tensor& target,
        const Operand& index,
        const Operand& source,
        int dim
    ) {
        count("scatter");
        const bool integer = !is_float(target.dtype);
        // All indices are checked before anything is written.
        for (int c = 0; c < cards_; ++c) {
            if (index.local(c).count()) {
                for (double i : read(index, c)) {
                    checked(i, target.shape[dim]);
                }
            }
        }
        for (int c = 0; c < cards_; ++c) {
            const Part to(target, cards_, c), by(index, c), from(source, c);
            Dims across = to.strides;
            across[dim] = 0;
            const Dims steps = spread(by.shape, from.shape, by.strides);
            std::vector<double> held(to.shape.count());
            std::vector<bool> touched(held.size());
            each<3>(from.shape, {across, steps, from.strides}, [&](int64_t, auto at) {
                const int64_t place = at[0] + by.i(by.first + at[1]) * to.strides[dim];
                const double v = from.get(from.first + at[2]);
                double& h = held[place];
                if (!touched[place]) {
                    touched[place] = true;
                    h = to.get(place);
                }
                switch (op) {
                    case ScatterOp::put:
                        h = v;
                        break;
                    case ScatterOp::add:
                        h = plus(h, v, integer);
                        break;
                    case ScatterOp::mul:
                        h = times(h, v, integer);
                        break;
                    case ScatterOp::max:
                        h = std::isnan(v) || v > h ? v : h;
                        break;
                    case ScatterOp::min:
                        h = std::isnan(v) || v < h ? v : h;
                        break;
                }
            });
            for (size_t e = 0; e < held.size(); ++e) {
                if (touched[e]) {
                    to.put(static_cast<int64_t>(e), held[e]);
                }
            }
        }
    }

    // ---- counts and rates ----

    Rates HostDevice::rates() const {
        return {3e11, 2e12, 5e10, 1e-5};
    }

    void HostDevice::count(const char* what, int64_t n) {
        std::lock_guard<std::mutex> hold(lock_);
        counts_[what] += n;
    }

    void HostDevice::multiplied(int card, int64_t n) {
        count(("multiplies.card" + std::to_string(card)).c_str(), n);
    }

    std::vector<Timed> HostDevice::time(bool) {
        throw Error("the host device runs no card: there are no times to take");
    }

    void HostDevice::poison(std::optional<uint32_t>, std::optional<int64_t>) {
        throw Error("the host device has no cores whose memory could be filled");
    }

    std::vector<std::pair<std::string, int64_t>> HostDevice::counts() const {
        std::lock_guard<std::mutex> hold(lock_);
        return {counts_.begin(), counts_.end()};
    }

}  // namespace knn::host
