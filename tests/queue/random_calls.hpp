// Random calls of a Device on the cards against the host reference, bit for bit: the
// exchanges, and the moves over views (what the bridge gives a device).
#pragma once

#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bridge/bridge.hpp"
#include "bridge/device.hpp"

namespace knn {

    class Dice {
    public:
        explicit Dice(uint64_t seed) : dice_(seed) {
        }

        int64_t operator()(int64_t least, int64_t most) {
            return least + static_cast<int64_t>(dice_() % (most - least + 1));
        }

        uint64_t bits() {
            return dice_();
        }

    private:
        std::mt19937_64 dice_;
    };

    inline int64_t seen_bytes(DType t) {
        return t == DType::bf16 ? 2 : t == DType::u8 ? 1 : 4;
    }

    // How two results differ on a card, or its call's failure; empty: they do not.
    inline std::string differs(
        Device& device, const Tensor& out, Device& host, const Tensor& reference
    ) {
        const int64_t count = out.count(), width = seen_bytes(out.dtype);
        const bool block = out.dtype == DType::bfp8 || out.dtype == DType::bfp4;
        for (int c = 0; c < device.cards(); ++c) {
            std::vector<uint8_t> got(count * width + 1), right(count * width + 1);
            Tensor seen = out, expected = reference;
            if (out.placement == Placement::same()) {  // each card's own copy
                seen.placement = expected.placement = Placement::one(c);
            }
            device.download(seen, got.data());
            host.download(expected, right.data());
            for (int64_t e = 0; block && e < count; ++e) {
                float v;  // a block float has no -0, the reference keeps one
                std::memcpy(&v, &right[e * 4], 4);
                v += 0.0f;
                std::memcpy(&right[e * 4], &v, 4);
            }
            const std::string* failed = out.storage->failure();
            if (got != right || failed) {
                int64_t e = 0, off = 0;
                for (int64_t at = count; at-- > 0;) {
                    if (std::memcmp(&got[at * width], &right[at * width], width)) {
                        e = at;
                        ++off;
                    }
                }
                return (
                    "differs on card " + std::to_string(c) + " in " +
                    std::to_string(off) + " elements from " + std::to_string(e) +
                    (failed ? ": " + *failed : "")
                );
            }
        }
        return {};
    }

    // Random exchanges between every pair of placements: what differs, or empty.
    // Block floats and partial values need the device's map.
    inline std::string exchanges(
        Device& device, uint64_t seed, int count, bool blocks, bool partial
    ) {
        const int n = device.cards();
        const auto host = host_device(n, int64_t(1) << 40);
        Dice pick(seed);
        for (int turn = 0; turn < count; ++turn) {
            constexpr DType types[] = {
                DType::bf16,
                DType::fp32,
                DType::i32,
                DType::u8,
                DType::bfp8,
                DType::bfp4
            };
            const DType dtype = types[pick(0, blocks ? 5 : 3)];
            const bool block = dtype == DType::bfp8 || dtype == DType::bfp4;
            Dims shape;
            const int rank = static_cast<int>(pick(block ? 2 : 0, 4));
            for (int d = 0; d < rank; ++d) {
                const int64_t size = pick(1, d + 2 < rank ? 5 : 150);
                shape.push_back(pick(0, 2) ? size : (size + 31) / 32 * 32 * n);
            }
            while (shape.count() > 1 << 18) {
                int64_t& largest = shape[static_cast<int>(pick(0, rank - 1))];
                largest = (largest + 1) / 2;
            }
            const auto placement = [&](bool terms) {
                const int64_t kind = pick(0, terms ? 3 : 2);
                if (kind == 1) {
                    return Placement::one(static_cast<int>(pick(0, n - 1)));
                }
                // a block float's rows are cut nowhere: they share exponents
                if (kind == 2 && rank > (block ? 1 : 0)) {
                    return Placement::split(pick(0, rank - 1 - block));
                }
                const auto how = static_cast<Placement::Combine>(pick(0, 2));
                return kind == 3 ? Placement::partial(how) : Placement::same();
            };
            const Placement from = placement(partial && dtype == DType::fp32);
            const Placement to = placement(false);
            const DType result = (
                from.kind == Placement::kPartial && pick(0, 1) ? DType::bf16 : dtype
            );
            const int64_t width = (
                dtype == DType::bf16     ? 2 : dtype == DType::u8 ? 1 : 4
            );
            const int64_t bytes = std::max<int64_t>(shape.count() * width, 1);
            const Tensor a = device.empty(dtype, shape, from);
            const Tensor b = host->empty(dtype, shape, from);
            // each card's own values in what each card holds: seen at `one`
            for (int c = 0; c < n; ++c) {
                std::vector<uint8_t> data(bytes);
                for (int64_t e = 0; e < shape.count(); ++e) {
                    if (block || dtype == DType::fp32) {
                        const auto v = static_cast<float>(pick(-100, 100));
                        std::memcpy(&data[e * width], &v, 4);
                    } else {
                        const uint64_t v = pick.bits() & 0x3FFF;
                        std::memcpy(&data[e * width], &v, width);
                    }
                }
                Tensor term = a, reference = b;
                if (from.kind == Placement::kPartial) {
                    term.placement = reference.placement = Placement::one(c);
                }
                device.upload(data.data(), term);
                host->upload(data.data(), reference);
            }
            const Tensor out = device.empty(result, shape, to);
            const Tensor reference = host->empty(result, shape, to);
            device.exchange({&a, 1}, {&out, 1});
            host->exchange({&b, 1}, {&reference, 1});
            const std::string wrong = differs(device, out, *host, reference);
            if (!wrong.empty()) {
                return (
                    "exchange " + std::to_string(turn) + " of seed " +
                    std::to_string(seed) + ": " + name(dtype) + shape.str() + " " +
                    from.str() + " -> " + name(result) + " " + to.str() + " " + wrong
                );
            }
        }
        return {};
    }

    // Many terms combined at once, more than one command lists: what differs, or empty.
    inline std::string combines(Device& device, uint64_t seed, int count) {
        const int n = device.cards();
        const auto host = host_device(n, int64_t(1) << 40);
        Dice pick(seed);
        const DType result = pick(0, 1) ? DType::bf16 : DType::fp32;
        std::vector<Tensor> terms, sums, references;
        for (int k = 0; k < count; ++k) {
            Dims shape;
            for (int d = static_cast<int>(pick(0, 3)); d > 0; --d) {
                shape.push_back(pick(1, d > 2 ? 3 : 100));
            }
            if (k == count / 2) {  // one that is added up where it lies
                shape = {pick(700, 900), pick(800, 1000)};
            }
            terms.push_back(device.empty(DType::fp32, shape, Placement::partial()));
            const Tensor term = (host->empty(DType::fp32, shape, Placement::partial()));
            for (int c = 0; c < n; ++c) {
                std::vector<float> data(shape.count());
                for (float& v : data) {
                    v = static_cast<float>(pick(-100, 100));
                }
                Tensor here = terms.back(), there = term;
                here.placement = there.placement = Placement::one(c);
                device.upload(data.data(), here);
                host->upload(data.data(), there);
            }
            sums.push_back(device.empty(result, shape, Placement::same()));
            references.push_back(host->empty(result, shape, Placement::same()));
            host->exchange({&term, 1}, {&references.back(), 1});
        }
        device.combine(terms, sums);
        for (int k = 0; k < count; ++k) {
            const std::string wrong = differs(device, sums[k], *host, references[k]);
            if (!wrong.empty()) {
                return "sum " + std::to_string(k) + sums[k].shape.str() + " " + wrong;
            }
        }
        return {};
    }

    // A tensor of random bits on both devices, and a view of it on every card made by
    // the same steps, none of them along the dim that is split.
    struct Seen {
        Tensor here, there;
        Dims shape;
        std::vector<View> views;
        int split = -1;

        Operand operand(const Tensor& base) const {
            Operand o;
            o.base = base;
            o.shape = shape;
            o.placement = split < 0 ? Placement::same() : Placement::split(split);
            o.views = views;
            return o;
        }
    };

    class Moves {
    public:
        Moves(Device& device, uint64_t seed) :
            device_(device),
            host_(host_device(device.cards(), int64_t(1) << 40)),
            dice_(seed),
            bits_(seed + 1),
            seed_(seed) {
        }

        // Each call three times, of other values in other memory: the last by the plan
        // kept of the second.
        std::string run(int count) {
            for (int turn = 0; turn < count; ++turn) {
                held_.clear();
                for (int time = 0; time < 3; ++time) {
                    dice_ = Dice(seed_ * 1000003 + turn);
                    const std::string wrong = one();
                    if (!wrong.empty()) {
                        return (
                            "call " + std::to_string(turn) + ", time " +
                            std::to_string(time) + ": " + wrong
                        );
                    }
                }
            }
            held_.clear();
            for (const auto& [what, n] : device_.counts()) {
                if (what == "kept_plans" && n >= count) {
                    return {};
                }
            }
            return "calls that came again did not go by a kept plan";
        }

    private:
        static constexpr int64_t kMostElements = 1 << 16;

        Seen fresh(DType dtype, const Dims& shape, int split, int64_t below = 0) {
            Seen s;
            s.shape = shape;
            s.split = split;
            const Placement at = (
                split < 0 ? Placement::same() : Placement::split(split)
            );
            s.here = device_.empty(dtype, shape, at);
            s.there = host_->empty(dtype, shape, at);
            const int64_t width = seen_bytes(dtype);
            std::vector<uint8_t> data(shape.count() * width + 1);
            for (int64_t e = 0; e < shape.count(); ++e) {
                const uint64_t v = below ? bits_(0, below - 1) : bits_.bits();
                std::memcpy(&data[e * width], &v, width);
            }
            device_.upload(data.data(), s.here);
            host_->upload(data.data(), s.there);
            for (int c = 0; c < device_.cards(); ++c) {
                s.views.push_back(View::whole(s.here.local(device_.cards(), c)));
            }
            return s;
        }

        Seen random(DType dtype, bool expand) {
            Dims shape;
            const int rank = static_cast<int>(dice_(0, 5));
            for (int d = 0; d < rank; ++d) {
                const int64_t size = dice_(1, d + 2 < rank ? 4 : 90);
                shape.push_back(dice_(0, 3) ? size : (size + 31) / 32 * 32);
            }
            while (shape.count() > kMostElements) {
                const auto at = std::max_element(shape.begin(), shape.end());
                int64_t& largest = shape[static_cast<int>(at - shape.begin())];
                largest = (largest + 1) / 2;
            }
            const bool cut = rank > 0 && device_.cards() > 1 && dice_(0, 1);
            Seen s = (
                fresh(dtype, shape, cut ? static_cast<int>(dice_(0, rank - 1)) : -1)
            );
            for (int64_t steps = dice_(0, 4); steps > 0 && rank > 0; --steps) {
                const int last = s.shape.size() - 1;
                const int d = static_cast<int>(dice_(0, last));
                if (const int64_t kind = dice_(0, 2); kind == 0) {  // two dims swapped
                    swap(s, d, static_cast<int>(dice_(0, last)));
                } else if (kind == 1 && d != s.split) {
                    slice(s, d);
                } else if (
                    kind == 2 && expand && last < 5 && s.shape.count() <= kMostElements
                ) {
                    const int64_t size = dice_(1, 3);
                    s.shape.insert(d, size);
                    s.split += s.split >= d;
                    for (View& view : s.views) {
                        view.sizes.insert(d, size);
                        view.strides.insert(d, 0);
                    }
                }
            }
            return s;
        }

        static void swap(Seen& s, int a, int b) {
            const auto turn = [&](Dims& dims) {
                const int64_t v = dims[a];
                dims[a] = dims[b];
                dims[b] = v;
            };
            turn(s.shape);
            for (View& view : s.views) {
                turn(view.sizes);
                turn(view.strides);
            }
            s.split = s.split == a ? b : s.split == b ? a : s.split;
        }

        void slice(Seen& s, int d) {
            const int64_t step = dice_(1, 3), start = dice_(0, s.shape[d] - 1);
            const int64_t most = (s.shape[d] - start + step - 1) / step;
            const int64_t size = dice_(1, most);
            const bool back = dice_(0, 2) == 0;
            s.shape[d] = size;
            for (View& view : s.views) {
                if (view.sizes.count() == 0) {  // a card with nothing keeps nothing
                    view.sizes[d] = size;
                    continue;
                }
                const int64_t first = start + (back ? (size - 1) * step : 0);
                view.offset += first * view.strides[d];
                view.strides[d] *= back ? -step : step;
                view.sizes[d] = size;
            }
        }

        std::string one() {
            constexpr DType types[] = {DType::bf16, DType::fp32, DType::i32, DType::u8};
            const DType dtype = types[dice_(0, 3)];
            const int64_t kind = dice_(0, 3);
            Seen in = random(dtype, kind != 1);
            const Placement at = (
                in.split < 0 ? Placement::same() : Placement::split(in.split)
            );
            const int rank = in.shape.size();
            const int free = in.split == 0 ? 1 : 0;  // a dim that is not split
            std::string what;
            Tensor out, reference;
            if (kind == 1) {  // write through the view
                const Seen value = fresh(dtype, in.shape, in.split);
                out = in.here;
                reference = in.there;
                const Operand from(value.here, device_.cards());
                const Operand right(value.there, device_.cards());
                device_.write(WriteOp::put, in.operand(in.here), from);
                host_->write(WriteOp::put, in.operand(in.there), right);
                what = "write";
            } else if (kind == 2 && rank > free) {
                std::vector<Seen> parts{in};
                Dims shape = in.shape;
                for (int64_t more = dice_(0, 3); more > 0; --more) {
                    Dims other = in.shape;
                    other[free] = dice_(1, 2 * in.shape[free] + 1);
                    parts.push_back(fresh(dtype, other, in.split));
                    shape[free] += other[free];
                }
                std::vector<Operand> here, there;
                for (const Seen& part : parts) {
                    here.push_back(part.operand(part.here));
                    there.push_back(part.operand(part.there));
                }
                out = device_.empty(dtype, shape, at);
                reference = host_->empty(dtype, shape, at);
                device_.concat(here, free, Operand(out, device_.cards()));
                host_->concat(there, free, Operand(reference, device_.cards()));
                what = "concat";
            } else if (kind == 3 && rank > free) {
                Dims shape = in.shape;
                shape[free] = dice_(1, 2 * in.shape[free] + 1);
                const Seen index = fresh(DType::i32, shape, in.split, in.shape[free]);
                out = device_.empty(dtype, shape, at);
                reference = host_->empty(dtype, shape, at);
                device_.gather(
                    in.operand(in.here), index.operand(index.here), free, out
                );
                host_->gather(
                    in.operand(in.there), index.operand(index.there), free, reference
                );
                what = "gather";
            } else {
                out = device_.empty(dtype, in.shape, at);
                reference = host_->empty(dtype, in.shape, at);
                device_.move(in.operand(in.here), out);
                host_->move(in.operand(in.there), reference);
                what = "move";
            }
            held_.push_back(out);
            const std::string wrong = differs(device_, out, *host_, reference);
            return (
                wrong.empty()
                    ? wrong
                    : what + " of " + name(dtype) + in.here.shape.str() + " seen as " +
                        in.shape.str() + " split " + std::to_string(in.split) + " " +
                        wrong
            );
        }

        Device& device_;
        std::unique_ptr<Device> host_;
        Dice dice_, bits_;  // of the calls, of the values
        uint64_t seed_;
        std::vector<Tensor> held_;  // so that no two of a turn lie in the same place
    };

}  // namespace knn
