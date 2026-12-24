// A Device with the queue's memory, transfers and exchanges, whose move, write and map
// run on the host reference: for testing the exchanges apart from the kernels.
#pragma once

#include <memory>
#include <vector>

#include "bridge/card/memory.hpp"
#include "bridge/card/pages.hpp"
#include "bridge/host/host.hpp"

namespace knn {

    class ThroughHost : public CardMemory {
    public:
        ThroughHost(std::shared_ptr<Queue> queue, uint32_t exchange) :
            CardMemory(std::move(queue), exchange),
            host_(host_device(cards(), int64_t(1) << 40)) {
        }

        Rates rates() const override {
            return host_->rates();
        }

        bool takes(Call, int, const Operand&) const override {
            return true;
        }

        void move(const Operand& in, const Tensor& out) override {
            Round r(*this);
            host_->move(r.in(in), r.out(out));
        }

        void write(WriteOp op, const Operand& to, const Operand& value) override {
            Round r(*this);
            host_->write(op, r.in_place(to), r.in(value));
        }

        void map(const Program& program, Operands inputs, Operands outputs) override {
            Round r(*this);
            std::vector<Operand> from, to;
            for (const Operand& in : inputs) {
                from.push_back(r.in(in));
            }
            for (const Operand& out : outputs) {
                to.push_back(r.in_place(out));
            }
            host_->map(program, from, to);
        }

        void reduce(
            ReduceOp, const Operand&, uint32_t, double, const Tensor&
        ) override {
            missing();
        }

        void softmax(const Operand&, int, bool, const Tensor&) override {
            missing();
        }

        void normalize(
            const Operand&,
            const Operand&,
            const Operand&,
            uint32_t,
            double,
            const Tensor&,
            const Tensor&,
            const Tensor&
        ) override {
            missing();
        }

        void normalize_backward(
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            uint32_t,
            double,
            const Tensor&,
            const Tensor&,
            const Tensor&
        ) override {
            missing();
        }

        void matmul(
            const Operand&, const Operand&, const Operand&, const Tensor&
        ) override {
            missing();
        }

        void conv(
            const Operand&, const Operand&, const Operand&, const Window&, const Tensor&
        ) override {
            missing();
        }

        void conv_input_grad(
            const Operand&, const Operand&, const Window&, const Tensor&
        ) override {
            missing();
        }

        void conv_weight_grad(
            const Operand&, const Operand&, const Window&, const Tensor&
        ) override {
            missing();
        }

        void attention(
            const Operand&,
            const Operand&,
            const Operand&,
            const Attention&,
            const Tensor&,
            const Tensor&
        ) override {
            missing();
        }

        void attention_backward(
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Attention&,
            const Tensor&,
            const Tensor&,
            const Tensor&
        ) override {
            missing();
        }

        void max_pool(
            const Operand&, const Dims&, const Window&, const Tensor&, const Tensor&
        ) override {
            missing();
        }

        void concat(Operands, int, const Tensor&) override {
            missing();
        }

        void gather(const Operand&, const Operand&, int, const Tensor&) override {
            missing();
        }

        void scatter(
            ScatterOp, const Tensor&, const Operand&, const Operand&, int
        ) override {
            missing();
        }

        void scan(ScanOp, const Operand&, int, const Tensor&, const Tensor&) override {
            missing();
        }

        void sort(const Operand&, int, bool, const Tensor&, const Tensor&) override {
            missing();
        }

        Tensor nonzero(const Operand&) override {
            missing();
            return {};
        }

        void random(RandomKind, uint64_t, uint64_t, const Tensor&) override {
            missing();
        }

    private:
        static void missing() {
            throw Error("only move, write and map run through the host");
        }

        // One call's tensors on the host; its results go back when it ends.
        class Round {
        public:
            explicit Round(ThroughHost& device) : device_(device) {
            }

            ~Round() {
                for (const auto& [here, there] : results_) {
                    device_.cross(there, here, false);
                }
            }

            Operand in(const Operand& there) {
                Operand here = there;
                here.base = out(there.base, false);
                device_.cross(there.base, here.base, true);
                return here;
            }

            Operand in_place(const Operand& there) {
                Operand here = in(there);
                results_.push_back({here.base, there.base});
                return here;
            }

            Tensor out(const Tensor& there, bool result = true) {
                const Tensor here = (
                    device_.host_->empty(there.dtype, there.shape, there.placement)
                );
                if (result) {
                    results_.push_back({here, there});
                }
                return here;
            }

        private:
            ThroughHost& device_;
            std::vector<std::pair<Tensor, Tensor>> results_;
        };

        // Every card's part of `there`, a tensor on the cards, to `here` or back.
        void cross(const Tensor& there, const Tensor& here, bool to_host) {
            for (int c = 0; c < cards(); ++c) {
                Tensor part = there;
                part.shape = there.local(cards(), c);
                part.placement = Placement::same();
                const Pages pages(part, 1, 0);
                auto* data = (
                    reinterpret_cast<uint8_t*>(host::Part(here, cards(), c).data)
                );
                if (to_host) {
                    queue_->push(
                        there,
                        c,
                        pages.count(),
                        [&](const uint8_t* from, uint64_t first, uint64_t count) {
                            pages.read(from, first, count, data);
                        }
                    );
                } else {
                    queue_->pull(
                        there,
                        c,
                        pages.count(),
                        [&](uint8_t* to, uint64_t first, uint64_t count) {
                            pages.fill(to, first, count, data);
                        }
                    );
                }
            }
        }

        std::unique_ptr<Device> host_;
    };

    // Random exchanges, every pair of placements, dtypes, layouts, ranks and sizes with
    // and without whole pages, against the host reference: what differs, or empty.
    inline std::string exchanges(Device& device, uint64_t seed, int count) {
        const int n = device.cards();
        const auto host = host_device(n, int64_t(1) << 40);
        std::mt19937_64 dice(seed);
        const auto pick = [&](int64_t least, int64_t most) {
            return least + static_cast<int64_t>(dice() % (most - least + 1));
        };
        for (int turn = 0; turn < count; ++turn) {
            constexpr DType types[] = {
                DType::bf16,
                DType::fp32,
                DType::i32,
                DType::u8,
                DType::bfp8,
                DType::bfp4
            };
            const DType dtype = types[pick(0, 5)];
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
            const auto placement = [&](bool partial) {
                const int64_t kind = pick(0, partial ? 3 : 2);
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
            const Placement from = placement(dtype == DType::fp32);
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
                        const uint64_t v = dice() & 0x3FFF;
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
            device.exchange(a, out);
            host->exchange(b, reference);
            for (int c = 0; c < n; ++c) {
                std::vector<uint8_t> got(bytes), right(bytes);
                Tensor seen = out, expected = reference;
                if (to == Placement::same()) {
                    seen.placement = expected.placement = Placement::one(c);
                }
                device.download(seen, got.data());
                host->download(expected, right.data());
                for (int64_t e = 0; block && e < shape.count(); ++e) {
                    float v;  // a block float has no -0, the reference keeps one
                    std::memcpy(&v, &right[e * 4], 4);
                    v += 0.0f;
                    std::memcpy(&right[e * 4], &v, 4);
                }
                const std::string* failed = out.storage->failure();
                if (got != right || failed) {
                    return (
                        "exchange " + std::to_string(turn) + " of seed " +
                        std::to_string(seed) + ": " + name(dtype) + shape.str() + " " +
                        from.str() + " -> " + name(result) + " " + to.str() +
                        " differs on card " + std::to_string(c) +
                        (failed ? ": " + *failed : "")
                    );
                }
            }
        }
        return {};
    }

}  // namespace knn
