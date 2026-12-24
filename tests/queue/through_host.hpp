// A Device with the queue's memory, transfers and exchanges, whose move, write and map
// run on the host reference: for testing the exchanges apart from the kernels.
#pragma once

#include <memory>
#include <vector>

#include "bridge/card/device.hpp"
#include "bridge/card/pages.hpp"
#include "bridge/host/host.hpp"

namespace knn {

    class ThroughHost : public CardDevice {
    public:
        ThroughHost(std::shared_ptr<Queue> queue, uint32_t exchange) :
            CardDevice(std::move(queue), exchange, {}),
            host_(host_device(cards(), int64_t(1) << 40)) {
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

    private:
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

}  // namespace knn
