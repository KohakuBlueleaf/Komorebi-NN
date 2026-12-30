// Random calls kept as a list (queue/recording.hpp) and given again on other values in
// other memory, against the host reference, bit for bit.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "bridge/card/device.hpp"
#include "bridge/recorder.hpp"
#include "random_calls.hpp"

namespace knn {

    class Lists {
    public:
        Lists(CardDevice& device, uint64_t seed) :
            device_(device),
            host_(host_device(device.cards(), int64_t(1) << 40)),
            dice_(seed) {
        }

        // A list of `calls` calls, given `times` times, and once more where no room is
        // left for it: then nothing is given.
        std::string run(int calls, int times) {
            draw(calls);
            std::vector<uint64_t> outside;
            Recording list;
            {
                const auto [here, there] = inputs();
                Recorder recorder;
                for (const Tensor& t : here) {
                    recorder.know(held(t));
                    outside.push_back(held(t).id);
                }
                Recorder::current() = &recorder;
                const std::vector<Tensor> made = given(device_, here);
                Recorder::current() = nullptr;
                if (const std::string why = recorder.broken(); !why.empty()) {
                    return "the list broke: " + why;
                }
                for (const int k : outputs_) {
                    outside.push_back(held(made[k]).id);
                }
                list = recorder.list(outside);
                const std::string wrong = compared(made, given(*host_, there));
                if (!wrong.empty()) {
                    return "recorded: " + wrong;
                }
            }
            if (const std::string wrong = crowded(list); !wrong.empty()) {
                return wrong;
            }
            for (int time = 0; time < times; ++time) {
                const auto [here, there] = inputs();
                std::vector<Tensor> all = here, made(shapes_.size());
                for (const int k : outputs_) {
                    made[k] = empty(device_, shapes_[k]);
                    all.push_back(made[k]);
                }
                device_.queue().replay(list, storages(all));
                const std::string wrong = compared(made, given(*host_, there));
                if (!wrong.empty()) {
                    return "time " + std::to_string(time) + ": " + wrong;
                }
            }
            return {};
        }

    private:
        static constexpr int kInputs = 4;

        enum Kind { kTurn, kJoin, kWrite };

        // to = from turned, or from and other side by side, or `from` written into the
        // first rows of `other`, which is `to`.
        struct Call {
            Kind kind;
            int from, other, to;
        };

        std::string crowded(const Recording& list) {
            Queue& queue = device_.queue();
            const auto [here, there] = inputs();
            std::vector<Tensor> all = here;
            for (const int k : outputs_) {
                all.push_back(empty(device_, shapes_[k]));
            }
            std::vector<std::shared_ptr<CardStorage>> rest;
            for (uint64_t bytes = uint64_t{1} << 30; bytes >= 64;) {
                try {
                    rest.push_back(
                        queue.allocate(std::vector<uint64_t>(device_.cards(), bytes))
                    );
                } catch (const OutOfMemory&) {
                    bytes /= 2;
                }
            }
            const uint64_t before = queue.last();
            try {
                queue.replay(list, storages(all));
            } catch (const OutOfMemory&) {
                return queue.last() == before ? "" : "a part of a list was given";
            }
            return "a list was given where there is no room for it";
        }

        static std::vector<std::shared_ptr<Storage>> storages(
            const std::vector<Tensor>& of
        ) {
            std::vector<std::shared_ptr<Storage>> all;
            for (const Tensor& t : of) {
                all.push_back(t.storage);
            }
            return all;
        }

        static const CardStorage& held(const Tensor& t) {
            return static_cast<const CardStorage&>(*t.storage);
        }

        static Tensor empty(Device& device, const Dims& shape) {
            return device.empty(DType::fp32, shape, Placement::same());
        }

        void draw(int calls) {
            for (int k = 0; k < kInputs; ++k) {
                shapes_.push_back({dice_(1, 90), dice_(1, 90)});
            }
            while (static_cast<int>(calls_.size()) < calls) {
                const int last = static_cast<int>(shapes_.size()) - 1;
                // mostly what was made lately, so that memory is used again soon
                const auto pick = [&] {
                    const int64_t from = dice_(0, 3) ? std::max(0, last - 6) : 0;
                    return static_cast<int>(dice_(from, last));
                };
                const int from = pick(), other = pick();
                const Dims &a = shapes_[from], &b = shapes_[other];
                const int64_t kind = dice_(0, 2);
                if (kind == kTurn) {
                    calls_.push_back({kTurn, from, from, last + 1});
                    shapes_.push_back({a[1], a[0]});
                } else if (kind == kJoin && a[1] == b[1] && a[0] + b[0] < 300) {
                    calls_.push_back({kJoin, from, other, last + 1});
                    shapes_.push_back({a[0] + b[0], b[1]});
                } else if (
                    kind == kWrite && from != other && other >= kInputs &&
                    a[1] == b[1] && a[0] <= b[0]
                ) {
                    calls_.push_back({kWrite, from, other, other});
                }
            }
            const int last = static_cast<int>(shapes_.size()) - 1;
            for (int k = std::max(kInputs, last - 2); k <= last; ++k) {
                outputs_.push_back(k);
            }
        }

        // New values on both devices.
        std::pair<std::vector<Tensor>, std::vector<Tensor>> inputs() {
            std::pair<std::vector<Tensor>, std::vector<Tensor>> made;
            for (int k = 0; k < kInputs; ++k) {
                std::vector<float> data(shapes_[k].count());
                for (float& v : data) {
                    v = static_cast<float>(dice_(-1000, 1000));
                }
                made.first.push_back(empty(device_, shapes_[k]));
                made.second.push_back(empty(*host_, shapes_[k]));
                device_.upload(data.data(), made.first.back());
                host_->upload(data.data(), made.second.back());
            }
            return made;
        }

        // Every tensor after the calls.
        std::vector<Tensor> given(Device& device, std::vector<Tensor> all) const {
            const int cards = device.cards();
            for (const Call& call : calls_) {
                if (call.kind == kWrite) {
                    Operand part(all[call.to], cards);
                    part.shape = shapes_[call.from];
                    for (View& view : part.views) {
                        view.sizes = part.shape;
                    }
                    device.write(WriteOp::put, part, Operand(all[call.from], cards));
                    continue;
                }
                all.push_back(empty(device, shapes_[call.to]));
                Operand from(all[call.from], cards);
                if (call.kind == kJoin) {
                    const std::vector<Operand> parts{
                        from, Operand(all[call.other], cards)
                    };
                    device.concat(parts, 0, Operand(all.back(), cards));
                    continue;
                }
                from.shape = shapes_[call.to];
                for (View& view : from.views) {
                    view.sizes = from.shape;
                    view.strides = {view.strides[1], view.strides[0]};
                }
                device.move(from, all.back());
            }
            return all;
        }

        std::string compared(
            const std::vector<Tensor>& made, const std::vector<Tensor>& reference
        ) {
            for (const int k : outputs_) {
                const std::string wrong = (
                    differs(device_, made[k], *host_, reference[k])
                );
                if (!wrong.empty()) {
                    return (
                        "tensor " + std::to_string(k) + shapes_[k].str() + " " + wrong
                    );
                }
            }
            return {};
        }

        CardDevice& device_;
        std::unique_ptr<Device> host_;
        Dice dice_;
        std::vector<Dims> shapes_;  // of every tensor: the inputs, then what is made
        std::vector<Call> calls_;
        std::vector<int> outputs_;
    };

}  // namespace knn
