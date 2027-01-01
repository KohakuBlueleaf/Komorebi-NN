// Random sums through CardDevice::run, each naming the input that its cores read early
// (plan::Command::early): as they come, by their kept plans, and as a list given again,
// against the same sums on the host.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "bridge/card/device.hpp"
#include "bridge/recorder.hpp"
#include "kernels/calls/calls.h"
#include "random_calls.hpp"

namespace knn {

    class EarlySums : public CardDevice {
    public:
        EarlySums(std::shared_ptr<Queue> queue, uint32_t exchange, uint64_t seed) :
            CardDevice(std::move(queue), exchange, kernels()), dice_(seed) {
        }

        // `calls` sums, `times` times one by one and as often as a list. forgets: the
        // list does not know what the named operands wait for, to see that it is found.
        std::string run(int calls, int times, bool forgets) {
            while (static_cast<int>(calls_.size()) < calls) {
                draw();
            }
            outputs_ = {count_ - 3, count_ - 2, count_ - 1};
            Recording list;
            std::vector<uint64_t> outside;
            {
                const std::vector<Tensor> here = inputs();
                Recorder recorder;
                for (const Tensor& t : here) {
                    recorder.know(held(t));
                    outside.push_back(held(t).id);
                }
                Recorder::current() = &recorder;
                const std::vector<Tensor> made = given(here);
                Recorder::current() = nullptr;
                if (const std::string why = recorder.broken(); !why.empty()) {
                    return "the list broke: " + why;
                }
                for (const int k : outputs_) {
                    outside.push_back(held(made[k]).id);
                }
                list = recorder.list(outside);
            }
            for (Recording::Step& step : list.steps) {
                for (auto& part : step.parts) {
                    if (forgets && part) {
                        part->early.clear();
                    }
                }
            }
            for (int time = 0; time < 2 * times; ++time) {
                const std::vector<Tensor> here = inputs();
                std::vector<Tensor> made;
                if (time % 2) {
                    made = given(here);
                } else {
                    made.resize(count_);
                    std::vector<std::shared_ptr<Storage>> all;
                    for (const Tensor& t : here) {
                        all.push_back(t.storage);
                    }
                    for (const int k : outputs_) {
                        made[k] = like();
                        all.push_back(made[k].storage);
                    }
                    queue().replay(list, all);
                }
                if (!forgets && !right(made)) {
                    return (
                        (time % 2 ? "call by call " : "the list ") +
                        std::to_string(time) + ": wrong numbers"
                    );
                }
            }
            queue().synchronize();
            return {};
        }

    private:
        static constexpr int kInputs = 3, kPages = 9;

        struct Call {
            int a, b, to;  // to: a new one, or one written again
        };

        static std::vector<uint32_t> kernels() {
            std::vector<uint32_t> all(static_cast<size_t>(kTake) + 1);
            all.back() = CALL_TAKE;  // of program 0
            return all;
        }

        // Any: the number of its handler is the test's.
        static constexpr nn::plan::Kernel kTake = nn::plan::Kernel::move_copy;

        static const CardStorage& held(const Tensor& t) {
            return static_cast<const CardStorage&>(*t.storage);
        }

        Tensor like() {
            return empty(DType::fp32, {kPages * 1024}, Placement::same(), false);
        }

        // Mostly of what was made lately: its writer is still under way. An operand
        // that is long done is read beside all of them.
        void draw() {
            const int last = count_ - 1;
            const auto lately = [&] {
                return static_cast<int>(dice_(std::max(0, last - 4), last));
            };
            const int a = lately();
            const int b = dice_(0, 1) ? lately() : static_cast<int>(dice_(0, last));
            const bool again = last > 2 * kInputs && dice_(0, 4) == 0;
            calls_.push_back({a, b, again ? lately() : count_++});
        }

        std::vector<Tensor> inputs() {
            std::vector<Tensor> made;
            values_.clear();
            for (int k = 0; k < kInputs; ++k) {
                values_.push_back(static_cast<float>(dice_(-9, 9)));
                const std::vector<float> data(kPages * 1024, values_.back());
                made.push_back(like());
                upload(data.data(), made.back());
            }
            values_.resize(count_);
            return made;
        }

        // Every tensor after the calls.
        std::vector<Tensor> given(std::vector<Tensor> all) {
            all.resize(count_);
            for (const Call& call : calls_) {
                if (!all[call.to]) {
                    all[call.to] = like();
                }
                take(all[call.to], all[call.a], all[call.b]);
            }
            return all;
        }

        void take(const Tensor& out, const Tensor& a, const Tensor& b) {
            CardDevice::run(
                "take",
                {a, b, out},
                CallKey::of(int64_t{kPages}),
                [&](Views& see, const nn::plan::Card&, Commands& commands) {
                    const uint32_t from = see(a).store.address;
                    const uint32_t by = see(b).store.address;
                    const uint32_t to = see(out).store.address;
                    const uint32_t words[] = {to, kPages, from, by};
                    nn::plan::Command& command = commands.emplace_back();
                    command.kernel = kTake;
                    command.reads = {from, by};
                    command.writes = {to};
                    command.early = 1;
                    command.block.resize(sizeof(words));
                    std::memcpy(command.block.data(), words, sizeof(words));
                }
            );
        }

        bool right(const std::vector<Tensor>& made) {
            for (const Call& call : calls_) {
                values_[call.to] = values_[call.a] + values_[call.b];
            }
            std::vector<float> got(kPages * 1024);
            for (const int k : outputs_) {
                for (int c = 0; c < cards(); ++c) {
                    Tensor seen = made[k];
                    seen.placement = Placement::one(c);
                    download(seen, got.data());
                    for (const float one : got) {
                        if (one != values_[k]) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        Dice dice_;
        std::vector<Call> calls_;
        int count_ = kInputs;  // of tensors: the inputs, then those made
        std::vector<int> outputs_;
        std::vector<float> values_;
    };

}  // namespace knn
