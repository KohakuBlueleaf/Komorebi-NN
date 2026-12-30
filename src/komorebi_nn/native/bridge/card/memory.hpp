// The storage half of the Device on Tenstorrent cards: tensors in the cards' memory,
// transfers and exchanges, over the queue. The Device that computes derives from it.
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "bridge/device.hpp"
#include "queue/queue.hpp"

namespace knn {

    class CardMemory : public Device {
    public:
        // send: the kernel, and the program field of kernels/exchange in the load.
        CardMemory(std::shared_ptr<Queue> queue, uint32_t send);

        int cards() const override {
            return queue_->cards();
        }

        const char* kind() const override {
            return "blackhole";
        }

        Queue& queue() {
            return *queue_;
        }

        Tensor empty(
            DType dtype, const Dims& shape, Placement placement, bool rows
        ) override;
        void upload(const void* data, const Tensor& out) override;
        void download(const Tensor& in, void* data) override;
        void exchange(std::span<const Tensor> in, std::span<const Tensor> out) override;
        void combine(
            std::span<const Tensor> terms, std::span<const Tensor> sums
        ) override;
        Tensor relabel(
            const Tensor& in, const Dims& shape, Placement placement
        ) override;

        void close() override;
        void wait() override;
        void synchronize() override;
        void hold(bool on) override;
        uint64_t event() override;
        bool done(uint64_t event) override;
        void wait(uint64_t event) override;
        Memory memory() override;
        void reset_peak() override;
        std::vector<Timed> time(bool on) override;
        std::vector<std::pair<std::string, int64_t>> counts() const override;

    protected:
        // The layout of a new tensor, by its dtype and shape alone.
        virtual Layout layout_of(DType dtype, const Dims& shape) const;
        // A new tensor in a layout given.
        Tensor make(DType dtype, Layout layout, const Dims& shape, Placement placement);

        // The cores of a card that calls compute on, its first ones: of several cards
        // the last core waits for what crosses the links.
        uint32_t workers(int card) const {
            return queue_->cores(card) - (cards() > 1 ? 1 : 0);
        }

        // Gives the maps held back that make one of these.
        static void before_reading(std::span<const Tensor> tensors);

        // Adds to a named count (counts()).
        void count(const char* what, int64_t n = 1);

        std::shared_ptr<Queue> queue_;

    private:
        // A box of a tensor's elements: a range of every dim.
        struct Box {
            Dims start, size;
        };

        // Where a box lies in a card's part of a tensor when it is whole pages: `runs`
        // runs of `pages` pages, page `first` on, a run `step` after the one before.
        struct Runs {
            int64_t first = 0, pages = 0, runs = 1, step = 0;
        };

        // One card's part in a call of `send` (exchange/send.hpp): from its pages here
        // to those there, on card `to`.
        struct Send {
            int to = 0;
            Runs here, there;
        };

        using Sends = std::vector<std::optional<Send>>;  // of every card

        std::optional<Runs> runs_of(
            const Tensor& tensor, int card, const Box& box
        ) const;

        // Pages of `in` for `out`: each card's part a command.
        struct Crossing {
            Tensor in, out;
            Sends parts;
        };

        // What an exchange is made of: pages that cross, and boxes placed after them.
        struct Rounds {
            std::vector<Crossing> crossings;
            std::vector<std::pair<Operand, Operand>> placed;  // to, from
        };

        std::optional<Command> sent(const Crossing& one, int card) const;
        // First what goes to another card, beside nothing else; then the rest.
        void cross(std::span<const Crossing> all);
        Operand part_of(const Tensor& tensor, const std::vector<Box>& boxes) const;
        void round(const Tensor& in, const Tensor& out, int turn, Rounds& made);
        void exchange_in(const Tensor& in, const Tensor& out, Rounds& made);
        // On every card the pages of `parts`, one tensor after another, side by side
        // into `whole` (packs), or from it into the parts.
        void listed(std::span<const Tensor> parts, const Tensor& whole, bool packs);
        // The terms of each tensor combined into its sum, of the same pages.
        void add_up(std::span<const Tensor> terms, std::span<const Tensor> sums);
        void sum_of(
            std::vector<Operand> given, const Operand& to, Placement::Combine how
        );

        uint32_t send_;  // the handler, its program << 8
        mutable std::mutex mutex_;
        std::map<std::string, int64_t, std::less<>> counts_;
    };

}  // namespace knn
