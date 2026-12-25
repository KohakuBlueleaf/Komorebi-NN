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
        // exchange: the program field of kernels/exchange in the load.
        CardMemory(std::shared_ptr<Queue> queue, uint32_t fetch);

        int cards() const override {
            return queue_->cards();
        }

        const char* kind() const override {
            return "blackhole";
        }

        Tensor empty(
            DType dtype, const Dims& shape, Placement placement, bool rows
        ) override;
        void upload(const void* data, const Tensor& out) override;
        void download(const Tensor& in, void* data) override;
        void exchange(const Tensor& in, const Tensor& out) override;
        void combine(
            std::span<const Tensor> terms, std::span<const Tensor> sums
        ) override;
        Tensor relabel(
            const Tensor& in, const Dims& shape, Placement placement
        ) override;

        void close() override;
        void wait() override;
        uint64_t event() override;
        bool done(uint64_t event) override;
        void wait(uint64_t event) override;
        Memory memory() override;
        void reset_peak() override;
        std::vector<std::pair<std::string, int64_t>> counts() const override;

    protected:
        // The layout of a new tensor, by its dtype and shape alone.
        virtual Layout layout_of(DType dtype, const Dims& shape) const;
        // A new tensor in a layout given.
        Tensor make(DType dtype, Layout layout, const Dims& shape, Placement placement);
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

        // One card's part in a call of `fetch` (exchange/fetch.hpp): from page there to
        // here.
        struct Fetch {
            int from = 0;
            Runs there, here;
        };

        std::optional<Runs> runs_of(
            const Tensor& tensor, int card, const Box& box
        ) const;
        void fetch(
            const Tensor& in,
            const Tensor& out,
            const std::vector<std::optional<Fetch>>& parts
        );
        Operand part_of(const Tensor& tensor, const std::vector<Box>& boxes) const;
        void round(const Tensor& in, const Tensor& out, int turn);
        // The pages of `parts`, one tensor after another, are shared out: card c takes
        // its share of them from card c + `turn`, side by side into `shares` (packs);
        // or that card's share from `shares` there into the parts here.
        void listed(
            std::span<const Tensor> parts, const Tensor& shares, int turn, bool packs
        );

        uint32_t fetch_;  // the handler, its program << 8
        mutable std::mutex mutex_;
        std::map<std::string, int64_t> counts_;
    };

}  // namespace knn
