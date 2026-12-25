// The Device on Tenstorrent cards: a call is the commands its family's planner gives
// (kernels/plan), each given to the queue with the storages it reads and writes.
#pragma once

#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "bridge/card/memory.hpp"
#include "kernels/plan/contract.hpp"

namespace knn {

    class CardDevice : public CardMemory {
    public:
        // kernels: for each nn::plan::Kernel in order, its handler | program field
        // << 8.
        CardDevice(
            std::shared_ptr<Queue> queue, uint32_t fetch, std::vector<uint32_t> kernels
        );

        Rates rates() const override;
        bool takes(Call call, int position, const Operand& operand) const override;

        void move(const Operand& in, const Tensor& out) override;
        void write(WriteOp op, const Operand& target, const Operand& value) override;
        void concat(Operands inputs, int dim, const Tensor& out) override;
        void gather(
            const Operand& in, const Operand& index, int dim, const Tensor& out
        ) override;
        void map(const Program& program, Operands inputs, Operands outputs) override;
        void matmul(
            const Operand& a, const Operand& b, const Operand& bias, const Tensor& out
        ) override;
        void conv(
            const Operand& x,
            const Operand& w,
            const Operand& bias,
            const Window& window,
            const Operand& out
        ) override;
        void random(
            RandomKind kind, uint64_t seed, uint64_t offset, const Tensor& out
        ) override;

        void reduce(
            ReduceOp op,
            const Operand& in,
            uint32_t dims,
            double correction,
            const Tensor& out
        ) override;

        void softmax(const Operand& in, int dim, bool log, const Tensor& out) override;
        void normalize(
            const Operand& x,
            const Operand& weight,
            const Operand& bias,
            uint32_t dims,
            double eps,
            const Operand& y,
            const Tensor& mean,
            const Tensor& rstd
        ) override;
        void normalize_backward(
            const Operand& grad,
            const Operand& x,
            const Operand& mean,
            const Operand& rstd,
            const Operand& weight,
            uint32_t dims,
            const Operand& dx,
            const Tensor& dweight,
            const Tensor& dbias
        ) override;

        // ---- no kernels yet: an error that names the call ----

        void conv_input_grad(
            const Operand&, const Operand&, const Window&, const Operand&
        ) override;
        void conv_weight_grad(
            const Operand&, const Operand&, const Window&, const Tensor&
        ) override;

        bool runs(Call call) const override {
            switch (call) {
                case Call::conv_input_grad:
                case Call::conv_weight_grad:
                case Call::attention_backward:
                case Call::max_pool:
                case Call::scan:
                case Call::sort:
                case Call::nonzero:
                    return false;
                default:
                    return true;
            }
        }

        // The kernel reads and writes tiles. A matrix that fills half of its tiles lies
        // in them whatever it is a part of (layout_of); one with fewer rows may not.
        bool attends(
            DType dtype, const Dims& q, const Dims& v, bool plain
        ) const override {
            const auto tiles = [](int64_t rows, int64_t columns) {
                return (
                    columns % 32 == 0 && rows > 1 && (rows + 31) / 32 * 32 <= 2 * rows
                );
            };
            return (
                plain && dtype == DType::bf16 && tiles(q[0], q[1]) &&
                tiles(q[0], v[1]) && tiles(v[0], q[1]) && tiles(v[0], v[1])
            );
        }

        bool attends_backward(DType, const Dims&, const Dims&, bool) const override {
            return false;
        }

        void attention(
            const Operand&,
            const Operand&,
            const Operand&,
            const Attention&,
            const Operand&,
            const Tensor&
        ) override;
        void attention_backward(
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Attention&,
            const Operand&,
            const Operand&,
            const Operand&
        ) override;
        void max_pool(
            const Operand&, const Dims&, const Window&, const Operand&, const Operand&
        ) override;
        void scatter(
            ScatterOp, const Tensor&, const Operand&, const Operand&, int
        ) override;
        void scan(ScanOp, const Operand&, int, const Tensor&, const Tensor&) override;
        void sort(const Operand&, int, bool, const Tensor&, const Tensor&) override;
        Tensor nonzero(const Operand&) override;

    private:
        using Commands = std::vector<nn::plan::Command>;
        // Adds card `card`'s commands of a call to `commands`.
        using Planner = std::function<
            void(int card, const nn::plan::Card& at, Commands& commands)>;

        // Queues the commands `plan` gives each card, their i-th ones as one call.
        // operands: every tensor the commands name, but for the scratch it makes.
        void run(const char* name, std::vector<Tensor> operands, const Planner& plan);

        // Adds card `card`'s commands of a product of `in` (a null operand: no view).
        using ProductPlanner = std::function<nn::plan::Estimate(
            int card,
            const std::vector<nn::plan::View>& in,
            const nn::plan::Store& out,
            nn::Fidelity fidelity,
            const nn::plan::Card& at,
            nn::plan::Products& products,
            Commands& commands
        )>;

        // run() for matmul and conv, whose plans and tables are kept.
        void product(
            const char* name,
            std::initializer_list<const Operand*> inputs,
            const Tensor& out,
            const ProductPlanner& plan
        );
        uint32_t keep(const std::vector<uint32_t>& words, int card);

        std::vector<uint32_t> kernels_;
        std::mutex products_lock_;
        std::vector<nn::plan::Products> products_;        // of each card
        std::vector<std::map<uint32_t, Tensor>> tables_;  // theirs, by bank address
    };

}  // namespace knn
