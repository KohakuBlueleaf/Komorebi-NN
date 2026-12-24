// The Device on Tenstorrent cards: a call is the commands its family's planner gives
// (kernels/plan), each given to the queue with the storages it reads and writes.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bridge/card/memory.hpp"
#include "kernels/plan/plan.hpp"

namespace knn {

    class CardDevice : public CardMemory {
    public:
        // kernels: for each nn::plan::Kernel in order, its handler | program field
        // << 8.
        CardDevice(
            std::shared_ptr<Queue> queue,
            uint32_t exchange,
            std::vector<uint32_t> kernels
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
            const Tensor& y,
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
            const Tensor& dx,
            const Tensor& dweight,
            const Tensor& dbias
        ) override;

        // ---- no kernels yet: an error that names the call ----

        void matmul(
            const Operand&, const Operand&, const Operand&, const Tensor&
        ) override;
        void conv(
            const Operand&,
            const Operand&,
            const Operand&,
            const Window&,
            const Operand&
        ) override;
        void conv_input_grad(
            const Operand&, const Operand&, const Window&, const Operand&
        ) override;
        void conv_weight_grad(
            const Operand&, const Operand&, const Window&, const Tensor&
        ) override;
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

        std::vector<uint32_t> kernels_;
    };

}  // namespace knn
