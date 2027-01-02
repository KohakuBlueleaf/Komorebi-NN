// The Device on Tenstorrent cards: a call is the commands its family's planner gives
// (kernels/plan), each given to the queue with the storages it reads and writes.
#pragma once

#include <atomic>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "bridge/card/memory.hpp"
#include "bridge/card/plans.hpp"
#include "bridge/joined.hpp"
#include "kernels/plan/contract.hpp"
#include "kernels/plan/window.hpp"
#include "queue/recording.hpp"

namespace knn {

    class Recorder;

    class CardDevice : public CardMemory {
    public:
        // kernels: for each nn::plan::Kernel in order, its handler | program field
        // << 8.
        CardDevice(
            std::shared_ptr<Queue> queue, uint32_t send, std::vector<uint32_t> kernels
        );

        Rates rates() const override;
        bool takes(Call call, int position, const Operand& operand) const override;
        bool gains_in_rows(
            const Operand& in, const Operand& index, int dim
        ) const override;
        int weight_bits() const override;

        // Gives the calls, numbered by their nodes, to the thread's recorder, those
        // together that can be. wanted: somebody else reads the result.
        void join(
            std::vector<Piece> pieces,
            const std::function<bool(const Tensor& out)>& wanted
        );

        bool joins_groups() const override {
            return true;
        }

        void poison(std::optional<uint32_t> word, std::optional<int64_t> only) override;

        void move(const Operand& in, const Tensor& out) override;
        void write(WriteOp op, const Operand& target, const Operand& value) override;
        void concat(Operands inputs, int dim, const Operand& out) override;
        void pad(
            const Operand& in, const Dims& before, double value, const Tensor& out
        ) override;
        void gather(
            const Operand& in, const Operand& index, int dim, const Tensor& out
        ) override;
        void map(const Program& program, Operands inputs, Operands outputs) override;
        void matmul(
            const Operand& a,
            const Operand& b,
            const Operand& bias,
            const Operand& plus,
            const Ending& end,
            const Tensor& out
        ) override;
        bool scales_sooner(
            const Operand& a, DType b, int64_t n, DType out, bool biased, bool copied
        ) override;
        bool totals_sooner(const Operand& a, const Operand& b, DType out) override;
        void conv(
            const Operand& x,
            const Operand& w,
            const Operand& bias,
            const Operand& plus,
            const Window& window,
            const Operand& out
        ) override;
        void conv_weight_grad(
            const Operand&, const Operand&, const Window&, const Operand&
        ) override;

        void reduce(
            ReduceOp op,
            const Operand& in,
            uint32_t dims,
            double correction,
            const Tensor& out
        ) override;

        void norms(NormTerm term, Operands inputs, const Tensor& out) override;
        void own(
            std::span<const OwnCall> each,
            std::span<const Tensor> inputs,
            std::span<const Tensor> outs
        ) override;
        void softmax(const Operand& in, int dim, bool log, const Tensor& out) override;
        void softmax_backward(
            const Operand& g, const Operand& y, int dim, bool log, const Tensor& dx
        ) override;
        void normalize(
            const Operand& x,
            const Operand& weight,
            const Operand& bias,
            uint32_t dims,
            bool centred,
            double eps,
            const Operand& y,
            const Operand& mean,
            const Operand& rstd,
            nn::Tail tail,
            bool ones
        ) override;
        void statistics(
            const Operand& x, uint32_t dims, const Operand& mean, const Operand& var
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

        bool runs(Call call) const override {
            return on_cards(call);
        }

        bool attends(
            DType dtype, const Dims& q, const Dims& v, bool plain
        ) const override;

        bool attends_backward(
            DType dtype, const Dims& q, const Dims& v, bool plain
        ) const override;

        // Not while plans are checked or scratch is poisoned, both call by call; nor on
        // several cards, where a call also goes by its tensors' roles (Storage::Role).
        Tensor made_of(
            const Tensor& from,
            std::span<const uint64_t> key,
            const std::function<Tensor()>& make
        ) override;

        bool forget_plans() override;

        bool keeps_calls() const override {
            return poison_ < 0 && !check_plans_ && cards() == 1;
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
            const Operand&,
            const Operand&
        ) override;
        bool pools(
            DType dtype,
            const Dims& in,
            const Dims& kernel,
            const Window& window,
            const Dims& out
        ) override;
        void max_pool(
            const Operand&, const Dims&, const Window&, const Operand&, const Operand&
        ) override;
        bool weighs(DType dtype, const Weighing& how) override;
        void weigh(
            const Operand& x,
            const Weighing& how,
            const Operand& out,
            const Operand& places
        ) override;
        void scatter(
            ScatterOp, const Tensor&, const Operand&, const Operand&, int
        ) override;
        void scan(ScanOp, const Operand&, int, const Tensor&, const Tensor&) override;
        void sort(const Operand&, int, bool, const Tensor&, const Tensor&) override;
        void search(
            const Operand&, const Operand&, bool, bool, const Tensor&
        ) override;
        Tensor nonzero(const Operand&) override;
        void nms(const Operand&, double, const Tensor&) override;
        void solve(const Operand&, const Operand&, bool, bool, const Tensor&) override;
        void recode(const Tensor&, const Tensor&) override;

    protected:  // the tests' devices have planners of their own
        using Commands = std::vector<nn::plan::Command>;
        // Adds one card's commands of a call to `commands`.
        using Planner = std::function<
            void(Views& see, const nn::plan::Card& at, Commands& commands)>;

        // The products' phases, by the calling thread's numerics.
        static nn::Fidelity phases();

        // Queues the commands `plan` gives each card, their i-th ones as one call.
        // operands: every tensor the commands name, but for the scratch it makes.
        // key: all else that `plan` reads. draws: the call's, which it takes by
        // Views::draw.
        void run(
            const char* name,
            std::vector<Tensor> operands,
            CallKey key,
            const Planner& plan,
            std::span<const Draw> draws = {}
        );

    private:
        // run() by the plan of an earlier call.
        void repeat(
            const char* name,
            std::vector<Tensor> operands,
            const KeptPlan& kept,
            const Planner& plan,
            std::span<const Draw> draws
        );
        void map_now(const Program& program, Operands inputs, Operands outputs);
        void reduce_now(
            const Fold& how, const Program& program, Operands inputs, const Operand& out
        );
        // Holds a map of a graph being recorded, or a reduction of what one makes;
        // false: it is to be given now.
        bool put_off(
            const Program& program,
            Operands inputs,
            Operands outputs,
            const std::optional<Fold>& fold = {}
        );
        // Holds a product of a graph being recorded, for the maps that read it.
        bool put_off(
            const Operand& a,
            const Operand& b,
            const Operand& bias,
            const Operand& plus,
            const Ending& end,
            const Tensor& out
        );
        HeldMaps& held_of(Recorder& recorder);
        void conv_now(const HeldWindow& one);
        void normalize_now(const HeldNorm& one);

        // The formula that a product ends with, and its second matrix and that one's
        // bias, where each result is of two sums.
        struct Formed {
            const nn::plan::Formula* formula = nullptr;
            Operand gate{}, gate_bias{};
        };

        void matmul_now(
            const Operand& a,
            const Operand& b,
            const Operand& bias,
            const Operand& plus,
            const Ending& end,
            const Formed& formed,
            const Tensor& out
        );
        // The products ended with a map of their results, by one call; false: the map
        // is no such formula, or two calls are sooner done.
        bool end_products(
            std::span<const HeldProduct* const> products, const Joint& map
        );
        // plan::ends_sooner(), kept by its arguments.
        bool ends_sooner(
            const Operand& a,
            DType b,
            int64_t n,
            DType out,
            bool biased,
            const nn::plan::Formula* formula,
            int gates,
            int scaled
        );
        // made_of() with its calls kept, if they can be.
        Tensor keep_making(
            const Tensor& from, const CallKey& key, const std::function<Tensor()>& make
        );
        // Adds a call given by `kept` to the thread's recorder. operands: with scratch.
        void record(
            const char* name,
            std::span<const Tensor> operands,
            size_t given,
            const KeptPlan& kept,
            std::span<const Draw> draws
        ) const;
        CardCommands plan_all(
            std::span<const Tensor> operands,
            const Planner& plan,
            bool apart,
            const std::function<uint32_t(int card, int64_t pages, uint32_t page_bytes)>&
                scratch
        );
        // `planned` as it is kept; null where it cannot be. tabled: a product's, whose
        // lock is held.
        std::shared_ptr<KeptPlan> learned(
            std::span<const Tensor> operands,
            const CardCommands& planned,
            const std::vector<Scratch>& made,
            const Planner& plan,
            bool tabled,
            std::span<const Draw> draws
        );
        // Raises where command `i` of a kept plan is not what the planner gives.
        void check_plan(
            const char* name,
            const Commands& fresh,
            size_t i,
            const nn::plan::Command& kept,
            std::span<const uint32_t> block
        ) const;
        Command command_of(
            const nn::plan::Command& from, std::span<const uint32_t> block
        ) const;
        Tensor scratch(int card, int64_t pages, uint32_t page_bytes);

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

        void give_held(std::span<const Tensor> operands, const Tensor& out);
        // run() for matmul and conv, whose plans and tables are kept. With `together`
        // the planner's `out` is one matrix of all rows of a dense one.
        void product(
            const char* name,
            std::initializer_list<const Operand*> inputs,
            const Tensor& out,
            const ProductPlanner& plan,
            bool together = false
        );
        nn::plan::Card estimated() const;
        std::function<void()> asking() const;
        std::unique_lock<std::mutex> planning();
        uint32_t keep(const std::vector<uint32_t>& words, int card);
        // Frees the tables of dropped plans: before a call is planned.
        void free_tables(int card);
        bool windowed(
            const char* name,
            const Operand& x,
            const Operand& out,
            const Operand& places,
            const nn::plan::Windows::Key& key,
            const std::function<nn::plan::WindowTable()>& make,
            int64_t each = 0
        );
        // Fills the arenas of the cores `commands` take, once nothing else runs.
        void fill_arenas(const std::vector<std::optional<Command>>& commands);
        // Adds the command that fills a new scratch storage of a call.
        void fill_scratch(
            uint32_t address, uint64_t bytes, uint32_t page_bytes, Commands& commands
        );

        std::vector<uint32_t> kernels_;
        const bool check_plans_;  // KOMOREBI_NN_CHECK_PLANS: each against a new one
        KeptPlans plans_;

        // What made_of() has made: its calls, and the tensor without its storage.
        struct KeptMaking {
            Recording list;  // outside: what it is made of, and it
            Tensor made;
            std::vector<uint64_t> bytes;
        };

        using Makings = nn::plan::
            Recent<std::vector<uint64_t>, std::shared_ptr<const KeptMaking>>;

        static constexpr size_t kMakingBytes = 16 << 20;  // of a generation
        std::mutex makings_lock_;
        // By their keys. Null: seen once; with no calls: they cannot be kept.
        Makings makings_{{kMakingBytes}};
        std::atomic<int64_t> poison_{-1};       // the word; negative: none
        std::atomic<int64_t> poison_only_{-1};  // the one command; negative: all
        std::atomic<int64_t> poisonable_{0};    // the commands since
        std::mutex products_lock_;
        std::map<std::vector<int64_t>, bool> ends_;  // ends_sooner(), by its arguments
        std::map<std::vector<int64_t>, bool> totals_;  // and totals_sooner()
        std::vector<nn::plan::Products> products_;     // of each card
        std::vector<nn::plan::Windows> windows_;
        std::vector<std::map<uint32_t, Tensor>> tables_;  // theirs, by bank address
    };

}  // namespace knn
