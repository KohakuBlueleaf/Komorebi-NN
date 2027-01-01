// The plans of calls that come again. A training step gives the same calls at every
// step, on other storages: what a planner made of one is kept, all but the addresses,
// and the next one gets it with its own.
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include "bridge/device.hpp"
#include "bridge/expr.hpp"
#include "bridge/tensor.hpp"
#include "kernels/plan/map.hpp"
#include "kernels/plan/plan.hpp"
#include "kernels/plan/recent.hpp"

namespace knn {

    // All a plan depends on but the addresses, as words. Two calls of one key have the
    // same plan, so whatever a planner reads must be here:
    // - the call's name, operands and numbers: each method of CardDevice adds its own;
    // - of a draw all but its numbers, which run() is given: another at every call;
    // - which operands are the same memory: alike(). Two that share a storage at
    //   different places may overlap, which no word says: such a call is not kept;
    // - the products' precision, which a user sets at any time: CardDevice::run;
    // - nothing of the cards: their cores, columns and banks stay while a CardDevice
    //   lives, and it has its own plans. While poison() is on no plan is kept or used.
    //   A profile times the commands and does not change them. The planners read no
    //   environment and have no state of their own but Products, which are not kept
    //   here.
    // Of the addresses themselves a planner reads nothing: they are only copied.
    class CallKey {
    public:
        CallKey() {
            words_.reserve(192);
        }

        // Of a call whose plan is not kept.
        static CallKey none() {
            CallKey key;
            key.keeps_ = false;
            return key;
        }

        bool keeps() const {
            return keeps_;
        }

        const std::vector<uint64_t>& words() const {
            return words_;
        }

        template <class... Parts>
        static CallKey of(const Parts&... parts) {
            CallKey key;
            (key.add(parts), ...);
            return key;
        }

        template <class Number>
            requires std::is_integral_v<Number> || std::is_enum_v<Number>
        CallKey& add(Number word) {
            words_.push_back(static_cast<uint64_t>(word));
            return *this;
        }

        CallKey& add(double value);
        CallKey& add(std::string_view text);
        CallKey& add(const Dims& dims);
        CallKey& add(const Tensor& tensor);
        CallKey& add(const Operand& operand);
        CallKey& add(Operands operands);
        CallKey& add(const Program& program);
        CallKey& add(const Draw& draw);

        CallKey& add(const CallKey& part) {
            words_.insert(words_.end(), part.words_.begin(), part.words_.end());
            return *this;
        }

        // Which of `operands` are the same memory; keeps() is false from then on where
        // two share a storage at different places.
        CallKey& alike(std::span<const Tensor> operands);

        uint64_t hash() const;

    private:
        std::vector<uint64_t> words_;
        bool keeps_ = true;
    };

    // The words that a command holds of a draw: its first counter's, with the key's
    // added, and the key's (map/codes.h, DrawScalar; attention/abi.h).
    constexpr int kDrawWords = 4;
    uint32_t word_of(const Draw& draw, int which);

    // A call's operands as the planners take them, on one card. `apart`: at addresses
    // that lie shift(k) after those of storage k, by which learn() tells them, and with
    // each word of draw j further by an odd number of its own.
    class Views {
    public:
        Views(int cards, int card, std::span<const Tensor> operands, bool apart) :
            card(card), cards_(cards), operands_(operands), apart_(apart) {
        }

        // blocks: for a kernel that takes a block float
        nn::plan::View operator()(const Operand& operand, bool blocks = false) const;

        nn::plan::View operator()(const Tensor& tensor) const {
            return (*this)(Operand(tensor, cards_));
        }

        // Null for one that is not there; it lives as long as this.
        const nn::plan::View* maybe(const Operand& operand) {
            return operand ? &held_.emplace_back((*this)(operand)) : nullptr;
        }

        const nn::plan::View* maybe(const Tensor& tensor) {
            return tensor ? &held_.emplace_back((*this)(tensor)) : nullptr;
        }

        // Draw `j` of the call's.
        Draw draw(const Draw& given, size_t j) const;

        // Whole pages of any type.
        static uint32_t shift(size_t storage);

        const int card;

    private:
        const int cards_;
        const std::span<const Tensor> operands_;
        const bool apart_;
        std::deque<nn::plan::View> held_;
    };

    // A storage a plan asked for on one card, and where it was.
    struct Scratch {
        int card = 0;
        int64_t pages = 0;
        uint32_t page_bytes = 0;
        uint32_t address = 0;
    };

    // Storages are numbered: the call's operands, then the scratch in its order, then
    // the tables.
    struct KeptPlan {
        struct Place {
            uint32_t word, storage;
        };

        struct Part {
            nn::plan::Command command;    // without its reads, writes and block
            int early = -1;               // its `early`, among the step's reads
            std::vector<uint32_t> block;  // the addresses in it taken off
            std::vector<Place> places;    // where they are added
            // The words of draws, taken off too: `storage` is kDrawWords times the
            // draw's number and which.
            std::vector<Place> numbers;
        };

        struct Step {
            std::vector<std::optional<Part>> parts;  // one a card
            std::vector<uint32_t> reads, writes;     // on all of them
        };

        std::vector<uint64_t> key;
        std::vector<Scratch> scratch;
        std::vector<Tensor> tables;  // of a product, which only a graph's list keeps
        std::vector<Step> steps;
        bool learned = true;  // false: this call is planned every time

        size_t bytes() const;
    };

    using CardCommands = std::vector<std::vector<nn::plan::Command>>;

    // The plan `made` with its addresses told apart by `moved`, the same call planned
    // at addresses shift(k) further. Null where a word is neither the same in both nor
    // one storage's address or one of `draws`: such a plan is not kept. It works on
    // what it is given alone, so two threads may learn one call at once: the later plan
    // replaces its equal. tables: of each card, by bank address.
    std::shared_ptr<KeptPlan> learn(
        const CardCommands& made,
        const CardCommands& moved,
        std::span<const Tensor> operands,
        std::vector<Scratch> scratch,
        const std::vector<std::map<uint32_t, Tensor>>& tables,
        std::span<const Draw> draws = {}
    );

    // By their keys. A call is kept at its second time: many come once.
    class KeptPlans {
    public:
        std::shared_ptr<const KeptPlan> find(const CallKey& key);
        // Whether the key has been here; it has from now on.
        bool again(const CallKey& key);
        // plan: null for a call that cannot be learned, which is remembered too.
        void add(std::shared_ptr<KeptPlan> plan, const CallKey& key);

    private:
        using Plans = nn::plan::Recent<uint64_t, std::shared_ptr<const KeptPlan>>;

        static constexpr size_t kBytes = 32 << 20;  // of a generation
        static constexpr size_t kSeen = 1 << 17;    // calls

        std::mutex lock_;
        Plans plans_{{kBytes}};
        nn::plan::Recent<uint64_t, std::monostate> seen_{{kSeen}};
    };

}  // namespace knn
