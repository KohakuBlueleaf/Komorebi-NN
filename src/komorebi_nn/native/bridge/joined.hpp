// Maps of a graph held back while it is recorded: one that reads another's result
// continues its program, and a sum may end one. What nobody else reads is not written.
// Products are held for the maps that read them: one may end with these.
#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "bridge/device.hpp"
#include "bridge/expr.hpp"

namespace knn {

    // What Device::reduce makes of a program's one result.
    struct Fold {
        ReduceOp op;
        uint32_t dims;
        double correction = 0;
        double count = 1;         // of the elements reduced to one, over all cards
        std::vector<Dims> sizes;  // of the values on each card
    };

    // One call of Device::map, or of Device::reduce with `fold`, and the node of the
    // graph it is of.
    struct HeldMap {
        Program program;
        std::vector<Operand> inputs, outputs;
        std::string op;
        int node = -1;
        std::optional<Fold> fold;
    };

    // Whether two operands are the same elements in the same order.
    bool same(const Operand& a, const Operand& b);

    // Several maps as one: `outputs` are those of the maps' that `wanted` names.
    struct Joint {
        Program program;
        std::vector<Operand> inputs, outputs;
        std::optional<Fold> fold;  // the last one's
    };

    // The maps, each after those it reads, the last perhaps with a fold, as one; null
    // past a program's limits. Values between are not rounded to the types they had.
    std::optional<Joint> joined(
        std::span<const HeldMap> maps,
        const std::function<bool(const Tensor& output)>& wanted
    );

    // A product a b + bias of matrices b, rounded to `out`, a whole new tensor. `also`,
    // here and below: the nodes of the maps it makes too.
    struct HeldProduct {
        Operand a, b, bias;
        Tensor out;
        std::string op;
        int node = -1;
        Operand plus{};  // added to it; HeldMaps holds none with one
        Tensor totals{};  // Ending::totals; nor with these
        std::vector<int> also{};
    };

    // A convolution, its result `out` all of a new tensor.
    struct HeldWindow {
        Operand x, w, bias, plus, out;
        Window window;
        std::string op;
        int node = -1;
        std::vector<int> also{};
    };

    // A call of Device::normalize, its results whole new tensors.
    struct HeldNorm {
        Operand x, weight, bias;
        uint32_t dims = 0;
        bool centred = false;
        double eps = 0;
        Operand y, mean, rstd;
        nn::Tail tail{};
        bool ones = false;
        std::string op;
        int node = -1;
        std::vector<int> also{};
    };

    // What one command was made of.
    using Piece = std::variant<HeldMap, HeldProduct, HeldWindow, HeldNorm>;

    // f(tensor) of each tensor that it reads, then result(tensor) of its results.
    template <class F, class G>
    void each_tensor(Piece& piece, const F& f, const G& result) {
        const auto of = [&](Operand& one) {
            if (one.base) {
                f(one.base);
            }
        };
        const auto made = [&](Operand& one) {
            if (one.base) {
                result(one.base);
            }
        };
        if (auto* const map = std::get_if<HeldMap>(&piece)) {
            std::ranges::for_each(map->inputs, of);
            std::ranges::for_each(map->outputs, made);
        } else if (auto* const product = std::get_if<HeldProduct>(&piece)) {
            of(product->a), of(product->b), of(product->bias), of(product->plus);
            result(product->out);
            if (product->totals) {
                result(product->totals);
            }
        } else if (auto* const norm = std::get_if<HeldNorm>(&piece)) {
            of(norm->x), of(norm->weight), of(norm->bias);
            made(norm->y), made(norm->mean), made(norm->rstd);
        } else {
            HeldWindow& window = std::get<HeldWindow>(piece);
            of(window.x), of(window.w), of(window.bias), of(window.plus);
            made(window.out);
        }
    }

    // f(tensor) of all of them.
    template <class F>
    void each_tensor(Piece& piece, const F& f) {
        each_tensor(piece, f, f);
    }

    // Whose steps a call's are: the operators' names and their nodes.
    struct Whose {
        std::string op;
        std::vector<int> nodes;
    };

    class HeldMaps {
    public:
        // Gives a product alone.
        using GiveProduct = std::function<void(const HeldProduct&, const Whose&)>;
        // Gives one, or two of the same a, that ends with a map of one result, if that
        // is right and sooner than both; false: it is not.
        using GiveEnded = std::function<bool(
            std::span<const HeldProduct* const>, const Joint&, const Whose&
        )>;
        using Give = std::function<void(const Joint& map, const Whose&)>;

        HeldMaps(Give give, GiveProduct product, GiveEnded ended) :
            give_(std::move(give)),
            give_product_(std::move(product)),
            give_ended_(std::move(ended)) {
        }

        void hold(HeldProduct product);

        // Holds `map`, joined to those it reads. Its outputs are whole new tensors.
        void hold(HeldMap map);

        bool has_maker(const Tensor& tensor) const {
            return maker(tensor) != held_.size();
        }

        // Gives what makes `tensor`, before another call reads it.
        void give_maker(const Tensor& tensor);
        // Gives what reads `tensor`, before another call writes it; nothing while that
        // call is the held product which makes it: they read what it writes.
        void give_readers(const Tensor& tensor);
        void give_all();

    private:
        using Group = std::vector<HeldMap>;  // each after those it reads

        // Gives a group, in parts where one program cannot hold it. A fold takes the
        // maps that nobody else needs, the others come before it.
        void give(Group group);
        // Gives the products that a group reads, those that can with some of its maps,
        // which are taken out of it. `held`: the results that others read.
        void give_products(Group& group, const std::set<const Storage*>& held);
        void give_product(size_t k);
        // Whether products that a map reads might end with it: it has no function that
        // is right to an fp32, and reads nothing but what is held.
        bool may_end(const HeldMap& map) const;
        // The number of the product that makes the tensor; their count: none does.
        size_t product_of(const Tensor& tensor) const;
        // A group taken out of `held_`.
        Group taken(size_t k);
        // The number of the group that makes the tensor; their count: none does.
        size_t maker(const Tensor& tensor) const;

        static constexpr size_t kMostHeld = 16;  // groups, and products

        Give give_;
        GiveProduct give_product_;
        GiveEnded give_ended_;
        std::vector<Group> held_;
        std::vector<HeldProduct> products_;
        const Storage* making_ = nullptr;  // by the product that is being given
    };

}  // namespace knn
