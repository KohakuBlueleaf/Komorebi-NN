// Maps of a graph held back while it is recorded: one that reads another's result
// continues its program, and a sum may end one. What nobody else reads is not written.
#pragma once

#include <functional>
#include <optional>
#include <span>
#include <string>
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

    class HeldMaps {
    public:
        // Gives one map; `nodes`: whose it is.
        using Give = std::function<void(
            const Joint& map, const std::string& op, const std::vector<int>& nodes
        )>;

        explicit HeldMaps(Give give) : give_(std::move(give)) {
        }

        // Holds `map`, joined to those it reads. Its outputs are whole new tensors.
        void hold(HeldMap map);

        bool has_maker(const Tensor& tensor) const {
            return maker(tensor) != held_.size();
        }

        // Gives the maps that make `tensor`, before another call reads it.
        void give_maker(const Tensor& tensor);
        // Gives the maps that read `tensor`, before another call writes it.
        void give_readers(const Tensor& tensor);
        void give_all();

    private:
        using Group = std::vector<HeldMap>;  // each after those it reads

        // Gives a group, in parts where one program cannot hold it. A fold takes the
        // maps that nobody else needs, the others come before it.
        void give(Group group);
        // A group taken out of `held_`.
        Group taken(size_t k);
        // The number of the group that makes the tensor; their count: none does.
        size_t maker(const Tensor& tensor) const;

        static constexpr size_t kMostHeld = 16;  // groups

        Give give_;
        std::vector<Group> held_;
    };

}  // namespace knn
