// What a pooling, a resizing and their gradients share: each place of a result takes
// some places of every spatial dim, its taps, and is their weighted sum or the largest.
#pragma once

#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "face/op.hpp"

namespace knn::face {

    using Sizes = std::vector<int64_t>;
    using Axes = std::vector<Weighing::Axis>;

    // The first of a key: whose list it is.
    enum class Taken : int64_t {
        averages,
        adaptive,
        resized,
        nearest,
        shuffled,
        unshuffled,
        largest,
        located
    };

    // An axis of `out` places, place i of what `row` lists for it: the places of `in`
    // and what each weighs. A place listed twice weighs the sum, 0 is not taken.
    using Row = std::vector<std::pair<int64_t, float>>;
    Weighing::Axis axis_of(
        int64_t in, int64_t out, const std::function<void(int64_t, Row&)>& row
    );
    // The gradient's: what an element gives to is what its gradient takes from.
    Weighing::Axis turned(const Weighing::Axis& given);

    // Writes `out`, whose sizes fit, from the last dims of x by an axis each. `key`:
    // all that the axes follow from.
    void weigh_onto(
        const at::Tensor& x,
        int64_t n,
        const Sizes& key,
        const std::function<Axes()>& make,
        const at::Tensor& out
    );

    // The windows over one dim: window i is count[i] places from first[i] on, `step`
    // apart; those outside the dim are not there.
    struct Spans {
        int64_t in = 1, step = 1;
        std::vector<int64_t> first, count;
        Sizes key{};  // all that these follow from, and what kind of windows they are

        int64_t out() const {
            return static_cast<int64_t>(first.size());
        }

        int64_t most() const;
        // One window over all of the dim; and each place its own.
        bool whole() const;
        bool same() const;
    };

    // What `make` lists, a Weighing for each Axes, once a key: the calls of a model ask
    // for the same again. `located`: the windows whose places are asked for.
    using Weighings = std::vector<Weighing>;
    std::shared_ptr<const Weighings> weighings(
        const Sizes& key,
        const std::function<std::vector<Axes>()>& make,
        int64_t each = 0,
        const Spans* located = nullptr
    );

    // The largest of each window over the last dims of x and, with `places`, where in
    // these dims it is, int32, row-major: the first of equals, but the last NaN.
    std::pair<at::Tensor, at::Tensor> largest_of(
        const at::Tensor& x, const std::vector<Spans>& by, bool places
    );

}  // namespace knn::face
