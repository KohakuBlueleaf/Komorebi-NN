// Eager calls held back until the next ones are known, and given together with them
// where that is fewer commands: torch.compile's joining (bridge/joined.hpp) without a
// graph. Held are kept calls (kept.hpp) whose commands can be joined and whose results
// are new, while the cards have others to do. docs/internals/queue.md, "Calls held".
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ATen/ATen.h>

#include "bridge/joined.hpp"
#include "bridge/recorder.hpp"
#include "face/listed.hpp"

namespace knn::face::line {

    // A kept call that can be held.
    struct Single {
        std::shared_ptr<const Listed> list;
        std::vector<Piece> pieces;   // a command each, over a storage that is none
        std::vector<size_t> places;  // of each tensor: where it is among those outside
        std::vector<size_t> results;  // and where the results are
        bool maps = false;            // a map is among them
        bool rounds = false;  // a cast to bf16: who reads it is to see it rounded
        // No call goes on from it: it is not held any more.
        mutable std::atomic<bool> alone{false};

        bool is_result(size_t place) const {
            return std::ranges::find(results, place) != results.end();
        }
    };

    // `list`, just recorded by `from`, as one; null: it cannot be held.
    std::shared_ptr<const Single> single_of(
        std::shared_ptr<const Listed> list, const Recorder& from
    );

    // Holds the call and lays its results, in `into` or new tensors; none: it is to be
    // given now.
    std::optional<Listed::Tensors> hold(
        const std::shared_ptr<const Single>& call,
        Listed::Held given,
        Listed::Given into = {}
    );

    // Whether calls are held; returns what it was.
    bool set_on(bool on);
    // The calls that have to be open for a line to begin, and for it to go on; returns
    // what they were.
    std::pair<size_t, size_t> set_behind(size_t begins, size_t goes_on);
    // A child process has none of its parent's calls.
    void leave();
    // Drops the joint lists; false: there is none.
    bool forget();
    std::vector<std::pair<std::string, int64_t>> counts();

}  // namespace knn::face::line
