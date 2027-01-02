// Eager calls held back until the next ones are known, and given together with them
// where that is fewer commands: torch.compile's joining (bridge/joined.hpp) without a
// graph. Held are kept calls (kept.hpp) of one command with one new result, while the
// cards have others to do. docs/internals/queue.md, "Calls held".
#pragma once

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
        Piece piece;                 // its tensors over a storage that is none
        std::vector<size_t> places;  // of each: where it is among those outside
        size_t result = 0;           // and where the result is
        bool rounds = false;  // a cast to bf16: who reads it is to see it rounded
        // No call goes on from it: it is not held any more.
        mutable std::atomic<bool> alone{false};
    };

    // `list`, just recorded by `from`, as one; null: it cannot be held.
    std::shared_ptr<const Single> single_of(
        std::shared_ptr<const Listed> list, const Recorder& from
    );

    // Holds the call and lays its result, in `into` or a new tensor; none: it is to be
    // given now.
    std::optional<at::Tensor> hold(
        const std::shared_ptr<const Single>& call,
        Listed::Given given,
        const at::Tensor* into = nullptr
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
