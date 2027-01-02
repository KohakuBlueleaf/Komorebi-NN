// Which module a call stands in, for what crosses between the cards
// (bridge/crossings.hpp): the one whose forward runs, and in a backward the one whose
// forward made the node that runs.
#include <ATen/SequenceNumber.h>
#include <ATen/record_function.h>
#include <torch/csrc/autograd/function.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <vector>

#include "bridge/crossings.hpp"
#include "face/whose.hpp"

namespace knn::face {

    namespace {

        thread_local int t_module = -1;
        std::mutex g_lock;

        // From this number on the nodes that a thread makes are this module's.
        struct From {
            uint64_t node;
            int module;
        };

        std::map<uint64_t, std::vector<From>> g_made;  // by the thread that made them

        int module_here() {
            if (t_module >= 0) {
                return t_module;
            }
            const auto node = torch::autograd::get_current_node();
            if (!node) {
                return -1;
            }
            const std::lock_guard hold(g_lock);
            const auto at = g_made.find(node->thread_id());
            if (at == g_made.end()) {
                return -1;
            }
            const auto& all = at->second;
            const auto next = std::upper_bound(
                all.begin(), all.end(), node->sequence_nr(), [](uint64_t n, From f) {
                    return n < f.node;
                }
            );
            return next == all.begin() ? -1 : std::prev(next)->module;
        }

    }  // namespace

    int enter_module(int module) {
        const int before = std::exchange(t_module, module);
        const std::lock_guard hold(g_lock);
        auto& all = g_made[at::RecordFunction::currentThreadId()];
        const uint64_t node = at::sequence_number::peek();
        if (!all.empty() && all.back().node == node) {
            all.back().module = module;
        } else {
            all.push_back({node, module});
        }
        return before;
    }

    std::vector<crossings::Crossing> note_crossings(bool on) {
        crossings::module_here = &module_here;
        auto noted = crossings::note(on);
        if (!on) {
            const std::lock_guard hold(g_lock);
            g_made.clear();
        }
        return noted;
    }

}  // namespace knn::face
