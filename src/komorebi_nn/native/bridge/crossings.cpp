#include "bridge/crossings.hpp"

#include <mutex>
#include <utility>

#include "bridge/bridge.hpp"

namespace knn::crossings {

    namespace {

        std::mutex g_lock;
        std::vector<Crossing> g_noted;
        std::atomic<uint64_t> g_number{0};

        uint64_t& number_here() {
            thread_local uint64_t number = 0;
            return number;
        }

        // What goes over the links. A term is on every card whole: each card gets its
        // share of the others', and for a sum that all have, the others' sums too.
        int64_t over_links(const Tensor& in, Placement at, int cards) {
            const int64_t bytes = bytes_of(in.dtype, in.count()), others = cards - 1;
            const bool all = at == Placement::same();
            if (in.placement.kind == Placement::kPartial) {
                return bytes * others * (all ? 2 : 1);
            }
            return all ? bytes * others : bytes * others / cards;
        }

    }  // namespace

    std::vector<Crossing> note(bool on) {
        const std::lock_guard hold(g_lock);
        g_asked = on;
        return std::exchange(g_noted, {});
    }

    Maker Maker::here() {
        if (!asked()) {
            return {};
        }
        return {current_op(), module_here ? module_here() : -1};
    }

    Exchange::Exchange() : before_(number_here()) {
        if (asked()) {
            number_ = number_here() = ++g_number;
        }
    }

    Exchange::~Exchange() {
        number_here() = before_;
    }

    void Exchange::add(
        const Tensor& in, Placement at, int cards, const Maker& maker
    ) const {
        if (number_ == 0 || in.count() == 0) {
            return;
        }
        const char* const kind =
            (in.placement.kind == Placement::kPartial ? "summed"
                 : at == Placement::same()            ? "gathered"
                                                      : "moved");
        const bool weight = in.storage && in.storage->role != Storage::Role::data;
        const int64_t bytes = over_links(in, at, cards);
        const std::lock_guard hold(g_lock);
        g_noted.push_back({number_, maker.op, kind, weight, maker.module, bytes});
    }

    uint64_t Exchange::current() {
        return number_here();
    }

}  // namespace knn::crossings
