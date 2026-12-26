#include "bridge/numerics.hpp"

#include <atomic>
#include <cstdlib>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace knn::numerics {

    namespace {

        // Every open scope of every thread, in the order they were opened.
        std::mutex g_mutex;
        std::list<Numerics> g_open;
        std::atomic<bool (*)()> g_backward{nullptr};

        using Scope = std::list<Numerics>::iterator;

        std::vector<Scope>& scopes() {
            thread_local std::vector<Scope> own;
            return own;
        }

        Numerics of_process() {
            static const Numerics chosen = [] {
                constexpr std::string_view names[] = {"LoFi", "HiFi2", "HiFi3", "HiFi4"};
                Numerics it;
                const char* asked = std::getenv("KOMOREBI_NN_FIDELITY");
                if (asked == nullptr || *asked == 0) {
                    return it;
                }
                for (int i = 0; i < 4; ++i) {
                    if (names[i] == asked) {
                        it.fidelity = Fidelity(i);
                        return it;
                    }
                }
                throw std::invalid_argument(
                    "KOMOREBI_NN_FIDELITY is LoFi, HiFi2, HiFi3 or HiFi4, not " +
                    std::string(asked)
                );
            }();
            return chosen;
        }

    }  // namespace

    Numerics current() {
        if (!scopes().empty()) {
            return *scopes().back();
        }
        const auto backward = g_backward.load();
        if (backward != nullptr && backward()) {
            const std::lock_guard lock(g_mutex);
            if (!g_open.empty()) {
                return g_open.back();
            }
        }
        return of_process();
    }

    void push(const Numerics& now) {
        const std::lock_guard lock(g_mutex);
        scopes().push_back(g_open.insert(g_open.end(), now));
    }

    void pop() {
        if (scopes().empty()) {
            throw std::logic_error("this thread has no scope of numerics open");
        }
        const std::lock_guard lock(g_mutex);
        g_open.erase(scopes().back());
        scopes().pop_back();
    }

    void set_backward(bool (*probe)()) {
        g_backward = probe;
    }

}  // namespace knn::numerics
