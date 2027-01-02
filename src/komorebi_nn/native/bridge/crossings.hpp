// What crosses between the cards, and for whom. Noted only while somebody asks: a call
// then says which exchange it makes, and the queue gives the commands of an exchange
// its number, by which their times are found.
#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "bridge/tensor.hpp"

namespace knn::crossings {

    // A tensor's part in an exchange: several may cross in one.
    struct Crossing {
        uint64_t exchange;  // from 1 on; Timed::exchange of its commands
        const char* op;     // torch's operator, or null
        const char* kind;   // gathered, moved (to another split), summed (terms)
        bool weight;        // of a parameter, not of what the calls make
        int module;         // as module_here gave it
        int64_t bytes;      // over the links, all cards together
    };

    inline std::atomic<bool> g_asked{false};

    inline bool asked() {
        return g_asked.load(std::memory_order_relaxed);
    }

    // Notes from now on, or no longer; gives what was noted since the last.
    std::vector<Crossing> note(bool on);

    // Which module the calling thread runs; -1: none. The torch side sets it.
    inline int (*module_here)() = nullptr;

    // Whose a result is that crosses later.
    struct Maker {
        const char* op = nullptr;
        int module = -1;

        // The call being made; nothing while nobody asks.
        static Maker here();
    };

    // For its lifetime the calling thread's commands belong to one exchange.
    class Exchange {
    public:
        Exchange();
        ~Exchange();
        Exchange(const Exchange&) = delete;
        Exchange& operator=(const Exchange&) = delete;

        // `in` goes to `at`.
        void add(const Tensor& in, Placement at, int cards, const Maker& maker) const;

        void add(const Tensor& in, Placement at, int cards) const {
            if (number_ != 0) {
                add(in, at, cards, Maker::here());
            }
        }

        // The one the calling thread is in, or 0.
        static uint64_t current();

    private:
        uint64_t number_ = 0, before_ = 0;
    };

}  // namespace knn::crossings
