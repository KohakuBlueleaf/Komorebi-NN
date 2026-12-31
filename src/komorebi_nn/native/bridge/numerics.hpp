// The precision of the calls, as each thread's own scopes: what a call reads when it is
// made and keeps, whatever is set when it runs.
#pragma once

#include <cstdint>

namespace knn {

    // The phases of a product of bf16 (matmul, conv, attention and their gradients):
    // bridge.hpp's bounds.
    enum class Fidelity : uint8_t { lofi, hifi2, hifi3, hifi4 };

    struct Numerics {
        Fidelity fidelity = Fidelity::hifi2;
        bool approx = false, strict = false;
    };

    namespace numerics {

        // The calling thread's: its innermost scope; without one, in a backward pass (a
        // thread of autograd's own) the scope opened last by any thread; else the
        // process's, HiFi2 or what KOMOREBI_NN_FIDELITY names.
        Numerics current();
        void push(const Numerics& now);
        void pop();
        // Whether functions that go from bf16 to bf16 take their short forms (expr.hpp):
        // at HiFi4 none does.
        inline bool shortens() {
            return current().fidelity != Fidelity::hifi4;
        }
        // How to tell that the calling thread runs a backward pass.
        void set_backward(bool (*probe)());

    }  // namespace numerics

}  // namespace knn
