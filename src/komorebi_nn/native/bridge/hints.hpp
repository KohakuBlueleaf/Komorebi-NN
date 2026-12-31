// What a graph has seen of the call it makes, and the call cannot: who reads its result.
#pragma once

namespace knn {

    struct Hints {
        // An fp32 result that ends in a bf16 whatever reads it: a function may take the
        // form that is right for a bf16.
        bool shortens = false;
        // A turn along a row whose result maps read, which lie heads first: so does it.
        bool heads_first = false;
    };

    // The calling thread's.
    inline Hints& hints() {
        thread_local Hints mine;
        return mine;
    }

}  // namespace knn
