// What a mover does side by side: parts that each go a step on where they can.
#pragma once

#include "tokens.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Steps `parts` until all are done; false: none could go on for too long.
    template <typename Core, typename... Parts>
    inline bool run_all(Core& core, Parts&... parts) {
        const auto step = [&] {
            uint32_t goes = 0;
            [[maybe_unused]] uint32_t number = 0;
            ((goes |= NN_STEP(parts, number++)), ...);
            // A part may end in a step that says nothing went on, and be the last to.
            return goes != 0 || (parts.done() && ...);
        };
        while (!(parts.done() && ...)) {
            if (step()) {
                continue;
            }
            NN_WAITING(parts);
            if (!core.wait(step)) {
                return false;
            }
        }
        (parts.clear(), ...);
        return true;
    }

}  // namespace nn

#endif
