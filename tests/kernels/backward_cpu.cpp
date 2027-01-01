// One CPU's library of test_backward.py: a command of an attention's gradients, in
// either way, as kernels.py has it.
#define NN_GRID
#include "grid_metal.h"

#if CPU >= 3
#include "attention/backward_movers.hpp"
#include "attention/long_movers.hpp"
#else
#include "attention/backward.hpp"
#include "attention/long.hpp"
#endif

extern "C" __attribute__((visibility("default"))) void cpu_runs(
    grid::Core* core,
    grid::Card* of,
    uint32_t number,
    uint32_t at,
    const uint32_t* blocks,
    uint32_t
) {
    using namespace grid;
    mine = core;
    card = of;
    me = number;
    base = at;
    ended = produces = 0;
    set_interfaces();
    const uint32_t block = blocks[0];
    // behind the block: whether it is a LongBackward
    const bool is_long = *reinterpret_cast<const uint32_t*>(uintptr_t(block + 1024));
#if CPU >= 3
    const auto& once = (
        *reinterpret_cast<const nn::AttentionBackward*>(uintptr_t(block))
    );
    const auto& side = *reinterpret_cast<const nn::LongBackward*>(uintptr_t(block));
    km::Movement movement;
    waited = true;
#if CPU == 3
    const bool ok = (
        is_long
            ? nn::bring_long_rows(movement, side, block, base, kWords, kReadyA)
            : nn::bring_backward_rows(movement, once, block, base, kWords, kReadyA)
    );
#else
    const uint32_t cells = base + kFlow;
    const bool ok = (
        is_long
            ? nn::cast_long_blocks(movement, side, base, cells, kReadyB, kMade)
            : nn::bring_backward_keys(
                movement, once, base, cells, kReadyB, kMade, kGiven, kSummed, kCame
            )
    );
#endif
    noc_async_write_barrier();
#else
    km::Compute compute;
    const nn::Formats formats{
        {kA16, kOthers}, {kB16, kOthers}, kOthers, kOthers, kSums
    };
    const nn::Ready ready{kWords, kReadyA, kReadyB, kPacked, kSummed, kCame, kMade};
    const bool ok = (
        is_long
            ? nn::make_long(compute, me, base, formats, ready)
            : nn::make_backward(compute, me, base, formats, ready, kGiven)
    );
#endif
    if (!ok) {
        fail("gave up");
    }
}
