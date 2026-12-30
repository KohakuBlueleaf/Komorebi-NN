// One CPU's library of test_grid.py: an attention's commands one after the other, each
// CPU going to the next as soon as it may, as kernels.py has them.
#include "grid_metal.h"

#if CPU >= 3
#include "attention/flow_movers.hpp"
#include "common/leave.hpp"
#else
#include "attention/attend.hpp"
#endif

extern "C" __attribute__((visibility("default"))) void cpu_runs(
    grid::Core* core,
    grid::Card* of,
    uint32_t number,
    uint32_t at,
    const uint32_t* blocks,
    uint32_t count
) {
    using namespace grid;
    mine = core;
    card = of;
    me = number;
    base = at;
    set_interfaces();
    for (uint32_t n = 0; n < count; ++n) {
        if (n >= nn::kFlowOpen) {  // the queue holds a command back until then
            wait_for(
                [&] {
                    return card->ended[n - nn::kFlowOpen] == 5 * mine->cores;
                },
                "waits for the commands before"
            );
        }
#if CPU >= 3
        km::Movement movement;
        km_command_t command;
        const auto& p = *reinterpret_cast<const nn::Attention*>(uintptr_t(blocks[n]));
        const uint32_t words = base + kFlow + n % nn::kFlowOpen * nn::kFlowLine;
        if (!nn::enter(movement, command)) {
            fail("does not enter");
        }
#if CPU == 3
        if (
            !nn::bring_keys(movement, p, blocks[n], base, words, kWords, kReadyA) ||
            !nn::leave(movement, kLeftA, kLeftB)
        ) {
            fail("gave up");
        }
#else
        if (!nn::bring_values(
            movement, p, base, words, kReadyB, kCame, kGivenOn, kMade
        ) ||
            !nn::leave(movement, kLeftA, kLeftB)) {
            fail("gave up");
        }
        nn::clear_flow(words);
#endif
#else
        km::Compute compute;
        nn::Ready ready{
            kWords, kReadyA, kReadyB, kPacked, kOthers, kCame, kMade, kStepped
        };
        ready.given = kGivenOn;
        if (!nn::make_attention(
            compute,
            me,
            base,
            {{kA16, kOthers}, {kB16, kOthers}, kOthers, kOthers, kSums},
            ready
        )) {
            fail("gave up");
        }
#endif
        ++card->ended[n];
    }
}
