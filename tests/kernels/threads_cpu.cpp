// One CPU's library of test_threads.py: the product's code as it is.
#include <algorithm>

#include "threads_metal.h"
#if CPU < 3
#include "contract/multiply.hpp"
#else
#include "common/leave.hpp"
#include "contract/movers.hpp"
#endif

extern "C" __attribute__((visibility("default"))) void cpu_runs(
    Machine* all, uint32_t core
) {
    begins(all, core);
    const uint32_t l1 = l1_of(core);
#if CPU < 3
    km::Compute compute;
    const nn::Formats formats{{kA16, kA32}, {kB16, kB32}, kB8, kB4, kSums};
    nn::Ready ready{kWords, kReadyA, kReadyB, kPacked, kSummed, kCame, kMade};
    ready.bias = kBias;
    ready.made_a = kMadeA;
    ready.plus = kPlus;
    ready.selected = kSelected;
#else
    km::Movement movement;
    const uint32_t cells = l1 + kCellsAt;
#endif
    // One after another, as a card's CPUs do: none waits for the others of its core.
    for (uint32_t number = 0; number < all->commands.size(); ++number) {
        bool ran = true;
        if (core < all->commands[number].cores) {
#if CPU < 3
            ran = (
                nn::make_product(compute, core, nn::address_of(kArena), formats, ready)
            );
#else
            const uint32_t words = l1 + kWordsAt + number * kWordsBytes;
            const nn::Product p = (
                *reinterpret_cast<const nn::Product*>(uintptr_t(words))
            );
            // Its cores write into one another's memory: all must have left the last.
            const km_command_t command{number ? 2u : 0, 0, 0, number + 1};
            ran = nn::enter(movement, command);
#if CPU == 3
            ran = (
                ran &&
                nn::bring_a(
                    movement, p, words, l1, cells, kWords, kSelected, kReadyA, kMadeA
                )
            );
#else
            ran = ran &&
                nn::bring_b(
                    movement,
                    p,
                    l1,
                    cells,
                    kReadyB,
                    {kBias, kSummed, kCame, kMade, kPlus}
                );
#endif
            ran = ran && nn::leave(movement, kLeftA, kLeftB);
#endif
        }
        if (!ran) {
            fail("gave up");
        }
#if CPU >= 3
        shared->left[CPU - 3]++;
        all->goes++;
#endif
    }
}
