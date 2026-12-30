// One CPU's library of test_threads.py: the product's compute code as it is.
#include "threads_metal.h"
#include "contract/multiply.hpp"

extern "C" __attribute__((visibility("default"))) void cpu_runs(
    Shared* all, const nn::Product* p, uint32_t core, uint32_t arena
) {
    shared = all;
    units = 0;
    dice = all->seed * 3 + CPU;
    for (Interface& each : interfaces) {
        each = {};
    }
    if (CPU != 1) {  // math sets no buffer up
        interfaces[kArena] = {arena, arena};
    }
    const nn::Seat here(*p, core);
    const nn::Formats formats{{kA16, kA32}, {kB16, kB32}, kB8, kB4, kSums};
    nn::Ready ready{0, kReadyA, kReadyB, kPacked, kSummed, kCame, kMade};
    ready.bias = kBias;
    ready.made_a = kMadeA;
    ready.plus = kPlus;
    km::Compute compute;
    const uint32_t at = nn::address_of(kArena);
    if (here.in && !nn::Multiplier(compute, *p, here, at, formats, ready).run()) {
        fail("gave up");
    }
}
