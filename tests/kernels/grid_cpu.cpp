// One CPU's library of test_grid.py: an attention's commands one after the other, each
// CPU going to the next as soon as it may, as kernels.py has them.
#define NN_GRID
#include "grid_metal.h"

#if CPU >= 3
#include "attention/flow_movers.hpp"
#include "common/leave.hpp"
#else
#include "attention/attend.hpp"
#endif

namespace {
    // Every so many words of the arena, no numbers to an attention.
    void marks(bool write) {
        for (uint32_t at = 0; at < 3 * grid::kArena / 4; at += 1024) {
            auto* const word = (
                reinterpret_cast<volatile uint32_t*>(uintptr_t(base + at))
            );
            if (write) {
                *word = 0x7FC00000 | at >> 10;
            } else if (*word != (0x7FC00000 | at >> 10)) {
                fail("finds the arena overwritten that it still reads");
            }
        }
    }

    // This CPU's part of a command whose movers meet while unpack and math are still in
    // its block: they read the arena after pack has given its last token.
#if CPU < 3
    void stays(km::Compute& compute) {
        uint32_t word = 0;
        nn::take(compute, grid::kWords, word);
#if CPU == 2
        nn::give(compute, grid::kMade, 1);
#else
        wait_for(
            [] {
                return finished(base + grid::kLive, km::kRolePack) > ended;
            },
            "waits for pack to end a command"
        );
        usleep(300);
        marks(false);
#endif
    }
#else
    void stays(km::Movement& movement) {
        const km_command_t command;
        uint32_t word = 0;
#if CPU == 3
        nn::enter(movement, command, grid::kLeftA);
        marks(true);
        nn::give(movement, grid::kWords, 1);
#else
        nn::enter(movement, command);
        nn::take(movement, grid::kMade, word);
#endif
        nn::leave(movement, grid::kLeftA, grid::kLeftB);
    }
#endif
}  // namespace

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
    ended = produces = 0;
    set_interfaces();
    for (uint32_t n = 0; n < count; ++n) {
#if CPU >= 3
        // what the queue has a command wait for: the one that had its words
        const auto before = [&] {
            wait_for(
                [&] {
                    return (
                        n < nn::kFlowOpen ||
                        card->ended[n - nn::kFlowOpen] == 5 * mine->cores
                    );
                },
                "waits for the commands before"
            );
            return waited = true;
        };
        km::Movement movement;
        const km_command_t command;
        if ((n + me) % 2 != 0) {
            stays(movement);
            ends_command();
        }
        const auto& p = *reinterpret_cast<const nn::Attention*>(uintptr_t(blocks[n]));
        const uint32_t words = base + kFlow + n % nn::kFlowOpen * nn::kFlowLine;
#if CPU == 3
        if (
            !nn::alone(movement, kLeftA) ||
            !nn::bring_keys(
                movement, p, blocks[n], base, words, kWords, kReadyA, kOwned, before
            ) ||
            !nn::leave(movement, kLeftA, kLeftB)
        ) {
            fail("gave up");
        }
#else
        if (!nn::bring_values(
            movement, p, base, words, kReadyB, kCame, kSummed, kMade, before
        ) ||
            !nn::leave(movement, kLeftA, kLeftB)) {
            fail("gave up");
        }
        nn::clear_flow(words);
#endif
        waited = false;
#else
        km::Compute compute;
        if ((n + me) % 2 != 0) {
            stays(compute);
            ends_command();
        }
        nn::Ready ready{
            kWords,
            kReadyA,
            kReadyB,
            kPacked,
            kSummed,
            kCame,
            kMade,
            kStepped,
            0,
            0,
            0,
            0,
            0,
            kOwned
        };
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
        ends_command();
        ++card->ended[n];
    }
}
