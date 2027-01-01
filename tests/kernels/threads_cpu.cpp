// One CPU's library of test_threads.py: the product's code as it is.
#include <algorithm>

#include "threads_metal.h"
#if CPU < 3
#include "contract/multiply.hpp"
#else
#include "common/leave.hpp"
#include "contract/movers.hpp"
#endif

namespace {
    constexpr uint32_t kMapBytes = 1 << 19, kMapBlock = 1 << 18, kMark = 0x4D415053;

    // Every so many words of a map's room: its block, then its pages.
    void marks(uint32_t first, uint32_t end, bool write) {
        for (uint32_t at = first; at < end; at += 1024) {
            uint32_t& word = word_at(l1_of(me) + at);
            if (write) {
                word = kMark + at;
            } else if (word != kMark + at) {
                fail("finds a map's room overwritten that it still uses");
            }
        }
    }

    // This CPU's part of a map that goes ahead (common/ahead.h): mover A leaves it with
    // its tokens still to come and its room in use, and the next command begins.
#if CPU < 3
    void map(const km::Compute& compute, const MapBefore& what) {
        compute.wait_front<false>(kWork, 1);
        marks(0, kMapBlock, false);
#if CPU == 2
        dawdle();
        marks(kMapBlock, kMapBytes, true);
        for (uint32_t i = 0; i < what.drained; ++i) {
            dawdle();
            compute.reserve_back(kDrained, 1);
            cb_push_back(kDrained, 1);
        }
        compute.reserve_back(kDone, 1);
        cb_push_back(kDone, 1);
#else  // these can still be in the block when pack has given its last token
        wait_for(
            [] {
                return finished(l1_of(me) + kLiveAt, km::kRolePack) > ended;
            },
            "waits for pack to end a map"
        );
        if (chance(4)) {
            usleep(500);
        }
        marks(0, kMapBlock, false);
#endif
        cb_pop_front(kWork, 1);
    }
#else
    void map(km::Movement& movement, const MapBefore& what) {
#if CPU == 3
        nn::Way<km::Movement> way(movement, kLeftA, kFreed, kDrained);
        uint32_t at = 0;
        way.claim(kMapBytes, nn::kArenaLeast, at);
        if (at != 0) {
            fail("finds no room for a map behind a product");
        }
        marks(0, kMapBlock, true);
        nn::give(movement, kWork, 1);
        way.leave(at, kMapBytes, what.freed, what.drained);
#else
        uint32_t word = 0;
        nn::take(movement, kDone, word);
        for (uint32_t i = 0; i < what.freed; ++i) {
            dawdle();
            marks(kMapBlock, kMapBytes, false);
            nn::give(movement, kFreed, 1);
        }
#endif
    }
#endif
}  // namespace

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
    ready.bias_a = kBiasA;
    ready.made_a = kMadeA;
    ready.plus = kPlus;
    ready.selected = kSelected;
#else
    km::Movement movement;
    const uint32_t cells = l1 + kCellsAt;
#if CPU == 3
    nn::begin_alone(kLeftA);  // as `clear` does after a load
#endif
#endif
    // One after another, as a card's CPUs do: none waits for the others of its core.
    for (uint32_t number = 0; number < all->commands.size(); ++number) {
        bool ran = true;
        const bool mine = core < all->commands[number].cores;
        const uint32_t place = all->places[number];
        const MapBefore& before = all->maps[number];
        if (mine && before.freed != 0) {
#if CPU < 3
            map(compute, before);
#else
            map(movement, before);
#endif
            ends_command();
        }
#if CPU >= 3
        shared->left[CPU - 3]++;
        all->goes++;
#endif
        if (mine) {
#if CPU < 3
            ran = (
                nn::make_product(
                    compute, core, place, nn::address_of(kArena), formats, ready
                )
            );
#else
            const uint32_t words = l1 + kWordsAt + number * kWordsBytes;
            const nn::Product p = (
                *reinterpret_cast<const nn::Product*>(uintptr_t(words))
            );
            // Its cores write into one another's memory: all must have left the last
            // product, and the map after it. None of them writes its b.
            const km_command_t command{
                number ? 6u : 2u, 0, 0, number * 2 + 2, nn::owns_b(p) ? 1u : 0u
            };
#if CPU == 3
            ran = nn::alone(movement, kLeftA) &&
                nn::bring_a(
                    movement,
                    p,
                    place,
                    words,
                    l1,
                    cells,
                    kWords,
                    kSelected,
                    kReadyA,
                    kBiasA,
                    kMadeA,
                    [&] {
                        return nn::has_left(movement, command);
                    },
                    [&] {
                        return nn::wait_early(movement, command);
                    },
                    [&] {
                        return nn::wait_before(movement, command);
                    }
                );
#else
            ran = nn::bring_b(
                movement,
                p,
                place,
                l1,
                cells,
                kReadyB,
                {kBias, kSummed, kCame, kMade, kPlus},
                [&] {
                    return nn::has_left(movement, command);
                },
                [&] {
                    return nn::wait_early(movement, command);
                },
                [&] {
                    return nn::enter(movement, command);
                }
            );
#endif
            ran = ran && nn::leave(movement, kLeftA, kLeftB);
#endif
            ends_command();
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
