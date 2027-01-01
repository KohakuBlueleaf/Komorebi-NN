// Whether an attention's deal finds the cheapest of the cuts that fit a core, by its
// own estimate: it is held against every cut of a plain walk through all of them. A
// search that does not know what fits ends at a single row a core where heads are wide,
// and reads their keys a hundred times.
#include <algorithm>
#include <cstdio>

#include "plan/attention.hpp"

using namespace nn;
using namespace nn::plan;

namespace {
    constexpr uint32_t kCores = 120;

    uint64_t time_of(const Attention& p) {
        const nn_shapes shapes{
            p.heads,
            p.rows,
            p.keys,
            p.share,
            p.head,
            p.value,
            p.block_keys,
            p.causal,
            kCores,
            {}
        };
        const nn_works works = nn_works_of(&shapes, &p);
        return nn_time(&shapes, &p, &works);
    }

    // The least time of all cuts with two places for queries.
    uint64_t least_of(Attention p, uint32_t arena) {
        uint64_t least = ~uint64_t{0};
        p.slots_q = 2;
        p.full = p.heads;
        for (const uint32_t block : {3, 6, 9, 12}) {
            p.block_keys = block;
            p.first_keys = kStep;
            for (uint32_t across = 1; across <= 8; ++across) {
                p.across = across;
                for (uint32_t rows = 1; rows <= std::min(p.rows, kTurnRows); ++rows) {
                    p.pieces = p.others = up(p.rows, rows);
                    p.block_rows = rows;
                    p.lines = std::min(kCores / across, p.heads * p.pieces);
                    if (!lay_out(p, arena)) {
                        break;
                    }
                    const uint32_t most = std::min<uint32_t>(p.pieces, p.lines);
                    for (const uint32_t chain : {1, 2, 3, 5, 10, 20, 40}) {
                        const bool hands = chain > 1 && !p.causal;
                        for (uint8_t one = 0; one <= hands && chain <= most; ++one) {
                            p.chain = chain;
                            p.one_reads = one;
                            least = std::min(least, time_of(p));
                        }
                    }
                }
            }
        }
        return least;
    }
}  // namespace

int main() {
    uint32_t held = 0, wrong = 0;
    for (const uint32_t arena : {819200u, kArenaLeast}) {
        for (const uint8_t causal : {0, 1}) {
            for (const uint32_t heads : {1, 2, 4, 10}) {
                for (const uint32_t rows : {32, 128, 512, 2048}) {
                    for (const uint32_t wide : {2, 4, 8, 12, 16, 20}) {
                        Attention p{};
                        p.heads = heads;
                        p.rows = p.keys = rows;
                        p.share = 1;
                        p.head = p.value = wide;
                        p.causal = p.weights.causal = causal;
                        const uint64_t least = least_of(p, arena);
                        const bool deals = deal(p, kCores, arena);
                        const uint64_t time = deals ? time_of(p) : 0;
                        ++held;
                        // chains between those walked here make no more of it
                        if (!deals || time > least + least / 50) {
                            ++wrong;
                            std::printf(
                                "%u heads, %u rows, %u tiles wide%s: %llu us, %llu is "
                                "there; %u rows a core, %u lines of %u\n",
                                heads,
                                32 * rows,
                                wide,
                                causal ? ", causal" : "",
                                static_cast<unsigned long long>(time / 1000),
                                static_cast<unsigned long long>(least / 1000),
                                p.block_rows,
                                p.lines,
                                p.across
                            );
                        }
                    }
                }
            }
        }
    }
    std::printf("%u deals, %u dearer than a cut that is there\n", held, wrong);
    return wrong != 0;
}
