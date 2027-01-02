// A long line sorted by one exchange: every CPU of compute sorts a run in L1, splitters
// picked from samples of the runs cut all of them into as many ranges as there are
// runs, and every core takes its ranges out of the other cores' L1 and ends them there.
// DRAM is read once and written once.
#pragma once

#include <stdint.h>

#include "sort.h"

namespace nn {

    constexpr uint32_t kSplitWays = 3;  // runs, and ranges, of a core: one a CPU
    constexpr uint32_t kMostTeam = 128;
    constexpr uint32_t kExRuns = kMostTeam * kSplitWays;
    constexpr uint32_t kMostSamples = 128;  // of a run

    // The block. Every line of n elements is cut into units of `span`, each sorted by
    // itself by a team of cores; team g of `teams` has the units g, g + teams, ...
    struct SortExchange {
        uint8_t type, descending;
        uint8_t last;     // 1: writes values, else keys
        uint8_t samples;  // of a run
        uint32_t source, first;
        uint32_t values, places;
        uint32_t lines, n, keep;  // the first `keep` of a unit are written
        uint32_t span;
        uint32_t to_pages;  // of a unit where it is written
        uint32_t teams, team;
    };

    // Elements of a unit, and where its runs begin: run r of `runs`.
    inline uint32_t run_start(uint32_t n, uint32_t team, uint32_t run) {
        const uint32_t core = run / kSplitWays, t = run - core * kSplitWays;
        const uint32_t from = n * core / team, to = n * (core + 1) / team;
        return core == team ? n : from + (to - from) * t / kSplitWays;
    }

    // Where sample i of a run of `n` lies. Runs begin at different parts of a step:
    // runs that are all alike would else be sampled at the same few values.
    inline uint32_t sample_at(uint32_t run, uint32_t i, uint32_t n, uint32_t samples) {
        return ((i << 8 | (run * 159 & 255)) * n) / (samples << 8);
    }

    // A sample, and the first element of a range: all before it by (key, run, place in the run) belong
    // to the ranges before. So equal keys are divided too.
    struct Splitter {
        uint32_t key;
        uint16_t run, at;
    };

    enum ExchangeStep : uint32_t { kSortRuns, kPickSplitters, kCutRuns, kEndRanges };

    struct ExchangeJob {
        uint32_t step;
        uint32_t rank;   // in the team
        uint32_t n;      // elements of the unit
        uint32_t place;  // of the unit's first in its line
        uint32_t from;   // kSortRuns: the core's first value in L1
        uint32_t start;  // kEndRanges: the rank of its first element in the unit
        uint32_t page;   // the unit's first page written
        uint32_t pad;
    };

    // Part of a result: `count` elements, the first of them `start` behind page `page`.
    struct ExchangePiece {
        uint32_t data, places, start, count;
    };

    // The arena, in bytes.
    constexpr uint32_t kExJobAt = 256;
    constexpr uint32_t kExPiecesAt = 512;     // kSplitWays of them, then the page
    constexpr uint32_t kExSamplesAt = 1024;   // this core's, in order
    constexpr uint32_t kExSplittersAt = 4096;  // the team's, each at its range's place
    constexpr uint32_t kExCutsAt = 7168;      // rows of 4 u16: where a range begins in
                                              // each of this core's runs
    constexpr uint32_t kExTakenAt = 10304;    // the rows of its ranges, of every core
    constexpr uint32_t kExTakenBytes = 48;
    constexpr uint32_t kExSegmentsAt = 16448;  // where each run's part lies in L1
    constexpr uint32_t kExPartsAt = 17984;     // for each CPU: its run's samples, then
                                               // where it looks, then its range's parts
    constexpr uint32_t kExPartsBytes = (kExRuns + 1) * 8;
    constexpr uint32_t kExDataAt = 28672;
    // Two areas of keys and places: the runs lie in the first while the second takes
    // what comes; then each is the other's scratch.
    constexpr uint32_t kExRoom = ((kArenaLeast - 256 - kExDataAt) / 16) & ~63u;
    constexpr uint32_t kExGap = 16;  // elements between two ranges
    constexpr uint32_t kExMost = kExRoom - 3 * kExRuns - 128;  // a core can take

    inline uint32_t ex_area(uint32_t arena, uint32_t which) {
        return arena + kExDataAt + which * 8 * kExRoom;
    }

    // Words of the other cores, one a core and phase, in `mail`: each waits for what all
    // cores of the team did in the phase before and for nothing later, so no two wait
    // for each other. A word is the command's and the unit's: none is ever cleared.
    enum ExchangePhase : uint32_t { kRunsSorted, kSplittersCame, kRunsCut, kRangesTaken };

    // Both top bits: no scatter's notice has them so.
    inline uint32_t phase_mark(uint32_t sequence, uint32_t turn) {
        return 0xC0000000u | (sequence & 0x3FFFF) << 12 | turn;
    }

    constexpr uint32_t kExTurns = 4096;

    // The most elements a core can be given of a unit that is `each` a core. A splitter
    // misses its rank by less than one step of each run.
    inline uint32_t most_taken(uint32_t each, uint32_t team, uint32_t samples) {
        return each + each * team / samples + 2 * kSplitWays * team;
    }

    static_assert(sizeof(SortExchange) <= kExJobAt);
    static_assert(sizeof(Splitter) == 8 && sizeof(ExchangePiece) == 16);
    static_assert(kExSamplesAt + kSplitWays * kMostSamples * sizeof(Splitter) <= kExSplittersAt);
    static_assert(kMostSamples * sizeof(Splitter) <= kExPartsBytes);
    static_assert(kExSplittersAt + kExRuns * sizeof(Splitter) <= kExCutsAt);
    static_assert(kExCutsAt + (kExRuns + 1) * 8 <= kExTakenAt);
    static_assert(kExTakenAt + kMostTeam * kExTakenBytes <= kExSegmentsAt);
    static_assert(kExSegmentsAt + kExRuns * 4 <= kExPartsAt);
    static_assert(kExPartsAt + kSplitWays * kExPartsBytes <= kExDataAt);

}  // namespace nn
