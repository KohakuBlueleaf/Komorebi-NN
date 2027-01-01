// The movers' parts of a triangular system: A reads a core's parts and their matrices,
// B writes the results.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "solve.h"

namespace nn {

    template <typename Core>
    class SolveReader {
    public:
        SolveReader(Core& core, const TileSolve& p, uint32_t arena) :
            core_(core), p_(p), arena_(arena) {
        }

        bool run(uint32_t work, uint32_t freed, uint32_t rank, uint32_t size) {
            const uint32_t first = p_.first(rank, size), end = p_.first(rank + 1, size);
            uint32_t word = 0, matrix = ~0u;
            for (uint32_t part = first; part != end; ++part) {
                const uint32_t begun = part - first;
                if (begun >= kSolvePlaces && !take(core_, freed, word)) {
                    return false;
                }
                // Parts of at most the last kSolvePlaces matrices are at hand, so the
                // place of a new one is free.
                const uint32_t m = part / p_.parts(), a = p_.a_step ? m : 0;
                if (a != matrix) {
                    matrix = a;
                    held_ = (held_ + 1) % kSolvePlaces;
                    read_factors(a * p_.a_step);
                }
                const uint32_t at = read(begun % kSolvePlaces, m, part % p_.parts());
                if (
                    !NN_TIMED(kReads, core_.flushed(km::kFlushReads, km::kStReader)) ||
                    !give(core_, work, at)
                ) {
                    return false;
                }
            }
            const uint32_t all = end - first;  // the last parts' places
            for (uint32_t i = all < kSolvePlaces ? all : kSolvePlaces; i != 0; --i) {
                if (!take(core_, freed, word)) {
                    return false;
                }
            }
            return give(core_, work, kEnd);
        }

    private:
        void page(uint32_t from, uint32_t page, uint32_t to) {
            noc_async_read(page_noc(from, page, 4096, 0), to, 4096);
        }

        // The matrix' tiles, without the one on the other side of its diagonal.
        void read_factors(uint32_t first) {
            const uint32_t to = factors_at();
            const uint32_t tall = p_.tall(), none = p_.backwards != p_.turned ? 2 : 1;
            for (uint32_t i = 0; i < tall * tall; ++i) {
                if (tall == 1 || i != none) {
                    page(p_.a, first + i, to + i * 4096);
                }
            }
        }

        // Part `part` of matrix `m` into place `place`; its words.
        uint32_t read(uint32_t place, uint32_t m, uint32_t part) {
            const uint32_t at = arena_ + kSolvePartsAt + place * sizeof(SolvePart);
            SolvePart& words = *reinterpret_cast<SolvePart*>(at);
            const uint32_t tall = p_.tall(), column = part * kSolveColumns;
            const uint32_t left = p_.wide - column;
            const uint32_t columns = left < kSolveColumns ? left : kSolveColumns;
            const uint32_t first = m * tall * p_.wide + column;
            const uint32_t to = arena_ + kSolveValuesAt + place * kSolveTogether * 4096;
            words = {
                factors_at(),
                to,
                first,
                static_cast<uint16_t>(tall),
                static_cast<uint16_t>(columns)
            };
            for (uint32_t i = 0; i < tall * columns; ++i) {
                page(
                    p_.b, first + i / columns * p_.wide + i % columns, to + i * 4096
                );
            }
            return at;
        }

        uint32_t factors_at() const {
            return arena_ + kSolveFactorsAt + held_ * kSolveFactors * 4096;
        }

        Core& core_;
        const TileSolve p_;  // where this CPU reads it at once
        const uint32_t arena_;
        uint32_t held_ = kSolvePlaces - 1;  // the place of the matrix at hand
    };

    template <typename Core>
    __attribute__((noinline)) bool read_solve(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        if (block.bytes != sizeof(TileSolve)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(TileSolve) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        invalidate_l1_cache();
        const TileSolve& p = *reinterpret_cast<const TileSolve*>(arena);
        return (
            give(core, work, arena) &&
            SolveReader<Core>(core, p, arena).run(work, freed, rank, size)
        );
    }

    template <typename Core>
    __attribute__((noinline)) bool write_solve(
        Core& core, uint32_t arena, uint32_t done, uint32_t freed
    ) {
        NN_PART();
        const TileSolve& p = *reinterpret_cast<const TileSolve*>(arena);
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return true;
            }
            const SolvePart part = *reinterpret_cast<const SolvePart*>(at);
            for (uint32_t i = 0; i < part.tall * part.columns; ++i) {
                const uint32_t row = i / part.columns, column = i % part.columns;
                noc_async_write(
                    part.values + i * 4096,
                    page_noc(p.y, part.page + row * p.wide + column, 4096, 0),
                    4096
                );
            }
            if (
                !NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter)) ||
                !give(core, freed, 1)
            ) {
                return false;
            }
        }
    }

}  // namespace nn
