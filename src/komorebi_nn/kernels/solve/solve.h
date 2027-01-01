// A triangular system for many matrices, the block of `solve`: X of L X = B or of
// U X = B, fp32 tiles of up to 64 rows. A part is up to four columns of tiles of one
// matrix of B; a core makes whole parts, and no part waits for another.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    constexpr uint32_t kSolveMost = 64;     // rows
    constexpr uint32_t kSolveColumns = 4;   // of tiles, of a part
    constexpr uint32_t kSolveFactors = 4;   // tiles of one triangular matrix
    constexpr uint32_t kSolveTogether = 8;  // tiles of a part: all registers

    struct TileSolve {
        uint32_t a, b, y;   // bank addresses
        uint32_t matrices;  // of B
        uint32_t a_step;    // pages from a matrix of A to the next; 0: one for all
        uint32_t rows;      // 1 .. kSolveMost
        uint32_t wide;      // columns of tiles of B
        uint8_t backwards;  // 1: from the last row to the first
        uint8_t turned;     // 1: row i's factor of row k lies at (k, i)
        uint8_t unit;       // 1: the diagonal is ones, whatever lies there
        uint8_t pad;

        uint32_t tall() const {  // tiles
            return (rows + 31) / 32;
        }

        uint32_t parts() const {  // of a matrix
            return (wide + kSolveColumns - 1) / kSolveColumns;
        }

        // The first part of core `rank` of `size`.
        uint32_t first(uint32_t rank, uint32_t size) const {
            const uint32_t all = matrices * parts();
            return all / size * rank + all % size * rank / size;
        }
    };

    // A part, read, solved and written together.
    struct SolvePart {
        uint32_t factors;  // L1: A's tiles, by rows
        uint32_t values;   // L1: B's tiles by rows, and X's in their place
        uint32_t page;     // the first of them in B and in X
        uint16_t tall, columns;
    };

    static_assert(sizeof(SolvePart) == 16);

    // The arena: the block, the parts' words, the matrices and the parts.
    constexpr uint32_t kSolvePlaces = 4;
    constexpr uint32_t kSolvePartsAt = 64;
    constexpr uint32_t kSolveFactorsAt = 1024;
    constexpr uint32_t kSolveValuesAt = (
        kSolveFactorsAt + kSolvePlaces * kSolveFactors * 4096
    );

    static_assert(sizeof(TileSolve) <= kSolvePartsAt);
    static_assert(kSolvePartsAt + kSolvePlaces * sizeof(SolvePart) <= kSolveFactorsAt);
    static_assert(
        kSolveValuesAt + kSolvePlaces * kSolveTogether * 4096 <= kArenaLeast
    );

}  // namespace nn
