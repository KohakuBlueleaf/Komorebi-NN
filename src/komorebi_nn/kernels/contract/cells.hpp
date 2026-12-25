// The words other cores write to say that a chunk, a sum or a free place is there. They
// are zero between commands: each core clears its own when its last message has come.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "product.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    enum Cell : uint32_t {
        kValid = 0,              // a slot's chunk number + 1
        kFree = kMostSlots,      // cores that have freed a slot, for each lane's chunks
        kSend = 3 * kMostSlots,  // the word each lane casts
        kSide = kSend + 2,       // of one operand; b's follow a's
        kArrived = 2 * kSide,    // sums of the block that have come
        kEmptied,                // cores whose place for this core's sums is free
        kParts,                  // of a reduction: parts of bundles that have come
        kSumsAcross,             // norm/sums.h: a bit for each core whose part has come
        kSumsDown,               // and for each group whose piece has
        kTeamsAcross,            // norm/group_norm.h: the same for parts of the first
        kTeamsDown = kTeamsAcross + 2,  // cell of groups a core shares, and of the last
        kCells = kTeamsDown + 2
    };

    constexpr uint32_t kCellBytes = 16;  // a cast's source and target agree modulo 16

    inline uint32_t cell_at(uint32_t cells, uint32_t cell) {
        return cells + cell * kCellBytes;
    }

    inline uint32_t cell(uint32_t cells, uint32_t which) {
        return *l1_words(cell_at(cells, which));
    }

    inline void set_cell(uint32_t cells, uint32_t which, uint32_t word) {
        *l1_words(cell_at(cells, which)) = word;
    }

    // One more in a cell of another core.
    template <typename Core>
    inline void count(Core& core, uint32_t to, uint32_t cells, uint32_t which) {
        noc_semaphore_inc(core.core_noc(to, cell_at(cells, which)), 1);
    }

    // The NoC address of `address` on every core of a strip, from core `first` on in
    // steps of `step`; NoC 1 runs from the far corner to the near one.
    template <typename Core>
    inline uint64_t strip_noc(
        Core& core, uint32_t first, uint32_t step, uint32_t count, uint32_t address
    ) {
        const uint32_t last = first + (count - 1) * step;
        const uint64_t near = core.core_noc(noc_index == 0 ? first : last, 0);
        const uint64_t far = core.core_noc(noc_index == 0 ? last : first, 0);
        return (
            get_noc_multicast_addr(
                NOC_UNICAST_ADDR_X(near),
                NOC_UNICAST_ADDR_Y(near),
                NOC_UNICAST_ADDR_X(far),
                NOC_UNICAST_ADDR_Y(far),
                address
            )
        );
    }

}  // namespace nn

#endif
