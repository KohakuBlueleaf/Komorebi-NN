// The words other cores write to say that a chunk, a sum or a free place is there. They
// are zero between commands: each core clears its own when its last message has come.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/wake.hpp"
#include "product.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    enum Cell : uint32_t {
        kValid = 0,           // of a part in L1: its number + 1
        kSend = kMostPlaces,  // the word each lane casts, and each hands on
        kFree = kSend + 4,    // words: cores that freed a part's place, by lane
        kUsed = kFree + kMostPlaces / 2,  // parts whose places this core has freed
        kPassed,  // of each lane: the last part sent on to the next rectangle, + 1
        kSide = kPassed + 2,   // of one operand; b's follow a's
        kArrived = 2 * kSide,  // sums of the block that have come
        kEmptied,              // cores whose place for this core's sums is free
        kParts,                // of a reduction: parts of bundles that have come
        kSumsAcross,           // norm/sums.h: a bit for each core whose part has come
        kSumsDown,             // and for each group whose piece has
        kTeams,                // norm/group_norm.h: the same, of four turns
        kCells = kTeams + 16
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

    // One more in a word of another core; of data: through common/wake.hpp.
    template <typename Core>
    inline void count_at(Core& core, uint32_t to, uint32_t address) {
        wake(core.core_noc(to, address), 1);
    }

    template <typename Core>
    inline void count(Core& core, uint32_t to, uint32_t cells, uint32_t which) {
        count_at(core, to, cell_at(cells, which));
    }

    // The NoC address of `address` on every core of across x down from core `first` on;
    // NoC 1 runs from the far corner to the near one.
    template <typename Core>
    inline uint64_t rect_noc(
        Core& core,
        uint32_t first,
        uint32_t across,
        uint32_t down,
        uint32_t grid_x,
        uint32_t address
    ) {
        const uint32_t last = first + (down - 1) * grid_x + across - 1;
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

    // One packet to the `others` cores of rect_noc's. It reserves no path: a
    // reservation refused on the way can stop the NoC. A core's packets to all its
    // rectangles queue behind one another on one channel, so they arrive in order, and
    // none waits in a circle while no other core's broadcast crosses their way.
    inline void broadcast(uint32_t from, uint64_t to, uint32_t bytes, uint32_t others) {
        ncrisc_noc_fast_write_any_len<noc_mode>(
            noc_index,
            write_cmd_buf,
            from,
            to,
            bytes,
            NOC_MULTICAST_WRITE_VC,
            true,   // a broadcast
            false,  // not linked
            others,
            false  // no path reserved
        );
    }

}  // namespace nn

#endif
