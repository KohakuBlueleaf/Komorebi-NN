// Mover B's part of a move: each whole page to its bank, then its slot back to mover A.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "lists.hpp"

namespace nn {

    template <typename Core>
    inline bool write_slots(Core& core, uint32_t done, uint32_t freed) {
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return true;
            }
            const Slot& slot = *reinterpret_cast<const Slot*>(at);
            noc_async_write(
                slot.data, page_noc(slot.address, slot.page, slot.bytes, 0), slot.bytes
            );
            if (!core.flushed(km::kFlushSent, km::kStWriter) || !give(core, freed, 1)) {
                return false;
            }
        }
    }

}  // namespace nn
