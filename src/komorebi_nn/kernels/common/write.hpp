// A slot's pages to their banks; mover B's part: each slot, then back to mover A.
#pragma once

#include <stdint.h>

#include "lists.hpp"
#include "tokens.hpp"

namespace nn {

    // Where a piece of a result goes to DRAM.
    inline void write_slot(const Slot& slot) {
        const uint32_t part = slot.part == 0 ? slot.bytes : slot.part;
        for (uint32_t i = 0; i < slot.count; ++i) {
            noc_async_write(
                slot.data + i * slot.bytes,
                page_noc(slot.address, slot.page + i, slot.bytes, slot.offset),
                part
            );
        }
    }

    template <typename Core>
    inline bool write_slots(Core& core, uint32_t done, uint32_t freed) {
        NN_PART();
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return true;
            }
            const Slot& slot = *reinterpret_cast<const Slot*>(at);
            write_slot(slot);
            NN_EVENT(kWritten, slot.page);
            if (
                !NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter)) ||
                !give(core, freed, 1)
            ) {
                return false;
            }
        }
    }

}  // namespace nn
