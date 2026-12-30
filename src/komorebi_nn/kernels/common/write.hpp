// A slot's pages to their banks; mover B's part: each slot, then back to mover A.
#pragma once

#include <stdint.h>

#include "lists.hpp"
#include "tokens.hpp"

namespace nn {

    // Where a piece of a result goes to DRAM.
    inline void write_slot(const Slot& slot) {
        if (slot.half != 0) {
            for (uint32_t i = 0; i < 2 * slot.count; ++i) {
                const uint32_t at = slot.page + 16 * i;
                noc_async_write(
                    slot.data + i / 2 * slot.bytes + i % 2 * slot.bytes / 4,
                    page_noc(
                        slot.address,
                        at / kPageItems,
                        slot.bytes,
                        at % kPageItems / 16 * slot.half
                    ),
                    slot.half
                );
            }
            return;
        }
        const uint32_t part = slot.part == 0 ? slot.bytes : slot.part;
        for (uint32_t i = 0; i < slot.count; ++i) {
            noc_async_write(
                slot.data + i * slot.bytes,
                page_noc(slot.address, slot.page + i, slot.bytes, slot.offset),
                part
            );
        }
    }

    // A token is a slot's place, and in its low bits how many follow it there.
    constexpr uint32_t kSlotsAtOnce = 16;

    // asked: the slots come from mover A while its reads for them are still under way.
    template <typename Core>
    inline bool write_slots(
        Core& core, uint32_t done, uint32_t freed, bool asked = false
    ) {
        NN_PART();
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return true;
            }
            const uint32_t more = at & (kSlotsAtOnce - 1);
            const Slot* slot = reinterpret_cast<const Slot*>(at - more);
            const auto landed = [&] {
                // mover A reads on its own NoC, the other one
                return (
                    ncrisc_noc_read_with_transaction_id_flushed(
                        1 - noc_index, slot->tag
                    )
                );
            };
            if (asked && !landed() && !NN_TIMED(kReads, core.wait(landed))) {
                return false;
            }
            const bool ends = asked && slot->last != 0;
            for (const Slot* const end = slot + more; slot <= end; ++slot) {
                write_slot(*slot);
                NN_EVENT(kWritten, slot->page);
            }
            if (
                !NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter)) ||
                !give(core, freed, 1)
            ) {
                return false;
            }
            if (ends) {
                return true;
            }
        }
    }

}  // namespace nn
