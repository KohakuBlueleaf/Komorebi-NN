// The live words of a core as the runtime keeps them (km_core.hpp), for the stand-ins
// of test_threads.py and test_grid.py: the commands each CPU has ended, and the pages
// each producer had pushed when it ended its last two.
#pragma once

#include <stdint.h>

#define KM_CONTROL_LIVE 0

namespace km {
    enum Role : uint32_t {
        kRoleReader,
        kRoleWriter,
        kRoleUnpack,
        kRoleMath,
        kRolePack
    };

    enum Producer : uint32_t { kProducerReader, kProducerPack, kProducerWriter };

    constexpr uint32_t kLvFinished = 15, kLvEnds = 32, kLvBytes = 512;

    inline volatile uint16_t* ends(
        uint32_t control, uint32_t producer, uint32_t index
    ) {
        const uint32_t word = kLvEnds + (producer * 2 + (index & 1)) * 16;
        return (
            reinterpret_cast<volatile uint16_t*>(
                uintptr_t(control + KM_CONTROL_LIVE + word * 4)
            )
        );
    }
}  // namespace km

#if CPU < 5
// The commands that `role` has ended, in the live words at `control`.
inline volatile uint32_t& finished(uint32_t control, uint32_t role) {
    return (
        *reinterpret_cast<volatile uint32_t*>(
            uintptr_t(control + (km::kLvFinished + role) * 4)
        )
    );
}

// This CPU ends its command number `ended`, having pushed pushed(i) pages into each
// buffer i of the mask `produces`. Unpack ends when math and pack have, and mover B
// last of all: then the core has left the command (km_ordered.hpp).
template <class Pushed>
void end_command(uint32_t control, uint32_t ended, uint32_t produces, Pushed pushed) {
    constexpr uint32_t kRole[] = {
        km::kRoleUnpack, km::kRoleMath, km::kRolePack, km::kRoleReader, km::kRoleWriter
    };
    constexpr uint32_t kProducer[] = {
        0, 0, km::kProducerPack, km::kProducerReader, km::kProducerWriter
    };
    const auto has = [&](uint32_t role) {
        return finished(control, role) >= ended;
    };
    if (CPU == 0 || CPU == 4) {
        wait_for(
            [&] {
                return (
                    has(km::kRoleMath) && has(km::kRolePack) &&
                    (CPU == 0 || (has(km::kRoleUnpack) && has(km::kRoleReader)))
                );
            },
            "waits for the others to end a command"
        );
    }
    if (CPU >= 2) {
        volatile uint16_t* const table = km::ends(control, kProducer[CPU], ended);
        for (uint32_t i = 0; i < 32; ++i) {
            if (produces >> i & 1) {
                table[i] = static_cast<uint16_t>(pushed(i));
            }
        }
    }
    invalidate_l1_cache();
    finished(control, kRole[CPU]) = ended;
}
#endif
