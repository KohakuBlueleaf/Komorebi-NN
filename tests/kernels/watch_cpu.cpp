// One CPU of a core for watch.cpp: the watched part of each command, by the real
// common/watch.hpp, on registers and words that the CPUs share.
#include <stdint.h>

#include <atomic>

#include "watch.h"

#define NN_WATCH 1
#define GET_MAILBOX_ADDRESS_DEV(name) (&machine->noted)
#define RISCV_DEBUG_REG_WALL_CLOCK_L 0xFFB121F0
#define KM_CONTROL_LIVE 0
#define KM_CONTROL_STOP 256

static Machine* machine;

namespace km {
    constexpr uint32_t kCArgControl = 0, kLvFinished = 15;
    enum Role : uint32_t { kRoleReader, kRoleWriter, kRoleUnpack, kRoleMath };
}  // namespace km

template <typename T>
static T get_arg_val(uint32_t) {
    return static_cast<T>(kControl);
}

static void invalidate_l1_cache() {
}

#include "common/watch.hpp"

extern "C" __attribute__((visibility("default"))) void run(
    Machine* all, uint32_t commands
) {
    constexpr bool kMath = nn::watch::kCpu == 3;
    machine = all;
    auto* const finished = reinterpret_cast<volatile uint32_t*>(uintptr_t(kControl)) +
        km::kLvFinished;
    for (uint32_t i = 0; i < commands && !all->ends; ++i) {
        if (!kMath) {
            // what it writes has been made; in a log's run the next command has begun
            const uint32_t least = all->overlaps && i + 1 < commands ? i + 2 : i + 1;
            while (all->begun < least && !all->ends) {
            }
        }
        {
            const nn::watch::Part part;
            if (kMath) {
                ++all->begun;
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        finished[kMath ? km::kRoleMath : km::kRoleWriter] = i + 1;
        if (!kMath) {
            ++all->done;
        }
    }
}
