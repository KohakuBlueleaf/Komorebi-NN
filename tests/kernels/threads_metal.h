// tt-metal's side of the product's code, for test_threads.py: each of a core's five
// CPUs is a library of its own, so its globals are its own, and a thread of each core
// has its copy of them. What a tile holds is a stamp of what it is made of.
#pragma once

#include <stdint.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

constexpr uint32_t kL1 = 0x10000000, kL1Bytes = 1 << 20;  // core after core
constexpr uint32_t kArenaBytes = 860000, kRings = 0xE0000, kCellsAt = 0xF0000;
constexpr uint32_t kWordsAt = 0xF8000, kWordsBytes = 1024;  // the commands' blocks
constexpr uint32_t kLiveAt = 0xF4000;                       // the runtime's live words
constexpr uint32_t kInARow = 20;                            // commands, at most
constexpr uint32_t kMostCores = 120, kBanks = 8;

enum Buffer : uint32_t {
    kArena,
    kWords,
    kReadyA,
    kReadyB,
    kPacked,
    kSelected,
    kSummed,
    kCame,
    kMade,
    kMadeA,
    kBias,
    kPlus,
    kLeftA,
    kLeftB,
    kWork,
    kDrained,
    kDone,
    kFreed,
    kA16,
    kA32,
    kB16,
    kB32,
    kB8,
    kB4,
    kSums,
    kBuffers
};

// The rings' pages, as kernels.py has them.
constexpr uint32_t kPages[kBuffers] = {
    1, 2, 16, 16, 2, 2, 1, 1, 16, 16, 2, 1, 1, 1, 2, 4, 1, 32
};

// What the map before a product leaves behind (threads_cpu.cpp).
struct MapBefore {
    uint32_t freed = 0, drained = 0;  // tokens still to come; no `freed`: no map
};

inline uint32_t mix(uint32_t a, uint32_t b) {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
    h = (h ^ h >> 15) * 0xC2B2AE3Du;
    return h ^ h >> 13;
}

// What the DRAM holds at a line of 64 bytes, but for the table.
inline uint32_t stamp(uint32_t bank, uint32_t address) {
    return mix(bank, address / 64);
}

struct Shared {  // of a core
    std::atomic<uint32_t> pushed[kBuffers], popped[kBuffers];
    std::atomic<uint32_t> mail[3][3][4], sent[3][3], read[3][3];
    std::atomic<uint32_t> dst[16][4], filled, computed, emptied;  // by each CPU
    std::atomic<uint32_t> left[2];  // commands, by each mover
    std::vector<uint32_t> did[3];   // by CPU: the products and copies, in order
    std::vector<uint32_t> regs[3];
    std::vector<uint32_t> met[2];  // of a and b, the stamps that the products met
    std::vector<uint32_t> starts;  // of each chunk: its number, how many were met
};

struct Machine {
    Shared cores[kMostCores];
    uint32_t count, columns, seed;

    struct Command {
        std::vector<uint32_t> table;
        uint32_t table_at, cores;  // in the DRAM, pages of 2 KB
    };

    std::vector<Command> commands;
    std::vector<MapBefore> maps;   // one before each command
    std::atomic<uint32_t> goes;    // steps of anyone
    std::atomic<uint32_t> result;  // a sum over the pages written
    std::mutex says;
};

struct Interface {
    uint32_t fifo_rd_ptr, fifo_wr_ptr, fifo_num_pages;
};

inline Machine* machine;
inline thread_local Shared* shared;
inline thread_local uint32_t me, dice;
inline thread_local Interface interfaces[kBuffers];
inline thread_local uint32_t produces, ended;  // buffers it filled; its commands
inline thread_local uint32_t units;  // what the units are set for: wide << 8 | high

inline uint32_t l1_of(uint32_t core) {
    return kL1 + core * kL1Bytes;
}

inline bool chance(uint32_t of_sixteen) {
    dice = dice * 1664525 + 1013904223;
    return dice >> 28 < of_sixteen;
}

// Now and then this CPU is late: a circle of waits shows in some orders only.
inline void dawdle() {
    if (chance(1)) {
        usleep(dice >> 20 & 127);
    }
}

[[noreturn]] inline void fail(const char* why) {
    const char* names[] = {"unpack", "math", "pack", "mover A", "mover B", "the host"};
    machine->says.lock();  // and the others say nothing more
    std::printf("%s of core %u %s\n", names[CPU], me, why);
    std::fflush(stdout);
    _exit(1);
}

inline uint32_t& word_at(uint32_t address) {
    if (address < kL1 || address - kL1 >= kMostCores * kL1Bytes) {
        fail("reads where nothing lies");
    }
    return *reinterpret_cast<uint32_t*>(uintptr_t(address));
}

inline void does(std::vector<uint32_t>& list, uint32_t what) {
    if (list.size() > 4000000) {
        fail("does not end");
    }
    list.push_back(what);
}

// Until `ready`; fails when nobody has gone on for some seconds.
template <class Ready>
void wait_for(Ready ready, const char* why) {
    using Clock = std::chrono::steady_clock;
    dawdle();
    uint32_t seen = machine->goes;
    Clock::time_point since{};
    for (int i = 0; !ready(); ++i) {
        usleep(i < 50 ? 0 : 50);
        if (i % 256 != 255) {
            continue;
        }
        const auto now = Clock::now();
        if (const uint32_t goes = machine->goes; goes != seen || i == 255) {
            seen = goes;
            since = now;
        } else if (now - since > std::chrono::seconds(4)) {
            fail(why);
        }
    }
    machine->goes++;
}

inline void begins(Machine* all, uint32_t core) {
    machine = all;
    shared = &all->cores[core];
    me = core;
    units = produces = ended = 0;
    dice = mix(all->seed, core * 8 + CPU);
    for (uint32_t i = 0; i < kBuffers; ++i) {
        const uint32_t ring = l1_of(core) + (i == kArena ? 0 : kRings + i * 512);
        interfaces[i] = {ring, ring, kPages[i]};
    }
}

inline Interface& get_local_cb_interface(uint32_t buffer) {
    if (CPU == 1) {
        fail("asks for a buffer's address, which math has none of");
    }
    return interfaces[buffer];
}

inline void invalidate_l1_cache() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void moves_on(uint32_t& at, uint32_t buffer, uint32_t pages) {
    const uint32_t ring = l1_of(me) + kRings + buffer * 512;
    const uint32_t end = ring + kPages[buffer] * 16;
    at += pages * 16;
    if (at > end && CPU >= 3) {  // a mover's pointer would stay outside
        fail("pushes or pops over the end of a ring");
    }
    at -= at >= end ? end - ring : 0;
}

inline void pushes(uint32_t buffer, uint32_t pages) {
    if (shared->pushed[buffer] + pages - shared->popped[buffer] > kPages[buffer]) {
        fail("pushes into a full buffer");
    }
    moves_on(interfaces[buffer].fifo_wr_ptr, buffer, pages);
    shared->pushed[buffer] += pages;
    produces |= 1u << buffer;
    machine->goes++;
}

inline void pops(uint32_t buffer, uint32_t pages) {
    if (shared->pushed[buffer] - shared->popped[buffer] < pages) {
        fail("pops what has not come");
    }
    moves_on(interfaces[buffer].fifo_rd_ptr, buffer, pages);
    shared->popped[buffer] += pages;
    machine->goes++;
}

// The live words of a core as the runtime keeps them (km_core.hpp): commands each CPU
// has ended, and the pages each producer had pushed when it ended its last two.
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

    constexpr uint32_t kLvFinished = 15, kLvEnds = 32;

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
inline volatile uint32_t& finished(uint32_t role) {
    const uint32_t word = l1_of(me) + kLiveAt + (km::kLvFinished + role) * 4;
    return *reinterpret_cast<volatile uint32_t*>(uintptr_t(word));
}

// The end of a command on this CPU.
inline void ends_command() {
    constexpr uint32_t kRole[] = {
        km::kRoleUnpack, km::kRoleMath, km::kRolePack, km::kRoleReader, km::kRoleWriter
    };
    constexpr uint32_t kProducer[] = {
        0, 0, km::kProducerPack, km::kProducerReader, km::kProducerWriter
    };
    ++ended;
    // Unpack ends when math and pack have, and mover B last of all: then the core has
    // left the command (km_ordered.hpp).
    if (CPU == 0 || CPU == 4) {
        wait_for(
            [] {
                return (
                    finished(km::kRoleMath) >= ended &&
                    finished(km::kRolePack) >= ended &&
                    (
                        CPU == 0 ||
                        (
                            finished(km::kRoleUnpack) >= ended &&
                            finished(km::kRoleReader) >= ended
                        )
                    )
                );
            },
            "waits for the others to end a command"
        );
    }
    if (CPU >= 2) {
        volatile uint16_t* table = km::ends(l1_of(me) + kLiveAt, kProducer[CPU], ended);
        for (uint32_t i = 0; i < kBuffers; ++i) {
            if (produces >> i & 1) {
                table[i] = static_cast<uint16_t>(shared->pushed[i]);
            }
        }
    }
    invalidate_l1_cache();
    finished(kRole[CPU]) = ended;
    machine->goes++;
}
#endif

#define tt_l1_ptr

#if CPU < 3
#include "threads_compute.h"
#elif CPU < 5
#include "threads_noc.h"
#endif
