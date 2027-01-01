// tt-metal's and Komorebi's side of the product's own kernels, for test_grid.py: the
// five CPUs of every core, each a library of its own so that its globals are its own.
// Writes and reads land late and in no order but that of one sender's writes; Dst has
// two halves, unpack is at most two operations ahead of math; tiles are computed.
// Nothing here goes by the clock but how long a CPU sleeps between two looks: the grid
// counts its changes, and a CPU says at which count it looked and could not go on.
#pragma once

#include <stdint.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace grid {
    constexpr uint32_t kBanks = 8, kBuffers = 32, kRingPage = 16;
    constexpr uint32_t kL1 = 0x10000000, kL1Bytes = 1 << 21, kArena = 1100000 / 64 * 64;
    constexpr uint32_t kRings = kArena, kFlow = kArena + kBuffers * 1024;
    constexpr uint32_t kZeros = kFlow + 2048;  // a face's, as the runtime keeps them
    constexpr uint32_t kLive = kZeros + 512;   // its words of the CPUs' commands
    constexpr uint64_t kDram = 1ull << 62;
    using Tile = std::vector<float>;  // 1024, row by row

    enum Buffer : uint32_t {
        kWords,
        kReadyA,
        kReadyB,
        kPacked,
        kStepped,
        kCame,
        kMade,
        kSummed,
        kLeftA,
        kLeftB,
        kOwned,
        kGiven,
        kTokens,  // from here on a format alone
        kA16 = kTokens,
        kB16,
        kSums,
        kOthers
    };

    constexpr uint32_t kPages[kTokens] = {2, 16, 16, 2, 16, 1, 1, 1, 1, 1, 16, 2};

    // A transfer of a mover: when it lands it is counted off its id.
    struct Transfer {
        uint64_t from = 0, to = 0;
        uint32_t bytes = 0, id = 0;  // no bytes: adds `by` to the word at `to`
        uint32_t by = 1;
    };

    struct Noc {
        std::mutex lock;
        std::deque<Transfer> reads, writes;
        std::atomic<uint32_t> reading[16], writing[16], open;
    };

    struct Unpacked {
        std::vector<Tile> a, b;
    };

    struct Core {
        std::atomic<uint32_t> received[kBuffers], acked[kBuffers];
        std::atomic<uint32_t> mail[3][3][4], sent[3][3], read[3][3];
        Noc noc[2];
        std::mutex lock;
        std::condition_variable moved;
        std::deque<Unpacked> sources;  // unpack's for math
        float dst[2][4][1024];
        uint32_t full = 0;               // halves of Dst that pack has or may take
        std::atomic<uint64_t> still[5];  // Card::moves when a CPU last could not go on
        uint32_t cores = 0;
        float scale = 0;  // of the vector unit's constants
    };

    struct Card {
        uint8_t* bank[kBanks];
        uint32_t bank_bytes;
        std::atomic<bool> failed, stuck;  // stuck: nobody can go on any more
        std::atomic<uint64_t> moves;      // changes of the grid, so far
        std::atomic<uint32_t> ended[32];  // CPUs that are done with a command
    };
}  // namespace grid

inline grid::Core* mine;
inline grid::Card* card;
inline uint32_t me, base;                 // this core, its L1's address
inline uint32_t ended = 0, produces = 0;  // commands; the buffers this CPU fills
inline const char* doing = "";

[[noreturn]] inline void fail(const char* why) {
    const char* names[] = {"unpack", "math", "pack", "mover A", "mover B"};
    if (!card->failed.exchange(true)) {
        std::printf("core %u, %s: %s %s\n", me, names[CPU], why, doing);
        std::fflush(stdout);
        _exit(1);
    }
    for (;;) {
        pause();
    }
}

// Until ready(), which may do a part of the work each time; rest(i) sleeps. A CPU is
// still once it has looked `looks` times since the grid last changed.
template <class Ready, class Rest>
void wait_still(Ready ready, uint32_t looks, Rest rest, const char* why) {
    if (ready()) {
        return;
    }
    uint64_t last = ++card->moves;  // what this CPU did before is a change for others
    for (uint32_t i = 0, times = 0;; ++i) {
        const uint64_t moves = card->moves;
        if (ready()) {
            break;
        }
        times = moves == last ? times + 1 : 1;
        last = moves;
        if (times >= looks) {
            mine->still[CPU] = moves;
        }
        if (card->stuck) {
            fail(why);
        }
        rest(i);
    }
    mine->still[CPU] = 0;
}

template <class Ready>
void wait_for(Ready ready, const char* why) {
    wait_still(
        ready,
        16,
        [](uint32_t i) {
            usleep(i < 50 ? 0 : 50);
        },
        why
    );
}

#define tt_l1_ptr
#define NN_HOST_GRID 1
constexpr uint32_t cb_addr_shift = 0;

struct Interface {
    uint32_t fifo_rd_ptr, fifo_wr_ptr, fifo_num_pages, fifo_limit, fifo_size;
};

inline Interface interfaces[grid::kBuffers];

inline Interface& get_local_cb_interface(uint32_t buffer) {
    return interfaces[buffer];
}

inline void set_interfaces() {
    for (uint32_t i = 0; i < grid::kBuffers; ++i) {
        const uint32_t at = base + grid::kRings + i * 1024;
        const uint32_t pages = i < grid::kTokens ? grid::kPages[i] : 1;
        interfaces[i] = {
            at, at, pages, at + pages * grid::kRingPage, pages * grid::kRingPage
        };
    }
}

inline void invalidate_l1_cache() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// On a card a push that crosses the end of its ring stops the core.
inline void move_on(uint32_t& at, uint32_t buffer, uint32_t pages) {
    at += pages * grid::kRingPage;
    if (at > interfaces[buffer].fifo_limit) {
        fail("pushes or pops over the end of a ring");
    }
    if (at == interfaces[buffer].fifo_limit) {
        at -= interfaces[buffer].fifo_size;
    }
}

inline void ring_push(uint32_t buffer, uint32_t pages) {
    move_on(interfaces[buffer].fifo_wr_ptr, buffer, pages);
    const uint32_t held = mine->received[buffer] - mine->acked[buffer];
    if (held + pages > interfaces[buffer].fifo_num_pages) {
        fail("pushes into a full ring");
    }
    mine->received[buffer] += pages;
    ++card->moves;
    produces |= 1u << buffer;
}

inline void ring_pop(uint32_t buffer, uint32_t pages) {
    move_on(interfaces[buffer].fifo_rd_ptr, buffer, pages);
    if (mine->received[buffer] - mine->acked[buffer] < pages) {
        fail("pops what is not there");
    }
    mine->acked[buffer] += pages;
    ++card->moves;
}

#include "live.h"

#if CPU < 5
// The end of a command on this CPU.
inline void ends_command() {
    end_command(base + grid::kLive, ++ended, produces, [](uint32_t buffer) {
        return mine->received[buffer].load();
    });
}
#endif

#if CPU >= 3
#include "grid_movers.h"
#else
#include "grid_compute.h"
#endif
