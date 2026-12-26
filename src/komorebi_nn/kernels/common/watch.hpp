// What a core's CPUs and units do in a command, for docs/measure/cores.py: a build with
// NN_WATCH notes it in L1, in tt-metal's room for its own profiler; others have none.
#pragma once

#include <stdint.h>

#if defined(NN_WATCH)

#include "hostdev/dev_msgs.h"

namespace nn::watch {

    // Cycles a CPU has waited, by what for. The movers' parts of a product or an
    // attention wait side by side: kParts on has eight slots for each part.
    enum Slot : uint32_t {
        kBegin,   // the clock when the command's part began
        kEnd,     // and ended
        kGoes,    // commands so far
        kIdle,    // a mover: none of its parts could go on
        kToken,   // for the CPU before it in the core
        kRoom,    // for room in a buffer the CPU after it empties
        kReads,   // for the DRAM, or a core it reads from
        kWrites,  // until its writes are sent
        kChunkA,  // compute: for a chunk of a, or a turn's queries
        kChunkB,  // for a chunk of b, or a block of keys
        kUnits,   // for the units to finish
        kMakes,   // a mover: making tiles of rows, not waiting
        kParts = 16,
        kCounts = 64,  // of the hardware's counters
        kEvents = 96,  // pairs: the clock, what
    };

    // Why a mover's part cannot go on.
    enum Why : uint32_t {
        kDone,
        kCompute,  // compute has not used or made something
        kArrival,  // a chunk another core casts has not come
        kPlace,    // a core of the strip still holds the slot
        kTurn,     // the core before has not cast its chunk
        kDram,
        kSends,  // its own writes or casts are not sent
        kSteps   // no wait: the time its steps have taken
    };

    constexpr uint32_t kWords = kernel_profiler::PROFILER_L1_VECTOR_SIZE;
    constexpr uint32_t kMark = 0x4E4E5700;  // in a CPU's last word: where they are

#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t kCpu = 0;
#elif defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t kCpu = 1;
#else
    constexpr uint32_t kCpu = 2 + COMPILE_FOR_TRISC;
#endif

    inline volatile uint32_t* words() {
        return (
            reinterpret_cast<volatile uint32_t*>(
                GET_MAILBOX_ADDRESS_DEV(profiler)->buffer[kCpu].data
            )
        );
    }

    inline volatile uint32_t& debug(uint32_t offset) {
        return *reinterpret_cast<volatile uint32_t*>(0xFFB12000 + offset);
    }

    inline uint32_t clock() {
        return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }

    // What a CPU's list of events tells: this, and a chunk's or block's number.
    enum Event : uint32_t {
        kBegun,   // a chunk's reads begin
        kLanded,  // it is in L1
        kCast,    // and given out
        kCame,    // a chunk is here
        kStarts,  // compute begins with it
        kEnds,    // compute's block is made
        kWritten  // and written
    };

    inline void event(Event which, uint32_t number) {
        const uint32_t what = which << 24 | number;
        volatile uint32_t* const at = words();
        const uint32_t n = at[kEvents];
        if (kEvents + 2 * n + 3 < kWords - 1) {
            at[kEvents + 2 * n + 1] = clock();
            at[kEvents + 2 * n + 2] = what;
            at[kEvents] = n + 1;
        }
    }

    // The hardware's banks of counters: control, mode, count.
    constexpr uint32_t kBanks[4][3] = {
        {0x08, 0x04, 0x104},  // the threads' instructions
        {0x20, 0x1C, 0x124},  // the matrix and the vector unit
        {0x14, 0x10, 0x10C},  // the unpackers
        {0xF8, 0xF4, 0x114}   // the packer
    };

    // What is read of them: bank << 24 | select, as tt-llk's perf_counters names them.
    constexpr uint32_t kReadings[] = {
        1u << 24 | 0,    // matrix unit busy
        1u << 24 | 1,    // vector unit busy
        1u << 24 | 257,  // either
        2u << 24 | 0,    // math's sources are there
        2u << 24 | 3,    // math instructions begun
        2u << 24 | 4,    // math instructions at hand
        2u << 24 | 7,    // unpacker 0 busy
        2u << 24 | 8,    // unpacker 1 busy
        3u << 24 | 18,   // packer busy
        24,              // thread stalled: unpack
        25,              // math
        26,              // pack
        27,              // waits: source a to be emptied
        28,              // source b to be emptied
        29,              // source a to be filled
        30,              // source b to be filled
        43,              // math for the matrix unit
        45,              // math for room in Dst
        48,              // math for the vector unit
        51,              // pack for the packer
        53,              // pack for tiles in Dst
        57,              // pack for the vector unit
        32,              // unpack for the unpackers
        256,             // instructions: unpack
        264,             // math
        272              // pack
    };
    static_assert(sizeof(kReadings) / 4 <= kEvents - kCounts);

    inline void start_counters() {
        for (const auto& bank : kBanks) {
            debug(bank[0] - 8) = 0xFFFFFFFF;
            debug(bank[1]) = 0;
            debug(bank[0]) = 0;
            debug(bank[0]) = 1;
        }
    }

    inline void stop_counters() {
        for (const auto& bank : kBanks) {
            debug(bank[0]) = 0;
            debug(bank[0]) = 2;
        }
        for (uint32_t i = 0; i < sizeof(kReadings) / 4; ++i) {
            const uint32_t* const bank = kBanks[kReadings[i] >> 24];
            const uint32_t mode = (kReadings[i] & 0xFFFFFF) << 8;
            debug(bank[1]) = mode;
            while (debug(bank[1]) != mode) {
                ;
            }
            words()[kCounts + i] = debug(bank[2]);
        }
    }

    // A command's part on this CPU. Math starts the counters, mover B, which ends last,
    // reads them.
    struct Part {
        Part() {
            volatile uint32_t* const at = words();
            for (uint32_t i = kIdle; i <= kEvents; ++i) {
                at[i] = 0;
            }
            at[kWords - 1] = kMark + kCpu;
            if (kCpu == 3) {
                start_counters();
            }
            at[kBegin] = clock();
        }

        ~Part() {
            words()[kEnd] = clock();
            if (kCpu == 1) {
                stop_counters();
            }
            words()[kGoes] = words()[kGoes] + 1;
        }
    };

    struct Span {
        const uint32_t slot, from;

        explicit Span(uint32_t which) : slot(which), from(clock()) {
        }

        ~Span() {
            words()[slot] = words()[slot] + clock() - from;
        }
    };

    template <typename Side>
    inline auto why_of(const Side& side, int) -> decltype(side.why()) {
        return side.why();
    }

    template <typename Side>
    inline uint32_t why_of(const Side&, long) {
        return kDone;
    }

    // The time in which none of a mover's parts can go on, to what each waits for.
    template <uint32_t count>
    struct Waiting {
        uint32_t whys[count];
        uint32_t from;

        template <typename... Sides>
        explicit Waiting(const Sides&... sides) :
            whys{why_of(sides, 0)...}, from(clock()) {
        }

        ~Waiting() {
            const uint32_t cycles = clock() - from;
            volatile uint32_t* const at = words();
            at[kIdle] = at[kIdle] + cycles;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t slot = kParts + 8 * i + whys[i];
                at[slot] = at[slot] + cycles;
            }
        }
    };

}  // namespace nn::watch

namespace nn::watch {

    // One step of a mover's part, its time noted.
    template <typename Side>
    inline bool step_of(Side& side, uint32_t number) {
        const uint32_t from = clock();
        const bool goes = side.step();
        volatile uint32_t* const at = words() + kParts + 8 * number + kSteps;
        *at = *at + clock() - from;
        return goes;
    }

}  // namespace nn::watch

// From a clock noted before to now, added to a slot.
#define NN_MARK(name) name = nn::watch::clock()
#define NN_SINCE(slot, name)                                                    \
    nn::watch::words()[nn::watch::slot] = nn::watch::words()[nn::watch::slot] + \
        nn::watch::clock() - (name)
#define NN_STEP(side, number) nn::watch::step_of(side, number)
#define NN_WAITING(sides) \
    const nn::watch::Waiting<sizeof...(sides)> nn_waiting(sides...)
#define NN_PART() const nn::watch::Part nn_part
// A call, its time added to a slot.
#define NN_TIMED(slot, ...) \
    [&] {                   \
        NN_SPAN(slot);      \
        return __VA_ARGS__; \
    }()
#define NN_SPAN(slot) const nn::watch::Span nn_span(nn::watch::slot)
#define NN_EVENT(which, number) nn::watch::event(nn::watch::which, number)

#else

#define NN_WAITING(sides)
#define NN_MARK(name)
#define NN_SINCE(slot, name)
#define NN_STEP(side, number) side.step()
#define NN_PART()
#define NN_TIMED(slot, ...) (__VA_ARGS__)
#define NN_SPAN(slot)
#define NN_EVENT(which, number)

#endif
