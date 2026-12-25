// One core after another of host memory for a move by blocks: the movers' own code runs
// on it, and every access it asks of the NoC is held against what the plan gave.
#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <random>
#include <sys/mman.h>
#include <ucontext.h>
#include <vector>

#define tt_l1_ptr
#define NN_HOST_CARD 1
#define COMPILE_FOR_BRISC 1
#define NUM_DRAM_BANKS banks
#define nn nn_movers  // the planners' library has functions of the same names

namespace {

    constexpr uint32_t kPacket = 16384;  // bytes of a NoC packet at most
    constexpr uint32_t kIdle = 1000000;  // turns of all CPUs without a step: stuck

    // A storage of the call: page p of `bytes` is in bank p % banks. None: not told.
    struct Area {
        uint32_t address, bytes;
        uint64_t pages;
        uint32_t reads, writes;  // whether a command may
    };

    struct Access {
        uint64_t noc;
        uint32_t l1, bytes;
    };

    struct Zone {
        uint32_t at, bytes;

        bool holds(int64_t from, int64_t size) const {
            return from >= at && from + size <= int64_t(at) + bytes;
        }
    };

    // What the library's caller reads back.
    struct Counts {
        uint64_t reads, read_bytes, writes, written_bytes, runs, turns, tagged;
    };

    uint8_t* image = nullptr;
    uint32_t base = 0, banks = 8;
    std::vector<Area> areas;
    Counts counts;
    char wrong[256];

    std::mt19937 dice;
    ucontext_t all, cpus[3];
    uint32_t running = 0, idle = 0;
    bool ended[3];

    std::vector<Access> tagged[16], sent;
    uint32_t tag = 0;
    Zone source, target, copy_from, copy_to;
    uint32_t block_bytes = 0;  // of a block's source pages

    struct Buffer {
        uint32_t fifo_num_pages, at;
        volatile uint32_t received, acked;
    };

    enum : uint32_t { kWork, kReady, kDone, kDrained, kFreed, kBuffers };

    Buffer buffers[kBuffers] = {{34}, {66}, {66}, {4}, {66}};  // local.py's

    // The first fault of a command, kept.
    bool check(bool fine, const char* format, ...) {
        if (!fine && wrong[0] == 0) {
            va_list values;
            va_start(values, format);
            std::vsnprintf(wrong, sizeof(wrong), format, values);
            va_end(values);
        }
        return fine;
    }

    // The bytes of the image, where the access lies inside pages of a storage of the
    // call that may be read (or written); null: it does not.
    uint8_t* dram(const Access& access, bool write) {
        const uint32_t bank = access.noc >> 36, address = access.noc;
        const char* what = write ? "write" : "read";
        if (!check(bank < banks, "%s of no bank: %u", what, bank)) {
            return nullptr;
        }
        bool fine = areas.empty();
        for (const Area& area : areas) {
            const uint64_t held = (area.pages + banks - 1 - bank) / banks * area.bytes;
            fine = (
                fine ||
                (
                    (write ? area.writes : area.reads) && address >= area.address &&
                    uint64_t(address) + access.bytes <= area.address + held
                )
            );
        }
        if (fine) {
            const uint64_t at = address - base;
            return image + (at / 4096 * banks + bank) * 4096 + at % 4096;
        }
        check(
            false, "%s of %u bytes at %#x, bank %u", what, access.bytes, address, bank
        );
        return nullptr;
    }

    bool sound(const Access& access, uint32_t aligned) {
        return (
            check(
                access.bytes != 0 && access.bytes <= kPacket,
                "a packet of %u bytes",
                access.bytes
            ) &&
            check(
                (uint32_t(access.noc) ^ access.l1) % aligned == 0,
                "bank address %#x and L1 %#x are not aligned alike",
                uint32_t(access.noc),
                access.l1
            )
        );
    }

    uint8_t* l1(uint32_t at) {
        return reinterpret_cast<uint8_t*>(uintptr_t(at));
    }

    void land(const Access& read) {
        std::memcpy(l1(read.l1), dram(read, false), read.bytes);
    }

    void yield() {
        swapcontext(&cpus[running], &all);
    }

    struct Core {
        template <typename Ready>
        bool wait(Ready ready) {
            while (dice() % 4 == 0 || !ready()) {
                if (++idle > kIdle) {
                    return check(false, "CPU %u waits forever", running);
                }
                yield();
            }
            idle = 0;
            return true;
        }

        void produce(uint32_t) {
        }

        void consume(uint32_t) {
        }

        // The writes leave L1 now, as late as they may.
        bool flushed(uint32_t, uint32_t) {
            yield();
            for (const Access& access : sent) {
                if (uint8_t* const to = dram(access, true)) {
                    std::memcpy(to, l1(access.l1), access.bytes);
                }
            }
            sent.clear();
            return true;
        }
    };

}  // namespace

namespace km {
    constexpr uint32_t kFlushSent = 1, kStWriter = 0;

    struct Block {
        const uint32_t* words;
        uint32_t bytes;
    };
}  // namespace km

constexpr uint32_t noc_index = 0;
constexpr uint32_t NOC_MAX_TRANSACTION_ID_COUNT = 255;

inline void invalidate_l1_cache() {
}

template <bool kDram>
inline uint64_t get_noc_addr_from_bank_id(uint32_t bank, uint32_t address) {
    return uint64_t(bank) << 36 | address;
}

inline volatile uint32_t* get_cb_tiles_received_ptr(uint32_t buffer) {
    return &buffers[buffer].received;
}

inline volatile uint32_t* get_cb_tiles_acked_ptr(uint32_t buffer) {
    return &buffers[buffer].acked;
}

inline Buffer& get_local_cb_interface(uint32_t buffer) {
    return buffers[buffer];
}

inline uint32_t get_write_ptr(uint32_t buffer) {
    const Buffer& b = buffers[buffer];
    return b.at + b.received % b.fifo_num_pages * 64;
}

inline uint32_t get_read_ptr(uint32_t buffer) {
    const Buffer& b = buffers[buffer];
    return b.at + b.acked % b.fifo_num_pages * 64;
}

inline void cb_push_back(uint32_t buffer, uint32_t count) {
    buffers[buffer].received = buffers[buffer].received + count;
}

inline void cb_pop_front(uint32_t buffer, uint32_t count) {
    buffers[buffer].acked = buffers[buffer].acked + count;
}

inline void noc_async_read_set_trid(uint32_t to) {
    tag = to;
    check(tag < 16, "tag %u", tag);
}

// The page comes when its tag is found flushed; until then its place holds other bytes.
inline void noc_async_read_one_packet(uint64_t from, uint32_t to, uint32_t bytes) {
    const Access access{from, to, bytes};
    const Zone ring{source.at + (tag - 1) * block_bytes, block_bytes};
    ++counts.reads;
    counts.read_bytes += bytes;
    if (
        !sound(access, 64) || dram(access, false) == nullptr ||
        !check(
            tag != 0 && source.holds(to, bytes) && ring.holds(to, bytes),
            "read of %u bytes to arena byte %d with tag %u",
            bytes,
            int(to - source.at),
            tag
        )
    ) {
        return;
    }
    std::memset(l1(to), 0xA5, bytes);
    tagged[tag].push_back(access);
    counts.tagged = std::max<uint64_t>(counts.tagged, tagged[tag].size());
    check(
        tagged[tag].size() <= NOC_MAX_TRANSACTION_ID_COUNT,
        "tag %u's counter overflows",
        tag
    );
}

inline bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t id) {
    if (!tagged[id].empty() && dice() % 2 == 0) {
        return false;
    }
    for (const Access& access : tagged[id]) {
        land(access);
    }
    tagged[id].clear();
    return true;
}

// How many reads more the tag's counter holds; the last one asked for lands meanwhile.
inline uint32_t noc_available_transactions(uint32_t, uint32_t id) {
    const uint32_t left = NOC_MAX_TRANSACTION_ID_COUNT - tagged[id].size();
    if (left == 0) {
        land(tagged[id].back());
        tagged[id].pop_back();
    }
    return left;
}

inline void noc_async_write_one_packet(uint32_t from, uint64_t to, uint32_t bytes) {
    const Access access{to, from, bytes};
    ++counts.writes;
    counts.written_bytes += bytes;
    if (
        sound(access, 16) && dram(access, true) != nullptr &&
        check(
            target.holds(from, bytes), "write from arena byte %d", int(from - target.at)
        )
    ) {
        sent.push_back(access);
    }
}

// What common/tokens.hpp also names, for an index outside its dim: no block has one.
constexpr uint32_t KM_BLOCK_BANK_SHIFT = 24;

struct km_command_t {
    uint32_t a7, a8;
};

inline void noc_async_write(uint32_t, uint64_t, uint32_t) {
    check(false, "a write that is no block's");
}

inline void noc_async_write_barrier() {
}

// Pack's vectors, a row at a time; Runs calls it.
inline void run_rows(
    uint32_t from,
    uint32_t to,
    uint32_t bytes,
    uint32_t t,
    int32_t from_across,
    int32_t to_across
) {
    check(bytes - 1 < 64 && t != 0, "%u rows of %u bytes", t, bytes);
    for (; t != 0; --t, from += from_across, to += to_across) {
        ++counts.runs;
        if (check(
            copy_from.holds(from, bytes) && copy_to.holds(to, bytes),
            "a run of %u bytes from block byte %d to %d",
            bytes,
            int(from - copy_from.at),
            int(to - copy_to.at)
        )) {
            std::memcpy(l1(to), l1(from), bytes);
        }
    }
}

#include "../../src/komorebi_nn/kernels/move/blocks.hpp"
#include "../../src/komorebi_nn/kernels/move/runs.hpp"

namespace {

    using namespace nn;

    // A page's tile with its rows as columns.
    void turn_tile(uint32_t from, uint32_t to, uint32_t item) {
        ++counts.turns;
        const auto place = [&](uint32_t at, uint32_t r, uint32_t c) {
            const uint32_t in = (
                (r & 16) << 5 | (c & 16) << 4 | (r & 15) << 4 | (c & 15)
            );
            return l1(at + (in << item));
        };
        for (uint32_t i = 0; i < kPageItems; ++i) {
            const uint32_t r = i / 32, c = i % 32;
            std::memcpy(place(to, c, r), place(from, r, c), 1u << item);
        }
    }

    // What unpack, math and pack do together (move/turn.hpp's move_blocks).
    void compute(Core& core) {
        uint32_t arena = 0;
        if (!take(core, kWork, arena)) {
            return;
        }
        const Blocks& p = *reinterpret_cast<const Blocks*>(uintptr_t(arena));
        if (p.way == kWholePages) {
            return;
        }
        const uint32_t item = p.from.side.item;
        const uint32_t from_bytes = p.from.slots * p.from.bytes;
        const uint32_t to_bytes = p.to.slots * p.to.bytes;
        std::optional<Runs> runs;
        if (p.way != kTurnTiles) {
            runs.emplace(
                p, arena + p.at_tables, p.way == kTurnThenCopy, p.way == kCopyThenTurn
            );
        }
        const auto copy = [&](uint32_t from, uint32_t to) {
            copy_from = {from, from_bytes};
            copy_to = {to, to_bytes};
            runs->copy(from, to);
        };
        const auto turn = [&](uint32_t from, uint32_t to, uint32_t pages) {
            for (; pages != 0; --pages) {
                turn_tile(from, to, item);
                from += kPageItems << item;
                to += kPageItems << item;
            }
        };
        for (uint32_t word = 0; take(core, kWork, word) && word != kEnd;) {
            const uint32_t from = block_at(p.from, arena, word - 1);
            const uint32_t to = block_at(p.to, arena, word - 1);
            const uint32_t stage = (
                arena + p.at_stage + (word - 1) % p.stages * p.stage_bytes
            );
            if (p.way == kCopyRuns) {
                copy(from, to);
            } else if (p.way == kTurnTiles) {
                turn(from, to, p.from.slots);
            } else if (p.way == kTurnThenCopy) {
                turn(from, stage, p.from.slots);
                copy(stage, to);
            } else {
                copy(from, stage);
                turn(stage, to, p.to.slots);
            }
            if (!give(core, kDrained, 1) || !give(core, kDone, word)) {
                return;
            }
        }
        give(core, kDone, kEnd);
    }

    // The parts of the arena the plan gave, one after another and none in another.
    void check_places(const Blocks& p, uint32_t arena) {
        const bool tables = p.way != kTurnTiles && p.way != kWholePages && p.nests == 0;
        block_bytes = p.from.slots * p.from.bytes;
        const uint32_t made = p.to.slots * p.to.bytes;
        source = {arena + p.from.at, p.from.rings * block_bytes};
        target = {arena + p.to.at, p.to.rings * made};
        const Zone zones[] = {
            {arena, sizeof(Blocks)},
            {arena + p.at_tables, tables ? kTableBytes : 0},
            {arena + p.at_stage, p.stages * p.stage_bytes},
            source,
            p.way == kWholePages ? Zone{source.at + source.bytes, 0} : target
        };
        uint32_t end = arena;
        for (const Zone& zone : zones) {
            check(
                zone.at >= end, "part %d of the arena is in another", int(&zone - zones)
            );
            end = zone.at + zone.bytes;
        }
        check(end <= arena + kArenaBytes, "%u bytes of arena", end - arena);
        for (const BlockSide* s : {&p.from, &p.to}) {
            check(
                s->rings - 1 < kMostRings && s->slots != 0, "%u blocks held", s->rings
            );
        }
        check(
            p.way != kWholePages || (source.at == target.at && block_bytes == made),
            "whole pages of two sizes"
        );
        const uint32_t stage = p.way == kTurnThenCopy ? block_bytes : made;
        check(
            p.stage_bytes == 0 || p.stage_bytes == stage, "%u of stage", p.stage_bytes
        );
    }

    std::function<void()> parts[3];

    void run_part() {
        parts[running]();
        ended[running] = true;
        yield();
    }

}  // namespace

extern "C" {

// Runs a move by blocks, core by core; the first fault, or null. more: the storages the
// call may touch, five words each.
const char* nn_run_blocks(
    uint8_t* bytes,
    uint32_t from,
    uint32_t bank_count,
    const int64_t* more,
    int area_count,
    uint32_t cores,
    const uint8_t* block,
    uint32_t size,
    uint64_t* totals
) {
    constexpr uint32_t kStack = 1 << 18, kBufferBytes = 8192;
    static std::vector<uint8_t> stacks(3 * kStack);
    static const uint32_t arena = (
        reinterpret_cast<uintptr_t>(mmap(
            nullptr,
            kArenaBytes + kBuffers * kBufferBytes + sizeof(Blocks),
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
            -1,
            0
        ))
    );
    image = bytes;
    base = from;
    banks = bank_count;
    areas.clear();
    for (int i = 0; i < area_count; ++i, more += 5) {
        areas.push_back({
            uint32_t(more[0]),
            uint32_t(more[1]),
            uint64_t(more[2]),
            uint32_t(more[3]),
            uint32_t(more[4])
        });
    }
    wrong[0] = 0;
    counts = {};
    uint8_t* const words = l1(arena + kArenaBytes + kBuffers * kBufferBytes);
    std::memcpy(words, block, sizeof(Blocks));
    const Blocks& p = *reinterpret_cast<const Blocks*>(words);
    check_places(p, arena);
    check(p.parts - 1u < kMostParts && p.count % p.parts == 0, "%u parts", p.parts);
    check(uint64_t(p.count) * cores <= UINT32_MAX, "%u blocks", p.count);
    const km::Block given{reinterpret_cast<const uint32_t*>(words), size};
    for (uint32_t rank = 0; rank < cores && wrong[0] == 0; ++rank) {
        Core core;
        for (uint32_t i = 0; i < kBuffers; ++i) {
            buffers[i].at = arena + kArenaBytes + i * kBufferBytes;
            buffers[i].received = buffers[i].acked = 0;
        }
        parts[0] = [&] {
            check(
                read_blocks(
                    core, given, arena, kWork, kReady, kDrained, kFreed, rank, cores
                ),
                "mover A gave up"
            );
        };
        parts[1] = [&] {
            compute(core);
        };
        parts[2] = [&] {
            check(
                write_blocks(core, given, arena, kReady, kDone, kFreed, rank, cores),
                "mover B gave up"
            );
        };
        idle = 0;
        for (uint32_t i = 0; i < 3; ++i) {
            ended[i] = false;
            getcontext(&cpus[i]);
            cpus[i].uc_stack = {stacks.data() + i * kStack, 0, kStack};
            makecontext(&cpus[i], run_part, 0);
        }
        while (wrong[0] == 0 && !(ended[0] && ended[1] && ended[2])) {
            running = dice() % 3;
            if (!ended[running]) {
                swapcontext(&all, &cpus[running]);
            }
        }
        for (uint32_t i = 0; i < 16; ++i) {
            check(tagged[i].empty(), "a read of tag %u is left", i);
            tagged[i].clear();
        }
        check(sent.empty() && tag == 0, "a write or a tag is left");
        sent.clear();
        for (const Buffer& buffer : buffers) {
            check(buffer.received == buffer.acked, "a token is left");
        }
    }
    const uint64_t made[] = {
        counts.reads,
        counts.read_bytes,
        counts.writes,
        counts.written_bytes,
        counts.runs,
        counts.turns,
        counts.tagged
    };
    std::memcpy(totals, made, sizeof(made));
    return wrong[0] == 0 ? nullptr : wrong;
}
}
