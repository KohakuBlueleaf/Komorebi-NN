// The cores of a move in host memory, all at once, by the movers' own code: every
// access is held against the plan. Whole pages: one move after another.
#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <random>
#include <sys/mman.h>
#include <ucontext.h>
#include <unordered_set>
#include <vector>

#define tt_l1_ptr
#define NN_HOST_CARD 1
#define NN_HOST_ROWS 1
#define COMPILE_FOR_BRISC 1
#define NUM_DRAM_BANKS banks
#define nn nn_movers  // the planners' library has functions of the same names

#include "../../src/komorebi_nn/kernels/common/ahead.h"
#include "../../src/komorebi_nn/kernels/move/blocks.h"

namespace {

    constexpr uint32_t kFlushReads = 0;
    constexpr uint32_t kPacket = 16384;   // bytes of a NoC packet at most
    constexpr uint32_t kIdle = 50000000;  // turns of all CPUs without a step: stuck
    constexpr uint32_t kMostCores = 128, kCpus = 3;
    constexpr uint32_t kStack = 1 << 16;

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

    struct Buffer {
        uint32_t fifo_num_pages, at;
        volatile uint32_t received, acked;
    };

    enum : uint32_t { kWork, kReady, kDone, kDrained, kFreed, kBuffers };

    constexpr uint32_t kDepths[kBuffers] = {34, 66, 66, 4, 66};  // local.py's
    constexpr uint32_t kBufferBytes = 8192;

    // A core: its L1 and what its CPUs have under way.
    struct Tile {
        uint32_t arena = 0;
        Buffer buffers[kBuffers];
        std::vector<Access> tagged[16], sent;
        uint32_t tag = 0;
        Zone source, target, copy_from, copy_to;
        // of moves of whole pages: each command's room, how many each CPU has done, and
        // the tokens it had given mover A by then
        std::vector<Zone> rooms;
        uint32_t ended[kCpus] = {}, ends[kCpus][2] = {};
        uint32_t passed = 0;  // commands whose reads mover A may begin with
        nn::Behind behind{};
    };

    uint8_t* image = nullptr;
    uint32_t base = 0, banks = 8;
    uint64_t bank_bytes = 0;  // not 0: the image is bank after bank of so many bytes
    std::vector<Area> areas;
    Counts counts;
    char wrong[256];

    std::mt19937 dice;
    ucontext_t all, cpus[kCpus * kMostCores];
    std::function<void()> parts[kCpus * kMostCores];
    std::vector<uint32_t> left;  // the CPUs whose part has not ended
    uint32_t running = 0, idle = 0;
    Tile tiles[kMostCores];
    Tile* here = tiles;                               // the core of the CPU that runs
    uint32_t block_bytes = 0;                         // of a block's source pages
    bool keeps = false;                               // Blocks::keep
    std::unordered_set<uint64_t> written;             // the command's pages
    std::vector<std::unordered_set<uint64_t>> wrote;  // each command's, of whole pages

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
        if (!check(bank < banks, "%s of no bank: %#llx", what, access.noc)) {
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
        if (!check(
            fine,
            "%s of %u bytes at %#x, bank %u",
            what,
            access.bytes,
            address,
            bank
        )) {
            return nullptr;
        }
        const uint64_t at = address - base;
        if (bank_bytes != 0) {
            return image + bank * bank_bytes + at;
        }
        return image + (at / 4096 * banks + bank) * 4096 + at % 4096;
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

    uint32_t& word_at(uint32_t at) {
        return *reinterpret_cast<uint32_t*>(uintptr_t(at));
    }

    void land(const Access& read) {
        std::memcpy(l1(read.l1), dram(read, false), read.bytes);
    }

    void yield() {
        swapcontext(&cpus[running], &all);
    }

    struct Core {
        uint32_t me;

        struct Args {
            uint32_t me;
        };

        Args args() const {
            return {me};
        }

        template <typename Ready>
        bool wait(Ready ready) {
            while (dice() % 4 == 0 || !ready()) {
                if (++idle > kIdle) {
                    return check(false, "CPU %u of core %u waits forever", running, me);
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

        // The reads land now, or the writes leave L1: as late as they may.
        bool flushed(uint32_t what, uint32_t) {
            yield();
            if (what == kFlushReads) {
                for (std::vector<Access>& under_way : here->tagged) {
                    for (const Access& access : under_way) {
                        land(access);
                    }
                    under_way.clear();
                }
                return true;
            }
            for (const Access& access : here->sent) {
                if (uint8_t* const to = dram(access, true)) {
                    std::memcpy(to, l1(access.l1), access.bytes);
                }
            }
            here->sent.clear();
            return true;
        }
    };

}  // namespace

namespace km {
    constexpr uint32_t kFlushReads = 0, kFlushSent = 1, kStWriter = 0, kStReader = 0;
    constexpr uint32_t kGaveBadItem = 0, kWhereData = 0;

    struct Block {
        const uint32_t* words;
        uint32_t bytes;
    };
}  // namespace km

constexpr uint32_t noc_index = 0, noc_mode = 0, write_at_cmd_buf = 0;
constexpr uint32_t NOC_UNICAST_WRITE_VC = 1;
constexpr uint32_t NOC_MAX_TRANSACTION_ID_COUNT = 255;

inline void invalidate_l1_cache() {
}

template <bool kDram>
inline uint64_t get_noc_addr_from_bank_id(uint32_t bank, uint32_t address) {
    return uint64_t(bank) << 36 | address;
}

inline volatile uint32_t* get_cb_tiles_received_ptr(uint32_t buffer) {
    return &here->buffers[buffer].received;
}

inline volatile uint32_t* get_cb_tiles_acked_ptr(uint32_t buffer) {
    return &here->buffers[buffer].acked;
}

inline Buffer& get_local_cb_interface(uint32_t buffer) {
    return here->buffers[buffer];
}

inline uint32_t get_write_ptr(uint32_t buffer) {
    const Buffer& b = here->buffers[buffer];
    return b.at + b.received % b.fifo_num_pages * 64;
}

inline uint32_t get_read_ptr(uint32_t buffer) {
    const Buffer& b = here->buffers[buffer];
    return b.at + b.acked % b.fifo_num_pages * 64;
}

inline void cb_push_back(uint32_t buffer, uint32_t count) {
    here->buffers[buffer].received = here->buffers[buffer].received + count;
}

inline void cb_pop_front(uint32_t buffer, uint32_t count) {
    here->buffers[buffer].acked = here->buffers[buffer].acked + count;
}

inline void noc_async_read_set_trid(uint32_t to) {
    here->tag = to;
    check(to < 16, "tag %u", to);
}

// The page comes when its tag is found flushed; until then its place holds other bytes.
void read_whole(const Access& access);

inline void noc_async_read_one_packet(uint64_t from, uint32_t to, uint32_t bytes) {
    const Access access{from, to, bytes};
    if (!here->rooms.empty()) {
        read_whole(access);
        return;
    }
    const uint32_t tag = here->tag;
    const Zone& source = here->source;
    const Zone ring{source.at + (tag - 1) * block_bytes, block_bytes};
    const bool kept = keeps && here->target.holds(to, bytes);  // the target's old page
    ++counts.reads;
    counts.read_bytes += bytes;
    if (
        !sound(access, 64) || dram(access, false) == nullptr ||
        !check(
            tag != 0 && (kept || (source.holds(to, bytes) && ring.holds(to, bytes))),
            "read of %u bytes to arena byte %d with tag %u",
            bytes,
            int(to - source.at),
            tag
        )
    ) {
        return;
    }
    std::memset(l1(to), 0xA5, bytes);
    std::vector<Access>& under_way = here->tagged[tag];
    under_way.push_back(access);
    counts.tagged = std::max<uint64_t>(counts.tagged, under_way.size());
    check(
        under_way.size() <= NOC_MAX_TRANSACTION_ID_COUNT,
        "tag %u's counter overflows",
        tag
    );
}

inline bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t id) {
    std::vector<Access>& under_way = here->tagged[id];
    if (!under_way.empty() && dice() % 2 == 0) {
        return false;
    }
    for (const Access& access : under_way) {
        land(access);
    }
    under_way.clear();
    return true;
}

// How many reads more the tag's counter holds; where that is one or none, the last one
// asked for lands meanwhile: a kernel keeps one back.
inline uint32_t noc_available_transactions(uint32_t, uint32_t id) {
    std::vector<Access>& under_way = here->tagged[id];
    const uint32_t room = NOC_MAX_TRANSACTION_ID_COUNT - under_way.size();
    if (room <= 1) {
        land(under_way.back());
        under_way.pop_back();
    }
    return room;
}

inline void noc_async_write_one_packet(uint32_t from, uint64_t to, uint32_t bytes) {
    const Access access{to, from, bytes};
    ++counts.writes;
    counts.written_bytes += bytes;
    if (
        sound(access, 16) && dram(access, true) != nullptr &&
        check(
            here->target.holds(from, bytes),
            "write from arena byte %d",
            int(from - here->target.at)
        ) &&
        check(written.insert(to).second, "a page is written twice")
    ) {
        here->sent.push_back(access);
    }
}

// What common/tokens.hpp also names, for an index outside its dim: no block has one.
constexpr uint32_t KM_BLOCK_BANK_SHIFT = 24;

struct km_command_t {
    uint32_t a7, a8;
};

// Whole pages: in the command's own room, and each page of the target written once.
void read_whole(const Access& access) {
    const auto& [from, to, bytes] = access;
    ++counts.reads;
    counts.read_bytes += bytes;
    if (
        sound(access, 64) && dram(access, false) != nullptr &&
        check(here->passed == here->ended[0] + 1, "a read before before()") &&
        check(here->rooms.back().holds(to, bytes), "a read out of its command's room")
    ) {
        std::memset(l1(to), 0xA5, bytes);
        std::vector<Access>& under_way = here->tagged[here->tag];
        under_way.push_back(access);
        counts.tagged = std::max<uint64_t>(counts.tagged, under_way.size());
        check(under_way.size() <= NOC_MAX_TRANSACTION_ID_COUNT, "a counter overflows");
    }
}

inline void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {
    read_whole({from, to, bytes});
}

inline void noc_async_write(uint32_t from, uint64_t to, uint32_t bytes) {
    const Access access{to, from, bytes};
    const uint32_t command = here->ended[running % kCpus];
    ++counts.writes;
    counts.written_bytes += bytes;
    if (
        check(command < here->rooms.size(), "a write before its command's room") &&
        sound(access, 16) && dram(access, true) != nullptr &&
        check(
            here->rooms[command].holds(from, bytes), "a write out of its command's room"
        ) &&
        check(wrote[command].insert(to).second, "a page is written twice")
    ) {
        here->sent.push_back(access);
    }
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
            here->copy_from.holds(from, bytes) && here->copy_to.holds(to, bytes),
            "a run of %u bytes from block byte %d to %d",
            bytes,
            int(from - here->copy_from.at),
            int(to - here->copy_to.at)
        )) {
            std::memcpy(l1(to), l1(from), bytes);
        }
    }
}

#include "../../src/komorebi_nn/kernels/common/write.hpp"
#include "../../src/komorebi_nn/kernels/map/read.hpp"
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
        const uint32_t item = p.from.side.item;
        const uint32_t from_bytes = p.from.slots * p.from.bytes;
        const uint32_t to_bytes = p.to.slots * p.to.bytes;
        std::optional<Runs> runs;
        if (p.way != kTurnTiles && p.nests == 0) {
            runs.emplace(
                p, arena + p.at_tables, p.way == kTurnThenCopy, p.way == kCopyThenTurn
            );
        }
        const auto copy = [&](uint32_t from, uint32_t to) {
            here->copy_from = {from, from_bytes};
            here->copy_to = {to, to_bytes};
            if (runs) {
                runs->copy(from, to);
            } else {
                copy_nests(p, from, to);
            }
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
    void check_places(const Blocks& p, Tile& tile) {
        const uint32_t arena = tile.arena;
        const bool tables = p.way != kTurnTiles && p.nests == 0;
        block_bytes = p.from.slots * p.from.bytes;
        keeps = p.keep != 0;
        const uint32_t made = p.to.slots * p.to.bytes;
        tile.source = {arena + p.from.at, p.from.rings * block_bytes};
        tile.target = {arena + p.to.at, p.to.rings * made};
        const Zone zones[] = {
            {arena, kBlocksRoomAt},
            {arena + p.at_tables, tables ? kTableBytes : 0},
            {arena + p.at_stage, p.stages * p.stage_bytes},
            tile.source,
            tile.target
        };
        uint32_t end = arena;
        for (const Zone& zone : zones) {
            check(
                zone.at >= end, "part %d of the arena is in another", int(&zone - zones)
            );
            end = zone.at + zone.bytes;
        }
        check(end <= arena + kArenaLeast, "%u bytes of arena", end - arena);
        for (const BlockSide* s : {&p.from, &p.to}) {
            check(
                s->rings - 1 < kMostRings && s->slots != 0, "%u blocks held", s->rings
            );
        }
        const uint32_t stage = p.way == kTurnThenCopy ? block_bytes : made;
        check(
            p.stage_bytes == 0 || p.stage_bytes == stage, "%u of stage", p.stage_bytes
        );
    }

    void run_part() {
        parts[running]();
        left.erase(std::find(left.begin(), left.end(), running));
        yield();
    }

    constexpr size_t kTileBytes = (
        kArenaLeast + kBuffers * kBufferBytes + sizeof(Blocks)
    );

    // A core as a command finds it: whatever the last one left, but no token.
    void begin(Tile& tile) {
        if (tile.arena == 0) {
            void* const at = (
                mmap(
                    nullptr,
                    kTileBytes,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
                    -1,
                    0
                )
            );
            if (at == MAP_FAILED) {
                std::perror("a simulated core's L1");
                std::abort();
            }
            tile.arena = reinterpret_cast<uintptr_t>(at);
        }
        for (uint32_t i = 0; i < kBuffers; ++i) {
            tile.buffers[i].fifo_num_pages = kDepths[i];
            tile.buffers[i].at = tile.arena + kArenaLeast + i * kBufferBytes;
            tile.buffers[i].received = tile.buffers[i].acked = 0;
        }
        for (std::vector<Access>& under_way : tile.tagged) {
            under_way.clear();
        }
        tile.sent.clear();
        tile.rooms.clear();
        tile.tag = 0;
        std::fill_n(tile.ended, kCpus, 0);
        std::fill_n(&tile.ends[0][0], kCpus * 2, 0);
        tile.behind = {};
        tile.passed = 0;
    }

    // A buffer that mover A drains, as Ahead asks for it (common/leave.hpp's Told).
    struct Told {
        Tile* tile;
        uint32_t buffer, from;

        Told(Core& core, uint32_t buffer, bool by_pack) :
            tile(&tiles[core.me]), buffer(buffer), from(by_pack ? 1 : 2) {
        }

        uint32_t unread() const {
            return nn::unread(buffer);
        }

        uint32_t pages() const {
            return tile->buffers[buffer].fifo_num_pages;
        }

        bool over() const {
            return tile->ended[from] >= tile->ended[0];
        }

        bool out() const {
            return tile->ended[1] >= tile->ended[0];
        }

        uint32_t left() const {
            return tile->ends[from][tile->ended[0] & 1] - tile->buffers[buffer].acked;
        }

        void pop() const {
            cb_pop_front(buffer, 1);
        }
    };

    // Which notes the room it finds for a command.
    class Way : public WayOf<Core, Told> {
    public:
        Way(Core& core, Tile& tile) :
            WayOf(core, tile.behind, kFreed, kDrained), tile_(&tile) {
        }

        bool claim(uint32_t need, uint32_t all, uint32_t& at) {
            const bool fine = Ahead::claim(need, all, at);
            tile_->rooms.push_back({tile_->arena + at, need});
            return fine;
        }

    private:
        Tile* tile_;
    };

    // A CPU's part of a command is done; `buffer` is the one it fills for mover A.
    void ends(Tile& tile, uint32_t cpu, uint32_t buffer) {
        tile.ends[cpu][(tile.ended[cpu] + 1) & 1] = tile.buffers[buffer].received;
        ++tile.ended[cpu];
    }

    void check_end(const Tile& tile) {
        for (const std::vector<Access>& under_way : tile.tagged) {
            check(under_way.empty(), "a read is left");
        }
        check(tile.sent.empty() && tile.tag == 0, "a write or a tag is left");
        for (const Buffer& buffer : tile.buffers) {
            check(buffer.received == buffer.acked, "a token is left");
        }
    }

    // What a run works on: the memory's image and the storages it may touch.
    void open_image(
        uint8_t* bytes,
        uint32_t from,
        uint32_t bank_count,
        const int64_t* more,
        int area_count
    ) {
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
        written.clear();
        idle = 0;
        left.clear();
    }

    void start_core(uint32_t rank) {
        static std::vector<uint8_t> stacks(kCpus * kMostCores * kStack);
        for (uint32_t i = kCpus * rank; i < kCpus * (rank + 1); ++i) {
            getcontext(&cpus[i]);
            cpus[i].uc_stack = {stacks.data() + i * kStack, 0, kStack};
            makecontext(&cpus[i], run_part, 0);
            left.push_back(i);
        }
    }

    // All CPUs, a random one at a time, to their ends; the first fault, or null.
    const char* run_all(uint32_t cores, uint64_t* totals) {
        while (wrong[0] == 0 && !left.empty()) {
            running = left[dice() % left.size()];
            here = &tiles[running / kCpus];
            swapcontext(&all, &cpus[running]);
        }
        for (uint32_t rank = 0; rank < cores && wrong[0] == 0; ++rank) {
            check_end(tiles[rank]);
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

}  // namespace

extern "C" {

// The next calls' memory holds bank after bank, `each` bytes of one; 0: 4096 in turn.
void nn_blocks_banks(uint64_t each) {
    bank_bytes = each;
}

// Gives the cores' L1 back: it lies below 2 GB, where only a few cards' fit.
void nn_blocks_close() {
    for (Tile& tile : tiles) {
        if (tile.arena != 0) {
            munmap(reinterpret_cast<void*>(uintptr_t(tile.arena)), kTileBytes);
            tile.arena = 0;
        }
    }
}

// Runs a move by blocks; the first fault, or null. more: the storages the call may
// touch, five words each.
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
    static std::vector<Core> kernels(kMostCores);
    open_image(bytes, from, bank_count, more, area_count);
    for (uint32_t rank = 0; rank < cores; ++rank) {
        Tile& tile = tiles[rank];
        begin(tile);
        const uint32_t at = tile.arena + kArenaLeast + kBuffers * kBufferBytes;
        std::memcpy(l1(at), block, size);
        static Blocks p;
        const uint8_t* next = block;
        if (size == sizeof(Blocks)) {
            std::memcpy(&p, block, size);
        } else {
            each_part(p, [&](uint32_t to, uint32_t count) {
                std::memcpy(reinterpret_cast<uint8_t*>(&p) + to, next, count);
                next += count;
            });
            check(next == block + size, "a block of %u bytes", size);
        }
        check_places(p, tile);
        check(p.parts - 1u < kMostParts && p.count % p.parts == 0, "%u parts", p.parts);
        check(uint64_t(p.count) * cores <= UINT32_MAX, "%u blocks", p.count);
        const km::Block given{reinterpret_cast<const uint32_t*>(uintptr_t(at)), size};
        Core& core = kernels[rank];
        core.me = rank;
        const uint32_t arena = tile.arena;
        parts[kCpus * rank] = [=, &core] {
            check(
                read_blocks(core, given, arena, {kWork, kDrained, kFreed}, rank, cores),
                "mover A gave up"
            );
        };
        parts[kCpus * rank + 1] = [&core] {
            compute(core);
        };
        parts[kCpus * rank + 2] = [=, &core] {
            check(
                write_blocks(core, given, arena, kDone, kFreed, rank, cores),
                "mover B gave up"
            );
        };
        start_core(rank);
    }
    return run_all(cores, totals);
}

// Runs moves of whole pages in a row, all on core 0 and up: `about` holds each one's
// cores, room and block's bytes, `blocks` 1024 bytes for each block.
const char* nn_run_pages(
    uint8_t* bytes,
    uint32_t from,
    uint32_t bank_count,
    const int64_t* more,
    int area_count,
    uint32_t count,
    const uint32_t* about,
    const uint8_t* blocks,
    uint64_t* totals
) {
    static std::vector<Core> kernels(kMostCores);
    open_image(bytes, from, bank_count, more, area_count);
    wrote.assign(count, {});
    uint32_t most = 0;
    for (uint32_t i = 0; i < count; ++i) {
        most = std::max(most, about[3 * i]);
    }
    for (uint32_t rank = 0; rank < most; ++rank) {
        Tile& tile = tiles[rank];
        Core& core = kernels[rank];
        begin(tile);
        core.me = rank;
        // every core has every command: one of fewer cores is empty on the others
        const auto each = [=, &tile, &core](uint32_t cpu, uint32_t buffer, auto part) {
            for (uint32_t i = 0; i < count; ++i) {
                core.wait([&] {  // the runtime hands on the next one, no third
                    return (
                        cpu != 0
                            ? tile.ended[0] >= i
                            : tile.ended[1] + 1 >= i && tile.ended[2] + 1 >= i
                    );
                });
                const uint32_t* const one = about + 3 * i;
                check(
                    part(one, blocks + 1024 * i, rank < one[0]), "CPU %u gave up", cpu
                );
                ends(tile, cpu, buffer);
            }
        };
        parts[kCpus * rank] = [=, &tile, &core] {
            each(0, kWork, [&](const uint32_t* one, const uint8_t* block, bool has) {
                const bool odd = tile.ended[0] % 2 != 0;
                Way way(core, tile);
                if (!has) {
                    uint32_t at = 0;
                    const bool fine = way.claim(4096, kArenaLeast, at);
                    way.leave(at, 4096, 1, 0);
                    return fine;
                }
                const auto* const words = reinterpret_cast<const uint32_t*>(block);
                return read_map(
                    core,
                    km::Block{words, one[2]},
                    tile.arena,
                    one[1],
                    kArenaLeast,
                    way,
                    {kWork, kFreed, kDrained, kReady},
                    true,
                    odd,
                    rank,
                    one[0],
                    [](uint32_t) {
                        return false;
                    },
                    [&] {  // now and then all cores must have left the ones before
                        const uint32_t number = tile.ended[0];
                        tile.passed = number + 1;
                        return number % 3 != 0 || core.wait([&] {
                            return std::all_of(
                                tiles, tiles + most, [&](const Tile& one) {
                                    return one.ended[2] >= number;
                                }
                            );
                        });
                    }
                );
            });
            uint32_t at = 0;
            check(
                Way(core, tile).claim(kArenaLeast, kArenaLeast, at) && at == 0,
                "what is owed does not come"
            );
        };
        parts[kCpus * rank + 1] = [=] {
            each(1, kDrained, [](const uint32_t*, const uint8_t*, bool) {
                return true;
            });
        };
        parts[kCpus * rank + 2] = [=, &core] {
            each(2, kFreed, [&](const uint32_t*, const uint8_t*, bool has) {
                return (
                    (!has || write_slots(core, kReady, kFreed, true)) &&
                    give(core, kFreed, 1)
                );
            });
        };
        start_core(rank);
    }
    return run_all(most, totals);
}
}
