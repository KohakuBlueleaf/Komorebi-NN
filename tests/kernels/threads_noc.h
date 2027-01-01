// The movers' part of threads_metal.h: a NoC that takes its time. What a core sends to
// another arrives in order, what it sends to several in any; bytes leave L1 late, and
// what a read asks for is there only when its transaction id is told to have landed.
#pragma once

#include <algorithm>

#define NUM_DRAM_BANKS kBanks
constexpr uint32_t noc_index = CPU - 3, noc_mode = 0;
constexpr uint32_t read_cmd_buf = 0, write_cmd_buf = 1;
constexpr uint32_t NOC_MAX_BURST_SIZE = 16384, NOC_MULTICAST_WRITE_VC = 4;
constexpr uint32_t NOC_ADDR_COORD_SHIFT = 32, NOC_COORDINATE_MASK = 0xFFFF;
constexpr uint32_t kDram = 0x8000;  // of a coordinate; a core's is y << 6 | x

enum Register : uint32_t {
    NOC_TARG_ADDR_COORDINATE,
    NOC_AT_LEN_BE,
    NOC_RET_ADDR_LO,
    NOC_TARG_ADDR_LO,
    NOC_CMD_CTRL
};

constexpr uint32_t NOC_CTRL_SEND_REQ = 1;

struct Asked {
    uint64_t from;
    uint32_t to, bytes;
};

struct Sent {
    uint32_t from, coordinate, to, bytes;  // 0 bytes: one more in a word there
};

inline thread_local std::vector<Asked> asked[16];
inline thread_local std::vector<Sent> sent;
inline thread_local uint32_t tag, registers[5];
inline uint32_t noc_reads_num_issued[2];

inline uint32_t core_at(uint32_t coordinate) {
    const uint32_t core = (coordinate >> 6) * machine->columns + (coordinate & 63);
    if (core >= machine->count) {
        fail("asks for a core that is none");
    }
    return core;
}

// An address of this core's L1 on another.
inline uint8_t* on(uint32_t core, uint32_t address) {
    word_at(address);
    return reinterpret_cast<uint8_t*>(uintptr_t(address - l1_of(me) + l1_of(core)));
}

inline void lands(const Asked& one) {
    const uint32_t where = one.from >> 32, address = one.from;
    uint8_t* const to = on(me, one.to);
    machine->goes++;
    if (!(where & kDram)) {
        std::memcpy(to, on(core_at(where), address), one.bytes);
        return;
    }
    const uint32_t bank = where & 7;
    for (const Machine::Command& each : machine->commands) {
        const uint32_t in = address - each.table_at;
        const uint32_t first = (in / 2048 * kBanks + bank) * 512 + in % 2048 / 4;
        if (address >= each.table_at && first < each.table.size()) {
            const uint32_t left = each.table.size() - first;
            std::memcpy(to, each.table.data() + first, std::min(one.bytes, left * 4));
            return;
        }
    }
    for (uint32_t i = 0; i < one.bytes; i += 4) {
        const uint32_t word = stamp(bank, address + i);
        std::memcpy(to + i, &word, 4);
    }
}

inline void leaves(const Sent& one) {
    machine->goes++;
    if (one.coordinate & kDram) {
        machine->result += (
            mix(
                one.coordinate, mix(one.to, *reinterpret_cast<uint32_t*>(on(me, one.from)))
            )
        );
        return;
    }
    // The next command of a core may use its room at once (nn::wait_early).
    const Shared& there = machine->cores[core_at(one.coordinate)];
    const uint32_t after = shared->left[CPU - 3] + 1;
    if (there.left[0] >= after || there.left[1] >= after) {
        fail("writes to a core that has left the command");
    }
    uint8_t* const to = on(core_at(one.coordinate), one.to);
    if (one.bytes == 0) {
        reinterpret_cast<std::atomic<uint32_t>*>(to)->fetch_add(1);
        return;
    }
    // A flag is one word, stored whole.
    if (one.bytes == 4) {
        reinterpret_cast<std::atomic<uint32_t>*>(to)->store(
            *reinterpret_cast<uint32_t*>(on(me, one.from))
        );
        return;
    }
    std::memcpy(to, on(me, one.from), one.bytes);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// One of what was sent, the oldest of the writes to its core, or of the wakes: those
// have a command buffer of their own, and can leave before a write given earlier.
inline void one_leaves() {
    if (sent.empty()) {
        return;
    }
    chance(16);
    const Sent one = sent[(dice >> 8) % sent.size()];
    size_t i = 0;
    while (
        sent[i].coordinate != one.coordinate || (sent[i].bytes == 0) != (one.bytes == 0)
    ) {
        ++i;
    }
    leaves(sent[i]);
    sent.erase(sent.begin() + i);
}

inline bool all_left() {
    if (!sent.empty() && chance(8)) {
        one_leaves();
        return false;
    }
    while (!sent.empty()) {
        one_leaves();
    }
    return true;
}

template <bool>
uint64_t get_noc_addr_from_bank_id(uint32_t bank, uint32_t address) {
    return uint64_t(kDram | bank) << 32 | address;
}

inline uint32_t NOC_UNICAST_ADDR_X(uint64_t noc) {
    return noc >> 32 & 63;
}

inline uint32_t NOC_UNICAST_ADDR_Y(uint64_t noc) {
    return noc >> 38 & 63;
}

inline uint64_t get_noc_multicast_addr(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t address
) {
    if (noc_index == 1) {  // it runs from the far corner
        std::swap(x0, x1);
        std::swap(y0, y1);
    }
    if (x0 > x1 || y0 > y1) {
        fail("broadcasts from the wrong corner");
    }
    return uint64_t(y1 << 18 | x1 << 12 | y0 << 6 | x0) << 32 | address;
}

inline void noc_async_read_set_trid(uint32_t id) {
    tag = id;
}

inline void noc_async_read_one_packet(uint64_t from, uint32_t to, uint32_t bytes) {
    if (asked[tag].size() >= 255) {
        fail("has more reads under way than an id counts");
    }
    asked[tag].push_back({from, to, bytes});
    registers[NOC_TARG_ADDR_COORDINATE] = from >> 32;  // a local_read goes on from it
    registers[NOC_AT_LEN_BE] = bytes;
}

inline uint32_t noc_available_transactions(uint32_t, uint32_t id) {
    if (!asked[id].empty() && chance(8)) {
        lands(asked[id].back());
        asked[id].pop_back();
    }
    return 255 - asked[id].size();
}

inline bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t id) {
    if (!asked[id].empty() && chance(8)) {
        return false;
    }
    for (const Asked& one : asked[id]) {
        lands(one);
    }
    asked[id].clear();
    return true;
}

inline bool noc_cmd_buf_ready(uint32_t, uint32_t) {
    return !chance(4);
}

inline void NOC_CMD_BUF_WRITE_REG(uint32_t, uint32_t, uint32_t which, uint32_t word) {
    registers[which] = word;
    if (which == NOC_CMD_CTRL) {
        noc_async_read_one_packet(
            uint64_t(registers[NOC_TARG_ADDR_COORDINATE]) << 32 |
                registers[NOC_TARG_ADDR_LO],
            registers[NOC_RET_ADDR_LO],
            registers[NOC_AT_LEN_BE]
        );
    }
}

inline void noc_async_write(uint32_t from, uint64_t to, uint32_t bytes) {
    sent.push_back({from, uint32_t(to >> 32), uint32_t(to), bytes});
}

inline void noc_async_write_one_packet_with_trid(
    uint32_t from, uint64_t to, uint32_t bytes, uint32_t, uint32_t = 0, uint32_t = 0
) {
    noc_async_write(from, to, bytes);
}

inline void noc_async_write_set_trid(uint32_t) {
}

inline void noc_async_write_barrier() {
    while (!all_left()) {
        ;
    }
}

inline void noc_semaphore_inc(uint64_t to, uint32_t) {
    sent.push_back({0, uint32_t(to >> 32), uint32_t(to), 0});
}

template <uint32_t>
void ncrisc_noc_fast_write_any_len(
    uint32_t,
    uint32_t,
    uint32_t from,
    uint64_t to,
    uint32_t bytes,
    uint32_t,
    bool,
    bool,
    uint32_t others,
    bool
) {
    const uint32_t where = to >> 32;
    uint32_t cores = 0;
    for (uint32_t y = where >> 6 & 63; y <= (where >> 18 & 63); ++y) {
        for (uint32_t x = where & 63; x <= (where >> 12 & 63); ++x) {
            if (core_at(y << 6 | x) != me) {
                sent.push_back({from, y << 6 | x, uint32_t(to), bytes});
                ++cores;
            }
        }
    }
    if (cores != others) {
        fail("broadcasts to more or fewer cores than it says");
    }
}

inline bool ncrisc_noc_nonposted_writes_sent(uint32_t) {
    return all_left();
}

inline bool ncrisc_noc_nonposted_write_with_transaction_id_sent(uint32_t, uint32_t) {
    return all_left();
}

inline bool ncrisc_noc_nonposted_write_with_transaction_id_flushed(uint32_t, uint32_t) {
    return all_left();
}

inline void event(const char*, uint32_t) {
}

inline void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {
    noc_async_read_one_packet(from, to, bytes);
}

struct km_command_t {
    uint32_t a5, a7, a8, sequence, a4 = 0;
};

constexpr uint32_t KM_BLOCK_BANK_SHIFT = 24;

inline volatile uint32_t* get_cb_tiles_received_ptr(uint32_t buffer) {
    return reinterpret_cast<volatile uint32_t*>(&shared->pushed[buffer]);
}

inline volatile uint32_t* get_cb_tiles_acked_ptr(uint32_t buffer) {
    return reinterpret_cast<volatile uint32_t*>(&shared->popped[buffer]);
}

inline void cb_push_back(uint32_t buffer, uint32_t pages) {
    pushes(buffer, pages);
}

inline void cb_pop_front(uint32_t buffer, uint32_t pages) {
    pops(buffer, pages);
}

inline uint32_t get_write_ptr(uint32_t buffer) {
    return interfaces[buffer].fifo_wr_ptr;
}

inline uint32_t get_read_ptr(uint32_t buffer) {
    return interfaces[buffer].fifo_rd_ptr;
}

namespace km {
    enum { kFlushAtomics, kFlushSent, kFlushWrites, kStReader, kStWriter };

    class Movement {
    public:
        struct Args {
            uint32_t me, control;
        };

        Args args() const {
            return {me, l1_of(me) + kLiveAt};
        }

        volatile uint32_t* control(uint32_t offset) const {
            return (
                reinterpret_cast<volatile uint32_t*>(uintptr_t(args().control + offset))
            );
        }

        uint64_t core_noc(uint32_t core, uint32_t address) const {
            const uint32_t x = core % machine->columns, y = core / machine->columns;
            return uint64_t(y << 6 | x) << 32 | address;
        }

        void produce(uint32_t) const {
        }

        void consume(uint32_t) const {
        }

        template <typename Ready>
        bool wait(Ready ready) const {
            wait_for(
                [&] {
                    if (chance(8)) {
                        one_leaves();
                    }
                    return ready();
                },
                "has no part that can go on"
            );
            return true;
        }

        bool flushed(int, int) const {
            noc_async_write_barrier();
            return true;
        }
    };

    inline uint32_t sequence_before(uint32_t sequence, uint32_t back) {
        return sequence - back;  // a grid's few commands
    }

    // Until every core has left the commands up to that one, both movers of it.
    template <typename Command>
    inline bool wait_left(const Movement& core, const Command& command, uint32_t back) {
        const uint32_t sequence = sequence_before(command.sequence, back);
        return core.wait([&] {
            return std::all_of(
                machine->cores,
                machine->cores + machine->count,
                [&](const Shared& each) {
                    return each.left[0] >= sequence && each.left[1] >= sequence;
                }
            );
        });
    }

    template <typename Command>
    inline bool has_left(const Movement&, const Command& command, uint32_t back) {
        const uint32_t sequence = sequence_before(command.sequence, back);
        return std::all_of(
            machine->cores, machine->cores + machine->count, [&](const Shared& each) {
                return each.left[0] >= sequence && each.left[1] >= sequence;
            }
        );
    }
}  // namespace km
