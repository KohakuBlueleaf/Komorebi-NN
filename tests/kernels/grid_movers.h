// A mover's side of grid_metal.h.
#pragma once

#define NUM_DRAM_BANKS 8
#define KM_BLOCK_BANK_SHIFT 28
constexpr uint32_t noc_index = CPU == 3 ? 0 : 1;

struct km_command_t {
    uint32_t sequence = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0, a8 = 0;
};

inline grid::Noc& my_noc() {
    return mine->noc[noc_index];
}

inline uint32_t read_id = 0, write_id = 0;

template <bool>
uint64_t get_noc_addr_from_bank_id(uint32_t bank, uint32_t address) {
    if (address >= card->bank_bytes) {
        fail("names a page outside the memory");
    }
    return grid::kDram | uint64_t(bank) << 32 | address;
}

inline uint32_t get_read_ptr(uint32_t buffer) {
    return interfaces[buffer].fifo_rd_ptr;
}

inline uint32_t get_write_ptr(uint32_t buffer) {
    return interfaces[buffer].fifo_wr_ptr;
}

inline volatile uint32_t* get_cb_tiles_received_ptr(uint32_t buffer) {
    return reinterpret_cast<volatile uint32_t*>(&mine->received[buffer]);
}

inline volatile uint32_t* get_cb_tiles_acked_ptr(uint32_t buffer) {
    return reinterpret_cast<volatile uint32_t*>(&mine->acked[buffer]);
}

inline void cb_push_back(uint32_t buffer, uint32_t pages) {
    ring_push(buffer, pages);
}

inline void cb_pop_front(uint32_t buffer, uint32_t pages) {
    ring_pop(buffer, pages);
}

inline void noc_async_read_set_trid(uint32_t id) {
    read_id = id;
}

inline void noc_async_write_set_trid(uint32_t id) {
    write_id = id;
}

inline uint32_t noc_available_transactions(uint32_t, uint32_t id) {
    return 255 - my_noc().reading[id] - my_noc().writing[id];
}

#define MEM_ZEROS_SIZE 512
#define MEM_ZEROS_BASE (base + grid::kZeros)

// Of this core's L1.
inline uint64_t get_noc_addr(uint32_t address) {
    return address - base + grid::kL1 + uint64_t(me) * grid::kL1Bytes;
}

inline bool waited = false;  // for the commands before, in this one

inline void send(bool read, const grid::Transfer& what) {
    if (!waited) {
        fail("reads or writes before it has waited for the commands before");
    }
    grid::Noc& noc = my_noc();
    std::lock_guard held(noc.lock);
    if ((read ? noc.reading : noc.writing)[what.id]++ >= 255) {
        fail("has more than 255 transfers of an id under way");
    }
    ++noc.open;
    (read ? noc.reads : noc.writes).push_back(what);
}

inline void noc_async_read_one_packet(uint64_t from, uint32_t to, uint32_t bytes) {
    const uint32_t line = (from & grid::kDram) != 0 ? 63 : 15;  // L1's lines are 16
    if ((from & line) != (to & line)) {
        fail("reads to a place that the bytes of a line do not lie at");
    }
    send(true, {from, to, bytes, read_id});
}

inline void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {
    noc_async_read_one_packet(from, to, bytes);
}

inline void noc_async_write(uint32_t from, uint64_t to, uint32_t bytes) {
    send(false, {from, to, bytes, write_id});
}

inline void noc_async_write_one_packet_with_trid(
    uint32_t from, uint64_t to, uint32_t bytes, uint32_t id
) {
    send(false, {from, to, bytes, id});
}

inline void noc_semaphore_inc(uint64_t at, uint32_t by) {
    send(false, {0, at, 0, 0, by});
}

inline bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t id) {
    return my_noc().reading[id] == 0;
}

inline bool ncrisc_noc_nonposted_writes_sent(uint32_t) {
    for (const auto& count : my_noc().writing) {
        if (count != 0) {
            return false;
        }
    }
    return true;
}

inline bool ncrisc_noc_nonposted_write_with_transaction_id_sent(uint32_t, uint32_t id) {
    return my_noc().writing[id] == 0;
}

inline bool ncrisc_noc_nonposted_write_with_transaction_id_flushed(
    uint32_t, uint32_t id
) {
    return my_noc().writing[id] == 0;
}

inline void noc_async_write_barrier() {
    wait_for(
        [] {
            return my_noc().open == 0;
        },
        "waits for its writes"
    );
}

namespace km {
    constexpr uint32_t kFlushReads = 1, kFlushWrites = 2, kFlushAtomics = 4;
    constexpr uint32_t kFlushSent = 8, kStReader = 0, kStWriter = 1;
    constexpr uint32_t kFirstRank = 120;  // the cards before this one have these

    struct Args {
        uint32_t me, control;
    };

    class Movement {
    public:
        const Args args_{::me, base + grid::kLive};

        const Args& args() const {
            return args_;
        }

        // From a rank among the cores of all cards; this is the second card.
        uint32_t core_of(uint32_t rank) const {
            return rank - kFirstRank;
        }

        // `core`: among this card's own, as args().me.
        uint64_t core_noc(uint32_t core, uint32_t address) const {
            if (core >= mine->cores) {
                fail("writes to a core that is not there");
            }
            return address - base + grid::kL1 + uint64_t(core) * grid::kL1Bytes;
        }

        volatile uint32_t* control(uint32_t offset) const {
            return (
                reinterpret_cast<volatile uint32_t*>(uintptr_t(args_.control + offset))
            );
        }

        void produce(uint32_t) const {
        }

        void consume(uint32_t) const {
        }

        template <typename Ready>
        bool wait(Ready ready) const {
            wait_for(ready, "waits for ever");
            return true;
        }

        bool flushed(uint32_t, uint32_t) const {
            noc_async_write_barrier();
            return true;
        }
    };

    template <typename Core, typename Command>
    bool wait_left(Core&, const Command&, uint32_t) {
        return true;
    }

    template <typename Core, typename Command>
    bool has_left(Core&, const Command&, uint32_t) {
        return true;
    }
}  // namespace km
