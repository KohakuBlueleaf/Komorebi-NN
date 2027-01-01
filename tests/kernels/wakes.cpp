// Whether a core tells another of data only once the data has left: each mover that
// sends to other cores runs as it is, on every core of real plans, over a NoC whose
// writes stay behind until the mover waits for them (test_wakes.py). On a card a wake
// has a command buffer of its own and may leave before a write given ahead of it.
#include <sys/mman.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#define tt_l1_ptr
#define COMPILE_FOR_BRISC 1
#define NUM_DRAM_BANKS 8u
#define NOC_MAX_BURST_SIZE 16384
#define NOC_UNICAST_ADDR_X(at) 0
#define NOC_UNICAST_ADDR_Y(at) 0

namespace {

    constexpr uint32_t kArena = 0x10000000, kArenaBytes = 4 << 20;
    constexpr uint32_t kCells = kArena + kArenaBytes, kBlock = kCells + 4096;
    constexpr uint32_t kBuffersAt = kBlock + 65536, kDepth = 64;
    constexpr uint64_t kOfCore = 1ull << 60;  // a NoC address in core `at >> 36`'s L1

    struct Buffer {
        uint32_t fifo_num_pages, at;
        volatile uint32_t received, acked;
    };

    Buffer buffers[8];
    std::set<uint32_t> unsent;  // the cores with writes that have not left
    std::set<uint32_t> untold;  // and those with writes that no wake has followed
    std::mt19937 dice(1);
    uint64_t wakes = 0, early = 0;

    uint32_t core_of(uint64_t at) {
        return uint32_t(at >> 36) & 0xFFFFFF;
    }

    void push(uint32_t buffer, uint32_t word) {
        Buffer& b = buffers[buffer];
        const uint32_t place = b.at + b.received % kDepth * 64;
        *reinterpret_cast<uint32_t*>(uintptr_t(place)) = word;
        b.received = b.received + 1;
    }

    struct Core {
        uint32_t me;

        struct Args {
            uint32_t me;
        };

        Args args() const {
            return {me};
        }

        uint64_t core_noc(uint32_t core, uint32_t at) const {
            return kOfCore | uint64_t(core) << 36 | at;
        }

        void produce(uint32_t) const {
        }

        void consume(uint32_t) const {
        }

        // The other cores are quick: whatever this one waits to hear is said.
        template <typename Ready>
        bool wait(Ready ready) const {
            for (uint32_t turn = 0; !ready(); ++turn) {
                if (turn == 1000) {
                    return false;
                }
                std::fill_n(reinterpret_cast<uint32_t*>(uintptr_t(kCells)), 1024, ~0u);
            }
            return true;
        }

        bool flushed(uint32_t what, uint32_t) const;
    };

}  // namespace

namespace km {
    constexpr uint32_t kFlushReads = 0, kFlushSent = 1, kFlushWrites = 2;
    constexpr uint32_t kFlushAtomics = 3, kStReader = 0, kStWriter = 1;
    constexpr uint32_t kWhereData = 0;

    struct Block {
        const uint32_t* words;
        uint32_t bytes;
    };
}  // namespace km

bool Core::flushed(uint32_t what, uint32_t) const {
    if (what == km::kFlushSent || what == km::kFlushWrites) {
        unsent.clear();
    }
    return true;
}

constexpr uint32_t noc_index = 0, noc_mode = 0, write_cmd_buf = 0;
constexpr uint32_t NOC_MULTICAST_WRITE_VC = 4, NOC_MAX_TRANSACTION_ID_COUNT = 255;
constexpr uint32_t KM_BLOCK_BANK_SHIFT = 24;

struct km_command_t {
    uint32_t a1, a2, a3, a4, a5, a6, a7, a8;
};

inline void invalidate_l1_cache() {
}

template <bool kDram>
inline uint64_t get_noc_addr_from_bank_id(uint32_t bank, uint32_t address) {
    return uint64_t(bank) << 36 | address;
}

inline uint64_t get_noc_multicast_addr(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t address
) {
    return address;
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
    return buffers[buffer].at + buffers[buffer].received % kDepth * 64;
}

inline uint32_t get_read_ptr(uint32_t buffer) {
    return buffers[buffer].at + buffers[buffer].acked % kDepth * 64;
}

inline void cb_push_back(uint32_t buffer, uint32_t count) {
    buffers[buffer].received = buffers[buffer].received + count;
}

inline void cb_pop_front(uint32_t buffer, uint32_t count) {
    buffers[buffer].acked = buffers[buffer].acked + count;
}

inline void noc_async_read_set_trid(uint32_t) {
}

inline void noc_async_read(uint64_t, uint32_t, uint32_t) {
}

inline void noc_async_read_one_packet(uint64_t, uint32_t, uint32_t) {
}

inline bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t) {
    return true;
}

inline uint32_t noc_available_transactions(uint32_t, uint32_t) {
    return NOC_MAX_TRANSACTION_ID_COUNT;
}

inline bool noc_cmd_buf_ready(uint32_t, uint32_t) {
    return true;
}

inline void noc_async_read_barrier() {
}

// The registers that contract/gather.hpp gives its reads by.
constexpr uint32_t read_cmd_buf = 1, NOC_TARG_ADDR_COORDINATE = 0, NOC_AT_LEN_BE = 0;
constexpr uint32_t NOC_ADDR_COORD_SHIFT = 36, NOC_COORDINATE_MASK = 0xFFFFFF;
constexpr uint32_t NOC_RET_ADDR_LO = 0, NOC_TARG_ADDR_LO = 0, NOC_CMD_CTRL = 0;
constexpr uint32_t NOC_CTRL_SEND_REQ = 1;
uint32_t noc_reads_num_issued[2] = {};

inline void NOC_CMD_BUF_WRITE_REG(uint32_t, uint32_t, uint32_t, uint32_t) {
}

inline void noc_async_write_barrier() {
    unsent.clear();
}

inline void noc_async_write(uint32_t, uint64_t to, uint32_t) {
    if (to & kOfCore) {
        unsent.insert(core_of(to));
        untold.insert(core_of(to));
    }
}

template <uint32_t kMode>
inline void ncrisc_noc_fast_write_any_len(
    uint32_t,
    uint32_t,
    uint32_t,
    uint64_t,
    uint32_t,
    uint32_t,
    bool,
    bool,
    uint32_t,
    bool
) {
}

// The writes leave, but not before they are asked after once in vain.
inline bool ncrisc_noc_nonposted_writes_sent(uint32_t) {
    if (!unsent.empty() && dice() % 4 != 0) {
        return false;
    }
    unsent.clear();
    return true;
}

inline void noc_semaphore_inc(uint64_t to, uint32_t) {
    ++wakes;
    early += unsent.count(core_of(to));
    untold.erase(core_of(to));
}

// The senders' own functions and states are called from here.
#define private public
#include "attention/backward_movers.hpp"
#include "common/walk.hpp"  // the reductions take least() from it
#include "contract/results.hpp"
#include "norm/grad_movers.hpp"
#include "norm/group_movers.hpp"
#include "reduce/send.hpp"
#include "reduce/tiles_write.hpp"
#undef private

#include "plan/attention.hpp"
#include "plan/contract.hpp"
#include "plan/norm.hpp"
#include "plan/reduce.hpp"

using namespace nn;
using namespace nn::plan;

namespace {

    using Sizes = std::vector<int64_t>;

    uint32_t scratch = 1 << 20;

    uint32_t room_for(int64_t pages, uint32_t bytes) {
        const uint32_t at = scratch;
        scratch += (pages + NUM_DRAM_BANKS - 1) / NUM_DRAM_BANKS * bytes;
        return at;
    }

    View whole(uint8_t type, bool tiles, const Sizes& sizes) {
        Store store{0, type, tiles, sizes};
        store.address = room_for(pages_of(store), kPageItems << item_shift(type));
        return View::whole(store);
    }

    Card card() {
        Card made{120, NUM_DRAM_BANKS, room_for, 12, {0, 7}};
        made.arena = 860000;
        return made;
    }

    const Command& of(const std::vector<Command>& commands, Kernel kernel) {
        for (const Command& each : commands) {
            if (each.kernel == kernel) {
                return each;
            }
        }
        std::printf("no command of kernel %d\n", int(kernel));
        std::exit(2);
    }

    template <typename Descriptor>
    Descriptor block_of(const Command& command) {
        Descriptor made;
        std::memcpy(&made, command.block.data(), sizeof(made));
        return made;
    }

    // Runs `part(core)` on every core of a command; tells of what is wrong.
    template <typename Part>
    int runs(const char* what, uint32_t cores, Part part) {
        wakes = early = 0;
        uint32_t stuck = 0, forgotten = 0;
        for (uint32_t me = 0; me < cores; ++me) {
            std::memset(reinterpret_cast<void*>(uintptr_t(kCells)), 0, 4096);
            for (uint32_t b = 0; b < 8; ++b) {
                buffers[b] = {kDepth, kBuffersAt + b * kDepth * 64, 0, 0};
            }
            unsent.clear();
            untold.clear();
            Core core{me};
            stuck += !part(core);
            forgotten += untold.size();
        }
        std::printf(
            "%s: %u cores, %llu wakes, %llu before their data had left, %u cores "
            "not told, %u stuck\n",
            what,
            cores,
            static_cast<unsigned long long>(wakes),
            static_cast<unsigned long long>(early),
            forgotten,
            stuck
        );
        return wakes == 0 || early != 0 || forgotten != 0 || stuck != 0;
    }

    void lay(uint32_t at, const std::vector<uint8_t>& bytes) {
        std::memcpy(reinterpret_cast<void*>(uintptr_t(at)), bytes.data(), bytes.size());
    }

    std::vector<Command> reduction(bool tiles, const Sizes& sizes, uint32_t dims) {
        Sizes to = sizes;
        for (size_t i = 0; i < to.size(); ++i) {
            to[i] = dims >> i & 1 ? 1 : to[i];
        }
        Program program;
        program.steps.push_back({Op::input, false, 0, 0, 0, 0});
        program.outputs = {0};
        program.integer = {false};
        std::vector<Command> commands;
        plan_reduce(
            {ReduceOp::sum, dims, 0},
            program,
            {whole(kFp32, tiles, sizes)},
            sizes,
            {whole(kFp32, true, to)},
            card(),
            commands
        );
        return commands;
    }

    int tiles() {
        const auto commands = reduction(true, {1, 4096, 4096}, 2);
        const Command& command = of(commands, Kernel::reduce_tiles);
        const TileFold fold = block_of<TileFold>(command);
        return runs("a reduction of tiles", command.cores, [&](Core& core) {
            lay(kArena, command.block);
            const auto team = TileShares(fold, command.cores).team(core.me);
            TileMade& made = (
                *reinterpret_cast<TileMade*>(uintptr_t(kArena + kTileMadeAt))
            );
            made = {kArena + kTileResultsAt, team.unit, 1, 0};
            if (team.count > 1 && core.me != team.first + team.count - 1) {
                push(0, kArena + kTileMadeAt);
            }
            push(0, kEnd);
            return write_tiles(core, kArena, kCells, 0, 1, core.me, command.cores);
        });
    }

    int folds() {
        const auto commands = reduction(false, {3, 100, 4000}, 4);
        const Command& command = of(commands, Kernel::reduce);
        return runs("a reduction", command.cores, [&](Core& core) {
            lay(kArena + kBlockAt, command.block);
            const FoldHead& head = nn::Block(kArena + kBlockAt).fold();
            const FoldShares shares(head, command.cores);
            const uint32_t note = kBlock;
            const uint32_t first = shares.bundle_of(shares.first(core.me));
            uint32_t from = 0, count = 0;
            shares.holders(first, from, count);
            *reinterpret_cast<FoldNote*>(uintptr_t(note)) = {
                first, 0, {kArena, 0}, 1, 0, {}
            };
            if (count > 1) {
                push(0, note);
            }
            push(0, kEnd);
            return send_folds(core, kArena, kCells, 0, 1, core.me, command.cores);
        });
    }

    int sums() {
        const Sizes sizes{64, 128, 2048}, line{1, 1, 2048}, column{64, 128, 1};
        const View x = whole(kFp32, true, sizes), g = whole(kFp32, true, sizes);
        const View mean = whole(kFp32, false, column);
        const View rstd = whole(kFp32, false, column);
        const View weight = whole(kFp32, false, line), dx = whole(kFp32, true, sizes);
        const View dw = whole(kFp32, false, line), db = whole(kFp32, false, line);
        std::vector<Command> commands;
        plan_normalize_backward(
            g, x, &mean, rstd, &weight, 4, &dx, &dw, &db, card(), commands
        );
        const Command& command = of(commands, Kernel::normalize_backward);
        const Sums sums = block_of<RowGrad>(command).sums;
        return runs("the sums of a norm's gradients", sums.cores, [&](Core& core) {
            for (uint32_t i = 0; i < 3; ++i) {
                push(0, 1);
            }
            return share_sums(core, sums, kArena, kCells, 0, 1);
        });
    }

    int rows() {
        const Sizes sizes{1, 32, 8192}, line{1, 1, 8192}, column{1, 32, 1};
        const View x = whole(kFp32, true, sizes), y = whole(kFp32, true, sizes);
        const View mean = whole(kFp32, false, column);
        const View rstd = whole(kFp32, false, column);
        std::vector<Command> commands;
        plan_normalize(
            x,
            nullptr,
            nullptr,
            4,
            true,
            1e-5,
            y,
            &mean,
            &rstd,
            Tail::None,
            false,
            card(),
            commands
        );
        const Command& command = of(commands, Kernel::normalize);
        return runs("the parts of a long row", command.cores, [&](Core& core) {
            RowNorm p = block_of<RowNorm>(command);
            p.member = core.me % p.parts;
            RowReader<Core> reader(
                core, p, kArena, 0, 1, 2, kCells, core.me, command.cores
            );
            reader.share();
            for (uint32_t i = 0; i < 100; ++i) {  // where it tells later, in its steps
                reader.step();
            }
            return true;
        });
    }

    int groups() {
        const int64_t n = 2, c = 320, of = 32, pixels = 4096;
        View x = whole(kBf16, true, {n, pixels, c});
        x.sizes = {n, pixels, of, c / of};
        x.strides = {pixels * c, c, c / of, 1};
        View y = x;
        y.store = whole(kBf16, true, {n, pixels, c}).store;
        const View mean = whole(kFp32, false, {n, 1, of, 1});
        const View rstd = whole(kFp32, false, {n, 1, of, 1});
        std::vector<Command> commands;
        plan_normalize(
            x,
            nullptr,
            nullptr,
            10,
            true,
            1e-5,
            y,
            &mean,
            &rstd,
            Tail::None,
            false,
            card(),
            commands
        );
        const Command& command = ::of(commands, Kernel::normalize_groups);
        const GroupNorm p = block_of<GroupNorm>(command);
        return runs("the parts of groups", command.cores, [&](Core& core) {
            lay(kArena, command.block);
            GroupReader<Core, GroupNorm> reader(
                core, p, kArena, kCells, p.grid.run_of(core.me), 0, 1, 2
            );
            for (uint32_t t = 0; t < p.turns; ++t) {
                reader.teams_[t] = (
                    GroupTeams(
                        p,
                        t,
                        p.grid.run_of(core.me),
                        t == 0 ? nullptr : &reader.teams_[t - 1].here
                    )
                );
                reader.send(t, 0);
                reader.send(t, 1);
            }
            return true;
        });
    }

    // Steps a sender's machine from `from` to `to`; the other cores are quick.
    template <typename Machine, typename State>
    bool steps(Machine& machine, State from, State to, uint32_t others) {
        machine.state_ = from;
        for (uint32_t i = 0; i < 1000 && machine.state_ != to; ++i) {
            machine.step();
            if (untold.empty() && machine.state_ != from) {
                set_cell(kCells, kArrived, others);
            }
        }
        return machine.state_ == to;
    }

    int attention() {
        const Sizes q{1, 8, 512, 64}, lse{1, 8, 512, 1};
        const auto like = [&](const Sizes& sizes) {
            return whole(kBf16, true, sizes);
        };
        const View one = whole(kFp32, true, lse);
        std::vector<Command> commands;
        plan_attention_backward(
            like(q),
            like(q),
            like(q),
            like(q),
            like(q),
            one,
            0.125,
            {},
            kHiFi2,
            like(q),
            like(q),
            like(q),
            nullptr,
            card(),
            commands
        );
        const Command& command = of(commands, Kernel::attention_backward);
        const AttentionBackward p = block_of<AttentionBackward>(command);
        return runs("attention's gradients", command.cores, [&](Core& core) {
            const BackwardSeat here(p, core.me);
            if (!here.in) {
                return true;
            }
            using Results = BackwardResults<Core>;
            Results results(core, p, here, kArena, kCells, 0, 1, 2);
            const bool sent = (
                steps(results, Results::kSend, Results::kAdded, p.strip - 1)
            );
            push(1, 1);
            results.step();
            return sent && results.state_ == Results::kEmpty;
        });
    }

    int products() {
        const int64_t n = 16, c = 64, o = 64, s = 32;
        const View image = whole(kBf16, true, {n, s * s, c});
        const View weight = whole(kBf16, true, {3, 3, o, c});
        const View grad = whole(kBf16, true, {n, s * s, o});
        const View x{image.store, {n, c, s, s}, {s * s * c, 1, s * c, c}, 0};
        const View g{grad.store, {n, o, s, s}, {s * s * o, 1, s * o, o}, 0};
        const View w{weight.store, {o, c, 3, 3}, {c, 1, 3 * o * c, o * c}, 0};
        std::vector<Command> commands;
        Products products([](const std::vector<uint32_t>& table) {
            return room_for((table.size() * 4 + 4095) / 4096, 4096);
        });
        const plan::Window window{{1, 1}, {1, 1}, {1, 1}};
        plan_conv_weight_grad(g, x, window, w, kHiFi2, card(), products, commands);
        const Command& command = of(commands, Kernel::contract_product);
        const Product p = block_of<Product>(command);
        return runs("the sums of a product", command.cores, [&](Core& core) {
            const Seat here(p, core.me);
            if (!here.in || here.shares < 2) {
                return true;
            }
            using Sender = Shares<Core>;
            Sender shares(core, p, here, kArena, kCells, Tokens{0, 1, 2, 3, 4});
            push(1, 1);
            return steps(shares, Sender::kSummed, Sender::kAdded, here.shares - 1);
        });
    }

}  // namespace

int main() {
    if (mmap(
        reinterpret_cast<void*>(uintptr_t(kArena)),
        kArenaBytes + (1 << 20),
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
        -1,
        0
    ) == MAP_FAILED) {
        return std::puts("no memory at L1's address"), 77;
    }
    int wrong = 0;
    for (const auto part : {tiles, folds, sums, rows, groups, attention, products}) {
        wrong += part();
    }
    return wrong != 0;
}
