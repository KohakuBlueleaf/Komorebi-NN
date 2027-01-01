// Plans of the real planner on small machines, run by the product's code as it is with
// a thread for each of the five CPUs of every core: does it end, do the CPUs do the
// same steps, and are the tiles of a that meet those of their chunk? Arguments: the
// five libraries.
#define CPU 5

#include <dlfcn.h>
#include <signal.h>
#include <sys/mman.h>

#include <algorithm>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <thread>

#include "threads_metal.h"
#include "plan/contract.hpp"

using namespace nn;
using namespace nn::plan;

namespace {
    constexpr uint32_t kJunk = 0x3FFFFFFF;  // as a place or a count: far outside
    constexpr uint32_t kSeeds = 3;

    using CpuRuns = void (*)(Machine*, uint32_t);
    CpuRuns g_cpus[5];
    Product g_product;
    std::vector<uint32_t> g_table;
    uint32_t g_table_at, g_next = 0x1000, g_maps = 0, g_moved = 0;

    uint32_t take(int64_t pages, uint32_t bytes) {
        const uint32_t at = g_next;
        g_next += (pages + 7) / 8 * bytes;
        return at;
    }

    Store store(uint8_t type, bool tiles, std::vector<int64_t> shape) {
        Store s{0, type, tiles, std::move(shape)};
        s.address = take(pages_of(s), 1024u << item_shift(type));
        return s;
    }

    // The stamps of the tiles that compute selects for a chunk of a, by the table.
    std::set<uint32_t> tiles_of(const Seat& here, const Chunk& chunk) {
        const Product& p = g_product;
        const uint32_t row = here.row_band * p.down + chunk.block.row_block;
        const bool turns = takes_turns(p);  // then each piece has a part of the table
        const uint32_t part = turns ? row * p.pieces + chunk.piece : row;
        const uint32_t* const begin = &g_table[part * p.table_pages * 512];
        const uint32_t* word = begin + begin[turns ? 0 : chunk.piece];
        std::map<uint32_t, uint32_t> rows;  // by place
        for (uint32_t left = *word++; left != 0; --left, ++word) {
            rows[*word >> kRowBits] = *word & ((1u << kRowBits) - 1);
        }
        std::set<uint32_t> stamps;
        for (uint32_t i = chunk.block.rows.count * chunk.taps.count; i-- != 0;) {
            const uint32_t count = *word++;
            for (uint32_t c = 0; c < chunk.channels.count; ++c) {
                uint32_t sum = 0;
                for (uint32_t k = 0; k < count; ++k) {
                    const uint32_t* pattern = (
                        begin + p.patterns / 4 + (word[k] >> 16) * (kPatternBytes / 4)
                    );
                    uint32_t picks = 0;
                    for (uint32_t at = 0; at < kPatternBytes / 4; ++at) {
                        picks = mix(picks, pattern[at]);
                    }
                    const uint32_t page = (
                        batch_page(p.a, chunk.block.run) +
                        int32_t(rows.at(word[k] & 0xFFFF)) * p.a.row +
                        int32_t(chunk.channels.first + c) * p.a.column
                    );
                    sum += (
                        mix(
                            stamp(page % kBanks, p.a.address + page / kBanks * 2048), picks
                        )
                    );
                }
                stamps.insert(sum);
            }
            word += count;
        }
        return stamps;
    }

    // Whether the products of a core met its chunks of a, each its own tiles.
    bool in_order(uint32_t core, const Shared& own) {
        const Seat here(g_product, core);
        const std::vector<uint32_t>& met = own.met[g_product.flipped];
        size_t at = 0;
        for (uint32_t number = 0; here.in && number < chunks_of(g_product); ++number) {
            const Chunk chunk(g_product, here, number);
            if (chunk.empty()) {
                continue;
            }
            if (at == own.starts.size() || own.starts[at] != number) {
                std::printf("core %u does not come to chunk %u\n", core, number);
                return false;
            }
            const uint32_t first = own.starts[at + 1];
            at += 2;
            const size_t end = (
                at == own.starts.size() ? met.size() : own.starts[at + 1]
            );
            const std::set<uint32_t> tiles = tiles_of(here, chunk);
            for (size_t i = first; i < end; ++i) {
                // or the ones that a bias is added by
                if (!tiles.count(met[i]) && (met[i] & 0xFFFF) != 0x3F80) {
                    std::printf(
                        "core %u meets another tile than chunk %u's\n", core, number
                    );
                    return false;
                }
            }
        }
        return at == own.starts.size();
    }

    // A command, and what it did alone.
    struct Alone {
        Product product;
        Machine::Command command;
        std::unique_ptr<Machine> did;
    };

    // The commands by `count` cores, one straight after another; false: something is
    // wrong.
    bool runs(
        const std::vector<const Alone*>& commands,
        uint32_t count,
        uint32_t columns,
        uint32_t seed,
        std::unique_ptr<Machine>& all
    ) {
        all = std::make_unique<Machine>();
        all->count = count;
        all->columns = columns;
        all->seed = seed;
        for (const Alone* each : commands) {
            all->commands.push_back(each->command);
        }
        std::mt19937 random(seed);
        for (size_t i = 0; i < commands.size(); ++i) {
            const bool some = random() % 4 != 0;
            const uint32_t freed = random() % kPages[kFreed] + 1;
            all->maps.push_back({some ? freed : 0, random() % (kPages[kDrained] + 1)});
            g_maps += some;
            // One after others stands anywhere on the grid that it fits.
            const Product& p = commands[i]->product;
            const uint32_t wide = columns - wide_of(p);
            const uint32_t high = count / columns - high_of(p);
            const uint32_t x = i ? random() % (wide + 1) : 0;
            const uint32_t y = i ? random() % (high + 1) : 0;
            all->places.push_back(x | y << 8);
            all->commands[i].cores += y * columns + x;
            g_moved += x + y != 0;
        }
        for (uint32_t core = 0; core < count; ++core) {
            auto* const l1 = reinterpret_cast<uint8_t*>(uintptr_t(l1_of(core)));
            std::fill_n(reinterpret_cast<uint32_t*>(l1), kL1Bytes / 4, kJunk);
            std::memset(l1 + kCellsAt, 0, kWordsAt - kCellsAt);
            for (size_t i = 0; i < commands.size(); ++i) {
                std::memcpy(
                    l1 + kWordsAt + i * kWordsBytes,
                    &commands[i]->product,
                    sizeof(Product)
                );
            }
        }
        std::vector<std::thread> cpus;
        for (uint32_t core = 0; core < count; ++core) {
            for (CpuRuns cpu : g_cpus) {
                cpus.emplace_back(cpu, all.get(), core);
            }
        }
        for (std::thread& cpu : cpus) {
            cpu.join();
        }
        for (uint32_t core = 0; core < count; ++core) {
            const Shared& own = all->cores[core];
            const char* wrong = nullptr;
            if (own.did[0] != own.did[1]) {
                wrong = "unpack and math do other steps";
            } else if (own.regs[1] != own.regs[2]) {
                wrong = "math and pack use Dst otherwise";
            }
            for (uint32_t i = 0; i < kBuffers; ++i) {
                if (own.pushed[i] != own.popped[i]) {
                    wrong = "a token is left";
                }
            }
            if (wrong) {
                return std::printf("core %u: %s\n", core, wrong), false;
            }
            if (commands.size() == 1 && selects_a(g_product) && !in_order(core, own)) {
                return false;
            }
        }
        return true;
    }

    // The command alone does the same in any order of the CPUs; `one` keeps it.
    bool steady(Alone& one, uint32_t cores, uint32_t columns, uint32_t from) {
        std::unique_ptr<Machine>& first = one.did;
        std::unique_ptr<Machine> other;
        for (uint32_t seed = 1; seed <= kSeeds; ++seed) {
            std::unique_ptr<Machine>& now = seed == 1 ? first : other;
            if (!runs({&one}, cores, columns, from + seed, now)) {
                return false;
            }
            for (uint32_t core = 0; core < cores; ++core) {
                for (int of : {0, 1}) {
                    if (now->cores[core].met[of] != first->cores[core].met[of]) {
                        std::printf(
                            "core %u meets other tiles in other orders\n", core
                        );
                        return false;
                    }
                }
            }
            if (now->result != first->result) {
                return std::puts("another result in another order"), false;
            }
        }
        return true;
    }

    // The commands in a row do what each does alone, whatever the one before left.
    bool in_a_row(
        const std::vector<const Alone*>& commands, uint32_t count, uint32_t columns
    ) {
        for (uint32_t seed = 1; seed <= kSeeds; ++seed) {
            std::unique_ptr<Machine> all;
            if (!runs(commands, count, columns, count * 1000 + seed, all)) {
                return false;
            }
            uint32_t result = 0;
            for (const Alone* each : commands) {
                result += each->did->result;
            }
            bool same = result == all->result;
            for (uint32_t core = 0; core < count; ++core) {
                for (int of : {0, 1}) {
                    std::vector<uint32_t> met;
                    for (size_t i = 0; i < commands.size(); ++i) {
                        const Alone& each = *commands[i];
                        const uint32_t as = (
                            from_place(each.product, core, all->places[i])
                        );
                        if (as < count) {
                            const auto& its = each.did->cores[as].met[of];
                            met.insert(met.end(), its.begin(), its.end());
                        }
                    }
                    same = same && met == all->cores[core].met[of];
                }
            }
            if (!same) {
                return std::puts("commands in a row do other than alone"), false;
            }
        }
        return true;
    }
}  // namespace

int main(int, char** given) {
    if (mmap(
        reinterpret_cast<void*>(uintptr_t(kL1)),
        size_t(kMostCores) * kL1Bytes,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
        -1,
        0
    ) == MAP_FAILED) {
        return std::puts("no memory at L1's address"), 77;
    }
    signal(SIGSEGV, [](int) {
        const char said[] = "a CPU reads where nothing lies\n";
        static_cast<void>(!write(1, said, sizeof said - 1));
        _exit(1);
    });
    for (int cpu = 0; cpu < 5; ++cpu) {
        void* library = dlopen(given[1 + cpu], RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            return std::puts(dlerror()), 2;
        }
        g_cpus[cpu] = reinterpret_cast<CpuRuns>(dlsym(library, "cpu_runs"));
    }
    std::mt19937 random(1);
    const auto one_of = [&](std::initializer_list<int64_t> of) {
        return of.begin()[random() % of.size()];
    };
    std::map<uint32_t, uint32_t> turns;  // plans whose rows of so many select in turns
    uint32_t alone = 0, few = 0, gradients = 0, deep = 0;
    std::map<uint32_t, std::vector<Alone>> rows;  // by the machine's cores
    uint32_t after[2][2] = {};  // in a row: whether one takes turns, and the next
    for (int i = 0; i < 240; ++i) {
        const uint32_t grids[][2] = {
            {1, 1}, {2, 2}, {6, 3}, {8, 4}, {12, 12}, {24, 12}
        };
        const uint32_t whole[2] = {120, 12};  // as a card's
        const bool real = i % 10 == 0;
        const auto& [cores, columns] = (
            real ? whole : grids[random() % std::size(grids)]
        );
        Card card{cores, kBanks, take, columns, {0}};
        if (columns == 12) {
            card.panels.push_back(7);
        }
        card.arena = kArenaBytes;
        Products products([](const std::vector<uint32_t>& table) {
            g_table = table;
            g_table_at = take((table.size() * 4 + 4095) / 4096, 4096);
            return g_table_at;
        });
        const bool gradient = i % 4 == 3;  // of the weight
        const int64_t n = one_of({1, 1, 2, 3}),
                      c = real ? 1280 : one_of({3, 32, 64, 100, 320});
        const int64_t o = one_of({32, 64, 100, 320, 640}), s = one_of({9, 16, 31, 32});
        const int64_t k = one_of({1, 3, 3, 3, 5}), st = one_of({1, 1, 2, 2, 3});
        // With taps far apart some chunks are padding alone.
        const int64_t apart = one_of({1, 1, 1, 2, 24}), pad = k / 2 * apart;
        const int64_t h = (s + 2 * pad - (k - 1) * apart - 1) / st + 1;
        const Store image = store(kBf16, true, {n, s * s, c}),
                    bias = store(kBf16, false, {o});
        const Store weight = store(kBf16, true, {k, k, o, c});
        const View x{image, {n, c, s, s}, {s * s * c, 1, s * c, c}, 0},
            b = View::whole(bias);
        const View w{weight, {o, c, k, k}, {c, 1, k * o * c, o * c}, 0};
        const Window window{{st, st}, {pad, pad}, {apart, apart}};
        const Store result = store(kBf16, true, {n * h * h, o});
        const View grad{result, {n, o, h, h}, {h * h * o, 1, h * o, o}, 0};
        std::vector<Command> commands;
        g_table.clear();
        if (gradient) {
            plan_conv_weight_grad(grad, x, window, w, kHiFi2, card, products, commands);
        } else {
            plan_conv(
                x,
                w,
                i % 3 ? &b : nullptr,
                nullptr,
                window,
                {n, o, h, h},
                result,
                kHiFi2,
                card,
                products,
                commands
            );
        }
        const auto found = std::find_if(
            commands.begin(), commands.end(), [](const Command& each) {
                return each.kernel == Kernel::contract_product;
            }
        );
        if (found == commands.end()) {
            return std::puts("no command is a product"), 2;
        }
        // Three of four send on where a row is parted, whatever the planner thinks of it.
        reinterpret_cast<Product*>(found->block.data())->relays = i % 4 != 0;
        std::memcpy(&g_product, found->block.data(), sizeof(Product));
        const Product& p = g_product;
        // Told first: a CPU that fails ends the program.
        std::printf(
            "%s%ld x %ld x %ld^2 to %ld, kernel %ld, stride %ld, taps %ld apart, %u "
            "cores: selects %u, rows of %u, %u chunks: ",
            gradient ? "gradient of " : "",
            n,
            c,
            s,
            o,
            k,
            st,
            apart,
            cores,
            p.selects,
            column_bands(p),
            chunks_of(p)
        );
        Alone one{p, {g_table, g_table_at, found->cores}, nullptr};
        if (!steady(one, cores, columns, i * 1000)) {
            return 1;
        }
        std::puts("right");
        turns[column_bands(p)] += takes_turns(p);
        few += takes_turns(p) && chunks_of(p) < column_bands(p);
        alone += selects_a(p) && !takes_turns(p);
        gradients += selects_b(p);
        deep += takes_turns(p) && p.pieces > 1 && p.block_c > 1;
        std::vector<Alone>& row = rows[cores];
        row.push_back(std::move(one));
        if (row.size() == kInARow) {
            std::vector<const Alone*> commands;
            for (const Alone& each : row) {
                if (!commands.empty()) {
                    after[takes_turns(commands.back()->product)]
                         [takes_turns(each.product)]++;
                }
                commands.push_back(&each);
            }
            std::printf("%u in a row by %u cores: ", kInARow, cores);
            if (!in_a_row(commands, cores, columns)) {
                return 1;
            }
            std::puts("right");
            row.clear();
        }
    }
    uint32_t shared = 0, spanned = 0;  // gated products by several shares; over images
    uint32_t ahead = 0;                // whose b is read before the command begins
    for (int i = 0; i < 48; ++i) {     // x + (a b + bias) gate
        const uint32_t grids[][2] = {{1, 1}, {2, 2}, {6, 3}, {8, 4}, {24, 12}};
        const auto& [cores, columns] = grids[random() % std::size(grids)];
        Card card{cores, kBanks, take, columns, {0}};
        card.arena = kArenaBytes;
        Products products([](const std::vector<uint32_t>&) {
            return 0;
        });
        int64_t images = one_of({1, 2, 5}), m = one_of({1, 32, 64, 300});
        int64_t k = one_of({32, 100, 640, 2048}), n = one_of({32, 64, 320, 700});
        if (i % 6 == 5) {  // one row of tiles by a long weight
            images = 1, m = 32, k = 2048, n = std::max<int64_t>(n, 320);
        }
        const int64_t rows = i % 2 ? images : 1;
        const View a = View::whole(store(kBf16, true, {images, m, k}));
        const View b = View::whole(store(kBf16, true, {k, n}));
        const View bias = View::whole(store(kBf16, false, {n}));
        const View plus = View::whole(store(kBf16, true, {images, m, n}));
        const int64_t wide = (n + 31) / 32 * 32;
        const View gate = View::whole(store(kBf16, false, {rows, 1, wide}));
        View scale = gate;
        scale.sizes[2] = n;
        const Store result = store(kBf16, true, {images, m, n});
        std::vector<Command> commands;
        plan_matmul(
            a,
            b,
            i % 3 ? &bias : nullptr,
            &plus,
            nullptr,
            {},
            result,
            nullptr,
            &scale,
            kHiFi2,
            card,
            products,
            commands
        );
        const Command& last = commands.back();
        std::memcpy(&g_product, last.block.data(), sizeof(Product));
        const Product& p = g_product;
        const uint32_t shares = Seat(p, 0).shares;
        std::printf(
            "gated %ld x %ld x %ld to %ld, %ld rows of factors, %u cores, %u shares: ",
            images,
            m,
            k,
            n,
            rows,
            cores,
            shares
        );
        Alone one{p, {{}, 0, last.cores}, nullptr};
        if (!steady(one, cores, columns, 500000 + i * 1000)) {
            return 1;
        }
        std::puts("right");
        shared += shares > 1;
        spanned += scales_most(p, p.block_m) > 1;
        ahead += owns_b(p);
    }
    std::printf(
        "gated: %u by shares, %u over images, %u with b ahead\n", shared, spanned, ahead
    );
    if (shared == 0 || spanned == 0 || ahead == 0) {
        return 1;
    }
    std::printf(
        "plans that select: %u for a core alone, %u of a gradient, %u with fewer "
        "chunks "
        "than cores in a row; in turns",
        alone,
        gradients,
        few
    );
    for (const auto& [cores, plans] : turns) {
        std::printf(", %u in rows of %u", plans, cores);
    }
    std::printf(
        "; %u with some taps of several channel tiles; %u maps left early before one; "
        "%u moved; in a row: %u in turns after others, %u others after them, %u after "
        "their like\n",
        deep,
        g_maps,
        g_moved,
        after[0][1],
        after[1][0],
        after[1][1]
    );
    return std::min({
        alone,
        gradients,
        few,
        deep,
        g_moved,
        after[0][1],
        after[1][0],
        after[1][1]
    }) == 0;
}
