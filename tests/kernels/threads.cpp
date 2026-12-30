// Plans of the real planner, run by the product's compute code with a thread for each
// of a core's three CPUs: do all three do the same steps? Arguments: the three
// libraries.
#define CPU 3

#include <dlfcn.h>
#include <signal.h>
#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <thread>

#include "threads_metal.h"
#include "plan/contract.hpp"

using namespace nn;
using namespace nn::plan;

namespace {
    constexpr uint32_t kL1 = 0x10000000, kL1Bytes = 1 << 21;
    constexpr uint32_t kJunk = 0x3FFFFFFF;  // as a place or a count: far outside

    using CpuRuns = void (*)(Shared*, const Product*, uint32_t, uint32_t);
    CpuRuns g_cpus[3];
    Shared* g_shared;
    Product g_product;
    const Seat* g_seat;
    std::vector<uint32_t> g_table;
    uint32_t g_last, g_next = 0x1000;

    // As the movers: the chunk's part of the table, over what lay there.
    void arrives(int of_b, uint32_t number) {
        const Product& p = g_product;
        const Chunk chunk(p, *g_seat, number * served(p, of_b ? p.held_b : p.held_a));
        const uint32_t row = chunk.block.row_block;
        if (!(of_b ? selects_b(p) : selects_a(p)) || chunk.empty()) {
            return;
        }
        const size_t each = size_t(p.table_pages) * kTablePage;
        size_t part = g_seat->row_band * p.down + row;
        uint32_t to = part_at(p, row);
        if (of_b) {
            const uint32_t in = chunk.channels.first - g_seat->channels.first;
            part = g_seat->share * p.groups + in / p.block_c;
            to = p.at_b + number % p.slots_b * p.chunk_b + p.at_table;
        } else if (row == g_last) {
            return;
        }
        g_last = row;
        std::memcpy(
            reinterpret_cast<void*>(uintptr_t(kL1 + to)),
            reinterpret_cast<const char*>(g_table.data()) + part * each,
            each
        );
    }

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

    bool same(const char* what, const auto& x, const auto& y) {
        if (x == y) {
            return true;
        }
        const size_t n = std::min(x.size(), y.size());
        const size_t at = (
            std::mismatch(x.begin(), x.begin() + n, y.begin()).first - x.begin()
        );
        std::printf(
            "%s: %zu and %zu, unlike from %zu on\n", what, x.size(), y.size(), at
        );
        return false;
    }

    bool runs(uint32_t core, uint32_t seed) {
        Shared shared{};
        shared.arrives = arrives;
        shared.chunk_parts[0] = g_product.parts_a;
        shared.chunk_parts[1] = g_product.parts_b;
        shared.seed = seed;
        g_shared = &shared;
        g_last = ~0u;
        const Seat seat(g_product, core);
        g_seat = &seat;
        std::fill_n(reinterpret_cast<uint32_t*>(uintptr_t(kL1)), kL1Bytes / 4, kJunk);
        std::vector<std::thread> cpus;
        for (CpuRuns cpu : g_cpus) {
            cpus.emplace_back(cpu, &shared, &g_product, core, kL1);
        }
        for (std::thread& cpu : cpus) {
            cpu.join();
        }
        return (
            same("unpack's and math's steps", shared.did[0], shared.did[1]) &&
            same("math's and pack's halves of Dst", shared.regs[1], shared.regs[2])
        );
    }
}  // namespace

int main(int, char** given) {
    if (mmap(
        reinterpret_cast<void*>(uintptr_t(kL1)),
        kL1Bytes,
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
    for (int cpu = 0; cpu < 3; ++cpu) {
        void* library = dlopen(given[1 + cpu], RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            return std::puts(dlerror()), 2;
        }
        g_cpus[cpu] = reinterpret_cast<CpuRuns>(dlsym(library, "cpu_runs"));
    }
    Card card{120, 8, take, 12, {0, 7}};
    card.arena = 860000;
    Products products([](const std::vector<uint32_t>& table) {
        g_table = table;
        return take((table.size() * 4 + 4095) / 4096, 4096);
    });
    std::mt19937 random(1);
    const auto one_of = [&](std::initializer_list<int64_t> of) {
        return of.begin()[random() % of.size()];
    };
    int selecting[2] = {};
    for (int i = 0; i < 120; ++i) {
        const bool gradient = i % 2;  // of the weight
        const int64_t n = one_of({1, 2, 16}), c = one_of({3, 32, 64, 100, 320});
        const int64_t o = one_of({32, 64, 100, 320}), s = one_of({16, 31, 32, 64});
        const int64_t k = one_of({1, 3, 3, 3, 5}), st = one_of({1, 2, 2, 3}),
                      pad = k / 2;
        const int64_t h = (s + 2 * pad - k) / st + 1;
        const Store image = store(kBf16, true, {n, s * s, c}),
                    bias = store(kBf16, false, {o});
        const Store weight = store(kBf16, true, {k, k, o, c});
        const View x{image, {n, c, s, s}, {s * s * c, 1, s * c, c}, 0},
            b = View::whole(bias);
        const View w{weight, {o, c, k, k}, {c, 1, k * o * c, o * c}, 0};
        const Window window{{st, st}, {pad, pad}, {1, 1}};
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
        const Command& last = *found;
        std::memcpy(&g_product, last.block.data(), sizeof(Product));
        if (g_product.selects && g_table.empty()) {
            continue;  // planned before
        }
        selecting[gradient] += g_product.selects;
        for (const uint32_t core : {0u, 59u, last.cores - 1}) {
            // Told first: a CPU that fails ends the program.
            std::printf(
                "%s%ld x %ld x %ld^2 to %ld, kernel %ld, stride %ld, selects %u, core "
                "%u: ",
                gradient ? "gradient of " : "",
                n,
                c,
                s,
                o,
                k,
                st,
                g_product.selects,
                core
            );
            for (uint32_t seed = 1; core < last.cores && seed <= 4; ++seed) {
                if (!runs(core, i * 1000 + core * 8 + seed)) {
                    return 1;
                }
            }
            std::puts("right");
        }
    }
    std::printf("%d plans select, and %d of a gradient\n", selecting[0], selecting[1]);
    return std::min(selecting[0], selecting[1]) < 10;
}
