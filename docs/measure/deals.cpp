// How the planner of today deals calls to one card's cores, as docs/images/deals.py
// draws them: two attentions, run by run, and the cut of a few products.
//
//     g++ -std=c++20 -O2 docs/measure/deals.cpp -o deals && ./deals
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../src/komorebi_nn/kernels/plan/attention.hpp"
#include "../../src/komorebi_nn/kernels/plan/contract.hpp"

using namespace nn;
using namespace nn::plan;

namespace {

    uint32_t g_next = 0x1000;

    uint32_t take(int64_t pages, uint32_t page_bytes) {
        const uint32_t at = g_next;
        g_next += (pages + 7) / 8 * page_bytes;
        return at;
    }

    Store store(std::vector<int64_t> shape) {
        Store made{0, kBf16, true, std::move(shape)};
        made.address = take(pages_of(made), 2048);
        return made;
    }

    void attention(const char* name, std::vector<int64_t> shape, bool causal) {
        const Card card{120, 8, take, 12, {0, 7}};
        const auto whole = [&] {
            return View::whole(store(shape));
        };
        Weighing how{};
        how.causal = causal;
        std::vector<Command> commands;
        plan_attention(
            whole(),
            whole(),
            whole(),
            whole(),
            nullptr,
            1 / std::sqrt(double(shape[3])),
            how,
            kHiFi2,
            card,
            commands
        );
        for (const Command& command : commands) {
            if (command.kernel != Kernel::attention) {
                continue;
            }
            Attention p;
            std::memcpy(&p, command.block.data(), sizeof(p));
            std::printf(
                "    '%s': {'heads': %u, 'rows': %u, 'keys': %u, 'full': %u,\n"
                "        'pieces': %u, 'others': %u, 'lines': %u, 'across': %u,\n"
                "        'chain': %u, 'block': (%u, %u), 'pairs': %u, 'one_reads': "
                "%u,\n"
                "        'words': %zu, 'runs': [\n",
                name,
                p.heads,
                p.rows,
                p.keys,
                p.full,
                p.pieces,
                p.others,
                p.lines,
                p.across,
                p.chain,
                p.block_rows,
                p.block_keys,
                p.pairs,
                p.one_reads,
                command.block.size() / 4
            );
            for (uint32_t line = 0; line < p.lines; ++line) {  // head, first, count,
                                                               // low, high
                std::printf("            [");
                for (FlowRuns runs(p, line); runs.next();) {
                    const FlowRun& r = runs.run;
                    std::printf(
                        "(%u, %u, %u, %u, %u), ",
                        r.head,
                        r.first,
                        r.count,
                        r.low,
                        r.high
                    );
                }
                std::printf("],\n");
            }
            std::printf("        ]},\n");
        }
    }

    void product(const char* name, int64_t batch, int64_t m, int64_t k, int64_t n) {
        const Card card{120, 8, take, 12, {0, 7}};
        Products products([&](const std::vector<uint32_t>& table) {
            return take(table.size() / 512 + 1, 2048);
        });
        std::vector<Command> commands;
        const View a = View::whole(store({batch, m, k})),
                   b = View::whole(store({k, n}));
        plan_matmul(
            a,
            b,
            nullptr,
            nullptr,
            nullptr,
            {},
            store({batch, m, n}),
            nullptr,
            nullptr,
            kHiFi2,
            card,
            products,
            commands
        );
        for (const Command& command : commands) {
            Product p;
            std::memcpy(&p, command.block.data(), sizeof(p));
            std::printf(
                "    '%s': {'rows': %u, 'columns': %u, 'cells': %u, 'cells_x': %u,\n"
                "        'cell': (%u, %u), 'rect': (%u, %u), 'split': (%u, %u),\n"
                "        'block': (%u, %u, %u), 'down': %u, 'across': %u, 'cores': "
                "%u},\n",
                name,
                p.rows,
                p.columns,
                p.cells,
                p.cells_x,
                p.cell_x,
                p.cell_y,
                p.rect_x,
                p.rect_y,
                p.split_x,
                p.split_y,
                p.block_m,
                p.block_n,
                p.block_c,
                p.down,
                p.across,
                command.cores
            );
        }
    }

}  // namespace

int main() {
    std::printf("ATTENTIONS = {\n");
    attention("plain", {1, 8, 4096, 64}, false);
    attention("short", {1, 8, 1024, 64}, false);
    attention("causal", {1, 8, 1024, 64}, true);
    attention("causal16", {2, 16, 1024, 64}, true);
    std::printf("}\nPRODUCTS = {\n");
    product("128 x 896 x 128", 1, 128, 896, 128);
    product("32 x 4096 x 4096", 1, 32, 4096, 4096);
    product("1024 x 1024 x 1024", 1, 1024, 1024, 1024);
    product("4096 x 4096 x 4096", 1, 4096, 4096, 4096);
    product("128 x 256 x 256 to 768", 128, 256, 256, 768);
    std::printf("}\n");
}
