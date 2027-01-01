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

    // The products among the commands: the cut, a core's blocks, who shares b.
    void print(const char* name, const std::vector<Command>& commands) {
        for (const Command& command : commands) {
            if (command.kernel != Kernel::contract_product) {
                std::printf("    # %s: another command on %u cores\n", name, command.cores);
                continue;
            }
            Product p;
            std::memcpy(&p, command.block.data(), sizeof(p));
            uint32_t work = 0;  // cores that have a part
            for (uint32_t core = 0; core < command.cores; ++core) {
                const Seat here(p, core);
                work += here.in && here.rows.count && here.columns.count;
            }
            std::printf(
                "    \"%s\": {\"rows\": %u, \"columns\": %u, \"channels\": %u, "
                "\"taps\": %u, \"cells\": %u, \"cells_x\": %u, \"cell\": (%u, %u), "
                "\"rect\": (%u, %u), \"split\": (%u, %u), \"share\": (%u, %u), "
                "\"block\": (%u, %u, %u), \"block_t\": %u, \"down\": %u, \"across\": "
                "%u, \"slots\": (%u, %u), \"held\": (%u, %u), \"lanes\": (%u, %u), \"stages\": (%u, %u), "
                "\"swapped\": %u, \"gather\": %u, \"cores\": %u, \"words\": %zu},\n",
                name, p.rows, p.columns, p.channels, p.taps, p.cells, p.cells_x,
                p.cell_x, p.cell_y, p.rect_x, p.rect_y, p.split_x, p.split_y,
                p.share_x, p.share_y, p.block_m, p.block_n, p.block_c, p.block_t,
                p.down, p.across, p.slots_a, p.slots_b, p.held_a, p.held_b, p.lanes_a,
                p.lanes_b, p.stages_a, p.stages_b, p.swapped, p.gather,
                work, command.block.size() / 4
            );
        }
    }

    void convolution(const char* name, int64_t channels, int64_t side) {
        const Card card{120, 8, take, 12, {0, 7}};
        Products products([&](const std::vector<uint32_t>& table) {
            return take(table.size() / 512 + 1, 2048);
        });
        std::vector<Command> commands;
        const int64_t pixels = side * side, c = channels;
        // The image as a convolution leaves it, channels last; the weight by taps.
        const View x{store({1, pixels, c}), {1, c, side, side}, {1, 1, side * c, c}, 0};
        const View w{store({3, 3, c, c}), {c, c, 3, 3}, {1, c, 3 * c * c, c * c}, 0};
        const View bias = View::whole(store({c}));
        plan::Window window{{1, 1}, {1, 1}, {1, 1}};
        plan_conv(
            x, w, &bias, nullptr, window, {1, c, side, side}, store({1, pixels, c}),
            kHiFi2, card, products, commands
        );
        print(name, commands);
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
        print(name, commands);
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
    convolution("3 x 3, 320 to 320, 64 x 64", 320, 64);
    std::printf("}\n");
}
