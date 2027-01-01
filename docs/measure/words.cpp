// The command of `self.qkv(x)` in examples/diffusion.py for 128 and for 160 images, as
// docs/images/measured.py holds it: its words, which of them differ, how it cuts the
// card, what a core's memory holds, and what planning it takes the host.
//
//     g++ -std=c++20 -O2 docs/measure/words.cpp -o words && ./words
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include "../../src/komorebi_nn/kernels/plan/contract.hpp"

using namespace nn;
using namespace nn::plan;

namespace {

    constexpr int64_t kTokens = 256, kWidth = 256;

    // The planner's command, the operands one after the other in an empty card.
    struct Planned {
        Command command;
        double first, again;  // microseconds
    };

    Planned of(int64_t images) {
        uint32_t next = 0x1000;
        const auto take = [&](int64_t pages, uint32_t page_bytes) {
            const uint32_t at = next;
            next += (pages + 7) / 8 * page_bytes;
            return at;
        };
        const Card card{120, 8, take, 12, {0, 7}};
        const auto store = [&](std::vector<int64_t> shape) {
            Store made{0, kBf16, true, std::move(shape)};
            made.address = take(pages_of(made), 2048);
            return made;
        };
        View weight = View::whole(store({3 * kWidth, kWidth}));
        std::swap(weight.sizes[0], weight.sizes[1]);
        std::swap(weight.strides[0], weight.strides[1]);
        const View bias = View::whole(store({3 * kWidth}));
        const View x = View::whole(store({images, kTokens, kWidth}));
        const Store out = store({images, kTokens, 3 * kWidth});
        Products products([&](const std::vector<uint32_t>& table) {
            return take(table.size() / 512 + 1, 2048);
        });
        std::vector<Command> commands;
        const auto plan = [&](int times) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < times; ++i) {
                commands.clear();
                plan_matmul(
                    x, weight, &bias, nullptr, nullptr, {}, out, nullptr, nullptr,
                    kHiFi2, card, products, commands
                );
            }
            const std::chrono::duration<double, std::micro> took = (
                std::chrono::steady_clock::now() - start
            );
            return took.count() / times;
        };
        const double first = plan(1), again = plan(1000);
        return {commands.at(0), first, again};
    }

}  // namespace

int main() {
    const Command one = of(128).command, two = of(160).command;
    std::printf("WORDS = %zu\nWORDS_THAT_DIFFER = [", one.block.size() / 4);
    for (size_t i = 0; i < one.block.size(); i += 4) {
        if (std::memcmp(&one.block[i], &two.block[i], 4) != 0) {
            std::printf("%zu, ", i / 4);
        }
    }
    std::printf("]\nPLANS = [\n");
    for (const Command* command : {&one, &two}) {
        Product p;
        std::memcpy(&p, command->block.data(), sizeof(Product));
        std::printf(
            "    {'rows': %u, 'columns': %u, 'cells': %u, 'cell': (%u, %u), "
            "'block': (%u, %u, %u), 'down': %u, 'slots': (%u, %u),\n",
            p.rows, p.columns, p.cells, p.cell_x, p.cell_y,
            p.block_m, p.block_n, p.block_c, p.down, p.slots_a, p.slots_b
        );
        const uint32_t each = p.block_t * p.block_c * 2048;
        std::printf(
            "     'memory': [('sums', %u), ('out', %u), ('bias', %u), ('stage a', %u), "
            "('stage b', %u), ('a', %u), ('b', %u), ('end', %u)],\n     'banks': [",
            p.at_sum, p.at_out, p.at_bias, p.stage_a, p.stage_b, p.at_a, p.at_b,
            p.at_b + p.slots_b * p.block_n * each
        );
        for (uint32_t cell = 0; cell < p.cells; ++cell) {  // a chunk's first bank
            const Seat here(p, cell * p.cell_x);
            std::printf("(");
            for (uint32_t at = 0; at < p.groups; ++at) {
                std::printf("%u, ", Chunk(p, here, at).channels.first % 8);
            }
            std::printf("), ");
        }
        std::printf("]},\n");
    }
    std::vector<double> first, again;
    for (int i = 0; i < 100; ++i) {
        const Planned made = of(128);
        first.push_back(made.first);
        again.push_back(made.again);
    }
    std::sort(first.begin(), first.end());
    std::sort(again.begin(), again.end());
    std::printf("]\nPLANNING_US = (%.0f, %.1f)\n", first[50], again[50]);
}
