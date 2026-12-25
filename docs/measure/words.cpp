// The command of `self.qkv(x)` in examples/diffusion.py for 128 and for 160 images: how
// many words it has and which differ, as docs/images/measured.py holds them.
//
//     g++ -std=c++20 -O2 docs/measure/words.cpp -o words && ./words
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
    Command of(int64_t images) {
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
        plan_matmul(x, weight, &bias, out, kHiFi3, card, products, commands);
        return commands.at(0);
    }

}  // namespace

int main() {
    const Command one = of(128), two = of(160);
    std::printf("WORDS = %zu\nWORDS_THAT_DIFFER = [", one.block.size() / 4);
    for (size_t i = 0; i < one.block.size(); i += 4) {
        if (std::memcmp(&one.block[i], &two.block[i], 4) != 0) {
            std::printf("%zu, ", i / 4);
        }
    }
    std::printf("]\nPRODUCT_ROWS = [");
    for (const Command* command : {&one, &two}) {
        Product p;
        std::memcpy(&p, command->block.data(), sizeof(Product));
        std::printf("(%u, %u), ", p.rows, p.block_m);
    }
    std::printf("]\n");
}
