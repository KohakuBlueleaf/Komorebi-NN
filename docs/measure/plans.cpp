// How the planner deals calls to one card's cores, as docs/images/measured.py holds it:
// an attention, its gradient and a norm of examples/diffusion.py with 128 images, and
// one call of each other family.
//
//     g++ -std=c++20 -O2 docs/measure/plans.cpp -o plans && ./plans
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

#include "../../src/komorebi_nn/kernels/plan/attention.hpp"
#include "../../src/komorebi_nn/kernels/plan/reduce.hpp"
#include "../../src/komorebi_nn/kernels/plan/row_norm.hpp"
#include "../../src/komorebi_nn/kernels/plan/sort.hpp"

using namespace nn;
using namespace nn::plan;

namespace {

    constexpr int64_t kImages = 128, kTokens = 256, kWidth = 256, kHeads = 4;
    uint32_t g_next = 0x1000;

    uint32_t take(int64_t pages, uint32_t page_bytes) {
        const uint32_t at = g_next;
        g_next += (pages + 7) / 8 * page_bytes;
        return at;
    }

    Store store(uint8_t type, std::vector<int64_t> shape) {
        Store made{0, type, true, std::move(shape)};
        made.address = take(pages_of(made), 1024u << item_shift(type));
        return made;
    }

    // Heads split from [B, S, parts H D]: part `at` of them.
    View heads(const Store& from, int64_t parts, int64_t at) {
        const int64_t each = kWidth / kHeads, line = parts * kWidth;
        return {
            from,
            {kImages, kHeads, kTokens, each},
            {kTokens * line, each, line, 1},
            at * kWidth
        };
    }

    template <typename Block>
    Block block_of(const Command& command) {
        Block block;
        std::memcpy(&block, command.block.data(), sizeof(Block));
        return block;
    }

}  // namespace

int main() {
    const Card card{120, 8, take, 12, {0, 7}};
    const double scale = 1 / std::sqrt(double(kWidth / kHeads));
    const Store qkv = store(kBf16, {kImages, kTokens, 3 * kWidth});
    const Store out = store(kBf16, {kImages, kTokens, kWidth});
    const View lse = View::whole(store(kFp32, {kImages, kHeads, kTokens, 1}));
    const View q = heads(qkv, 3, 0), k = heads(qkv, 3, 1), v = heads(qkv, 3, 2);
    const View y = heads(out, 1, 0);

    std::vector<Command> commands;
    plan_attention(q, k, v, y, &lse, scale, {}, kHiFi3, card, commands);
    for (const Command& command : commands) {
        if (command.kernel == Kernel::attention) {
            const Attention p = block_of<Attention>(command);
            std::printf(
                "ATTENTION = {'cores': %u, 'heads': %u, 'rows': %u, 'keys': %u, "
                "'pieces': %u, 'lines': %u, 'across': %u, 'chain': %u, "
                "'block': (%u, %u), 'words': %zu}\n",
                command.cores,
                p.heads,
                p.rows,
                p.keys,
                p.pieces,
                p.lines,
                p.across,
                p.chain,
                p.block_rows,
                p.block_keys,
                command.block.size() / 4
            );
        }
    }
    commands.clear();
    const View g = heads(store(kBf16, {kImages, kTokens, kWidth}), 1, 0);
    const auto whole = [&] {
        return View::whole(store(kBf16, {kImages, kHeads, kTokens, kWidth / kHeads}));
    };
    plan_attention_backward(
        g,
        q,
        k,
        v,
        y,
        lse,
        scale,
        {},
        kHiFi3,
        whole(),
        whole(),
        whole(),
        nullptr,
        card,
        commands
    );
    for (const Command& command : commands) {
        if (command.kernel == Kernel::attention_backward) {
            const AttentionBackward p = block_of<AttentionBackward>(command);
            std::printf(
                "BACKWARD = {'commands': %zu, 'cores': %u, 'heads': %u, "
                "'block': (%u, %u),\n    'memory': [('rows', %u), ('keys', %u), "
                "('p', %u), ('d', %u), ('turned', %u), ('dq', %u), "
                "('sums', %u), ('out', %u)]}\n",
                commands.size(),
                command.cores,
                p.runs,
                p.block_rows,
                p.block_keys,
                p.at_held,
                p.at_cast,
                p.at_p,
                p.at_d,
                p.at_turned,
                p.at_dq,
                p.at_sums,
                p.at_out
            );
        }
    }
    commands.clear();
    const View x = View::whole(store(kBf16, {kImages, kTokens, kWidth}));
    const View rstd = View::whole(store(kFp32, {kImages, kTokens, 1}));
    const bool dealt = plan_rows(
        x, nullptr, nullptr, false, true, 1e-6, x, nullptr, &rstd, card, commands
    );
    if (dealt) {
        const RowNorm p = block_of<RowNorm>(commands.at(0));
        std::printf(
            "NORM = {'cores': %u, 'rows': %u, 'wide': %u, 'held': %u}\n",
            commands[0].cores,
            p.rows,
            p.wide,
            p.held
        );
    }
    // one call of each other family (docs/measure/families.py)
    const std::map<Kernel, const char*> names{
        {Kernel::move_copy, "copy"},
        {Kernel::move_blocks, "blocks"},
        {Kernel::map, "map"},
        {Kernel::reduce, "reduce"},
        {Kernel::scatter, "scatter"},
        {Kernel::sort, "sort"},
        {Kernel::reduce_tiles, "reduce_tiles"},
        {Kernel::move_pages, "map"},
        {Kernel::move_uneven, "uneven_blocks"}
    };
    const auto told = [&](const char* name) {
        std::printf("%s = [", name);
        for (const Command& command : commands) {
            const char* kernel = names.at(command.kernel);
            std::printf("('%s', %u), ", kernel, command.cores);
        }
        std::printf("]\n");
        commands.clear();
    };
    commands.clear();
    const std::vector<int64_t> sizes{kImages, kTokens, kWidth};
    const auto tiled = [&](uint8_t type, std::vector<int64_t> shape) {
        return View::whole(store(type, std::move(shape)));
    };
    const auto dense = [&](uint8_t type, std::vector<int64_t> shape) {
        Store made{0, type, false, std::move(shape)};
        made.address = take(pages_of(made), 1024u << item_shift(type));
        return View::whole(made);
    };
    Program same, sum;
    same.steps.push_back({Op::input, false, 0, 0});
    same.outputs = sum.outputs = {0};
    same.integer = sum.integer = {false};
    sum.steps = {
        {Op::input, false, 0, 0}, {Op::input, false, 1, 1}, {Op::add, false, 0, 0, 1}
    };
    plan_map(sum, {x, tiled(kBf16, sizes)}, {tiled(kBf16, sizes)}, {}, card, commands);
    told("MAP");
    plan_reduce(
        {ReduceOp::sum, 3},
        same,
        {x},
        sizes,
        {tiled(kFp32, {1, 1, kWidth})},
        card,
        commands
    );
    told("REDUCE");
    View turned = x;
    std::swap(turned.sizes[1], turned.sizes[2]);
    std::swap(turned.strides[1], turned.strides[2]);
    plan_move(turned.sizes, turned, tiled(kBf16, turned.sizes), card, commands);
    told("MOVE");
    const int64_t rows = kImages * kTokens;
    View flat = x, index = dense(kI32, {rows, 1});
    flat.sizes = {rows, kWidth};
    flat.strides = {kWidth, 1};
    const Store target = dense(kBf16, {1024, kWidth}).store;
    plan_scatter(ScatterOp::kSum, target, 0, index, flat, card, commands);
    told("SCATTER");
    const View line = dense(kFp32, {1 << 20});
    plan_sort(
        line, 0, false, dense(kFp32, {1 << 20}), dense(kI32, {1 << 20}), card, commands
    );
    told("SORT");
}
