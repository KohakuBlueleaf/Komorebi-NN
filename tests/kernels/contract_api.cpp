// The product's planners for the tests, and a card of host memory that runs a product's
// own readers core by core and multiplies in float64.
#include "api.cpp"

#include "../../src/komorebi_nn/kernels/plan/contract.hpp"

constexpr uint64_t kInL1 = 1ull << 62;  // a host NoC address in the core's own L1
constexpr uint32_t noc_index = 0;

inline void noc_async_read_one_packet(uint64_t from, uint32_t to, uint32_t bytes) {
    const uint8_t* const source = (
        from & kInL1
            ? reinterpret_cast<const uint8_t*>(uintptr_t(from & ~kInL1))
            : image + from
    );
    std::memcpy(reinterpret_cast<void*>(uintptr_t(to)), source, bytes);
}

inline bool ncrisc_noc_reads_flushed(uint32_t) {
    return true;
}

inline bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t) {
    return true;
}

inline void noc_async_read_set_trid(uint32_t) {
}

namespace nn {
    inline void local_reads_begin(uint64_t) {
    }

    inline void local_read(uint64_t self, uint32_t from, uint32_t to, uint32_t bytes) {
        noc_async_read_one_packet(self + from, to, bytes);
    }
}  // namespace nn

inline void invalidate_l1_cache() {
}

#include "../../src/komorebi_nn/kernels/contract/gather.hpp"
#include "../../src/komorebi_nn/kernels/contract/pages.hpp"

namespace {

    float value_at(const uint8_t* bytes, uint8_t type) {
        uint32_t word = 0;
        std::memcpy(
            reinterpret_cast<uint8_t*>(&word) + (type == nn::kBf16 ? 2 : 0),
            bytes,
            1u << nn::item_shift(type)
        );
        float value;
        std::memcpy(&value, &word, 4);
        return value;
    }

    uint32_t item_of(uint32_t r, uint32_t c) {
        return (r & 16) << 5 | (c & 16) << 4 | (r & 15) << 4 | (c & 15);
    }

    // A tile's elements in rows, turned back where it holds its transpose.
    void open_tile(uint32_t at, const nn::Pages& pages, double* values) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(uintptr_t(at));
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t item = pages.turned ? item_of(c, r) : item_of(r, c);
                values[r * 32 + c] = (
                    value_at(bytes + (item << nn::item_shift(pages.type)), pages.type)
                );
            }
        }
    }

    std::vector<Estimate> estimates;
    std::vector<uint32_t> panels = {0, 7};
    uint32_t columns = 12, arena_bytes = 1085440;

    template <typename Plan>
    int planned_product(uint32_t cores, uint32_t scratch, Plan plan) {
        return planned(cores, scratch, [&](const Card& card) {
            Card whole = card;
            whole.columns = columns;
            whole.panels = panels;
            whole.arena = arena_bytes;
            estimates = {plan(whole)};
        });
    }

    template <typename Fill>
    void fill_all(Fill& fill, const nn::Chunk& chunk, uint32_t at) {
        fill.begin(chunk, at, 0);
        while (fill.issue()) {
            ;
        }
        fill.finish(0);
    }

}  // namespace

extern "C" {

void nn_grid(uint32_t wide, const uint32_t* starts, int count, uint32_t bytes) {
    columns = wide;
    panels.assign(starts, starts + count);
    arena_bytes = bytes;
}

int nn_plan_matmul(
    const int64_t* words, int with_bias, int fidelity, uint32_t cores, uint32_t scratch
) {
    const View a = view_of(words), b = view_of(words), out = view_of(words);
    const View bias = with_bias ? view_of(words) : View{};
    return planned_product(cores, scratch, [&](const Card& card) {
        return (
            plan_matmul(
                a,
                b,
                with_bias ? &bias : nullptr,
                out.store,
                static_cast<nn::Fidelity>(fidelity),
                card,
                commands
            )
        );
    });
}

// `window`: the output's sizes [N, O, ..], then stride, padding and dilation.
int nn_plan_conv(
    const int64_t* words,
    const int64_t* window,
    int with_bias,
    int fidelity,
    uint32_t cores,
    uint32_t scratch
) {
    const View x = view_of(words), w = view_of(words), out = view_of(words);
    const View bias = with_bias ? view_of(words) : View{};
    const size_t rank = x.sizes.size(), d = rank - 2;
    const std::vector<int64_t> sizes(window, window + rank);
    window += rank;
    const Window how{
        {window, window + d},
        {window + d, window + 2 * d},
        {window + 2 * d, window + 3 * d}
    };
    return planned_product(cores, scratch, [&](const Card& card) {
        return (
            plan_conv(
                x,
                w,
                with_bias ? &bias : nullptr,
                how,
                sizes,
                out.store,
                static_cast<nn::Fidelity>(fidelity),
                card,
                commands
            )
        );
    });
}

// The last plan's cycles: the whole, then compute, DRAM and movers.
void nn_estimate(double* out) {
    const Estimate& e = estimates.at(0);
    const double cycles[4] = {e.cycles, e.compute, e.dram, e.movers};
    std::memcpy(out, cycles, sizeof(cycles));
}

// Command i's words beside nn_command's: exclusive, and its table's address and bytes
// (copied into the memory).
void nn_more(int i, uint32_t* out) {
    const Command& command = commands[i];
    out[0] = command.exclusive;
    out[1] = command.table_address;
    out[2] = command.table.size() * 4;
    for (size_t at = 0; at * command.table_page < out[2]; ++at) {
        std::memcpy(
            image + nn::page_noc(command.table_address, at, command.table_page, 0),
            command.table.data() + at * command.table_page / 4,
            command.table_page
        );
    }
}

// Runs a product on the host card; 0: done, else 1 + the core that went wrong.
int nn_host_product(uint32_t cores, const uint8_t* block) {
    static uint8_t* const l1 = (
        static_cast<uint8_t*>(mmap(
            nullptr,
            1 << 21,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
            -1,
            0
        ))
    );
    nn::Product p;
    std::memcpy(&p, block, sizeof(p));
    const uint32_t arena = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(l1));
    std::vector<double> sums(size_t(p.runs) * p.rows * p.columns * 1024);
    std::vector<uint32_t> inner(size_t(p.runs) * p.rows * p.columns);
    double a[1024], b[1024];
    for (uint32_t core = 0; core < cores; ++core) {
        const nn::Seat here(p, core);
        if (!here.in) {
            continue;
        }
        nn::Pager pages_a(p, p.a, true), pages_b(p, p.b, false);
        nn::Gather rows(p, here, arena, kInL1, 0);
        for (uint32_t at = 0; at < nn::chunks_of(p); ++at) {
            const nn::Chunk chunk(p, here, at);
            if (chunk.empty()) {
                continue;
            }
            // Its strip's cores make a's chunks in turns: this one makes them all, so
            // the later chunks of a group of channels find their rows.
            const uint32_t to_a = arena + p.at_a, to_b = arena + p.at_b;
            if (p.gather) {
                fill_all(rows, chunk, to_a);
            } else {
                fill_all(pages_a, chunk, to_a);
            }
            fill_all(pages_b, chunk, to_b);
            const uint32_t k_tiles = chunk.inner(), n_tiles = chunk.block.columns.count;
            for (uint32_t i = 0; i < chunk.block.rows.count; ++i) {
                for (uint32_t k = 0; k < k_tiles; ++k) {
                    open_tile(
                        to_a + (i * k_tiles + k) * nn::tile_bytes(p.a.type), p.a, a
                    );
                    for (uint32_t j = 0; j < n_tiles; ++j) {
                        open_tile(
                            to_b + (k * n_tiles + j) * nn::tile_bytes(p.b.type), p.b, b
                        );
                        const size_t tile = (
                            (
                                size_t(chunk.block.run) * p.rows +
                                chunk.block.rows.first + i
                            ) *
                                p.columns +
                            chunk.block.columns.first + j
                        );
                        ++inner[tile];
                        double* const sum = &sums[tile * 1024];
                        for (uint32_t r = 0; r < 32; ++r) {
                            for (uint32_t x = 0; x < 32; ++x) {
                                const double left = a[r * 32 + x];
                                const uint32_t c_tile = (
                                    chunk.channels.first + k % chunk.channels.count
                                );
                                if (
                                    c_tile * 32 + x >=
                                    p.channels * 32 - (32 - p.rest) % 32
                                ) {
                                    continue;  // compute masks it, or b is zero there
                                }
                                for (uint32_t c = 0; c < 32; ++c) {
                                    sum[r * 32 + c] += left * b[x * 32 + c];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (size_t tile = 0; tile < inner.size(); ++tile) {
        if (inner[tile] != p.channels * p.taps) {
            return -1;
        }
        const uint32_t j = tile % p.columns, i = tile / p.columns % p.rows;
        const uint32_t run = tile / p.columns / p.rows;
        const uint32_t size = 1u << nn::item_shift(p.out.type);
        uint8_t* const to = (
            image +
            nn::page_noc(
                p.out.address,
                nn::batch_page(p.out, run) + int32_t(i) * p.out.row +
                    int32_t(j) * p.out.column,
                nn::tile_bytes(p.out.type),
                0
            )
        );
        const uint32_t bias_bytes = nn::tile_bytes(p.bias.type);
        const uint8_t* const bias = (
            image +
            nn::page_noc(
                p.bias.address,
                nn::batch_page(p.bias, run) + int32_t(j) * p.bias.column,
                bias_bytes,
                0
            )
        );
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                double value = sums[tile * 1024 + r * 32 + c];
                if (p.bias.address) {
                    value += (
                        value_at(
                            bias + (item_of(0, c) << nn::item_shift(p.bias.type)),
                            p.bias.type
                        )
                    );
                }
                const float result = value;
                uint32_t word;
                std::memcpy(&word, &result, 4);
                if (p.out.type == nn::kBf16) {
                    word = (word + 0x7FFF + (word >> 16 & 1)) >> 16;
                }
                std::memcpy(to + item_of(r, c) * size, &word, size);
            }
        }
    }
    return 0;
}
}
