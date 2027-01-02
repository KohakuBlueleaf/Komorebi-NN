// The product's planners for the tests, and a card of host memory that runs a product's
// own readers core by core and multiplies in float64.
#include "api.cpp"

#include "../../src/komorebi_nn/kernels/attention/backward.h"
#include "../../src/komorebi_nn/kernels/plan/contract.hpp"
#include "../../src/komorebi_nn/kernels/plan/ends.hpp"
#include "routes.hpp"

constexpr uint32_t noc_index = 0;

inline bool ncrisc_noc_reads_flushed(uint32_t) {
    return true;
}

static bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t id) {
    under_way[id] = 0;
    return true;
}

static void noc_async_read_set_trid(uint32_t id) {
    tag_now = id;
}

// How many reads more the id's counter holds; the others land meanwhile.
static uint32_t noc_available_transactions(uint32_t, uint32_t id) {
    return 255 - std::exchange(under_way[id], 0);
}

namespace nn {
    inline void local_reads_begin(uint64_t) {
    }

    inline void local_read(
        uint64_t self, uint32_t from, uint32_t to, uint32_t bytes, bool
    ) {
        noc_async_read_one_packet(self + from, to, bytes);
    }
}  // namespace nn

inline void invalidate_l1_cache() {
}

// One after the other: each token is there as soon as it is asked for.
inline void cb_push_back(uint32_t, uint32_t) {
}

inline void cb_pop_front(uint32_t, uint32_t) {
}

#include "../../src/komorebi_nn/kernels/contract/chunks.hpp"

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
    uint32_t columns = 12;

    template <typename Plan>
    int planned_product(uint32_t cores, uint32_t scratch, Plan plan) {
        return planned(cores, scratch, [&](const Card& card) {
            Card whole = card;
            whole.columns = columns;
            whole.panels = panels;
            // each plan made anew: the tests' memory keeps no table
            Products products([&](const std::vector<uint32_t>& table) {
                const uint32_t bytes = nn::kTablePage;
                const uint32_t at = card.scratch(table.size() * 4 / bytes, bytes);
                for (size_t i = 0; i * bytes < table.size() * 4; ++i) {
                    std::memcpy(
                        image + nn::page_noc(at, i, bytes, 0),
                        table.data() + i * bytes / 4,
                        bytes
                    );
                }
                return at;
            });
            estimates = {plan(whole, products)};
        });
    }

    // A chunk's tiles of what is gathered at `to`, as compute makes them of the source
    // tiles at `raw`; false: the table names a place past them.
    bool select(
        const nn::Product& p,
        const nn::Chunk& chunk,
        uint32_t arena,
        uint32_t raw,
        uint32_t to
    ) {
        const auto at = [](uint32_t place) {
            return reinterpret_cast<uint8_t*>(uintptr_t(place));
        };
        const bool of_b = nn::selects_b(p);
        const uint32_t part = nn::part_at(p, arena, raw, chunk.block.row_block);
        const auto* word = reinterpret_cast<const uint32_t*>(at(part));
        word += word[nn::takes_turns(p) ? 0 : chunk.piece];
        const uint32_t held = *word;
        word += 1 + held;
        const nn::Band& columns = chunk.block.columns;
        const nn::Band all = of_b ? nn::channels_of(p, columns) : chunk.channels;
        const uint32_t wide = all.count;
        const uint32_t taps = of_b ? p.fan : chunk.taps.count;
        const uint32_t lines = of_b ? chunk.channels.count : chunk.block.rows.count;
        std::vector<uint16_t> line(wide * 1024);
        for (uint32_t tile = 0; tile < lines * taps; ++tile) {
            uint16_t* const made = line.data();
            std::memset(made, 0, wide * 2048);
            for (uint32_t count = *word++; count != 0; --count, ++word) {
                const uint32_t place = *word & 0xFFFF;
                const uint32_t end = part + p.table_pages * 2048;
                const uint32_t first = (
                    part + p.patterns + (*word >> 16) * nn::kPatternBytes
                );
                if (place >= held || first + nn::kPatternBytes > end) {
                    return false;
                }
                for (uint32_t i = 0; i < 1024; ++i) {  // to row i / 32, of row i % 32
                    const uint32_t item = item_of(i / 32, i % 32);
                    if ((at(first)[64 + item / 2] >> item % 2 * 4 & 15) == 0) {
                        continue;
                    }
                    if (at(first)[item / 16] != 127) {
                        return false;
                    }
                    for (uint32_t c = 0; c < wide * 32; ++c) {
                        const uint32_t from = raw + (place * wide + c / 32) * 2048;
                        std::memcpy(
                            made + c / 32 * 1024 + item_of(i / 32, c % 32),
                            at(from) + item_of(i % 32, c % 32) * 2,
                            2
                        );
                    }
                }
            }
            for (uint32_t c = 0; c < wide; ++c) {  // of b's columns only the block's
                const uint32_t column = (all.first + c) * taps + tile % taps;
                if (of_b && column - columns.first >= columns.count) {
                    continue;
                }
                const uint32_t place = (
                    of_b
                        ? (column - columns.first) * lines + tile / taps
                        : tile * wide + c
                );
                std::memcpy(at(to + place * 2048), made + c * 1024, 2048);
            }
        }
        return true;
    }

    // Chunk `number` of a stream made part by part, as the makers do.
    void fill_all(nn::Chunks& chunks, uint32_t number, uint32_t parts, uint32_t at) {
        for (uint32_t part = 0; part < parts; ++part) {
            if (chunks.begin(number * parts + part, at + chunks.offset(part, 0), 0)) {
                while (chunks.issue()) {
                    ;
                }
                chunks.finish(0);
            }
        }
    }

}  // namespace

extern "C" {

// The formulas that the tests end a product with: contract_card.py's ENDS.
static Program program_of(int number, bool two) {
    constexpr uint8_t kS = 0x80;  // a scalar's number
    Program made;
    const auto step = [&](Op op, uint8_t dst, uint8_t a, uint8_t b = 0, uint8_t c = 0) {
        made.steps.push_back({op, false, dst, a, b, c});
        return dst;
    };
    uint8_t last = step(Op::input, 0, 0);
    if (two) {
        last = step(Op::input, 1, 1);
    }
    // As the bridge's: a step writes over what no later one reads.
    switch (number) {
        case 1:
            step(Op::silu_short, last, last);
            break;
        case 2:
            step(Op::gelu_short, last, last);
            break;
        case 3:
            made.scalars = {0};
            step(Op::max, last, last, kS);
            break;
        case 4:  // 25 tanh(x / 25) sigmoid(x)
            made.scalars = {0.04, 25};
            step(Op::mul, 2, last, kS);
            step(Op::tanh_short, 2, 2);
            step(Op::mul, 2, 2, kS | 1);
            step(Op::sigmoid_short, last, last);
            step(Op::mul, last, 2, last);
            break;
        default:  // x / 2 - 3
            made.scalars = {0.5, 3};
            step(Op::mul, last, last, kS);
            step(Op::sub, last, last, kS | 1);
    }
    if (two) {
        last = step(Op::mul, 0, 0, last);
    }
    made.outputs = {last};
    made.integer = {false};
    return made;
}

int nn_plan_matmul(
    const int64_t* words,
    int with_bias,
    int with_plus,  // 2: and a row of factors before it
    int tail,       // the number of a formula of program_of()
    int with_gate,
    int with_total,
    int fidelity,
    uint32_t cores,
    uint32_t scratch
) {
    const View a = view_of(words), b = view_of(words), out = view_of(words);
    const View bias = with_bias ? view_of(words) : View{};
    const View plus = with_plus ? view_of(words) : View{};
    const View scale = with_plus == 2 ? view_of(words) : View{};
    const View second = with_gate ? view_of(words) : View{};
    const View line = with_gate && with_bias ? view_of(words) : View{};
    const View total = with_total ? view_of(words) : View{};
    const Gate gate{
        with_gate ? &second : nullptr, with_gate && with_bias ? &line : nullptr
    };
    return planned_product(cores, scratch, [&](const Card& card, Products& products) {
        return into_tiles(out.store, card, commands, [&](const Store& to) {
            const View* row = with_bias ? &bias : nullptr;
            const View* sum = with_plus ? &plus : nullptr;
            const auto how = static_cast<nn::Fidelity>(fidelity);
            const auto end = tail == 0 ? std::nullopt : (
                formula_of(program_of(tail, with_gate), false)
            );
            if (tail != 0 && !end) {
                throw std::logic_error("a product cannot end with this formula");
            }
            return (
                plan_matmul(
                    a,
                    b,
                    row,
                    sum,
                    end ? &*end : nullptr,
                    gate,
                    to,
                    with_total ? &total.store : nullptr,
                    with_plus == 2 ? &scale : nullptr,
                    how,
                    card,
                    products,
                    commands
                )
            );
        });
    });
}

// `window`: the output's sizes [N, O, ..], then stride, padding and dilation.
int nn_plan_conv(
    const int64_t* words,
    const int64_t* window,
    int with_bias,
    int with_plus,
    int fidelity,
    uint32_t cores,
    uint32_t scratch
) {
    const View x = view_of(words), w = view_of(words), out = view_of(words);
    const View bias = with_bias ? view_of(words) : View{};
    const View plus = with_plus ? view_of(words) : View{};
    const size_t rank = x.sizes.size(), d = rank - 2;
    const std::vector<int64_t> sizes(window, window + rank);
    window += rank;
    const Window how{
        {window, window + d},
        {window + d, window + 2 * d},
        {window + 2 * d, window + 3 * d}
    };
    return planned_product(cores, scratch, [&](const Card& card, Products& products) {
        return into_tiles(out.store, card, commands, [&](const Store& to) {
            const View* line = with_bias ? &bias : nullptr;
            const View* sum = with_plus ? &plus : nullptr;
            const auto of = static_cast<nn::Fidelity>(fidelity);
            return (
                plan_conv(x, w, line, sum, how, sizes, to, of, card, products, commands)
            );
        });
    });
}

// `window`: stride, padding and dilation of the convolution whose weight's gradient is
// asked, seen as the weight is.
int nn_plan_conv_weight_grad(
    const int64_t* words,
    const int64_t* window,
    int fidelity,
    uint32_t cores,
    uint32_t scratch
) {
    const View grad = view_of(words), x = view_of(words), out = view_of(words);
    const size_t d = x.sizes.size() - 2;
    const Window how{
        {window, window + d},
        {window + d, window + 2 * d},
        {window + 2 * d, window + 3 * d}
    };
    return planned_product(cores, scratch, [&](const Card& card, Products& products) {
        const auto of = static_cast<nn::Fidelity>(fidelity);
        return plan_conv_weight_grad(grad, x, how, out, of, card, products, commands);
    });
}

// The last plan's cycles: the whole, then compute, DRAM and movers.
void nn_estimate(double* out) {
    const Estimate& e = estimates.at(0);
    const double cycles[4] = {e.cycles, e.compute, e.dram, e.movers};
    std::memcpy(out, cycles, sizeof(cycles));
}

// A product's cell, its rectangle of bands, and the parts of its channels.
void nn_cut(const uint8_t* block, uint32_t* out) {
    nn::Product p;
    std::memcpy(&p, block, sizeof(p));
    const uint32_t cut[5] = {
        p.cell_x, p.cell_y, p.rect_x, p.rect_y, uint32_t(p.split_x) * p.split_y
    };
    std::memcpy(out, cut, sizeof(cut));
}

// Whether command i has its cores alone.
int nn_exclusive(int i) {
    return commands[i].exclusive;
}

// Whether two cores' groups have the same cores, and casters.
static bool same_group(const nn::Group& x, const nn::Group& y, const nn::Product& p) {
    bool same = x.count() == y.count();
    for (uint32_t i = 0; same && i < x.count(); ++i) {
        same = x.core(i, p.grid_x) == y.core(i, p.grid_x);
    }
    return (
        same && x.caster(0, p.grid_x) == y.caster(0, p.grid_x) &&
        x.caster(1, p.grid_x) == y.caster(1, p.grid_x)
    );
}

// 0, or 1 + a core of the product whose broadcast meets another's on its way.
int nn_broadcasts_meet(uint32_t cores, const uint8_t* block) {
    nn::Product p;
    std::memcpy(&p, block, sizeof(p));
    return routes::meet(p, cores);
}

// The same of the strips of an attention's gradients, in a grid of 12 x 10; `far`: were
// the broadcasts by the first core of each strip.
int nn_strips_meet(uint32_t strip, uint32_t strips, uint32_t lanes, int far) {
    nn::AttentionBackward p{};
    p.grid_x = 12;
    p.strip = strip;
    p.strips = strips;
    p.lanes = lanes;
    p.runs = p.rows = p.share = 1;
    return routes::meet_down<nn::BackwardSeat>(p, 120, far);
}

// The formula behind a product, of result `at` of a half of Dst: its sum, or its two.
static double ended(const uint8_t* block, uint32_t at, double one, double two) {
    nn::Ends ends;
    std::memcpy(&ends, block, sizeof(ends));
    const uint8_t* const scalars = block + sizeof(ends);
    const uint8_t* const steps = scalars + ends.scalars * 4;
    const bool pair = !std::isnan(two);
    double held[4] = {NAN, NAN, NAN, NAN};  // what a step of another result reads
    held[at << pair] = one;
    if (pair) {
        held[at * 2 + 1] = two;
    }
    const auto value = [&](uint8_t r) -> double {
        if (!(r & nn::kScalarBit)) {
            return held[r];
        }
        float scalar;
        std::memcpy(&scalar, scalars + (r & ~nn::kScalarBit) * 4, 4);
        return scalar;
    };
    const auto gelu = [](double x) {
        return x * std::erfc(x * -std::sqrt(0.5)) / 2;
    };
    for (uint32_t i = 0; i < ends.steps; ++i) {
        nn::MapStep step;
        std::memcpy(&step, steps + (at * ends.steps + i) * sizeof(step), sizeof(step));
        const double a = value(step.a), b = value(step.b), c = value(step.c);
        double& to = held[step.dst];
        switch (step.code) {
            case nn::kReluHere:
                to = std::max(to, 0.0);
                break;
            case nn::kTimesGelu:
                to *= gelu(a);
                break;
            case nn::kSiluShort:
                to = a / (1 + std::exp(-a));
                break;
            case nn::kGeluShort:
                held[step.c] = NAN;  // it works there
                to = gelu(a);
                break;
            case nn::kTanhShort:
                to = c * std::tanh(b * a);
                break;
            case nn::kSigmoidShort:
                to = c / (1 + std::exp2(b * a));
                break;
            case nn::kExpShort:
                to = c * std::exp2(b * a);
                break;
            case nn::kAddF:
                to = a + b;
                break;
            case nn::kSubF:
                to = a - b;
                break;
            case nn::kMulF:
                to = a * b;
                break;
            case nn::kMulAdd:
                to = a * b + c;
                break;
            case nn::kMulSub:
                to = a * b - c;
                break;
            case nn::kSubMul:
                to = c - a * b;
                break;
            default:
                return NAN;
        }
    }
    return held[at << pair];
}

// Tables of copies longer than so many bytes are folded where that makes them half.
void nn_whole_table(uint32_t bytes) {
    whole_table = bytes;
}

int nn_indexed(const uint8_t* block) {
    nn::Product p;
    std::memcpy(&p, block, sizeof(p));
    return p.gather != nn::kNone && p.indexed;
}

// Runs a product on the host card; 0: done, else 1 + the core that went wrong.
int nn_host_product(uint32_t cores, const uint8_t* block) {
    static uint8_t* const l1 = (
        static_cast<uint8_t*>(mmap(
            nullptr,
            256 << 20,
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
        std::memset(l1, 0x7F, nn::kArenaLeast);  // NaN where nothing is written
        const uint32_t raw_bytes = (
            p.raw_rows * p.raw_wide *
            nn::tile_bytes(p.gather == nn::kOfB ? p.b.type : p.a.type)
        );
        // Each walk of a gathered b by a gatherer of its own, with its own L1.
        const uint32_t walks = p.gather == nn::kOfB ? nn::walkers(p) : 1;
        std::vector<nn::Gather> rows;
        std::vector<uint32_t> open(walks);
        for (uint32_t walk = 0; walk < walks; ++walk) {
            std::memset(
                l1 + walk * size_t(nn::kArenaLeast) + p.at_raw, 0x7F, raw_bytes
            );
            rows.emplace_back(
                p, here, arena + walk * nn::kArenaLeast, kInL1, 0, nn::SelectTokens{}
            );
        }
        const uint64_t ones = kInL1 + arena + p.at_bias;
        if (p.totals) {
            nn::make_ones(arena + p.at_bias, p.b);
        }
        std::vector<bool> summed(nn::blocks_of(p));
        for (uint32_t at = 0; at < nn::chunks_of(p); ++at) {
            const nn::Chunk chunk(p, here, at);
            // Any core of a group reads a chunk for it, by its own seat.
            uint32_t to_b = arena + p.at_b;
            uint32_t to_a = arena + p.at_a;
            const uint32_t x = at % here.a.count(), y = at % here.b.count();
            const nn::Seat of_a(p, here.a.core(x, p.grid_x));
            const nn::Seat of_b(p, here.b.core(y, p.grid_x));
            if (!same_group(here.a, of_a.a, p) || !same_group(here.b, of_b.b, p)) {
                return 1 + core;  // two cores of a group disagree on who casts
            }
            const uint32_t made_b = at / nn::served(p, p.held_b);
            nn::Gather* const gather = &rows[made_b % walks];
            nn::Gather* const of_rows = p.gather == nn::kOfA ? gather : nullptr;
            nn::Gather* const of_columns = p.gather == nn::kOfB ? gather : nullptr;
            nn::Chunks left(p, of_a, of_rows, true, ones);
            nn::Chunks right(p, of_b, of_columns, false, ones);
            std::memset(l1 + p.at_a, 0x7F, p.at_a < p.at_b ? p.at_b - p.at_a : 0);
            // One chunk may serve many blocks.
            fill_all(left, at / nn::served(p, p.held_a), p.parts_a, to_a);
            if (nn::selects_a(p)) {
                const bool turns = nn::takes_turns(p);  // from the maker's L1 to all
                const uint32_t from = arena + (turns ? p.at_raw : p.at_a);
                to_a = arena + (turns ? p.at_a : p.at_turned);
                if (!chunk.empty() && !select(p, chunk, arena, from, to_a)) {
                    return 1 + core;
                }
            }
            // On a chip each walk is a mover's, which counts its own reads.
            std::swap(under_way[nn::kTagGather], open[made_b % walks]);
            fill_all(right, made_b, p.parts_b, to_b);
            std::swap(under_way[nn::kTagGather], open[made_b % walks]);
            if (nn::selects_b(p)) {
                to_b = arena + p.at_turned_b;
                if (!chunk.empty() && !select(p, chunk, arena, arena + p.at_b, to_b)) {
                    return 1 + core;
                }
            }
            if (chunk.empty()) {
                continue;
            }
            summed[at / (uint32_t(p.groups) * p.pieces)] = true;
            const uint32_t k_tiles = chunk.inner(), n_tiles = chunk.block.columns.count;
            for (uint32_t i = 0; i < chunk.block.rows.count; ++i) {
                for (uint32_t k = 0; k < k_tiles; ++k) {
                    open_tile(
                        to_a + (i * k_tiles + k) * nn::tile_bytes(p.a.type), p.a, a
                    );
                    for (uint32_t j = 0; j < n_tiles; ++j) {
                        open_tile(
                            to_b + (j * k_tiles + k) * nn::tile_bytes(p.b.type), p.b, b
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
                                    p.rest != 0 && x >= p.rest &&
                                    (c_tile + 1) % p.each == 0
                                ) {
                                    const double* const row = &b[x * 32];
                                    if (nn::selects_b(p) &&
                                        std::any_of(row, row + 32, [](double v) {
                                            return v != 0;
                                        })) {
                                        return 1 + core;  // it is not cleared then
                                    }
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
        for (uint32_t i = 0; i < nn::blocks_of(p); ++i) {
            if (nn::ProductBlock(p, here, i).tiles() != 0 && !summed[i]) {
                return 1 + core;  // it would send sums it never wrote
            }
        }
    }
    // Element [r, c] of a tile of the sums, its bias added.
    const auto sum_at = [&](size_t tile, uint32_t r, uint32_t c) {
        double value = sums[tile * 1024 + r * 32 + c];
        if (p.biased) {
            const uint32_t j = tile % p.columns, run = tile / p.columns / p.rows;
            const nn::Column at = nn::column_of(p, p.bias, p.gate_bias, run, j);
            const uint32_t bytes = nn::tile_bytes(p.bias.type);
            const bool line = p.biased == nn::kBiasLine;
            const uint32_t from = (
                nn::page_noc(
                    at.address,
                    line ? at.page / 32 : at.page,
                    bytes,
                    line ? at.page % 32 * (bytes / 32) : 0
                )
            );
            value += (
                value_at(
                    image + from +
                        ((line ? c : item_of(0, c)) << nn::item_shift(p.bias.type)),
                    p.bias.type
                )
            );
        }
        return value;
    };
    for (size_t tile = 0; tile < inner.size(); ++tile) {
        if (inner[tile] != p.channels * p.taps) {
            return -1;
        }
    }
    for (size_t tile = 0; tile < inner.size(); tile += 1 + p.pairs) {
        const uint32_t j = tile % p.columns >> p.pairs, i = tile / p.columns % p.rows;
        const uint32_t run = tile / p.columns / p.rows;
        const uint32_t size = 1u << nn::item_shift(p.out.type);
        if (p.totals && j + 1 == p.columns) {
            for (uint32_t r = 0; r < 32; ++r) {
                const float result = sum_at(tile, r, 0);
                uint32_t word;
                std::memcpy(&word, &result, 4);
                if (p.out.type == nn::kBf16) {
                    word = (word + 0x7FFF + (word >> 16 & 1)) >> 16;
                }
                const uint32_t bytes = nn::tile_bytes(p.out.type);
                const uint32_t in = (i % 32 * 32 + r) * size;
                std::memcpy(
                    image + nn::page_noc(p.total, i / 32, bytes, in), &word, size
                );
            }
            continue;
        }
        const uint32_t page = nn::result_page(p, run, i, j);
        uint8_t* const to = (
            image + nn::page_noc(p.out.address, page, nn::tile_bytes(p.out.type), 0)
        );
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                double value = sum_at(tile, r, c);
                if (p.scaled) {
                    const uint32_t of = run * (p.rows / p.matrix) + i / p.matrix;
                    const uint32_t at = p.scale_first + of * p.scale_step + j;
                    const uint32_t in = at % 32 * 64 + c * 2;
                    const uint64_t from = nn::page_noc(p.scale, at / 32, 2048, in);
                    value *= value_at(image + from, nn::kBf16);
                }
                if (p.adds) {
                    value += (
                        value_at(
                            image +
                                nn::page_noc(p.plus, page, nn::tile_bytes(p.plus_type), 0) +
                                (item_of(r, c) << nn::item_shift(p.plus_type)),
                            p.plus_type
                        )
                    );
                }
                if (p.ends != 0) {  // as any result of a half of Dst
                    const uint32_t most = (4 - p.spares) >> p.pairs;
                    value = (
                        ended(
                            block + sizeof(p),
                            tile / (1 + p.pairs) % most,
                            value,
                            p.pairs ? sum_at(tile + 1, r, c) : NAN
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
