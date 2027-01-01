// Attentions of the real planner, run by the product's own movers and compute on a grid
// of cores, a thread for each CPU: does everybody end, and is every number right?
// Arguments: the five libraries, a folder for a copy of each for each core, and how
// many calls to make.
#include "grid_host.h"

namespace {
    // [batch, tokens, heads * width], as a model holds heads of whole tiles; or [batch,
    // heads, tokens, width].
    struct Heads {
        Store store;
        uint32_t tokens, heads, width;

        View view(uint32_t batch) const {
            const int64_t all = int64_t(heads) * width, high = tokens;
            if (apart()) {
                return View::whole(store);
            }
            return {store, {batch, heads, high, width}, {high * all, width, all, 1}, 0};
        }

        bool apart() const {
            return width % 32 != 0;
        }

        uint32_t matrices(uint32_t batch) const {
            return apart() ? batch * heads : batch;
        }

        uint32_t across() const {
            return apart() ? width : heads * width;
        }

        uint8_t* at(uint32_t b, uint32_t h, uint32_t token, uint32_t c) const {
            if (apart()) {
                const uint32_t across = (width + 31) / 32, down = (tokens + 31) / 32;
                return element(store, across, down, b * heads + h, token, c);
            }
            const uint32_t wide = (heads * width + 31) / 32, high = (tokens + 31) / 32;
            return element(store, wide, high, b, token, h * width + c);
        }
    };

    struct Call {
        uint32_t batch, heads, share, queries, keys, width, value;

        // kOwn: as kFull, and a mask of each head's own is added beside
        enum Kind { kPlain, kCausal, kRow, kFull, kOwn, kKinds } kind;

        Heads q, k, v, out;
        Store lse;
        bool with_lse, drops;
        double scale;
        std::vector<uint8_t> sees;  // [batch][queries or 1][keys]
        Attention p;
        uint32_t cores;

        bool seen(uint32_t b, uint32_t i, uint32_t j) const {
            return (
                kind == kPlain
                    ? true
                    : kind == kCausal
                        ? j <= i
                        : sees [(b * (kind >= kFull ? queries : 1) +
                             (kind >= kFull ? i : 0)) *
                                keys +
                            j
                        ] != 0
            );
        }

        // What a mask of kOwn adds where a key is seen, bf16's numbers, in some rows
        // all the same and far below 0; and a row's largest of it.
        float added(uint32_t b, uint32_t h, uint32_t i, uint32_t j) const {
            const uint32_t at = ((b * heads + h) * 5 + i * 11 + j * 7) % 23;
            const float low = -1073741824;
            return (
                kind != kOwn
                    ? 0
                    : i % 3 == 0
                        ? low
                        : 14.0f * (i % 3) - 42 + at / 8.0f
            );
        }

        float largest(uint32_t b, uint32_t h, uint32_t i) const {
            float most = -INFINITY;
            for (uint32_t j = 0; j < keys; ++j) {
                most = seen(b, i, j) ? std::max(most, added(b, h, i, j)) : most;
            }
            return most;
        }
    };

    template <typename Random>
    void fill(const Heads& x, uint32_t batch, float size, Random& random) {
        std::normal_distribution<float> normal(0, size);
        const uint32_t wide = (x.across() + 31) / 32;
        const uint32_t high = (x.tokens + 31) / 32;
        for (uint32_t page = 0; page < x.matrices(batch) * high * wide; ++page) {
            for (uint32_t i = 0; i < 512; ++i) {  // what is past the shape: no number
                const uint32_t junk = 0x7FC07FC0;
                std::memcpy(page_at(x.store.address, page, 2048, 4 * i), &junk, 4);
            }
        }
        for (uint32_t h = 0; h < batch * x.heads; ++h) {
            for (uint32_t t = 0; t < x.tokens; ++t) {
                for (uint32_t c = 0; c < x.width; ++c) {
                    const uint32_t bits = std::bit_cast<uint32_t>(normal(random));
                    std::memcpy(
                        x.at(h / x.heads, h % x.heads, t, c),
                        reinterpret_cast<const uint8_t*>(&bits) + 2,
                        2
                    );
                }
            }
        }
    }

    // A call as the planner deals it.
    struct Given {
        uint32_t heads, queries, keys;
        bool causal = false, with_lse = false, drops = false;
        uint32_t cores = kMost;
        uint32_t width = 64;
        bool chained = false;  // norms go along its chains
    };

    // Calls that models make, on a whole grid. The first trials.
    constexpr Given kUsual[] = {
        {1, 1, 4096},
        {10, 1, 4096},
        {10, 1, 1024},
        {10, 1024, 77},
        {10, 4096, 77},
        {10, 512, 512},
        {20, 256, 256},
        {20, 128, 128}
    };

    // From this trial on: every small call, on few cores and on a whole grid.
    constexpr uint32_t kSmall = 100000;

    // From this one on: heads whose keys' norms go from core to core, some of whose
    // cores have queries too large for the short form.
    constexpr uint32_t kChained = 200000;

    Given chained_call(uint32_t at) {
        std::mt19937 random(at);
        Given g{1 + uint32_t(random() % 3)};
        g.queries = 32 * (4 + random() % 9) - random() % 32;
        g.keys = 32 * (16 + random() % 20) - random() % 32;
        g.width = random() % 3 != 0 ? 128 : 64;
        g.cores = 4 + random() % 20;
        g.chained = true;
        return g;
    }

    Given small_call(uint32_t at) {
        const auto one_of = [&](std::initializer_list<uint32_t> of) {
            const uint32_t i = at % of.size();
            at /= of.size();
            return of.begin()[i];
        };
        Given g{};
        g.causal = one_of({1, 0});
        g.with_lse = g.drops = one_of({1, 0});
        g.queries = 32 * one_of({2, 1, 3, 4});
        g.keys = 32 * one_of({2, 1, 3, 4});
        g.heads = one_of({1, 2, 3, 5});
        g.cores = one_of({kMost, 1, 2, 3, 5, 12});
        return g;
    }

    // Another cut of `p` for `cores` cores, any that its shapes allow; as it was where
    // that does not fit.
    void recut(Attention& p, uint32_t cores, std::mt19937& random) {
        const Attention before = p;
        p.across = 1 + random() % std::min({p.keys, cores, 64u});
        p.pairs = p.causal != 0 && random() % 2 != 0;
        const auto pieces = [&] {
            const uint32_t held = 1 + random() % std::min(p.rows, kTurnRows);
            const uint32_t some = up(p.rows, held);
            return (
                p.pairs && some > 1 ? std::min(some + some % 2, p.rows / 2 * 2) : some
            );
        };
        p.pieces = pieces();
        p.others = pieces();
        p.full = random() % (p.heads / p.share + 1) * p.share;
        p.block_rows = up(p.rows, std::min<uint32_t>(p.pieces, p.others));
        const uint32_t units = (
            p.full * nn_units(&p, p.pieces) +
            (p.heads - p.full) * nn_units(&p, p.others)
        );
        p.lines = std::min(cores / p.across, units);
        p.chain = 1 + random() % 8;
        p.one_reads = p.causal == 0 && random() % 2 != 0;
        p.block_keys = kStep * (1 + random() % kBlockSteps);
        p.first_keys = kStep * (1 + random() % (p.block_keys / kStep));
        p.slots_q = 1 + random() % 2;
        if (p.block_rows > kTurnRows || !lay_out(p, grid::kArena / 4096 * 4096)) {
            p = before;
        }
    }

    // A call of random shapes, or the one `usual`.
    Call made(std::mt19937& random, uint32_t cores, const Given* usual) {
        const auto one_of = [&](std::initializer_list<uint32_t> of) {
            return of.begin()[random() % of.size()];
        };
        Call c{};
        c.batch = one_of({1, 1, 2});
        c.share = one_of({1, 1, 1, 2});
        c.heads = c.share * one_of({1, 2, 3, 5});
        c.queries = one_of({1, 1, 7, 32, 64, 77, 130, 200});
        c.keys = one_of({1, 20, 32, 77, 96, 128, 300, 512, 700, 1024, 4096});
        c.width = one_of({32, 64, 40});
        c.value = one_of({32, 64, 64, 96, 128});
        c.kind = Call::Kind(random() % Call::kKinds);
        c.with_lse = random() % 2;
        c.drops = random() % 4 == 0;
        if (usual != nullptr) {
            c.batch = c.share = 1;
            c.heads = usual->heads;
            c.queries = usual->queries;
            c.keys = usual->keys;
            c.width = c.value = usual->width;
            c.kind = usual->causal ? Call::kCausal : Call::kPlain;
            c.with_lse = usual->with_lse;
            c.drops = usual->drops;
        }
        if (c.kind == Call::kOwn) {  // the movers read a row that is alone
            c.queries = std::max(c.queries, 2u);
        }
        c.scale = 1 / std::sqrt(double(c.width));
        const auto heads = [&](uint32_t tokens, uint32_t many, uint32_t width) {
            std::vector<int64_t> shape{c.batch, tokens, int64_t(many) * width};
            if (width % 32 != 0) {
                shape = {c.batch, many, tokens, width};
            }
            return Heads{store(kBf16, true, shape), tokens, many, width};
        };
        c.q = heads(c.queries, c.heads, c.width);
        c.k = heads(c.keys, c.heads / c.share, c.width);
        c.v = heads(c.keys, c.heads / c.share, c.value);
        c.out = heads(c.queries, c.heads, c.value);
        c.lse = store(kFp32, false, {c.batch, c.heads, (c.queries + 31) / 32 * 32, 1});
        const float size = one_of({1, 1, 3});
        fill(c.q, c.batch, size, random);
        fill(c.k, c.batch, size, random);
        // One key's scores are large: a core of many has it. Where norms go along
        // chains its powers are past fp32 in the short form.
        const bool chained = usual != nullptr && usual->chained;
        if (random() % 3 == 0 || (chained && random() % 2 == 0)) {
            const float times = chained ? 400 : 40;
            const uint32_t token = random() % c.keys;
            for (uint32_t i = 0; i < c.width; ++i) {
                uint8_t* const at = c.k.at(0, 0, token, i);
                const uint32_t bits = std::bit_cast<uint32_t>(times * read16(at));
                std::memcpy(at, reinterpret_cast<const uint8_t*>(&bits) + 2, 2);
            }
        }
        if (chained) {
            for (uint32_t i = random() % c.queries; i < c.queries; ++i) {
                for (uint32_t d = 0; d < c.width; ++d) {
                    uint8_t* const at = c.q.at(0, 0, i, d);
                    const uint32_t bits = std::bit_cast<uint32_t>(6 * read16(at));
                    std::memcpy(at, reinterpret_cast<const uint8_t*>(&bits) + 2, 2);
                }
            }
        }
        fill(c.v, c.batch, 1, random);
        View mask;
        if (c.kind >= Call::kRow) {
            const uint32_t rows = c.kind >= Call::kFull ? c.queries : 1;
            c.sees.resize(size_t(c.batch) * rows * c.keys);
            for (uint32_t row = 0; row < c.batch * rows; ++row) {
                const uint32_t some = random() % c.keys, begin = random() % (some + 1);
                const uint32_t end = some + 1;
                const bool scattered = random() % 3 == 0, none = random() % 9 == 0;
                for (uint32_t j = 0; j < c.keys; ++j) {
                    c.sees[row * c.keys + j] = (
                        !none && (scattered ? random() % 2 : j >= begin && j < end)
                    );
                }
            }
            const Store bytes = store(kU8, false, {c.batch, 1, rows, c.keys});
            for (size_t i = 0; i < c.sees.size(); ++i) {
                *page_at(bytes.address, i / 1024, 1024, i % 1024) = c.sees[i];
            }
            mask = View::whole(bytes);
        }
        if (c.kind == Call::kOwn) {
            mask = View::whole(
                store(kBf16, true, {c.batch, c.heads, c.queries, c.keys})
            );
        }
        Weighing how;
        how.mask = c.kind >= Call::kRow ? &mask : nullptr;
        how.causal = c.kind == Call::kCausal;
        how.dropout = c.drops ? 0.1 : 0;  // whose draws keep all here (grid_vector.h)
        how.draw = {1, 0, false, {8 << 20, 1 << 20, 4096, 1}};
        Card card{cores, 8, take, 12, {0, 7}};
        card.arena = grid::kArena / 4096 * 4096;
        std::vector<Command> commands;
        const View lse = View::whole(c.lse);
        plan_attention(
            c.q.view(c.batch),
            c.k.view(c.batch),
            c.v.view(c.batch),
            c.out.view(c.batch),
            c.with_lse && c.queries % 32 == 0 ? &lse : nullptr,
            c.scale,
            how,
            kHiFi2,
            card,
            commands
        );
        c.p = {};
        if (commands.size() != 1 && c.kind < Call::kRow) {
            for (const Command& each : commands) {
                std::printf("kernel %d ", int(each.kernel));
            }
            std::printf(
                "kind %d, %u x %u, wide %u and %u: a call of other commands\n",
                c.kind,
                c.queries,
                c.keys,
                c.width,
                c.value
            );
            std::exit(2);
        }
        for (const Command& command : commands) {
            if (command.kernel == Kernel::attention) {
                std::memcpy(&c.p, command.block.data(), sizeof(c.p));
                c.cores = command.cores;
            }
        }
        if (usual == nullptr && random() % 3 != 0) {
            recut(c.p, cores, random);
        }
        if (chained) {
            do {
                recut(c.p, cores, random);
            } while (!c.p.hands_norms || c.p.lines < 3 || c.p.pieces < 3);
        }
        if (c.kind == Call::kOwn) {  // the mask, and what commands before make of it
            if (c.p.weights.per == 0) {
                std::puts("a mask of each head's own is not read as it lies");
                std::exit(2);
            }
            const uint32_t wide = (c.keys + 31) / 32, high = (c.queries + 31) / 32;
            const Store rise{c.p.weights.rise.address, kBf16, true, {}};
            const auto put = [](uint8_t* at, float x) {
                const uint32_t bits = std::bit_cast<uint32_t>(x);
                std::memcpy(at, reinterpret_cast<const uint8_t*>(&bits) + 2, 2);
            };
            for (uint32_t n = 0; n < c.batch * c.heads; ++n) {
                const uint32_t b = n / c.heads, h = n % c.heads;
                for (uint32_t i = 0; i < high * 32; ++i) {
                    const bool row = i < c.queries;  // past the shape: no number
                    const float most = row ? c.largest(b, h, i) : NAN;
                    for (uint32_t j = 0; j < wide * 32; ++j) {
                        const bool in = row && j < c.keys;
                        const float x = (
                            !in
                                ? NAN
                                : c.seen(b, i, j)
                                    ? c.added(b, h, i, j)
                                    : -INFINITY
                        );
                        put(element(mask.store, wide, high, n, i, j), x);
                    }
                    for (uint32_t j = 0; j < 32; ++j) {
                        put(
                            element(rise, 1, high, n, i, j),
                            most == -INFINITY ? -1e38f : -most
                        );
                    }
                }
            }
        } else if (c.p.weights.masked) {  // what a map makes of the mask before
            const uint32_t wide = (c.keys + 31) / 32;
            const uint32_t rows = c.kind == Call::kFull ? c.queries : 32;
            const uint32_t high = (rows + 31) / 32;
            Store tiles{c.p.weights.mask.address, kBf16, true, {}};
            for (uint32_t b = 0; b < c.batch; ++b) {
                for (uint32_t i = 0; i < high * 32; ++i) {
                    for (uint32_t j = 0; j < wide * 32; ++j) {
                        const bool in = i < rows && j < c.keys;
                        const uint16_t word = in && !c.seen(b, i, j) ? 0xF149 : 0;
                        std::memcpy(element(tiles, wide, high, b, i, j), &word, 2);
                    }
                }
            }
        }
        return c;
    }

    // A call's worst difference from what float64 makes of its inputs, over the
    // largest value; a row that sees no key: 0.
    double worst(const Call& c) {
        double most = 0;
        const double times = c.drops ? 1 / 0.9 : 1;  // dropout keeps all here
        for (uint32_t b = 0; b < c.batch; ++b) {
            for (uint32_t h = 0; h < c.heads; ++h) {
                for (uint32_t i = 0; i < c.queries; ++i) {
                    std::vector<double> scores(c.keys), row(c.value);
                    double top = -INFINITY, sum = 0;
                    const float less = c.kind == Call::kOwn ? c.largest(b, h, i) : 0;
                    for (uint32_t j = 0; j < c.keys; ++j) {
                        for (uint32_t d = 0; d < c.width; ++d) {
                            scores[j] += (
                                double(read16(c.q.at(b, h, i, d))) *
                                read16(c.k.at(b, h / c.share, j, d))
                            );
                        }
                        scores[j] = (
                            c.seen(b, i, j)
                                ? scores[j] * c.scale + c.added(b, h, i, j) - less
                                : -INFINITY
                        );
                        top = std::max(top, scores[j]);
                    }
                    for (uint32_t j = 0; j < c.keys && top > -INFINITY; ++j) {
                        const double weight = std::exp(scores[j] - top);
                        sum += weight;
                        for (uint32_t d = 0; weight != 0 && d < c.value; ++d) {
                            row[d] += weight * read16(c.v.at(b, h / c.share, j, d));
                        }
                    }
                    for (uint32_t d = 0; d < c.value; ++d) {
                        const double want = sum == 0 ? 0 : row[d] / sum * times;
                        const double got = read16(c.out.at(b, h, i, d));
                        const double off = std::fabs(got - want);
                        most = off > most || off != off ? off : most;  // a NaN stays
                    }
                    if (c.p.lse != 0) {
                        const uint32_t line = (b * c.heads + h) * c.p.rows + i / 32;
                        float got;
                        std::memcpy(
                            &got,
                            page_at(
                                c.p.lse, line / 32, 4096, line % 32 * 128 + i % 32 * 4
                            ),
                            4
                        );
                        const double want = sum == 0 ? 1e30 : top + std::log(sum);
                        const double off = (
                            sum == 0 ? got != 1e30f : std::fabs(got - want) / 10
                        );
                        most = off > most || off != off ? off : most;
                    }
                }
            }
        }
        return most;
    }

}  // namespace

int main(int count, char** given) {
    prepare(given);
    const int trials = std::atoi(given[7]);
    const uint32_t first = count > 8 ? std::atoi(given[8]) : 0;
    uint32_t chains = 0, trees = 0, calls = 0;
    double most = 0;
    for (int trial = 0; trial < trials; ++trial) {
        std::mt19937 random(first + trial);
        g_next = 4096;
        const uint32_t at = first + trial;
        const Given few = (at >= kChained ? chained_call(at) : small_call(at - kSmall));
        const Given* usual = (
            at >= kSmall
                ? &few
                : at < std::size(kUsual)
                    ? &kUsual[at]
                    : nullptr
        );
        const uint32_t cores = (
            usual != nullptr
                ? usual->cores
                : random() % 4 == 0
                    ? kMost
                    : 1 + random() % 24
        );
        std::vector<Call> all;
        const uint32_t many = random() % 4 == 0 ? 9 + random() % 12 : 1 + random() % 4;
        for (uint32_t n = many; n != 0; --n) {
            all.push_back(made(random, cores, usual));
            const Call& c = all.back();
            // Told first: a CPU that fails ends the program.
            std::printf(
                "%u: %u x %u heads (%u share), %u x %u, wide %u and %u, kind %d: %u "
                "lines of %u, %u pieces of %u heads, %u of others, chains of %u, "
                "blocks "
                "of %u, then %u, short to %d%s%s%s, %u cores\n",
                first + trial,
                c.batch,
                c.heads,
                c.share,
                c.queries,
                c.keys,
                c.width,
                c.value,
                c.kind,
                c.p.lines,
                c.p.across,
                c.p.pieces,
                c.p.full,
                c.p.others,
                c.p.chain,
                c.p.first_keys,
                c.p.block_keys,
                c.p.short_limit,
                c.p.pairs ? ", in pairs" : "",
                c.p.lse != 0 ? ", logarithms" : "",
                c.p.weights.drops ? ", dropout" : "",
                cores
            );
            chains += c.p.chain > 1;
            trees += c.p.across > 1;
            ++calls;
        }
        std::fflush(stdout);
        auto grid_cores = std::make_unique<grid::Core[]>(cores);
        std::vector<std::vector<uint32_t>> blocks(cores);
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t at = grid::kL1 + core * grid::kL1Bytes;
            grid_cores[core].cores = cores;
            auto* const words = reinterpret_cast<uint32_t*>(uintptr_t(at));
            std::fill_n(words, grid::kArena / 4, 0x7FC07FC0);  // no number
            std::fill_n(
                words + grid::kArena / 4, (grid::kL1Bytes - grid::kArena) / 4, 0
            );
            for (size_t n = 0; n < all.size(); ++n) {
                blocks[core].push_back(at + grid::kFlow + 4096 + n * 1024);
                std::memcpy(
                    reinterpret_cast<void*>(uintptr_t(blocks[core][n])),
                    &all[n].p,
                    sizeof(Attention)
                );
            }
        }
        run_all(grid_cores.get(), cores, blocks, first + trial);
        for (const Call& c : all) {
            const double off = worst(c);
            std::printf("off by %.4f\n", off);
            most = std::max(most, off);
            if (!(off < 0.05)) {
                std::puts("a wrong number");
                return 1;
            }
        }
    }
    std::printf(
        "%u calls, %u with chains, %u with trees: the worst is "
        "off by %.4f\n",
        calls,
        chains,
        trees,
        most
    );
}
