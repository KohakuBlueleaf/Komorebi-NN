// An attention's gradients as the real planner has them, in one command or in two, run
// by the product's own movers and compute on a grid of cores: does everybody end, and
// is every number right? Arguments: the libraries and their folder (grid_host.h), how
// many calls to make, the first one's number.
#include "grid_host.h"

namespace {
    // [batch, heads, rows, columns] in tiles, what is past its rows and columns no
    // number.
    struct Matrices {
        Store store;
        uint32_t all, rows, columns;

        uint8_t* at(uint32_t n, uint32_t r, uint32_t c) const {
            return element(store, (columns + 31) / 32, (rows + 31) / 32, n, r, c);
        }

        void put(uint32_t n, uint32_t r, uint32_t c, double value) const {
            const uint32_t bits = std::bit_cast<uint32_t>(static_cast<float>(value));
            const uint16_t near = (bits + 0x7FFF + (bits >> 16 & 1)) >> 16;
            std::memcpy(at(n, r, c), &near, 2);
        }

        double get(uint32_t n, uint32_t r, uint32_t c) const {
            return read16(at(n, r, c));
        }

        template <typename Value>
        void fill(Value value) const {
            for (uint32_t n = 0; n < all; ++n) {
                for (uint32_t r = 0; r < (rows + 31) / 32 * 32; ++r) {
                    for (uint32_t c = 0; c < (columns + 31) / 32 * 32; ++c) {
                        put(n, r, c, r < rows && c < columns ? value(n, r, c) : NAN);
                    }
                }
            }
        }
    };

    Matrices matrices(uint32_t batch, uint32_t heads, uint32_t rows, uint32_t columns) {
        return {
            store(kBf16, true, {batch, heads, rows, columns}),
            batch * heads,
            rows,
            columns
        };
    }

    // What hides keys: nothing, causal, a row of bytes a batch, a bool a query of a
    // batch, or a mask of each head's own that is added.
    enum Kind { kPlain, kCausal, kRow, kFull, kOwn, kKinds };

    struct Counts {
        uint32_t calls, once, both, learned, two_places, given;
    } counts{};

    // rms of the difference over that of `want`, or over a tenth where it is smaller.
    struct Away {
        double off = 0, all = 0;
        uint64_t count = 0;

        void add(double got, double want) {
            off += (got - want) * (got - want);
            all += want * want;
            ++count;
        }

        double far() const {
            return std::sqrt(off / std::max(all, 1e-2 * count));
        }
    };

    bool call(uint32_t number) {
        std::mt19937 random(number);
        const auto one_of = [&](std::initializer_list<uint32_t> of) {
            return of.begin()[random() % of.size()];
        };
        const uint32_t batch = one_of({1, 2}), share = one_of({1, 1, 2});
        const uint32_t heads = share * one_of({1, 2, 3, 7});
        const uint32_t rows = one_of({2, 7, 49, 77, 130, 300});
        const uint32_t keys = one_of({2, 20, 49, 96, 231, 400});
        const uint32_t wide = one_of({32, 64, 40}), value = one_of({32, 64, 96});
        const Kind kind = Kind(random() % kKinds);
        const bool learns = random() % 3 != 0, drops = random() % 4 == 0;
        const uint32_t cores = one_of({12, 24, 36, 60});
        const double scale = 1 / std::sqrt(double(wide)), times = drops ? 1 / 0.9 : 1;
        std::normal_distribution<double> normal;
        const auto any = [&](uint32_t, uint32_t, uint32_t) {
            return normal(random);
        };
        const Matrices q = matrices(batch, heads, rows, wide);
        const Matrices k = matrices(batch, heads / share, keys, wide);
        const Matrices v = matrices(batch, heads / share, keys, value);
        const Matrices g = matrices(batch, heads, rows, value);
        const Matrices out = matrices(batch, heads, rows, value);
        q.fill(any);
        k.fill(any);
        v.fill(any);
        g.fill(any);

        // The mask: -inf where a key is hidden, as the call has it.
        const uint32_t runs = batch * heads;
        std::vector<float> added(size_t(runs) * rows * keys);
        const auto mask_at = [&](uint32_t n, uint32_t i, uint32_t j) -> float& {
            return added[(size_t(n) * rows + i) * keys + j];
        };
        for (uint32_t n = 0; n < runs; ++n) {
            const uint32_t from = n / heads * heads;  // the batch's first head
            for (uint32_t i = 0; i < rows; ++i) {
                const bool blank = random() % 7 == 0;
                for (uint32_t j = 0; j < keys; ++j) {
                    float& x = mask_at(n, i, j);
                    const bool hides = blank || random() % 3 == 0;
                    x = hides ? -INFINITY : 0;
                    if (kind == kPlain || kind == kCausal) {
                        x = kind == kCausal && j > i ? -INFINITY : 0;
                    } else if (kind == kRow) {
                        x = n == from && i == 0 ? x : mask_at(from, 0, j);
                    } else if (kind == kFull) {
                        x = n == from ? x : mask_at(from, i, j);
                    } else if (!hides) {  // in some rows all far below 0
                        x = i % 3 == 0 ? -1073741824.0f : int(random() % 64) / 8.0f - 4;
                    }
                }
            }
        }
        View mask;
        const Matrices own = matrices(batch, heads, rows, keys);
        if (kind == kOwn) {
            own.fill(mask_at);
            mask = View::whole(own.store);
        } else if (kind == kRow || kind == kFull) {
            const uint32_t high = kind == kRow ? 1 : rows;
            const Store bytes = store(kU8, false, {batch, 1, high, keys});
            for (uint32_t at = 0; at < batch * high * keys; ++at) {
                const uint32_t line = at / keys;
                const float x = mask_at(line / high * heads, line % high, at % keys);
                *page_at(bytes.address, at / 1024, 1024, at % 1024) = x == 0;
            }
            mask = View::whole(bytes);
        }

        // In float64: P, the output, its rows' logarithms, and the gradients.
        const Store lse = store(kFp32, false, {batch, heads, rows, 1});
        std::vector<double> weights(added.size()), d(added.size());
        std::vector<float> most(size_t(runs) * rows);
        const auto place = [&](uint32_t n, uint32_t i, uint32_t j) {
            return (size_t(n) * rows + i) * keys + j;
        };
        for (uint32_t n = 0; n < runs; ++n) {
            for (uint32_t i = 0; i < rows; ++i) {
                float& largest = most[n * rows + i];
                largest = -INFINITY;
                for (uint32_t j = 0; j < keys; ++j) {
                    largest = std::max(largest, mask_at(n, i, j));
                }
                double sum = 0;
                for (uint32_t j = 0; j < keys && largest != -INFINITY; ++j) {
                    double score = 0;
                    for (uint32_t e = 0; e < wide; ++e) {
                        score += q.get(n, i, e) * k.get(n / share, j, e);
                    }
                    weights[place(n, i, j)] = std::exp(
                        score * scale + double(mask_at(n, i, j)) - largest
                    );
                    sum += weights[place(n, i, j)];
                }
                const float log = sum == 0 ? 1e30 : std::log(sum);
                const uint32_t line = n * rows + i;
                std::memcpy(
                    page_at(lse.address, line / 1024, 4096, line % 1024 * 4), &log, 4
                );
                std::vector<double> row(value);
                for (uint32_t j = 0; j < keys; ++j) {
                    double& p = weights[place(n, i, j)];
                    p = sum == 0 ? 0 : p / sum;
                    for (uint32_t e = 0; e < value; ++e) {
                        row[e] += p * times * v.get(n / share, j, e);
                    }
                }
                double mean = 0;
                for (uint32_t e = 0; e < value; ++e) {
                    out.put(n, i, e, row[e]);
                    mean += g.get(n, i, e) * row[e];
                }
                for (uint32_t j = 0; j < keys; ++j) {
                    double met = 0;
                    for (uint32_t e = 0; e < value; ++e) {
                        met += g.get(n, i, e) * v.get(n / share, j, e);
                    }
                    d[place(
                        n, i, j
                    )] = (scale * weights[place(n, i, j)] * (met * times - mean));
                }
            }
        }

        const Matrices dq = matrices(batch, heads, rows, wide);
        const Matrices dk = matrices(batch, heads / share, keys, wide);
        const Matrices dv = matrices(batch, heads / share, keys, value);
        const Matrices dscores = matrices(batch, heads, rows, keys);
        for (const Matrices& each : {dq, dk, dv, dscores}) {  // not written: no number
            each.fill([](uint32_t, uint32_t, uint32_t) {
                return NAN;
            });
        }
        Weighing how;
        how.mask = kind >= kRow ? &mask : nullptr;
        how.causal = kind == kCausal;
        how.dropout = drops ? 0.1 : 0;  // whose draws keep all here (grid_vector.h)
        how.draw = {1, 0, false, {8 << 20, 1 << 20, 4096, 1}};
        const View scores = View::whole(dscores.store);
        std::vector<Command> commands;
        // Where a head's keys do not fit a core, two commands.
        uint32_t arena = one_of({0, 1}) != 0 ? grid::kArena : 150000;
        for (bool fits = false; !fits; arena += 100000) {
            Card card{cores, 8, take, 12, {0, 7}};
            card.arena = std::min(arena, grid::kArena) / 4096 * 4096;
            commands.clear();
            try {
                plan_attention_backward(
                    View::whole(g.store),
                    View::whole(q.store),
                    View::whole(k.store),
                    View::whole(v.store),
                    View::whole(out.store),
                    View::whole(lse),
                    scale,
                    how,
                    kHiFi2,
                    View::whole(dq.store),
                    View::whole(dk.store),
                    View::whole(dv.store),
                    learns ? &scores : nullptr,
                    card,
                    commands
                );
                fits = true;
            } catch (const std::runtime_error&) {
                if (arena > grid::kArena) {
                    throw;
                }
            }
        }
        bool once = false;
        uint32_t places = 0;
        Weights w{};
        for (const Command& command : commands) {
            if (command.kernel == Kernel::attention_backward) {
                AttentionBackward p;
                std::memcpy(&p, command.block.data(), sizeof(p));
                w = p.weights;
                once = true;
                places = p.places;
            } else if (command.kernel == Kernel::attention_long_backward) {
                LongBackward p;
                std::memcpy(&p, command.block.data(), sizeof(p));
                w = p.weights;
            }
        }
        std::printf(
            "%u: %u x %u heads (%u share), %u x %u, wide %u and %u, kind %d%s%s: %s, "
            "%u places, %u cores\n",
            number,
            batch,
            heads,
            share,
            rows,
            keys,
            wide,
            value,
            kind,
            learns ? ", learns" : "",
            drops ? ", dropout" : "",
            once ? "one command" : "two commands",
            places,
            cores
        );
        std::fflush(stdout);
        ++counts.calls;
        ++(once ? counts.once : counts.both);
        counts.learned += learns;
        counts.two_places += places == 2;
        counts.given += w.per != 0;

        // What the commands before these two make of a mask.
        if (w.per != 0) {
            Matrices rise{{w.rise.address, kBf16, true, {}}, runs, rows, 32};
            rise.fill([&](uint32_t n, uint32_t i, uint32_t) {
                const float largest = most[n * rows + i];
                return largest == -INFINITY ? -1e38f : -largest;
            });
        } else if (w.masked) {
            const uint32_t high = kind == kFull ? rows : 32;
            Matrices tiles{{w.mask.address, kBf16, true, {}}, batch, high, keys};
            tiles.fill([&](uint32_t b, uint32_t i, uint32_t j) {
                return mask_at(b * heads, kind == kFull ? i : 0, j) == 0 ? 0 : -1e30;
            });
        }
        for (const Command& command : commands) {
            const bool sides = command.kernel == Kernel::attention_long_backward;
            if (!sides && command.kernel != Kernel::attention_backward) {
                continue;
            }
            auto all = std::make_unique<grid::Core[]>(cores);
            std::vector<std::vector<uint32_t>> blocks(cores);
            for (uint32_t core = 0; core < cores; ++core) {
                const uint32_t at = grid::kL1 + core * grid::kL1Bytes;
                all[core].cores = cores;
                auto* const words = reinterpret_cast<uint32_t*>(uintptr_t(at));
                std::fill_n(words, grid::kArena / 4, 0x7FC07FC0);  // no number
                std::fill_n(
                    words + grid::kArena / 4, (grid::kL1Bytes - grid::kArena) / 4, 0
                );
                blocks[core].push_back(at + grid::kFlow + 4096);
                auto* const block = (
                    reinterpret_cast<uint32_t*>(uintptr_t(blocks[core][0]))
                );
                std::memcpy(block, command.block.data(), command.block.size());
                block[256] = sides;
            }
            run_all(all.get(), cores, blocks, number);
        }

        Away far[4];
        std::vector<double> key_sums(wide), value_sums(value);
        for (uint32_t n = 0; n < runs; ++n) {
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t e = 0; e < wide; ++e) {
                    double sum = 0;
                    for (uint32_t j = 0; j < keys; ++j) {
                        sum += d[place(n, i, j)] * k.get(n / share, j, e);
                    }
                    far[0].add(dq.get(n, i, e), sum);
                }
                for (uint32_t j = 0; learns && j < keys; ++j) {
                    far[3].add(dscores.get(n, i, j), d[place(n, i, j)]);
                }
            }
        }
        for (uint32_t head = 0; head < runs / share; ++head) {
            for (uint32_t j = 0; j < keys; ++j) {
                std::fill(key_sums.begin(), key_sums.end(), 0);
                std::fill(value_sums.begin(), value_sums.end(), 0);
                for (uint32_t n = head * share; n < (head + 1) * share; ++n) {
                    for (uint32_t i = 0; i < rows; ++i) {
                        for (uint32_t e = 0; e < wide; ++e) {
                            key_sums[e] += d[place(n, i, j)] * q.get(n, i, e);
                        }
                        for (uint32_t e = 0; e < value; ++e) {
                            value_sums[e] += (
                                weights[place(n, i, j)] * times * g.get(n, i, e)
                            );
                        }
                    }
                }
                for (uint32_t e = 0; e < wide; ++e) {
                    far[1].add(dk.get(head, j, e), key_sums[e]);
                }
                for (uint32_t e = 0; e < value; ++e) {
                    far[2].add(dv.get(head, j, e), value_sums[e]);
                }
            }
        }
        bool right = true;
        for (const Away& each : far) {
            right = right && (each.count == 0 || each.far() < 0.03);
        }
        std::printf(
            "dq %.4f, dk %.4f, dv %.4f, scores %.4f\n",
            far[0].far(),
            far[1].far(),
            far[2].far(),
            far[3].count != 0 ? far[3].far() : 0
        );
        return right;
    }
}  // namespace

int main(int, char** given) {
    prepare(given);
    const uint32_t trials = std::atoi(given[7]), first = std::atoi(given[8]);
    for (uint32_t i = 0; i < trials; ++i) {
        g_next = 4096;
        if (!call(first + i)) {
            std::puts("a wrong number");
            return 1;
        }
    }
    std::printf(
        "%u calls: %u in one command, %u in two, %u learn, %u with two places, %u with "
        "a mask as it lies\n",
        counts.calls,
        counts.once,
        counts.both,
        counts.learned,
        counts.two_places,
        counts.given
    );
}
