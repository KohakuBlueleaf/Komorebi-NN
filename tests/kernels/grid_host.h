// The host's side of grid_metal.h: the cores' L1 and the card's memory, transfers that
// land late, and each core's five CPUs, a copy of a library each so that its globals
// are its own. For grid.cpp and backward.cpp, whose arguments begin with the five
// libraries and a folder for the copies.
#pragma once

#define CPU 5

#include "grid_metal.h"

#include <dlfcn.h>
#include <signal.h>
#include <sys/mman.h>

#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <thread>

#include "plan/attention.hpp"

using namespace nn;
using namespace nn::plan;

namespace {
    using CpuRuns = void (*)(
        grid::Core*, grid::Card*, uint32_t, uint32_t, const uint32_t*, uint32_t
    );
    constexpr uint32_t kMost = 120, kBankBytes = 64 << 20;  // cores
    CpuRuns g_cpus[kMost][5];
    constexpr uint64_t kEnded = ~0ull;  // Core::still of a CPU that is done
    grid::Card g_card;
    uint32_t g_next = 4096;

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

    // Byte `offset` of page `page` of a storage whose pages have `bytes`.
    uint8_t* page_at(uint32_t address, uint32_t page, uint32_t bytes, uint32_t offset) {
        return g_card.bank[page % 8] + address + page / 8 * bytes + offset;
    }

    // Element [m, r, c] of a tiled bf16 or fp32 storage of matrices `wide` tiles across
    // and `high` down.
    uint8_t* element(
        const Store& s, uint32_t wide, uint32_t high, uint32_t m, uint32_t r, uint32_t c
    ) {
        const uint32_t page = (m * high + r / 32) * wide + c / 32;
        const uint32_t item = (r & 16) << 5 | (c & 16) << 4 | (r & 15) << 4 | (c & 15);
        const uint32_t shift = item_shift(s.type);
        return page_at(s.address, page, 1024u << shift, item << shift);
    }

    float read16(const uint8_t* at) {
        uint32_t word = 0;
        std::memcpy(reinterpret_cast<uint8_t*>(&word) + 2, at, 2);
        return std::bit_cast<float>(word);
    }

    uint8_t* place(uint64_t at) {
        return (
            at & grid::kDram
                ? g_card.bank[at >> 32 & 7] + uint32_t(at)
                : reinterpret_cast<uint8_t*>(uintptr_t(at))
        );
    }

    // Which transfer of a mover lands next: reads in any order, a core's own zeros
    // mostly last; writes in their own, but a wake has a command buffer of its own and
    // often overtakes the writes given before it.
    size_t lands_next(
        const std::deque<grid::Transfer>& list, bool read, std::mt19937& random
    ) {
        const size_t some = std::min<size_t>(8, list.size()), at = random() % some;
        if (read) {
            const bool zeros = (list[at].from & grid::kDram) == 0;
            return zeros && random() % 8 != 0 ? list.size() : at;
        }
        for (size_t i = 0; i < some && random() % 4 != 0; ++i) {
            if (list[i].bytes == 0) {
                return i;
            }
        }
        return 0;
    }

    void lands(const grid::Transfer& now) {
        if (now.bytes == 0) {
            reinterpret_cast<std::atomic<uint32_t>*>(place(now.to))->fetch_add(now.by);
        } else {
            std::memcpy(place(now.to), place(now.from), now.bytes);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
    }

    // Whether a write to the card's memory, and with it those its mover gave later,
    // stays in L1 for now.
    bool stays(const grid::Noc& noc) {
        return !noc.writes.empty() && (noc.writes.front().to & grid::kDram) != 0;
    }

    // Finds when no CPU can go on and nothing is under way but the writes that stay:
    // then those land, as late as they may. Is there none, the grid is stuck. Every CPU
    // must have looked since all had: one may have left another a word without a count.
    class Latest {
    public:
        Latest(grid::Core* cores, uint32_t count) : cores_(cores), count_(count) {
        }

        void look() {
            const uint64_t moves = g_card.moves;
            if (!all_still(moves)) {
                return;
            }
            rounds_ = moves == last_ ? rounds_ + 1 : 1;
            last_ = moves + 1;
            if (rounds_ >= 2 && land_all()) {
                rounds_ = 0;
            }
            g_card.stuck = rounds_ >= 20;
            ++g_card.moves;
        }

    private:
        // Every CPU, and at least one of them waits: the others are done.
        bool all_still(uint64_t moves) const {
            bool waits = false;
            for (uint32_t i = 0; i < count_; ++i) {
                for (const auto& still : cores_[i].still) {
                    const uint64_t at = still;
                    if (at != moves && at != kEnded) {
                        return false;
                    }
                    waits = waits || at == moves;
                }
                for (grid::Noc& noc : cores_[i].noc) {
                    std::lock_guard held(noc.lock);
                    if (!noc.reads.empty() || (!noc.writes.empty() && !stays(noc))) {
                        return false;
                    }
                }
            }
            return waits;
        }

        bool land_all() {
            bool any = false;
            for (uint32_t i = 0; i < 2 * count_; ++i) {
                grid::Noc& noc = cores_[i / 2].noc[i % 2];
                std::lock_guard held(noc.lock);
                for (; stays(noc); noc.writes.pop_front()) {
                    lands(noc.writes.front());
                    --noc.writing[noc.writes.front().id];
                    --noc.open;
                    any = true;
                }
            }
            return any;
        }

        grid::Core* const cores_;
        const uint32_t count_;
        uint64_t last_ = 0;
        uint32_t rounds_ = 0;
    };

    // Lets the cores' transfers land: with `latest` a write to the card's memory only
    // when that says so.
    void land(
        grid::Core* cores,
        uint32_t count,
        std::atomic<bool>& over,
        uint32_t seed,
        bool latest
    ) {
        std::mt19937 random(seed);
        const uint32_t slow = seed / 2 % count;  // its transfers land late
        Latest last(cores, count);
        while (!over) {
            bool any = false;
            if (seed % 2 == 0) {  // one of the two threads
                last.look();
            }
            for (uint32_t i = 0; i < 2 * count; ++i) {
                grid::Noc& noc = cores[i / 2].noc[i % 2];
                if (noc.open == 0 || random() % (i / 2 == slow ? 32 : 4) == 0) {
                    continue;
                }
                std::unique_lock held(noc.lock, std::try_to_lock);
                if (!held) {
                    continue;
                }
                for (uint32_t some = random() % 16; some != 0; --some) {
                    const bool read = random() % 2;
                    auto& list = read ? noc.reads : noc.writes;
                    if (list.empty() || (!read && latest && stays(noc))) {
                        continue;
                    }
                    const size_t at = lands_next(list, read, random);
                    if (at == list.size()) {
                        continue;
                    }
                    const grid::Transfer now = list[at];
                    lands(now);
                    list.erase(list.begin() + at);
                    --(read ? noc.reading : noc.writing)[now.id];
                    --noc.open;
                    ++g_card.moves;
                    any = true;
                }
            }
            if (!any) {
                usleep(random() % 30);
            }
        }
    }

    void prepare(char** given) {
        for (auto& bank : g_card.bank) {
            bank = (
                static_cast<uint8_t*>(mmap(
                    nullptr,
                    kBankBytes,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                    -1,
                    0
                ))
            );
        }
        g_card.bank_bytes = kBankBytes;
        if (mmap(
            reinterpret_cast<void*>(uintptr_t(grid::kL1)),
            size_t(kMost) * grid::kL1Bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
            -1,
            0
        ) == MAP_FAILED) {
            std::puts("no memory at L1's address");
            std::exit(77);
        }
        signal(SIGSEGV, [](int) {
            const char said[] = "a CPU reads where nothing lies\n";
            static_cast<void>(!write(1, said, sizeof said - 1));
            _exit(1);
        });
        const std::filesystem::path folder = given[6];
        for (uint32_t core = 0; core < kMost; ++core) {
            for (uint32_t cpu = 0; cpu < 5; ++cpu) {
                const auto copy = (
                    folder / (std::to_string(core) + "_" + std::to_string(cpu))
                );
                std::filesystem::copy_file(
                    given[1 + cpu],
                    copy,
                    std::filesystem::copy_options::overwrite_existing
                );
                void* library = dlopen(copy.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (library == nullptr) {
                    std::puts(dlerror());
                    std::exit(2);
                }
                g_cpus[core][cpu] = (
                    reinterpret_cast<CpuRuns>(dlsym(library, "cpu_runs"))
                );
            }
        }
    }

    // Runs the commands at `blocks` of each core on all of them, to their end. Every
    // other seed's writes to the card's memory land as late as they may.
    void run_all(
        grid::Core* cores,
        uint32_t count,
        const std::vector<std::vector<uint32_t>>& blocks,
        uint32_t seed
    ) {
        for (auto& ended : g_card.ended) {
            ended = 0;
        }
        for (uint32_t core = 0; core < count; ++core) {
            for (auto& still : cores[core].still) {
                still = 0;
            }
        }
        std::atomic<bool> over = false;
        std::vector<std::thread> nocs, cpus;
        for (uint32_t i = 0; i < 2; ++i) {
            nocs.emplace_back(
                land, cores, count, std::ref(over), seed * 2 + i, seed % 2 == 0
            );
        }
        for (uint32_t core = 0; core < count; ++core) {
            for (uint32_t cpu = 0; cpu < 5; ++cpu) {
                cpus.emplace_back([&, core, cpu] {
                    g_cpus[core][cpu](
                        &cores[core],
                        &g_card,
                        core,
                        grid::kL1 + core * grid::kL1Bytes,
                        blocks[core].data(),
                        blocks[core].size()
                    );
                    cores[core].still[cpu] = kEnded;
                    ++g_card.moves;
                });
            }
        }
        for (std::thread& cpu : cpus) {
            cpu.join();
        }
        over = true;
        for (std::thread& noc : nocs) {
            noc.join();
        }
    }
}  // namespace
