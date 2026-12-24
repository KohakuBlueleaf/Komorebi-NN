// The planners for the tests, called through ctypes, and a card of host memory that
// runs a move's own reader, so its walk is tested without a card.
#include <cstdint>
#include <cstring>
#include <deque>
#include <sys/mman.h>

#define tt_l1_ptr
#define NN_HOST_CARD 1

#include "../../src/komorebi_nn/kernels/common/tokens.hpp"

namespace km {
    constexpr uint32_t kFlushReads = 0, kStReader = 0, kGaveBadItem = 0, kWhereData = 0;
}

namespace {

    // The banks' bytes from `base` on, 4096 of each bank in turn: a card's memory as a
    // tensor of 4096-byte pages holds it.
    uint8_t* image = nullptr;
    uint32_t base = 0, banks = 8;
    uint64_t bank_bytes = 0;  // not 0: the image is bank after bank of so many bytes

    uint64_t place_in(uint32_t bank, uint64_t address) {
        const uint64_t at = address - base;
        if (bank_bytes != 0) {
            return bank * bank_bytes + at;
        }
        return (at / 4096 * banks + bank) * 4096 + at % 4096;
    }

    enum : uint32_t { kWork, kDone, kFreed, kDrained };

    std::deque<uint32_t> tokens[4];

    struct Core {
        bool flushed(uint32_t, uint32_t) {
            return true;
        }

        bool gave_up_at(uint32_t, uint32_t, uint32_t) {
            return false;
        }
    };

}  // namespace

namespace nn {

    inline uint64_t page_noc(uint32_t at, uint32_t page, uint32_t bytes, uint32_t in) {
        return place_in(page % banks, at + uint64_t(page / banks) * bytes + in);
    }

    inline uint32_t unread(uint32_t buffer) {
        return tokens[buffer].size();
    }

    inline bool take(Core&, uint32_t buffer, uint32_t& word) {
        if (tokens[buffer].empty()) {
            return false;
        }
        word = tokens[buffer].front();
        tokens[buffer].pop_front();
        return true;
    }

    bool give(Core&, uint32_t buffer, uint32_t word);

}  // namespace nn

inline void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {
    std::memcpy(reinterpret_cast<void*>(uintptr_t(to)), image + from, bytes);
}

#include "../../src/komorebi_nn/kernels/move/read.hpp"
#include "../../src/komorebi_nn/kernels/plan/move.hpp"

namespace nn {

    // Pack's and mover B's part, done as the token is given.
    bool give(Core&, uint32_t buffer, uint32_t word) {
        if (word == kEnd) {
            return true;
        }
        uint32_t written = buffer == kWork ? 0 : word;
        if (buffer == kWork) {
            const List& list = *reinterpret_cast<const List*>(uintptr_t(word));
            const Piece* piece = reinterpret_cast<const Piece*>(&list + 1);
            const uint32_t size = 1u << list.item;
            for (uint32_t i = 0; i < list.count; ++i, ++piece) {
                for (int32_t t = 0; t < piece->t; ++t) {
                    for (int32_t n = 0; n < piece->n; ++n) {
                        const uint32_t from = (
                            piece->from +
                            (t * piece->from_across + n * piece->from_along) * size
                        );
                        const uint32_t to = (
                            piece->to +
                            (t * piece->to_across + n * piece->to_along) * size
                        );
                        std::memcpy(
                            reinterpret_cast<void*>(uintptr_t(to)),
                            reinterpret_cast<const void*>(uintptr_t(from)),
                            size
                        );
                    }
                }
            }
            if (list.drained) {
                tokens[kDrained].push_back(1);
            }
            written = list.last ? list.slot : 0;
        }
        if (written != 0) {
            const Slot& slot = *reinterpret_cast<const Slot*>(uintptr_t(written));
            for (uint32_t i = 0; i < slot.count; ++i) {
                std::memcpy(
                    image + page_noc(slot.address, slot.page + i, slot.bytes, 0),
                    reinterpret_cast<const void*>(
                        uintptr_t(slot.data + i * slot.bytes)
                    ),
                    slot.bytes
                );
            }
            tokens[kFreed].push_back(1);
        }
        return true;
    }

}  // namespace nn

using namespace nn::plan;

namespace {

    std::vector<Command> commands;
    std::string message;
    uint32_t scratch_at = 0;

    // A view as int64 words: address, type, tiles, rank of the store, its shape, rank
    // of the view, its sizes, its strides, its offset.
    View view_of(const int64_t*& word) {
        View view;
        view.store.address = *word++;
        view.store.type = *word++;
        view.store.tiles = *word++ != 0;
        view.store.shape.resize(*word++);
        for (int64_t& size : view.store.shape) {
            size = *word++;
        }
        const int64_t rank = *word++;
        view.sizes.assign(word, word + rank);
        view.strides.assign(word + rank, word + 2 * rank);
        view.offset = word[2 * rank];
        word += 2 * rank + 1;
        return view;
    }

    template <typename Plan>
    int planned(uint32_t cores, uint32_t scratch, Plan plan) {
        commands.clear();
        scratch_at = scratch;
        const Card card{cores, banks, [](int64_t pages, uint32_t page_bytes) {
                            const uint32_t at = scratch_at;
                            scratch_at += (
                                ((pages + banks - 1) / banks * page_bytes + 4095) /
                                4096 * 4096
                            );
                            return at;
                        }};
        try {
            plan(card);
        } catch (const std::exception& error) {
            message = error.what();
            return -1;
        }
        return commands.size();
    }

}  // namespace

extern "C" {

const char* nn_message() {
    return message.c_str();
}

// Both plan the call in `words` and return how many commands it has; -1: refused.
int nn_plan_move(const int64_t* words, uint32_t cores, uint32_t scratch) {
    const View from = view_of(words), to = view_of(words);
    return planned(cores, scratch, [&](const Card& card) {
        plan_move(from.sizes, from, to, card, commands);
    });
}

int nn_plan_concat(
    const int64_t* words, int inputs, int dim, uint32_t cores, uint32_t scratch
) {
    std::vector<View> from;
    for (int i = 0; i < inputs; ++i) {
        from.push_back(view_of(words));
    }
    const View to = view_of(words);
    return planned(cores, scratch, [&](const Card& card) {
        plan_concat(from, dim, to, card, commands);
    });
}

int nn_plan_gather(const int64_t* words, int dim, uint32_t cores, uint32_t scratch) {
    const View from = view_of(words), index = view_of(words), to = view_of(words);
    return planned(cores, scratch, [&](const Card& card) {
        plan_gather(from, dim, index, to, card, commands);
    });
}

// Command i of the last plan: its kernel and cores, where the plan's scratch storages
// end, and its block.
int nn_command(int i, uint32_t* out, uint8_t* block) {
    const Command& command = commands[i];
    out[0] = static_cast<uint32_t>(command.kernel);
    out[1] = command.cores;
    out[2] = scratch_at;
    std::memcpy(block, command.block.data(), command.block.size());
    return command.block.size();
}

// The memory the calls below work on.
void nn_memory(uint8_t* bytes, uint32_t from, uint32_t count) {
    image = bytes;
    base = from;
    banks = count;
}

// The same for a memory that holds bank after bank, `each` bytes of one.
void nn_banks(uint8_t* bytes, uint32_t count, uint64_t each) {
    nn_memory(bytes, 0, count);
    bank_bytes = each;
}

// A storage's elements between the memory and row-major order (put: into the memory).
void nn_elements(const int64_t* words, uint8_t* values, int put) {
    const nn::plan::Store store = view_of(words).store;
    const nn::Side side = side_of(store);
    const uint32_t size = 1u << side.item, page_bytes = nn::kPageItems << side.item;
    const int64_t count = store.count(), width = store.width(), height = store.height();
    for (int64_t i = 0; i < count;) {
        int64_t page = i / nn::kPageItems, item = i % nn::kPageItems;
        int64_t run = std::min<int64_t>(nn::kPageItems - item, count - i);
        if (store.tiles) {
            const int64_t row = i / width, c = i % width, r = row % height;
            page = row / height * side.matrix + r / 32 * side.wide + c / 32;
            item = (r & 16) << 5 | (c & 16) << 4 | (r & 15) << 4 | (c & 15);
            run = std::min<int64_t>(16 - (c & 15), width - c);
        }
        uint8_t* const
            at = (image + nn::page_noc(side.address, page, page_bytes, item * size));
        std::memcpy(
            put ? at : values + i * size, put ? values + i * size : at, run * size
        );
        i += run;
    }
}

int64_t nn_pages(const int64_t* words) {
    return pages_of(view_of(words).store);
}

// Runs a move on the host card, core by core; 0: it ran to its end.
int nn_host_move(uint32_t kernel, uint32_t cores, const uint8_t* block) {
    static uint8_t* const l1 = (
        static_cast<uint8_t*>(mmap(
            nullptr,
            nn::kMoveBytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
            -1,
            0
        ))
    );
    nn::Move move;
    std::memcpy(&move, block, sizeof(move));
    const uint32_t arena = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(l1));
    const uint32_t pages = move.count_m * move.count_tr * move.count_tc;
    for (uint32_t rank = 0; rank < cores; ++rank) {
        for (auto& queue : tokens) {
            queue.clear();
        }
        Core core;
        const uint32_t first = pages * rank / cores, end = pages * (rank + 1) / cores;
        bool fine;
        if (static_cast<Kernel>(kernel) == Kernel::move_pages) {
            fine = nn::read_pages(core, move, arena, kDone, kFreed, first, end);
        } else {
            nn::Mover<Core> mover(core, move, arena, {kWork, kDone, kFreed, kDrained});
            fine = mover.run(first, end);
        }
        if (!fine || !tokens[kFreed].empty() || !tokens[kDrained].empty()) {
            return rank + 1;
        }
    }
    return 0;
}
}
