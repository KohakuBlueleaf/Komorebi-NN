// The planners for the tests, called through ctypes, and a card of host memory that
// runs a move's own reader, so its walk is tested without a card.
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <utility>
#include <vector>

#define tt_l1_ptr
#define NN_HOST_CARD 1

#include "../../src/komorebi_nn/kernels/common/tokens.hpp"

namespace km {
    constexpr uint32_t kFlushReads = 0, kStReader = 0, kGaveBadItem = 0, kWhereData = 0;

    struct Block {
        const uint32_t* words;
        uint32_t bytes;
    };
}  // namespace km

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

    // The storages a command may touch: address, bytes of a page, pages, read, written;
    // none: not told. Then the arena at hand, and accesses that lay elsewhere.
    std::vector<std::array<int64_t, 5>> may;
    uint32_t arena_at = 0;
    uint64_t strays = 0;
    bool may_read = true;  // whether a map's before() has let it read

    // Counts an access of the image's bytes from `at` on that is no storage's, or
    // whose other end is not in the arena.
    void look(uint64_t at, uint32_t l1, uint32_t bytes, bool write) {
        const int64_t bank = at / 4096 % banks;
        const int64_t address = base + at / 4096 / banks * 4096 + at % 4096;
        bool fine = may.empty();
        for (const auto& [from, page, pages, reads, writes] : may) {
            const int64_t end = from + (pages + banks - 1 - bank) / banks * page;
            const bool inside = address >= from && address + bytes <= end;
            fine = fine || (inside && (write ? writes : reads));
        }
        const bool held = (
            l1 >= arena_at && uint64_t(l1) + bytes <= arena_at + nn::kArenaLeast
        );
        strays += !fine || (arena_at != 0 && !held) || bytes == 0;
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

    inline void tell_outside(uint64_t, uint32_t, int32_t, uint32_t) {
    }

}  // namespace nn

inline void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {
    look(from, to, bytes, false);
    strays += !may_read;
    std::memcpy(reinterpret_cast<void*>(uintptr_t(to)), image + from, bytes);
}

constexpr uint64_t kInL1 = 1ull << 62;  // a host NoC address in the core's own L1

// The reads under way of each transaction id, and the id of those asked for now. The
// data is there at once; an id's count, as the hardware's, holds no more than 255.
static uint32_t under_way[16] = {}, tag_now = 0;

static void noc_async_read_one_packet(uint64_t from, uint32_t to, uint32_t bytes) {
    if (tag_now != 0 && ++under_way[tag_now] > 255) {
        throw std::runtime_error(
            "more than 255 reads under way of transaction id " + std::to_string(tag_now)
        );
    }
    if (from & kInL1) {
        const auto* const source = (
            reinterpret_cast<const void*>(uintptr_t(from & ~kInL1))
        );
        std::memcpy(reinterpret_cast<void*>(uintptr_t(to)), source, bytes);
    } else {
        noc_async_read(from, to, bytes);
    }
}

#include "../../src/komorebi_nn/kernels/move/read.hpp"
#include "../../src/komorebi_nn/kernels/map/read.hpp"
#include "../../src/komorebi_nn/kernels/plan/norm.hpp"

namespace nn {

    uint32_t map_block = 0;

    // Compute's part of a map whose steps only read inputs: the bits go through.
    void pass_through(uint32_t word) {
        const uint32_t at = word & ~3u;
        if ((word & 3) == kWorkBlock) {
            map_block = at;
            return;
        }
        const Block block(map_block);
        const Areas areas(block);
        const Batch& batch = *reinterpret_cast<const Batch*>(uintptr_t(at));
        for (uint32_t k = 0; k < block.head->outputs; ++k) {
            const MapOutput& output = block.outputs[k];
            const MapStep* step = block.steps;
            while (step->dst != output.from || step->code != kInput) {
                ++step;
            }
            const MapInput& input = block.inputs[step->a];
            const uint32_t bytes = kPageItems << item_shift(output.type);
            const uint32_t in_bytes = kPageItems << item_shift(input.type);
            for (uint32_t i = 0; i < batch.count; ++i) {
                const uint8_t* from = (
                    reinterpret_cast<const uint8_t*>(uintptr_t(
                        walked(input.reading)
                            ? batch.composed[step->a][i]
                            : batch.data + areas.inputs[step->a] + i * in_bytes
                    ))
                );
                uint8_t* to = (
                    image +
                    page_noc(output.address, batch.first + output.first + i, bytes, 0)
                );
                for (uint32_t n = 0; n < kPageItems; ++n) {
                    const uint32_t size = 1u << item_shift(output.type);
                    uint32_t at = n;
                    if (input.reading > kComposed) {  // math spreads its line
                        const uint32_t right = n >> 8 & 1;
                        const uint32_t far = input.reading == kRowFaces ? 256 : 16;
                        at = right * far + (n & 15);
                    }
                    const uint32_t shift = item_shift(input.type);
                    uint32_t word = 0;  // a u8 is a 32-bit integer in a register
                    if (input.reading == kHeld) {  // the bits a register has
                        word = input.address >> (input.type == kBf16 ? 16 : 0);
                    } else {
                        std::memcpy(&word, from + (at << shift), 1u << shift);
                    }
                    std::memcpy(to + n * size, &word, size);
                }
            }
            tokens[kFreed].push_back(1);
        }
    }

    // Pack's and mover B's part, done as the token is given.
    bool give(Core&, uint32_t buffer, uint32_t word) {
        if (word == kEnd) {
            return true;
        }
        if (buffer == kWork && (word & 3) != 0) {
            pass_through(word);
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
            const uint32_t part = slot.part == 0 ? slot.bytes : slot.part;
            for (uint32_t i = 0; i < slot.count; ++i) {
                const uint64_t at = (
                    page_noc(slot.address, slot.page + i, slot.bytes, slot.offset)
                );
                look(at, slot.data + i * slot.bytes, part, true);
                std::memcpy(
                    image + at,
                    reinterpret_cast<const void*>(
                        uintptr_t(slot.data + i * slot.bytes)
                    ),
                    part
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
    // The storages of the last call, where it is a move: address, bytes of a page,
    // pages, read, written.
    std::vector<std::array<int64_t, 5>> areas;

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

    void touches(const Store& store, bool reads, bool writes) {
        const int64_t bytes = nn::kPageItems << nn::item_shift(store.type);
        areas.push_back({store.address, bytes, pages_of(store), reads, writes});
    }

    template <typename Plan>
    int planned(uint32_t cores, uint32_t scratch, Plan plan) {
        commands.clear();
        areas.clear();
        scratch_at = scratch;
        const Card card{cores, banks, [](int64_t pages, uint32_t page_bytes) {
                            const uint32_t at = scratch_at;
                            if (!areas.empty()) {
                                areas.push_back({at, page_bytes, pages, 1, 1});
                            }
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

    // The steps, the outputs and the scalars after a call's views; `words` goes past
    // them.
    Program program_of(
        const int64_t*& words, const int* counts, const double* scalars
    ) {
        Program program;
        for (int i = 0; i < counts[2]; ++i, words += 6) {
            program.steps.push_back({
                static_cast<Op>(words[0]),
                words[1] != 0,
                static_cast<uint8_t>(words[2]),
                static_cast<uint8_t>(words[3]),
                static_cast<uint8_t>(words[4]),
                static_cast<uint8_t>(words[5])
            });
        }
        for (int i = 0; i < counts[1]; ++i, words += 2) {
            program.outputs.push_back(words[0]);
            program.integer.push_back(words[1] != 0);
        }
        program.scalars.assign(scalars, scalars + counts[3]);
        return program;
    }

}  // namespace

extern "C" {

const char* nn_message() {
    return message.c_str();
}

// Which overlay a step's code is in (codes.h): 0 none, 1 the rare steps', 2 the
// special ones'.
int nn_rare_step(uint32_t code) {
    return nn::rare_step(code) + nn::special_step(code);
}

// Both plan the call in `words` and return how many commands it has; -1: refused.
int nn_plan_move(const int64_t* words, uint32_t cores, uint32_t scratch) {
    const View from = view_of(words), to = view_of(words);
    return planned(cores, scratch, [&](const Card& card) {
        touches(from.store, true, false);
        touches(to.store, !in_order(to), true);  // read to keep the rest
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
        for (const View& view : from) {
            touches(view.store, true, false);
        }
        touches(to.store, true, true);  // a page of two inputs is read again
        plan_concat(from, dim, to, card, commands);
    });
}

// Words: the input, the output, the input's place in it.
int nn_plan_pad(
    const int64_t* words, uint32_t value, uint32_t cores, uint32_t scratch
) {
    const View from = view_of(words), to = view_of(words);
    const std::vector<int64_t> before(words, words + to.sizes.size());
    return planned(cores, scratch, [&](const Card& card) {
        touches(from.store, true, false);
        touches(to.store, false, true);
        if (!plan_pad(from, before, to, value, card, commands)) {
            throw std::invalid_argument("a pad that is not whole pages");
        }
    });
}

int nn_plan_gather(const int64_t* words, int dim, uint32_t cores, uint32_t scratch) {
    const View from = view_of(words), index = view_of(words), to = view_of(words);
    return planned(cores, scratch, [&](const Card& card) {
        touches(from.store, true, false);
        touches(index.store, true, false);
        touches(to.store, !in_order(to), true);  // read to keep the rest
        plan_gather(from, dim, index, to, card, commands);
    });
}

// Words: the outputs, the inputs, their number of dimensions' first places, then the
// steps (op, integer, dst, a, b, c), the outputs' operands and kinds.
int nn_plan_map(
    const int64_t* words,
    const int* counts,  // inputs, outputs, steps, scalars
    const double* scalars,
    uint32_t cores,
    uint32_t scratch
) {
    std::vector<View> to, from;
    for (int i = 0; i < counts[1]; ++i) {
        to.push_back(view_of(words));
    }
    for (int i = 0; i < counts[0]; ++i) {
        from.push_back(view_of(words));
    }
    const std::vector<int64_t> first(words, words + to[0].sizes.size());
    words += first.size();
    const Program program = program_of(words, counts, scalars);
    return planned(cores, scratch, [&](const Card& card) {
        plan_map(program, from, to, first, card, commands);
    });
}

// The views of y, mean, rstd, x and, with `scaled`, of the weight and the bias.
int nn_plan_normalize(
    const int64_t* words,
    int scaled,
    uint32_t dims,
    double eps,
    uint32_t cores,
    uint32_t scratch
) {
    std::vector<View> views;
    for (int i = 0; i < 4 + 2 * scaled; ++i) {
        views.push_back(view_of(words));
    }
    const View* v = views.data();
    return planned(cores, scratch, [&](const Card& card) {
        plan_normalize(
            v[3],
            scaled ? v + 4 : nullptr,
            scaled ? v + 5 : nullptr,
            dims,
            true,
            eps,
            v[0],
            v + 1,
            v + 2,
            nn::Tail::None,
            false,
            card,
            commands
        );
    });
}

// The views of dx, dweight, dbias, grad, x, mean, rstd and the weight.
int nn_plan_normalize_backward(
    const int64_t* words, uint32_t dims, uint32_t cores, uint32_t scratch
) {
    std::vector<View> views;
    for (int i = 0; i < 8; ++i) {
        views.push_back(view_of(words));
    }
    const View* v = views.data();
    return planned(cores, scratch, [&](const Card& card) {
        plan_normalize_backward(
            v[3], v[4], v + 5, v[6], v + 7, dims, v, v + 1, v + 2, card, commands
        );
    });
}

int nn_plan_softmax(
    const int64_t* words, int dim, int log, uint32_t cores, uint32_t scratch
) {
    const View out = view_of(words), x = view_of(words);
    return planned(cores, scratch, [&](const Card& card) {
        plan_softmax(x, dim, log, out, card, commands);
    });
}

// The outputs' views, the inputs', the values' sizes, then the program.
int nn_plan_reduce(
    const int64_t* words,
    const int* counts,  // inputs, outputs, steps, scalars, rank
    const double* scalars,
    int op,
    uint32_t dims,
    double correction,
    uint32_t cores,
    uint32_t scratch
) {
    std::vector<View> to, from;
    for (int i = 0; i < counts[1]; ++i) {
        to.push_back(view_of(words));
    }
    for (int i = 0; i < counts[0]; ++i) {
        from.push_back(view_of(words));
    }
    const std::vector<int64_t> sizes(words, words + counts[4]);
    words += counts[4];
    const int one[] = {counts[0], 1, counts[2], counts[3]};  // a program's outputs
    const Program program = program_of(words, one, scalars);
    const Reduction how{static_cast<ReduceOp>(op), dims, correction};
    return planned(cores, scratch, [&](const Card& card) {
        plan_reduce(how, program, from, sizes, to, card, commands);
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

// Bytes of a core's arena that command i needs; 0: all.
uint32_t nn_room(int i) {
    return commands[i].room;
}

// The storages the last plan's commands may touch, five words each; how many.
int nn_areas(int64_t* out) {
    std::memcpy(out, areas.data(), areas.size() * sizeof(areas[0]));
    return areas.size();
}

// The storages the next commands may touch, as nn_areas gave them.
void nn_may_touch(const int64_t* words, int count) {
    may.resize(count);
    std::memcpy(may.data(), words, count * sizeof(may[0]));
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

// Runs a command on the host card, core by core; 0: it ran to its end, -1: it touched
// what it may not.
int nn_host_run(uint32_t kernel, uint32_t cores, const uint8_t* block, uint32_t bytes) {
    static uint8_t* const l1 = (
        static_cast<uint8_t*>(mmap(
            nullptr,
            nn::kArenaLeast,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
            -1,
            0
        ))
    );
    const uint32_t arena = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(l1));
    arena_at = arena;
    strays = 0;
    for (uint32_t rank = 0; rank < cores; ++rank) {
        for (auto& queue : tokens) {
            queue.clear();
        }
        Core core;
        const auto part = [&](uint64_t pages, uint32_t end) -> uint32_t {
            return pages * (rank + end) / cores;
        };
        bool fine = true;
        if (static_cast<Kernel>(kernel) == Kernel::map) {
            std::memcpy(l1 + nn::kBlockAt, block, bytes);
            nn::MapReader<Core> reader(core, arena, {kWork, kFreed, kDrained});
            may_read = false;
            fine = reader.run(
                rank,
                cores,
                [](uint32_t) {
                    return true;
                },
                [] {
                    return may_read = true;
                }
            );
        } else {
            nn::Move move;
            std::memcpy(&move, block, sizeof(move));
            const uint32_t pages = (
                move.count_m * move.count_tr * move.count_tc << move.cut
            );
            const uint32_t first = part(pages, 0), end = part(pages, 1);
            nn::Lists<Core> lists(core, arena, nn::kMoveRoom, kWork, kDrained);
            nn::Mover<Core> mover(
                core, move, arena, {kWork, kDone, kFreed, kDrained}, lists, 0
            );
            fine = mover.run(first, end);
        }
        if (!fine || !tokens[kFreed].empty() || !tokens[kDrained].empty()) {
            return rank + 1;
        }
    }
    return strays == 0 ? 0 : -1;
}
}
