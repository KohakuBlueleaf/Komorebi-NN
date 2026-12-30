// What the CPUs of a map share in L1: the batches' pages, the block, and where the
// block's parts are.
#pragma once

#include <stdint.h>

#include "../common/lists.hpp"
#include "../reduce/fold_abi.h"
#include "map_abi.h"

namespace nn {

    // A page of a reduction's batch: its number, the place of its first element among
    // those reduced, and what of it counts (reduce/fold_abi.h).
    struct FoldPage {
        uint32_t page, place;
        uint8_t flags, top, lines, lanes;
        uint16_t from, to;  // the elements that count (kPeriod)
        uint32_t group;
    };

    // Pages that go through L1 together.
    struct Batch {
        uint32_t data;   // the inputs' pages, then the outputs'
        uint32_t first;  // the outputs' page number of the first
        uint32_t count;
        uint32_t pad;
        uint32_t composed[kMapInputs][kMostBatch];  // where a walked input's pages are
        FoldPage pages[kMostBatch];                 // of a reduction
        Slot slots[kMapOutputs];
    };

    static_assert(sizeof(Batch) % 16 == 0);

    // The buffers of a map's tokens.
    struct MapTokens {
        uint32_t work, freed, drained;
        uint32_t ready = 0;  // from mover to mover: slots of pages that lie as read
    };

    // What a token of the buffer `work` is, in its low bits.
    enum Work : uint32_t {
        kWorkList = 0,
        kWorkBatch = 1,
        kWorkBlock = 2,
        kWorkJoin = 3
    };

    // The arena of a map, in bytes from its start.
    constexpr uint32_t kBatchesAt = 0;
    constexpr uint32_t kBlockAt = kBatchesAt + kBatches * sizeof(Batch);
    constexpr uint32_t kMovesAt = kBlockAt + kBlockBytes;
    // 64 bytes for each input of one element: those that hold it
    constexpr uint32_t kHeldAt = (kMovesAt + kMapInputs * sizeof(Move) + 63) / 64 * 64;
    constexpr uint32_t kDataAt = (kHeldAt + kMapInputs * 64 + 4095) / 4096 * 4096;
    // of a reduction: the chunk's and the totals' pages; this core's parts of the two
    // bundles it shares; those that came from others; the notes and a line's fields
    constexpr uint32_t kFoldAt = kDataAt + kBatches * kFoldBatchBytes;
    constexpr uint32_t kPartsAt = kFoldAt + 24 * 4096;
    constexpr uint32_t kPartBytes = 6 * 4096;
    constexpr uint32_t kCameAt = kPartsAt + 2 * kPartBytes;
    constexpr uint32_t kCameBytes = 12 * 4096;
    constexpr uint32_t kNotesAt = kCameAt + 2 * kCameBytes;
    constexpr uint32_t kLineAt = kNotesAt + 1024;
    constexpr uint32_t kMapRunsAt = kDataAt + kBatches * kBatchBytes;
    constexpr uint32_t kMapTableAt = kMapRunsAt + 4096;
    constexpr Room kMapRoom{
        kMapRunsAt,
        kMapTableAt,
        11,
        kMapTableAt + 4096,
        1024,
        kMapTableAt + 12288,
        12288,
        45056
    };
    constexpr uint32_t kMapBytes = kMapRoom.end();

    // of pages that go as they are: each batch's slots, where a map has its moves
    constexpr uint32_t kPageSlotsAt = (kMovesAt + 15) / 16 * 16;
    constexpr uint32_t kPageSlotBytes = kMostBatch * sizeof(Slot);

    static_assert(kPageSlotsAt + kBatches * kPageSlotBytes <= kDataAt);
    static_assert(kMapBytes <= kArenaLeast);
    static_assert(kLineAt + 1024 <= kMapRunsAt);

    // A kept page: its number among the distinct ones, the last batch that read it.
    struct Kept {
        uint32_t page, batch;
    };

    static_assert(kMostKept * sizeof(Kept) == kKeptBytes);

    // The parts of a block at `at`.
    struct Block {
        const MapHead* head;
        const MapInput* inputs;
        const MapOutput* outputs;
        const uint32_t* scalars;
        const uint8_t* sources;
        const MapStep* steps;

        __attribute__((noinline)) explicit Block(uint32_t at) :
            head(reinterpret_cast<const MapHead*>(at)),
            inputs(reinterpret_cast<const MapInput*>(head + 1)),
            outputs(reinterpret_cast<const MapOutput*>(inputs + head->inputs)),
            scalars(reinterpret_cast<const uint32_t*>(outputs + head->outputs)),
            sources(reinterpret_cast<const uint8_t*>(scalars + head->scalars)) {
            for (uint32_t i = 0; i < head->inputs; ++i) {
                if (walked(inputs[i].reading)) {
                    const auto* loops = (
                        reinterpret_cast<const MapLoops*>(sources + sizeof(Side))
                    );
                    sources += (
                        sizeof(Side) + sizeof(MapLoops) +
                        (loops->m + loops->r + loops->c) * sizeof(Loop) +
                        loops->repeats * sizeof(Repeat)
                    );
                }
            }
            steps = reinterpret_cast<const MapStep*>(sources);
            sources = reinterpret_cast<const uint8_t*>(scalars + head->scalars);
        }

        // What follows the steps in a reduction's block.
        const FoldHead& fold() const {
            const uint32_t end = reinterpret_cast<uint32_t>(steps + head->steps);
            return *reinterpret_cast<const FoldHead*>((end + 3) & ~3u);
        }
    };

    // Where each operand's pages begin in a batch's data, by its place among them.
    struct Areas {
        uint32_t inputs[kMapInputs], outputs[kMapOutputs];
        uint32_t end;  // the bytes of a batch

        __attribute__((noinline)) explicit Areas(const Block& block) {
            const uint32_t batch = block.head->batch;
            const uint32_t made = block.head->made;
            uint32_t at = 0;
#pragma GCC unroll 1
            for (uint32_t i = 0; i < block.head->inputs; ++i) {
                inputs[i] = at;
                if (block.inputs[i].reading != kHeld) {
                    at += batch * (kPageItems << item_shift(block.inputs[i].type));
                }
            }
#pragma GCC unroll 1
            for (uint32_t i = 0; i < block.head->outputs; ++i) {
                outputs[i] = at;
                const uint32_t page = kPageItems << item_shift(block.outputs[i].type);
                at += batch * (made ? made : page);
            }
            end = at;
        }
    };

}  // namespace nn
