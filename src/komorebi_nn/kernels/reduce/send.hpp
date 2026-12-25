// Mover B's part of a reduction: finished lines to the outputs, and a part of a bundle
// to the cores that join it.
#pragma once

#include <stdint.h>

#include "../contract/cells.hpp"
#include "../map/arena.hpp"

namespace nn {

    template <typename Core>
    class FoldSender {
    public:
        FoldSender(
            Core& core, uint32_t arena, uint32_t cells, uint32_t rank, uint32_t size
        ) :
            core_(core),
            arena_(arena),
            cells_(cells),
            rank_(rank),
            block_(arena + kBlockAt),
            fold_(block_.fold()),
            shares_(fold_, size) {
        }

        void tell(FoldNote note) {
            if (note.part) {
                part(note);
                return;
            }
            note.count = least(note.first + note.count, fold_.lines);
            note.count -= least(note.first, note.count);
            for (uint32_t i = 0; i < block_.head->outputs && note.count != 0; ++i) {
                const FoldHome& home = fold_.homes[i];
                if (home.to == kTileRows) {
                    rows(block_.outputs[i], home, note, note.data[i]);
                } else {
                    lines(block_.outputs[i], home, note, note.data[i]);
                }
            }
        }

    private:
        // n elements from `from` to element `inside` of an output's page.
        __attribute__((noinline)) void put(
            uint32_t from,
            const MapOutput& output,
            uint32_t page,
            uint32_t inside,
            uint32_t n
        ) {
            const uint32_t shift = item_shift(output.type);
            noc_async_write(
                from,
                page_noc(
                    output.address,
                    output.first + page,
                    kPageItems << shift,
                    inside << shift
                ),
                n << shift
            );
        }

        // Lines side by side, or a page each.
        void lines(
            const MapOutput& output,
            const FoldHome& home,
            const FoldNote& note,
            uint32_t from
        ) {
            const uint32_t shift = item_shift(output.type);
            const uint32_t each = home.to == kTileColumns ? kPageItems : 32;
            uint32_t at = note.first * each;
            const uint32_t end = at + note.count * each;
            while (at < end) {
                const uint32_t inside = at & (kPageItems - 1);
                const uint32_t n = least(kPageItems - inside, end - at);
                put(from, output, at >> kPageShift, inside, n);
                from += n << shift;
                at += n;
            }
        }

        // Each line one row of a tile: 16 elements in each of two faces.
        void rows(
            const MapOutput& output,
            const FoldHome& home,
            const FoldNote& note,
            uint32_t from
        ) {
            const uint32_t shift = item_shift(output.type);
            const uint32_t tall = (home.rows + 31) / 32;
            for (uint32_t i = 0; i < note.count; ++i) {
                const uint32_t line = note.first + i, down = line / home.wide;
                const uint32_t matrix = down / home.rows;
                const uint32_t row = down - matrix * home.rows;
                const uint32_t page = (
                    output.first + (matrix * tall + (row >> 5)) * home.wide + line -
                    down * home.wide
                );
                const uint32_t inside = ((row & 16) << 5) + ((row & 15) << 4);
                for (uint32_t half = 0; half < 2; ++half, from += 16 << shift) {
                    put(from, output, page - output.first, inside + half * 256, 16);
                }
            }
        }

        // To each core with a part of the bundle the lines it joins, in the place it
        // keeps for this core.
        void part(const FoldNote& note) {
            const uint32_t fields = fields_of(fold_.op), all = shares_.lines;
            uint32_t from = 0, count = 0;
            shares_.holders(note.first, from, count);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t first = shares_.line(i, count);
                const uint32_t n = shares_.line(i + 1, count) - first;
                if (n == 0) {
                    continue;
                }
                const uint32_t to = (
                    arena_ + kCameAt + shares_.side(from + i, note.first) * kCameBytes +
                    (rank_ - from) * n * fields * kFoldLine
                );
                for (uint32_t field = 0; field < fields; ++field) {
                    noc_async_write(
                        note.data[0] + (field * all + first) * kFoldLine,
                        core_.core_noc(from + i, to + field * n * kFoldLine),
                        n * kFoldLine
                    );
                }
                count_part(from + i);
            }
        }

        // It comes after the lines: both take the same way.
        void count_part(uint32_t to) {
            count(core_, to, cells_, kParts);
        }

        Core& core_;
        const uint32_t arena_, cells_, rank_;
        const Block block_;
        const FoldHead& fold_;
        const FoldShares shares_;
    };

    // Mover B's part of `reduce`.
    template <typename Core>
    __attribute__((noinline)) bool send_folds(
        Core& core,
        uint32_t arena,
        uint32_t cells,
        uint32_t done,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        uint32_t at = 0;
        if (!take(core, done, at)) {  // the block is there before the first note
            return false;
        }
        FoldSender<Core> sender(core, arena, cells, rank, size);
        while (at != kEnd) {
            const FoldNote& note = *reinterpret_cast<const FoldNote*>(at);
            sender.tell(note);
            const uint32_t frees = note.frees;
            if (!NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter))) {
                return false;
            }
            for (uint32_t i = 0; i < frees; ++i) {
                if (!give(core, freed, 1)) {
                    return false;
                }
            }
            if (!take(core, done, at)) {
                return false;
            }
        }
        return core.flushed(km::kFlushAtomics, km::kStWriter);
    }

}  // namespace nn
