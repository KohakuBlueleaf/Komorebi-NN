// The movers' parts of a normalisation of groups and of its gradients. Mover A reads
// the run's tiles and gives each batch to compute as it lands: first to add up, then to
// make the result of. Mover B carries the parts between the cores that share a cell,
// writes, and sees to the sums by column of a weight's and a bias' gradients.
#pragma once

#include <stdint.h>

#include <type_traits>

#include "../common/team.hpp"
#include "../common/tokens.hpp"
#include "../contract/cells.hpp"
#include "group_grad.h"
#include "group_norm.h"
#include "read.hpp"
#include "sums.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Notes that mover B gets before those of the result.
    inline uint32_t notes_before(const GroupNorm& p, uint32_t run) {
        return GroupSeat(p, run).notes(p);
    }

    inline uint32_t notes_before(const GroupGrad&, uint32_t) {
        return 0;
    }

    template <typename Core, typename Block>
    class GroupReader {
        // batches under way, a transaction id each; the values a column have their own
        static constexpr uint32_t kTags = 8, kValuesTag = 9;

    public:
        GroupReader(
            Core& core,
            const Block& p,
            uint32_t arena,
            uint32_t run,
            uint32_t work,
            uint32_t drained,
            uint32_t freed
        ) :
            core_(core),
            p_(p),
            arena_(arena),
            run_(run),
            work_(work),
            drained_(drained),
            freed_(freed),
            batches_(p, run) {
            core.produce(work);
            core.consume(drained);
            core.consume(freed);
            depth_ = get_local_cb_interface(work).fifo_num_pages;
            more_ = batches_.next(next_);
        }

        // The few values a column or a group: `begin()` starts their reads. Of a
        // normalisation nothing waits for them but y.
        template <typename Begin>
        void begin_values(Begin begin) {
            noc_async_read_set_trid(kValuesTag);
            begin();
            noc_async_read_set_trid(0);
        }

        bool run() {
            return core_.wait([&] {
                return step();
            }) &&
                give(core_, work_, kEnd) && core_.wait([&] {
                    collect();
                    return written_ == notes_ + kept_ + twice_;
                });
        }

    private:
        // Whether all batches are given.
        bool step() {
            collect();
            if (given_ != begun_ && unread(work_) < depth_ && landed(given_)) {
                (void)give(core_, work_, words_[given_ % kTags]);
                ++given_;
            }
            if (more_ && begun_ - given_ < kTags) {
                begin();
            }
            return !more_ && given_ == begun_;
        }

        void collect() {
            uint32_t word = 0;
            while (unread(drained_) != 0) {
                (void)take(core_, drained_, word);
                ++added_;
            }
            while (unread(freed_) != 0) {
                (void)take(core_, freed_, word);
                ++written_;
            }
        }

        bool landed(uint32_t number) const {
            const auto flushed = [](uint32_t id) {
                return ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
            };
            return (
                (!reads_[number % kTags] || flushed(tag(number))) &&
                (
                    (p_.tensors == 1 && !(words_[number % kTags] & kMakes)) ||
                    flushed(kValuesTag)
                )
            );
        }

        static uint32_t tag(uint32_t number) {
            return 1 + number % kTags;
        }

        // Whether the place of the next batch that is read twice is free: the batch
        // that had it is added up, or its y written.
        bool free() const {
            if (placed_ < p_.places) {
                return true;
            }
            const uint32_t before = placed_ - p_.places;
            return (
                pass_ == 0 || before < twice_
                    ? added_ > before
                    : written_ > notes_ + kept_ + before - twice_
            );
        }

        void begin() {
            const uint32_t bytes = p_.page_bytes(), set = p_.set_bytes();
            const bool twice = next_.flags & kReadTwice;
            uint32_t at = 0;  // among the batches' descriptors
            if (twice) {
                if (!free()) {
                    return;
                }
                const uint32_t place = placed_++ % p_.places;
                next_.data = arena_ + p_.at_tiles + (p_.kept + place * p_.batch) * set;
                at = p_.kept + place;
                twice_ += pass_ == 0;
            } else {
                const uint32_t from = next_.tile - p_.grid.first(run_);
                next_.data = arena_ + p_.at_tiles + from * set;
                at = from;
                kept_ += pass_ == 0;
            }
            GroupBatch* batch = reinterpret_cast<GroupBatch*>(arena_ + p_.at_batches);
            batch += at;
            const bool reads = twice || pass_ == 0;
            if (reads) {
                *batch = next_;
                noc_async_read_set_trid(tag(begun_));
                const uint32_t page = p_.page_of(next_.tile);
                uint32_t to = next_.data;
                for (uint32_t t = 0; t < p_.tensors; ++t) {
                    const uint32_t from = t == 0 ? p_.x : p_.g;
                    const uint32_t first = page + (t == 0 ? p_.x_page : p_.g_page);
                    for (uint32_t i = 0; i < next_.count; ++i, to += bytes) {
                        noc_async_read_one_packet(
                            page_noc(from, first + i * p_.grid.wide, bytes, 0),
                            to,
                            bytes
                        );
                    }
                }
                noc_async_read_set_trid(0);
            }
            reads_[begun_ % kTags] = reads;
            words_[begun_ % kTags] = reinterpret_cast<uint32_t>(batch) | pass_;
            ++begun_;
            more_ = batches_.next(next_);
            if (!more_ && pass_ == 0) {
                pass_ = kMakes;
                notes_ = notes_before(p_, run_);
                batches_.again();
                more_ = batches_.next(next_);
            }
        }

        Core& core_;
        const Block& p_;
        const uint32_t arena_, run_, work_, drained_, freed_;
        Batches batches_;
        uint32_t notes_ = 0;  // of the statistics, written before any result
        GroupBatch next_;
        bool more_;
        uint32_t depth_, pass_ = 0;
        uint32_t words_[kTags];
        bool reads_[kTags];
        uint32_t begun_ = 0, given_ = 0;  // batches, of both passes
        uint32_t kept_ = 0, twice_ = 0;   // of the run
        uint32_t placed_ = 0;             // reads of those read twice
        uint32_t added_ = 0, written_ = 0;
    };

    // Starts the reads of a weight or a bias for the run's tile columns: all cores read
    // the same page or two, so no more than that.
    inline void read_columns(
        const CellGrid& grid,
        uint32_t run,
        uint32_t address,
        uint32_t page,
        uint8_t type,
        uint32_t to
    ) {
        const uint32_t begin = grid.column_of(grid.first(run));
        const uint32_t past = grid.column_of(grid.first(run + 1) - 1) + 1;
        const uint32_t shift = item_shift(type);
        for (uint32_t i = begin; i < past; ++i, to += kAffineBytes) {
            const uint32_t first = i % grid.wide * 32;
            noc_async_read_one_packet(
                page_noc(
                    address,
                    page + first / kPageItems,
                    kPageItems << shift,
                    first % kPageItems << shift
                ),
                to,
                32 << shift
            );
        }
    }

    // What the run needs besides tiles.
    inline void read_values_of(const GroupNorm& p, uint32_t arena, uint32_t run) {
        const CellGrid& grid = p.grid;
        const uint32_t columns = (
            grid.column_of(grid.first(run + 1) - 1) + 1 -
            grid.column_of(grid.first(run))
        );
        const uint32_t to = arena + p.at_affine;
        if (p.weighted & 1) {
            read_columns(grid, run, p.weight, p.weight_page, p.weight_type, to);
        }
        if (p.weighted & 2) {
            const uint32_t after = to + columns * kAffineBytes;
            read_columns(grid, run, p.bias, p.bias_page, p.bias_type, after);
        }
    }

    inline void read_values_of(const GroupGrad& p, uint32_t arena, uint32_t run) {
        const GroupSeat here(p, run);
        for (uint32_t cell = here.first_cell; cell <= here.last_cell; ++cell) {
            const uint32_t k = cell - cell / p.grid.cells() * p.grid.cells();
            for (uint32_t which = 0; which < 2; ++which) {
                read_values(
                    which == 0 ? p.mean : p.rstd,
                    p.stat_first(cell, which),
                    p.groups_of(k).count,
                    arena + p.stat_place(cell - here.first_cell, which)
                );
            }
        }
        if (p.weighted) {
            const uint32_t to = arena + p.at_affine;
            read_columns(p.grid, run, p.weight, p.weight_page, p.weight_type, to);
        }
    }

    template <typename Block, typename Core>
    __attribute__((noinline)) bool read_groups(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank
    ) {
        if (block.bytes != sizeof(Block)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(Block) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        const Block& p = *reinterpret_cast<const Block*>(arena);
        if (!give(core, work, arena)) {
            return false;
        }
        const uint32_t run = p.grid.run_of(rank);
        GroupReader<Core, Block> reader(core, p, arena, run, work, drained, freed);
        reader.begin_values([&] {
            read_values_of(p, arena, run);
        });
        return reader.run();
    }

    // The parts of the cells this core shares, to its line and then to the others.
    // `done`: pack's word that this core's own, then its line's, are whole; `came`:
    // those of the line, then of the lines, are here.
    template <typename Core>
    __attribute__((noinline)) bool share_groups(
        Core& core,
        const GroupWork& p,
        uint32_t arena,
        uint32_t cells,
        uint32_t run,
        uint32_t done,
        uint32_t came
    ) {
        const GroupTeams teams(p, run);
        const uint32_t bytes = p.share;
        uint32_t word = 0;
        const auto parts = [&](uint32_t side) {
            const uint32_t from = teams.here.cell(side) - teams.here.first_cell;
            return arena + p.at_parts + from * bytes;
        };
        // This core's parts of a cell to run `to`, which has it as its first cell or as
        // its last, to sender `sender`'s place there.
        const auto send = [&](
            uint32_t side, uint32_t to, uint32_t which, uint32_t sender, uint32_t from
        ) {
            const uint32_t cell = teams.here.cell(side);
            const uint32_t its = p.grid.cell_of(p.grid.first(to)) == cell ? 0 : 1;
            send_part(
                core,
                p.grid.core_of(to),
                parts(side),
                arena + p.at_came + (its * p.senders + from + sender) * bytes,
                bytes,
                cell_at(cells, which + its),
                sender
            );
        };
        for (uint32_t side = 0; side < 2; ++side) {
            const auto& [team, seat, shared] = teams.sides[side];
            if (!shared) {
                continue;
            }
            if (!take(core, done, word)) {
                return false;
            }
            for (uint32_t i = 1, j = seat.place; i < seat.length; ++i) {
                j = j + 1 == seat.length ? 0 : j + 1;
                send(side, team.begin_of(seat.line) + j, kTeamsAcross, seat.place, 0);
            }
        }
        if (!core.flushed(km::kFlushSent, km::kStWriter)) {
            return false;
        }
        for (uint32_t side = 0; side < 2; ++side) {
            const auto& [team, seat, shared] = teams.sides[side];
            if (!shared) {
                continue;
            }
            const uint32_t across = cell_at(cells, kTeamsAcross + side);
            if (
                !hear_all(core, across, seat.length, seat.place) ||
                !give(core, came, 1) || !take(core, done, word)
            ) {
                return false;
            }
            // the last line is longer: some of a line tell two of its cores
            const uint32_t from = p.senders - seat.lines;
            for (uint32_t i = 1, j = seat.line; i < seat.lines; ++i) {
                j = j + 1 == seat.lines ? 0 : j + 1;
                if (seat.place >= team.across) {
                    break;
                }
                const uint32_t length = team.length_of(j);
                for (uint32_t k = seat.place; k < length; k += team.across) {
                    send(side, team.begin_of(j) + k, kTeamsDown, seat.line, from);
                }
            }
        }
        if (!core.flushed(km::kFlushSent, km::kStWriter)) {
            return false;
        }
        for (uint32_t side = 0; side < 2; ++side) {
            const auto& [team, seat, shared] = teams.sides[side];
            if (!shared || seat.lines == 1) {
                continue;
            }
            const uint32_t down = cell_at(cells, kTeamsDown + side);
            if (!hear_all(core, down, seat.lines, seat.line) || !give(core, came, 1)) {
                return false;
            }
        }
        return core.flushed(km::kFlushAtomics, km::kStWriter);
    }

    // Writes what pack names, until its last word.
    template <typename Core>
    inline bool write_notes(Core& core, uint32_t done, uint32_t freed) {
        for (;;) {
            uint32_t at = 0;
            if (!take(core, done, at)) {
                return false;
            }
            if (at == kEnd) {
                return true;
            }
            const GroupNote& note = *reinterpret_cast<const GroupNote*>(at);
            for (uint32_t i = 0; i < note.count; ++i) {
                noc_async_write(
                    note.data + i * note.bytes,
                    page_noc(
                        note.address, note.page + i * note.step, note.bytes, note.offset
                    ),
                    note.part
                );
            }
            if (!core.flushed(km::kFlushSent, km::kStWriter) || !give(core, freed, 1)) {
                return false;
            }
        }
    }

    // Mover B's part.
    template <typename Block, typename Core>
    __attribute__((noinline)) bool write_groups(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t cells,
        uint32_t rank,
        uint32_t done,
        uint32_t freed,
        uint32_t came
    ) {
        if (block.bytes != sizeof(Block)) {
            return false;
        }
        const Block p = (
            *reinterpret_cast<const Block*>(reinterpret_cast<uint32_t>(block.words))
        );
        if (
            !share_groups(core, p, arena, cells, p.grid.run_of(rank), done, came) ||
            !write_notes(core, done, freed)
        ) {
            return false;
        }
        if constexpr (std::is_same_v<Block, GroupGrad>) {
            return (
                p.sums.cores == 0 || share_sums(core, p.sums, arena, cells, done, came)
            );
        }
        return true;
    }

}  // namespace nn

#endif
