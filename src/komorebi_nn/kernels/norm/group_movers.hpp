// The movers' parts of a normalisation of groups. Mover A reads the run's tiles and
// gives each batch to compute as it lands: first to add up, then to make y of. Mover B
// carries the parts between the cores that share a cell, then writes.
#pragma once

#include <stdint.h>

#include "../common/team.hpp"
#include "../common/tokens.hpp"
#include "../contract/cells.hpp"
#include "group_norm.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    template <typename Core>
    class GroupReader {
        // batches under way, a transaction id each; the weight's and the bias' own id
        static constexpr uint32_t kTags = 8, kAffineTag = 9;

    public:
        GroupReader(
            Core& core,
            const GroupNorm& p,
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

        // The weight's and the bias' values for the run's tile columns: all cores read
        // the same page or two, so no more than that, and nothing waits for them but y.
        void begin_affine() {
            const CellGrid& grid = p_.grid;
            const uint32_t begin = grid.column_of(grid.first(run_));
            const uint32_t past = grid.column_of(grid.first(run_ + 1) - 1) + 1;
            uint32_t to = arena_ + p_.at_affine;
            noc_async_read_set_trid(kAffineTag);
            for (uint32_t which = 0; which < 2; ++which) {
                if (!(p_.weighted >> which & 1)) {
                    to += (past - begin) * kAffineBytes;
                    continue;
                }
                const uint32_t address = which == 0 ? p_.weight : p_.bias;
                const uint32_t page = which == 0 ? p_.weight_page : p_.bias_page;
                const uint32_t shift = (
                    item_shift(which == 0 ? p_.weight_type : p_.bias_type)
                );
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
                (!(words_[number % kTags] & kMakes) || flushed(kAffineTag))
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
            const uint32_t bytes = p_.page_bytes();
            const bool twice = next_.flags & kReadTwice;
            uint32_t at = 0;  // among the batches' descriptors
            if (twice) {
                if (!free()) {
                    return;
                }
                const uint32_t place = placed_++ % p_.places;
                next_.data = arena_ + p_.at_tiles + (p_.kept + place * kBatch) * bytes;
                at = p_.kept + place;
                twice_ += pass_ == 0;
            } else {
                const uint32_t from = next_.tile - p_.grid.first(run_);
                next_.data = arena_ + p_.at_tiles + from * bytes;
                at = from;
                kept_ += pass_ == 0;
            }
            GroupBatch* batch = reinterpret_cast<GroupBatch*>(arena_ + p_.at_batches);
            batch += at;
            const bool reads = twice || pass_ == 0;
            if (reads) {
                *batch = next_;
                noc_async_read_set_trid(tag(begun_));
                const uint32_t page = p_.x_page + p_.page_of(next_.tile);
                for (uint32_t i = 0; i < next_.count; ++i) {
                    noc_async_read_one_packet(
                        page_noc(p_.x, page + i * p_.grid.wide, bytes, 0),
                        next_.data + i * bytes,
                        bytes
                    );
                }
                noc_async_read_set_trid(0);
            }
            reads_[begun_ % kTags] = reads;
            words_[begun_ % kTags] = reinterpret_cast<uint32_t>(batch) | pass_;
            ++begun_;
            more_ = batches_.next(next_);
            if (!more_ && pass_ == 0) {
                pass_ = kMakes;
                notes_ = GroupSeat(p_, run_).notes(p_);
                batches_.again();
                more_ = batches_.next(next_);
            }
        }

        Core& core_;
        const GroupNorm& p_;
        const uint32_t arena_, run_, work_, drained_, freed_;
        Batches batches_;
        uint32_t notes_ = 0;  // of the statistics, written before any y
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

    template <typename Core>
    __attribute__((noinline)) bool read_groups(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank
    ) {
        if (block.bytes != sizeof(GroupNorm)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(GroupNorm) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        const GroupNorm& p = *reinterpret_cast<const GroupNorm*>(arena);
        if (!give(core, work, arena)) {
            return false;
        }
        GroupReader<Core> reader(
            core, p, arena, p.grid.run_of(rank), work, drained, freed
        );
        reader.begin_affine();
        return reader.run();
    }

    // The parts of the cells this core shares, to its line and then to the others.
    // `done`: pack's word that this core's own, then its line's, are whole; `came`:
    // those of the line, then of the lines, are here.
    template <typename Core>
    __attribute__((noinline)) bool share_groups(
        Core& core,
        const GroupNorm& p,
        uint32_t arena,
        uint32_t cells,
        uint32_t run,
        uint32_t done,
        uint32_t came
    ) {
        const GroupTeams teams(p, run);
        const uint32_t bytes = p.cell_groups() * sizeof(GroupPart);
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

    // Mover B's part.
    template <typename Core>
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
        if (block.bytes != sizeof(GroupNorm)) {
            return false;
        }
        const GroupNorm p = (
            *reinterpret_cast<const GroupNorm*>(reinterpret_cast<uint32_t>(block.words))
        );
        if (!share_groups(core, p, arena, cells, p.grid.run_of(rank), done, came)) {
            return false;
        }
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

}  // namespace nn

#endif
