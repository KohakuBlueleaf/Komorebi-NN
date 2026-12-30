// The movers' parts of a normalisation of groups and of its gradients. Mover A is the
// core's scheduler; mover B writes, and at the end sees to the sums by column of a
// weight's and a bias' gradients.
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

    // Where a piece of a result goes to DRAM.
    inline void write_note(const GroupNote& note) {
        for (uint32_t i = 0; i < note.count; ++i) {
            noc_async_write(
                note.data + i * note.bytes,
                page_noc(
                    note.address, note.page + i * note.step, note.bytes, note.offset
                ),
                note.part
            );
        }
    }

    // Notes that mover B gets before those of the result.
    inline uint32_t notes_before(const GroupNorm& p, const GroupSeat& here) {
        return here.notes(p);
    }

    inline uint32_t notes_before(const GroupGrad&, const GroupSeat&) {
        return 0;
    }

    // Starts the reads of a weight or a bias for a turn's tile columns: all cores read
    // the same page or two, so no more than that.
    inline void read_columns(
        const GroupSeat& here,
        uint32_t address,
        uint32_t page,
        uint8_t type,
        uint32_t to,
        ReadRoom& reads
    ) {
        const uint32_t shift = item_shift(type);
        for (uint32_t i = here.begins; i <= here.ends; ++i) {
            reads.take(1);
            const uint32_t first = i % here.grid.wide * 32;
            noc_async_read_one_packet(
                page_noc(
                    address,
                    page + first / kPageItems,
                    kPageItems << shift,
                    first % kPageItems << shift
                ),
                to + here.place(i) * kAffineBytes,
                32 << shift
            );
        }
    }

    // What a turn needs besides tiles: of many small images up to four hundred reads.
    inline void read_values_of(
        const GroupNorm& p, uint32_t arena, const GroupSeat& here, ReadRoom& reads
    ) {
        const uint32_t to = arena + p.at_affine;
        if (p.weighted & 1) {
            read_columns(here, p.weight, p.weight_page, p.weight_type, to, reads);
        }
        if (p.weighted & 2) {
            const uint32_t after = to + p.columns * kAffineBytes;
            read_columns(here, p.bias, p.bias_page, p.bias_type, after, reads);
        }
    }

    inline void read_values_of(
        const GroupGrad& p, uint32_t arena, const GroupSeat& here, ReadRoom& reads
    ) {
        for (uint32_t cell = here.first_cell; cell <= here.last_cell; ++cell) {
            const uint32_t k = cell - cell / p.grid.cells() * p.grid.cells();
            const uint32_t groups = p.groups_of(k).count;
            for (uint32_t which = 0; which < 2; ++which) {
                reads.take(groups / kPageItems + 2);  // the pages it may lie in
                read_values(
                    which == 0 ? p.mean : p.rstd,
                    p.stat_first(cell, which),
                    groups,
                    arena + p.stat_place(here.held(cell), which)
                );
            }
        }
        if (p.weighted) {
            const uint32_t to = arena + p.at_affine;
            read_columns(here, p.weight, p.weight_page, p.weight_type, to, reads);
        }
    }

    // The core's scheduler: reads its tiles, sends and hears the parts of the cells it
    // shares, and tells compute what is here to be done: to add up a batch, to join
    // parts, to make a result. Nothing of a turn waits for another turn's.
    template <typename Core, typename Block>
    class GroupReader {
        // batches under way, a transaction id each, 8 reads at most; the values a
        // column have their own
        static constexpr uint32_t kTags = 8, kValuesTag = 9;

        enum State : uint8_t { kAdding, kSent, kLine, kSentOn, kWhole, kMaking };

    public:
        GroupReader(
            Core& core,
            const Block& p,
            uint32_t arena,
            uint32_t cells,
            uint32_t run,
            uint32_t work,
            uint32_t drained,
            uint32_t freed
        ) :
            core_(core),
            p_(p),
            arena_(arena),
            cells_(cells),
            run_(run),
            work_(work),
            drained_(drained),
            freed_(freed),
            teams_(reinterpret_cast<GroupTeams*>(arena + p.at_teams)),
            reads_from_(p, teams_[0].here, 0),
            makes_from_(p, teams_[0].here, 0) {
            core.produce(work);
            core.consume(drained);
            core.consume(freed);
            depth_ = get_local_cb_interface(work).fifo_num_pages;
            begin_turn();
            makes_from_ = Batches(p, teams_[0].here, 0);
        }

        bool run() {
            return NN_TIMED(kReads, core_.wait([&] {
                return step();
            })) &&
                give(core_, work_, kEnd) && NN_TIMED(kToken, core_.wait([&] {
                    collect();
                    return written_ == notes_ + made_;
                })) &&
                core_.flushed(km::kFlushSent, km::kStReader) &&
                core_.flushed(km::kFlushAtomics, km::kStReader);
        }

    private:
        // The core's part of the next turn: worked out, then its few values a column or
        // a group begun; of a normalisation nothing waits for them but a whole turn.
        void begin_turn() {
            const uint32_t t = reading_;
            const GroupSeat* const before = t == 0 ? nullptr : &teams_[t - 1].here;
            teams_[t] = GroupTeams(p_, t, run_, before);
            invalidate_l1_cache();
            reads_from_ = Batches(p_, teams_[t].here, t);
            place_ = reads_from_.place();
            more_ = reads_from_.next(next_);
            noc_async_read_set_trid(kValuesTag);
            read_values_of(p_, arena_, teams_[t].here, values_);
            noc_async_read_set_trid(0);
        }

        // Whether all is given to compute.
        bool step() {
            collect();
            for (uint32_t t = 0; t < p_.turns; ++t) {
                exchange(t);
            }
            make();
            if (given_ != begun_ && room() && landed(given_)) {
                NN_EVENT(kLanded, given_);
                (void)give(core_, work_, words_[given_ % kTags]);
                ++given_;
            }
            if (more_ && begun_ - given_ < p_.ahead) {
                begin();
            }
            return making_ == p_.turns && given_ == begun_;
        }

        bool room() const {
            return unread(work_) < depth_;
        }

        void collect() {
            uint32_t word = 0;
            while (unread(drained_) != 0) {
                (void)take(core_, drained_, word);
                if (word >= kPlaceWords) {  // a part of the result that is this mover's
                    write_note(*reinterpret_cast<const GroupNote*>(word));
                    ++written_;
                } else if (word == kAddedTwice) {
                    ++added_;
                } else {
                    const uint32_t t = word % 16;
                    if (word >= kTurnLine) {
                        send(t, 1);
                    } else {
                        send(t, 0);
                    }
                }
            }
            while (unread(freed_) != 0) {
                cb_pop_front(freed_, 1);
                ++written_;
            }
        }

        // A turn goes on when what it waits for is here.
        void exchange(uint32_t t) {
            State& state = states_[t];
            if (state == kSent && room() && heard(t, 0)) {
                (void)give(core_, work_, kTurnLine + t);
                state = kLine;
            } else if (state == kSentOn && heard(t, 1)) {
                state = kWhole;
            }
            // what makes y's factors reads the weight and the bias
            if (state == kWhole && room() && flushed(kValuesTag)) {
                notes_ += notes_before(p_, teams_[t].here);
                (void)give(core_, work_, kTurnWhole + t);
                state = kMaking;
            }
        }

        uint32_t cell(uint32_t t, uint32_t hop, uint32_t side) const {
            return cell_at(cells_, kTeams + 4 * t + 2 * hop + side);
        }

        // Whether all parts of a hop are here; then their cells are cleared.
        bool heard(uint32_t t, uint32_t hop) {
            const GroupTeams& teams = teams_[t];
            const auto each = [&](auto one) {
                for (uint32_t side = 0; side < 2; ++side) {
                    const auto& [team, seat, shared] = teams.sides[side];
                    if (shared && (hop == 0 || seat.lines != 1)) {
                        one(
                            cell(t, hop, side),
                            hop == 0 ? seat.length : seat.lines,
                            hop == 0 ? seat.place : seat.line
                        );
                    }
                }
            };
            bool all = true;
            each([&](uint32_t at, uint32_t senders, uint32_t self) {
                all = all && heard_all(at, senders, self);
            });
            if (all) {
                each([&](uint32_t at, uint32_t, uint32_t) {
                    *l1_words(at) = 0;
                });
            }
            return all;
        }

        // The core's parts of a turn's cells to its line (hop 0), or its line's to the
        // other lines.
        __attribute__((noinline)) void send(uint32_t t, uint32_t hop) {
            const GroupTeams& teams = teams_[t];
            const CellGrid& grid = teams.here.grid;
            // the gradients' parts are dx's alone
            const bool heeded = p_.makes() || std::is_same_v<Block, GroupNorm>;
            if (teams.hops() <= hop || !heeded) {
                states_[t] = kWhole;
                return;
            }
            // the parts, or the words that they are there; to run `to`, which has the
            // cell as its first or as its last, for sender `sender`'s place there
            bool sent = false;
            const auto tell = [&](
                uint32_t side, uint32_t to, uint32_t sender, uint32_t from
            ) {
                const uint32_t which = teams.here.cell(side);
                // only the team's first may begin in the cell before
                const uint32_t its = (
                    to == teams.sides[side].team.first &&
                    grid.first(to) < grid.band_of(which).first
                );
                if (sent) {
                    tell_part(core_, grid.core_of(to), cell(t, hop, its), sender);
                    return;
                }
                const uint32_t place = (
                    arena_ + p_.came(t, its) + (from + sender) * p_.share
                );
                noc_async_write(
                    arena_ + p_.at_parts + teams.here.held(which) * p_.share,
                    core_.core_noc(grid.core_of(to), place),
                    p_.share
                );
            };
            const auto each = [&]() __attribute__((noinline)) {
                for (uint32_t side = 0; side < 2; ++side) {
                    const auto& [team, seat, shared] = teams.sides[side];
                    if (!shared) {
                        continue;
                    }
                    if (hop == 0) {
                        for (uint32_t i = 1, j = seat.place; i < seat.length; ++i) {
                            j = j + 1 == seat.length ? 0 : j + 1;
                            tell(side, team.begin_of(seat.line) + j, seat.place, 0);
                        }
                        continue;
                    }
                    // the last line is longer: some of a line tell two of its cores
                    const uint32_t from = p_.senders - seat.lines;
                    for (uint32_t i = 1, j = seat.line; i < seat.lines; ++i) {
                        j = j + 1 == seat.lines ? 0 : j + 1;
                        if (seat.place >= team.across) {
                            break;
                        }
                        const uint32_t length = team.length_of(j);
                        for (uint32_t k = seat.place; k < length; k += team.across) {
                            tell(side, team.begin_of(j) + k, seat.line, from);
                        }
                    }
                }
            };
            each();
            // compute, too, writes over what is sent once the others' parts are here
            (void)wake_when_sent(core_, km::kStReader, [&] {
                sent = true;
                each();
            });
            states_[t] = hop == 0 ? kSent : kSentOn;
        }

        static bool flushed(uint32_t id) {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
        }

        // A normalisation's sums need no values; its results come after a whole turn.
        bool landed(uint32_t number) const {
            return flushed(tag(number)) && (p_.tensors == 1 || flushed(kValuesTag));
        }

        static uint32_t tag(uint32_t number) {
            return 1 + number % kTags;
        }

        // Whether the place of the next batch that is read twice is free: the batch
        // that had it is added up, or its result written.
        bool free() const {
            if (placed_ < p_.places) {
                return true;
            }
            const uint32_t before = placed_ - p_.places;
            return (
                before < twice_
                    ? added_ > before
                    : written_ > notes_ + made_kept_ + before - twice_
            );
        }

        GroupBatch* described(uint32_t at) const {
            return reinterpret_cast<GroupBatch*>(arena_ + p_.at_batches) + at;
        }

        // Reads a batch of a tensor's tiles, or of both, for `word`; false: later.
        bool read(GroupBatch& batch, uint32_t place, uint32_t word) {
            const uint32_t bytes = p_.page_bytes(), set = p_.set_bytes();
            uint32_t at = place;  // among the batches' descriptors
            if (batch.flags & kReadTwice) {
                if (!free()) {
                    return false;
                }
                const uint32_t which = placed_++ % p_.places;
                batch.data = arena_ + p_.at_tiles + (p_.kept + which * p_.batch) * set;
                at = p_.kept + which;
                twice_ += word == 0;
            } else {
                batch.data = arena_ + p_.at_tiles + place * set;
            }
            *described(at) = batch;
            noc_async_read_set_trid(tag(begun_));
            const uint32_t page = batch.page;
            uint32_t to = batch.data;
            for (uint32_t t = 0; t < p_.tensors; ++t) {
                const uint32_t from = t == 0 ? p_.x : p_.g;
                const uint32_t first = page + (t == 0 ? p_.x_page : p_.g_page);
                for (uint32_t i = 0; i < batch.count; ++i, to += bytes) {
                    noc_async_read_one_packet(
                        page_noc(from, first + i * p_.grid.wide, bytes, 0), to, bytes
                    );
                }
            }
            noc_async_read_set_trid(0);
            words_[begun_ % kTags] = reinterpret_cast<uint32_t>(described(at)) | word;
            ++begun_;
            return true;
        }

        // Where a core is about to read a piece of its inputs.
        void begin() {
            NN_EVENT(kBegun, begun_);
            if (!read(next_, place_, 0)) {
                return;
            }
            place_ = reads_from_.place();
            more_ = reads_from_.next(next_);
            if (!more_ && reading_ + 1 < p_.turns) {
                ++reading_;
                begin_turn();
            }
        }

        // The next batch of a turn whose statistics are here goes to compute again.
        void make() {
            if (making_ == p_.turns || states_[making_] != kMaking) {
                return;
            }
            if (!p_.makes()) {
                ++making_;
                return;
            }
            if (!has_make_) {
                make_place_ = makes_from_.place();
                has_make_ = makes_from_.next(make_);
            }
            if (make_.flags & kReadTwice) {
                if (begun_ - given_ == p_.ahead || !read(make_, make_place_, kMakes)) {
                    return;
                }
            } else {
                if (!room()) {
                    return;
                }
                // with nothing left to read this mover writes 3 of 8
                const bool helps = (
                    p_.helps && !more_ && given_ == begun_ &&
                    (0x52 >> (made_ & 7) & 1) != 0
                );
                (void)give(
                    core_,
                    work_,
                    reinterpret_cast<uint32_t>(described(make_place_)) | kMakes |
                        (helps ? kHelped : 0)
                );
                ++made_kept_;
            }
            ++made_;
            has_make_ = false;
            if ((make_.flags & kTurnEnds) && ++making_ < p_.turns) {
                makes_from_ = Batches(p_, teams_[making_].here, making_);
            }
        }

        Core& core_;
        const Block& p_;
        const uint32_t arena_, cells_, run_, work_, drained_, freed_;
        GroupTeams* const teams_;  // of each turn
        Batches reads_from_, makes_from_;
        GroupBatch next_, make_;
        bool more_, has_make_ = false;
        State states_[kMostTurns] = {kAdding, kAdding, kAdding, kAdding};
        uint32_t depth_;
        uint32_t reading_ = 0, making_ = 0;    // turns
        uint32_t place_ = 0, make_place_ = 0;  // of the next batches
        uint32_t words_[kTags];
        ReadRoom values_{kValuesTag};
        uint32_t begun_ = 0, given_ = 0;     // batches that are read
        uint32_t notes_ = 0;                 // of the statistics
        uint32_t made_ = 0, made_kept_ = 0;  // batches given to make a result of
        uint32_t twice_ = 0, placed_ = 0;    // batches read twice, reads of them
        uint32_t added_ = 0, written_ = 0;
    };

    template <typename Block, typename Core>
    __attribute__((noinline)) bool read_groups(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t cells,
        uint32_t work,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank
    ) {
        NN_PART();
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
        GroupReader<Core, Block> reader(
            core, p, arena, cells, run, work, drained, freed
        );
        return reader.run();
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
            write_note(note);
            NN_EVENT(kWritten, note.page);
            if (
                !NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter)) ||
                !give(core, freed, 1)
            ) {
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
        uint32_t done,
        uint32_t freed,
        uint32_t came
    ) {
        NN_PART();
        if (block.bytes != sizeof(Block)) {
            return false;
        }
        if (!write_notes(core, done, freed)) {
            return false;
        }
        if constexpr (std::is_same_v<Block, GroupGrad>) {
            const Sums sums = (
                reinterpret_cast<const Block*>(reinterpret_cast<uint32_t>(block.words))
                    ->sums
            );
            return sums.cores == 0 || share_sums(core, sums, arena, cells, done, came);
        }
        return true;
    }

}  // namespace nn

#endif
