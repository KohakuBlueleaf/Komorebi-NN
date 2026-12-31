// Mover A's part of a reduction of tiles: a core's batches of tiles go to compute as
// they land; the part it shares with others comes first, so that the parts travel while
// the units of its own are made.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "../contract/cells.hpp"
#include "tiles.h"

namespace nn {

    template <typename Core>
    class TileReader {
        static constexpr uint32_t kTags = 8;  // transaction ids, from 1 on

    public:
        TileReader(
            Core& core,
            const TileFold& fold,
            uint32_t arena,
            uint32_t cells,
            uint32_t work,
            uint32_t freed,
            uint32_t rank,
            uint32_t size
        ) :
            core_(core),
            fold_(fold),
            arena_(arena),
            cells_(cells),
            work_(work),
            freed_(freed),
            bytes_(kPageItems << item_shift(fold.type)) {
            core.produce(work);
            core.consume(freed);
            depth_ = get_local_cb_interface(work).fifo_num_pages;
            const TileShares shares(fold, size);
            whole_ = shares.whole;
            first_ = rank * whole_;
            turn_ = first_turn(rank, whole_);
            const TileShares::Team team = shares.team(rank);
            if (team.count == 0) {
                open();
                return;
            }
            const uint32_t all = fold.tiles_of(team.unit), member = rank - team.first;
            unit_ = team.unit;
            const uint32_t at = all * member / team.count;
            left_ = all * (member + 1) / team.count - at;
            if (team.count > 1) {
                const bool joins = member + 1 == team.count;
                shared_ = kInParts | (joins ? kJoinsParts : 0);
                member_ = member;
                parts_ = joins ? team.count : 0;
                results_ -= joins;  // its own part stays
                team_unit_ = unit_;
            }
            begin_piece(at);
        }

        bool run() {
            if (left_ != 0) {
                begin_batch();  // before the wait is set up, which takes a while
            }
            if (!give(core_, work_, arena_)) {  // compute begins
                return false;
            }
            const bool done = core_.wait([&] {
                return step();
            });
            noc_async_read_set_trid(0);
            return done;
        }

    private:
        // Whether all is read, added up and written: one wait for all.
        bool step() {
            while (unread(freed_) != 0) {
                cb_pop_front(freed_, 1);
                --results_;
            }
            if (given_ != begun_) {
                if (unread(work_) != depth_ && flushed(tag(given_))) {
                    NN_EVENT(kLanded, given_);
                    push(place_of(given_));
                    ++given_;
                }
            } else if (left_ == 0) {
                return finish();
            }
            if (left_ != 0 && begun_ - given_ < fold_.ahead &&
                // unpack is done with a batch once it has taken the next but one
                begun_ + 3 < fold_.held + given_ - unread(work_) &&
                results_ <= static_cast<int32_t>(kMostMade)) {
                begin_batch();
            }
            return false;
        }

        // After the last batch: the parts, once all are here; then no more.
        bool finish() {
            if (unread(work_) == depth_) {
                return false;
            }
            if (joined_ < parts_ && results_ < static_cast<int32_t>(kMostMade)) {
                invalidate_l1_cache();
                if (joined_ == 0) {
                    if (cell(cells_, kParts) != parts_ - 1) {
                        return false;
                    }
                    set_cell(cells_, kParts, 0);
                    NN_EVENT(kCame, parts_);
                    ++results_;
                }
                give_parts();
            } else if (joined_ >= parts_ && !ended_) {
                push(kEnd);
                ended_ = true;
            }
            return ended_ && results_ == 0;
        }

        // The next batch of parts, pages or tiles of 32 lines.
        void give_parts() {
            const bool pages = fold_.shape == kEach;
            const uint32_t each = pages ? 1 : 32, left = parts_ - joined_;
            const uint32_t tiles = (left + each - 1) / each;
            const uint32_t count = tiles < kTogether ? tiles : kTogether;
            const uint32_t first = joined_;
            joined_ += count * each;
            const uint32_t at = (
                arena_ + kTileBatchesAt +
                (kMostTilePlaces + first / kTogether) * sizeof(TileBatch)
            );
            TileBatch& batch = *reinterpret_cast<TileBatch*>(at);
            batch = {arena_ + kTilePartsAt + first / each * 4096, team_unit_};
            batch.count = count;
            batch.flags = (
                kOfParts | (first == 0 ? kGroupBegins : 0) |
                (joined_ >= parts_ ? kGroupStops | kUnitStops : 0)
            );
            batch.lines = joined_ > parts_ ? parts_ % 32 : 32;  // of the last tile
            if (batch.lines % 4 != 0 || (count != 1 && joined_ > parts_)) {
                batch.short_down = 1 << (count - 1);
            }
            push(at);
        }

        // Which of its `whole` units a core begins with. The tiles of a column of 8, 16
        // .. tiles a row lie in one bank, the next column's in the next: with an even
        // `whole` several cores' first units are at one bank, with 8 those of all.
        static uint32_t first_turn(uint32_t rank, uint32_t whole) {
            uint32_t alike = 1;  // the largest power of 2 in `whole`, the banks at most
            while (alike != NUM_DRAM_BANKS && whole != 0 && whole % (2 * alike) == 0) {
                alike *= 2;
            }
            return rank / (NUM_DRAM_BANKS / alike) % alike;
        }

        // The unit after the one at hand, if there is one.
        void open() {
            if (opened_ != whole_) {
                const uint32_t turn = turn_ + opened_++;
                unit_ = first_ + (turn < whole_ ? turn : turn - whole_);
                left_ = fold_.tiles_of(unit_);
                shared_ = 0;
                begin_piece(0);
            }
        }

        // `left_` tiles of the unit from number `at` on.
        void begin_piece(uint32_t at) {
            ++results_;
            begins_ = kUnitBegins;
            lane_ = at / fold_.tiles;
            begin_group(at - lane_ * fold_.tiles);
        }

        // The unit's group `lane_` from its tile `at` on.
        void begin_group(uint32_t at) {
            const uint32_t group = unit_ * fold_.bundle + lane_;
            const uint32_t outer = group / fold_.inner;
            const uint32_t each = fold_.across * fold_.down, m = at / each;
            at_ = at;
            down_ = (at - m * each) / fold_.across;
            across_ = at - m * each - down_ * fold_.across;
            matrix_ = (
                fold_.x_page + outer * fold_.outer_step +
                (group - outer * fold_.inner) * fold_.inner_step + m * fold_.matrix
            );
            row_ = matrix_ + down_ * fold_.wide;
            begins_ |= kGroupBegins;
        }

        // The next tiles of the group at hand.
        __attribute__((noinline)) void begin_batch() {
            uint32_t count = least(fold_.tiles - at_, kTogether);
            count = least(count, left_);
            const uint32_t data = arena_ + kTilePlacesAt + place_ * kTogether * bytes_;
            TileBatch& batch = *reinterpret_cast<TileBatch*>(place_of(begun_));
            uint8_t down = 0, across = 0;
            noc_async_read_set_trid(tag(begun_));
            for (uint32_t i = 0; i < count; ++i) {
                noc_async_read_one_packet(
                    page_noc(fold_.x, row_ + across_, bytes_, 0),
                    data + i * bytes_,
                    bytes_
                );
                down |= (down_ + 1 == fold_.down) << i;
                if (++across_ == fold_.across) {
                    across |= 1 << i;
                    across_ = 0;
                    row_ += fold_.wide;
                    if (++down_ == fold_.down) {
                        down_ = 0;
                        matrix_ += fold_.matrix;
                        row_ = matrix_;
                    }
                }
            }
            noc_async_read_set_trid(0);  // only then is the id's count whole (ReadRoom)
            at_ += count;
            left_ -= count;
            const bool stops = at_ == fold_.tiles || left_ == 0;
            batch.data = data;
            batch.unit = unit_;
            batch.count = count;
            batch.flags = (
                shared_ | begins_ | (stops ? kGroupStops : 0) |
                (left_ == 0 ? kUnitStops : 0)
            );
            batch.lane = lane_;
            batch.lines = fold_.lines;
            batch.lanes = fold_.lanes;
            batch.short_down = fold_.lines != 32 ? down : 0;
            batch.short_across = fold_.lanes != 32 ? across : 0;
            batch.member = member_;
            NN_EVENT(kBegun, begun_);
            begins_ = 0;
            place_ = place_ + 1 == fold_.held ? 0 : place_ + 1;
            ++begun_;
            if (left_ == 0) {
                open();
            } else if (stops) {
                ++lane_;
                begin_group(0);
            }
        }

        // Batch `number`, whose words have a place of their own among more than the
        // reads and compute can have at hand.
        uint32_t place_of(uint32_t number) const {
            return (
                arena_ + kTileBatchesAt + number % kMostTilePlaces * sizeof(TileBatch)
            );
        }

        // A word to compute, where there is room for it.
        __attribute__((noinline)) void push(uint32_t word) {
            *l1_words(get_write_ptr(work_)) = word;
            invalidate_l1_cache();
            cb_push_back(work_, 1);
        }

        static uint32_t tag(uint32_t number) {
            return 1 + number % kTags;
        }

        static bool flushed(uint32_t id) {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
        }

        Core& core_;
        const TileFold fold_;  // where this CPU reads it at once
        const uint32_t arena_, cells_, work_, freed_, bytes_;
        uint32_t depth_;
        uint32_t first_, whole_;               // units of its own: which, how many,
        uint32_t turn_, opened_ = 0;           // the one it begins with, those begun
        uint32_t unit_ = 0, left_ = 0;         // the one at hand, and its tiles to read
        uint32_t lane_ = 0, at_ = 0;           // the group of it, and the tile of that:
        uint32_t across_ = 0, down_ = 0;       // its column and row in a matrix,
        uint32_t row_ = 0, matrix_ = 0;        // the pages these begin with
        uint32_t place_ = 0;                   // of the next batch's tiles
        uint32_t team_unit_ = 0, member_ = 0;  // of the shared unit
        uint32_t parts_ = 0, joined_ = 0;      // that this core adds up
        uint32_t begun_ = 0, given_ = 0;       // batches
        int32_t results_ = 0;                  // begun, not yet written
        uint8_t shared_ = 0, begins_ = 0;      // flags of the unit, of the next batch
        bool ended_ = false;
    };

    template <typename Core>
    __attribute__((noinline)) bool read_tiles(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t cells,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        if (block.bytes != sizeof(TileFold)) {
            return false;
        }
        copy_block(block.words, sizeof(TileFold), arena);
        const TileFold& fold = *reinterpret_cast<const TileFold*>(arena);
        return (
            TileReader<Core>(core, fold, arena, cells, work, freed, rank, size).run()
        );
    }

}  // namespace nn
