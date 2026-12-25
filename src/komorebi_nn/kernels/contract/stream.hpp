// An operand's way into the cores. A group of cores holds the same chunks: a caster on
// one or both NoCs reads their parts, or takes them from the cores that make them in
// turns, and sends them to all.
#pragma once

#include <stdint.h>

#include "../common/watch.hpp"
#include "cells.hpp"
#include "pages.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // The word of a part that is with its caster, and not yet cast.
    constexpr uint32_t kHanded = 1u << 31;

    struct Route {
        Group group;
        uint32_t grid_x;
        const uint8_t* panels;  // first columns of the runs one multicast covers
        uint32_t slots, count;  // address of slot 0, and how many
        uint32_t bytes;         // of a chunk at most
        uint32_t parts;         // of a chunk
        uint32_t part_bytes;    // of one at most
        uint32_t stage;         // where hand 0 makes parts to pass on; hand 1 behind it
        uint32_t stages;        // of a hand; 0: the caster makes all, in their places
        uint32_t lanes;         // casters: one for every so many-th part, on its mover
        uint32_t hands;         // movers of a core that make parts, the lanes' first
        uint32_t noc;           // of lane 0; lane 1's is the other
        uint32_t cells;

        // Parts a maker has under way at most, whatever the plan says: a Fill keeps so
        // many apart, by their ids.
        uint32_t most() const {
            return stages != 0 && stages < kMostSlots ? stages : kMostSlots;
        }

        // Parts in L1 at a time.
        uint32_t places() const {
            return count * parts;
        }

        uint32_t place(uint32_t part) const {
            return part % places();
        }

        // The cores that make parts of a lane, in turns.
        uint32_t makers() const {
            return stages == 0 ? 1 : group.count();
        }

        uint32_t caster(uint32_t lane) const {
            return group.caster(noc ^ lane, grid_x);
        }

        uint32_t maker(uint32_t part) const {
            return (
                stages == 0
                    ? caster(part % lanes)
                    : group.core(part / hands % group.count(), grid_x)
            );
        }

        // The word of a maker where the cores count `part`'s place freed.
        uint32_t free_at(uint32_t part) const {
            const uint32_t hand = part % hands;
            return cell_at(cells, kFree) + (hand * kMostPlaces + place(part)) * 4;
        }
    };

    // The way of chunks in one part each, down a strip of a grid column.
    inline Route whole_chunks(
        const Strip& strip,
        uint32_t x,
        uint32_t grid_x,
        uint32_t slots,
        uint32_t count,
        uint32_t bytes,
        uint32_t stage,
        uint32_t stages,
        uint32_t lanes,
        uint32_t cells
    ) {
        const Group group{x, strip.first, 0, 1, 1, strip.count};
        return {
            group,
            grid_x,
            nullptr,
            slots,
            count,
            bytes,
            1,
            bytes,
            stage,
            strip.count > 1 ? stages : 0,
            lanes,
            lanes,
            1,
            cells
        };
    }

    // Hands arrived parts to compute, and used places back to the makers.
    template <typename Core>
    class Receiver {
    public:
        Receiver(Core& core, const Route& route, uint32_t total, uint32_t tokens) :
            core_(core), route_(route), total_(total), tokens_(tokens) {
            core.produce(tokens);
            room_ = get_local_cb_interface(tokens).fifo_num_pages;
            for (uint32_t lane = 0; lane < route.lanes; ++lane) {
                casters_[lane] = core.core_noc(route.caster(lane), 0);
            }
        }

        bool done() const {
            return freed_ == total_;
        }

        bool step() {
            invalidate_l1_cache();
            return arrive() | release();
        }

        // After done(): no message to this core is under way.
        void clear() {
            for (uint32_t place = 0; place < route_.places(); ++place) {
                set_cell(route_.cells, kValid + place, 0);
            }
            set_cell(route_.cells, kUsed, 0);
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return (
                done()
                    ? watch::kDone
                    : next_ == total_ || unread(tokens_) == room_
                        ? watch::kCompute
                        : watch::kArrival
            );
        }
#endif

    private:
        bool arrive() {
            if (
                next_ == total_ || unread(tokens_) == room_ ||
                cell(route_.cells, kValid + route_.place(next_)) != next_ + 1
            ) {
                return false;
            }
            cb_push_back(tokens_, 1);
            NN_EVENT(kCame, next_);
            ++next_;
            return true;
        }

        // Tells the maker of a place's next part that this core has freed it.
        bool release() {
            const uint32_t used = next_ - unread(tokens_);
            if (freed_ == used) {
                return false;
            }
            for (; freed_ != used; ++freed_) {
                const uint32_t later = freed_ + route_.places();
                if (later >= total_) {
                    continue;
                }
                const uint32_t word = route_.free_at(later);
                if (route_.group.count() == 1) {
                    *l1_words(word) = 1;
                } else if (route_.stages == 0) {
                    noc_semaphore_inc(casters_[later % route_.lanes] + word, 1);
                } else {
                    count_at(core_, route_.maker(later), word);
                }
            }
            set_cell(route_.cells, kUsed, freed_);
            return true;
        }

        Core& core_;
        const Route& route_;
        const uint32_t total_, tokens_;
        uint32_t room_;
        uint32_t next_ = 0, freed_ = 0;  // parts arrived, used by compute
        uint64_t casters_[2] = {};       // each lane's
    };

    // Whether all this mover's writes are acknowledged but those of results. The count
    // of all is read first: a result acknowledged in between never hides a cast.
    inline bool casts_landed() {
        const uint32_t left = (
            noc_nonposted_writes_acked[noc_index] -
            NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED)
        );
        return (
            left ==
            NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(kTagResults))
        );
    }

    // A lane's caster: sends the parts that are with it to the group's other cores, a
    // broadcast for each run of those that touch. No broadcast may meet another on its
    // way: the caster is the core where its NoC enters the group.
    template <typename Core>
    class Caster {
    public:
        Caster(Core& core, const Route& route, uint32_t lane, uint32_t total) :
            core_(core), route_(route), lane_(lane), total_(total), next_(lane) {
            if (
                lane >= route.lanes || route.group.count() == 1 ||
                route.caster(lane) != core.args().me
            ) {
                next_ = total_;
                return;
            }
            find_runs();
        }

        bool done() const {
            return next_ >= total_;
        }

        void clear() {
        }

        // Casts the next part once it is here: `part(number)` gives its place and
        // bytes.
        template <typename Part>
        bool step(const Part& part) {
            bool goes = false;
            if (state_ == kWord && ncrisc_noc_nonposted_writes_sent(noc_index)) {
                // Only now may compute use it here, and give its place back.
                set_cell(route_.cells, valid_, next_ + 1);
                NN_EVENT(kCast, next_);
                state_ = kNone;
                next_ += route_.lanes;
                goes = true;
            }
            if (state_ == kNone) {
                if (done()) {
                    return goes;
                }
                valid_ = kValid + route_.place(next_);
                if (cell(route_.cells, valid_) != (kHanded | (next_ + 1))) {
                    return goes;
                }
                bytes_ = part(next_);
                set_cell(route_.cells, kSend + lane_, next_ + 1);
                invalidate_l1_cache();
                static_cast<void>(cell(route_.cells, kSend + lane_));  // it is in L1
                word_ = cell_at(route_.cells, kSend + lane_);
                at_ = run_at_ = 0;
                state_ = kData;
            }
            return send() || goes;
        }

#if defined(NN_WATCH)
        bool sending() const {
            return state_ != kNone;
        }
#endif

    private:
        // Cores one send reaches: a rectangle, or one core.
        struct Run {
            uint64_t noc;
            uint32_t others;
            bool one;
        };

        // On a grid of 12 x 10: 2 x 2 rectangles' places, each sent its own.
        static constexpr uint32_t kMostRuns = 30;
        static constexpr uint32_t kPacket = NOC_MAX_BURST_SIZE;

        // Gives the NoC the part and its word, run after run. A broadcast goes when the
        // last one is acknowledged, a core's own packets as the NoC takes them: the
        // mover asks for pages meanwhile.
        bool send() {
            bool goes = false;
            while (state_ == kData) {
                const Run& run = run_[run_at_];
                if (!run.one) {
                    if (!casts_landed()) {
                        return goes;
                    }
                    broadcast(run);
                } else if (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
                    return goes;
                } else if (at_ < bytes_.count) {
                    const uint32_t from = bytes_.first + at_;
                    noc_async_write(from, run.noc + from, packet(at_));
                    at_ += kPacket;
                    goes = true;
                    continue;
                } else {
                    noc_async_write(word_, run.noc + valid_at(), 4);
                }
                goes = true;
                at_ = 0;
                if (++run_at_ == runs_) {
                    state_ = kWord;
                }
            }
            return goes;
        }

        // The part's packets and its word to a rectangle, one linked transaction: this
        // NoC may be asked for nothing else before its last request.
        void broadcast(const Run& run) {
            for (uint32_t at = 0; at < bytes_.count; at += kPacket) {
                const uint32_t from = bytes_.first + at;
                noc_async_write_multicast(
                    from, run.noc + from, packet(at), run.others, true
                );
            }
            noc_async_write_multicast(word_, run.noc + valid_at(), 4, run.others);
        }

        uint32_t packet(uint32_t at) const {
            const uint32_t left = bytes_.count - at;
            return left < kPacket ? left : kPacket;
        }

        uint32_t valid_at() const {
            return cell_at(route_.cells, valid_);
        }

        void find_runs() {
            const Group& g = route_.group;
            const uint32_t high = g.step_y == 1 ? g.down : 1;
            for (uint32_t row = 0; row < g.down; row += high) {
                for (uint32_t column = 0, wide; column < g.across; column += wide) {
                    wide = across(column);
                    const uint32_t first = (
                        g.core(row * g.across + column, route_.grid_x)
                    );
                    add_run(first, wide, high);
                }
            }
        }

        // The columns from `column` on that one multicast covers.
        uint32_t across(uint32_t column) const {
            const Group& g = route_.group;
            if (g.step_x != 1) {
                return 1;
            }
            uint32_t end = g.across;
            for (uint32_t i = 0; i < kPanels && route_.panels[i] != 0xFF; ++i) {
                const uint32_t panel = route_.panels[i];
                if (panel > g.x + column && panel < g.x + end) {
                    end = panel - g.x;
                }
            }
            return end - column;
        }

        void add_run(uint32_t first, uint32_t wide, uint32_t high) {
            const uint32_t grid_x = route_.grid_x, me = core_.args().me;
            const uint32_t x = me % grid_x - first % grid_x;
            const uint32_t y = me / grid_x - first / grid_x;
            const uint32_t others = wide * high - (x < wide && y < high);
            if (others == 0) {
                return;
            }
            const bool one = wide * high == 1;
            run_[runs_++] = {
                one ? core_.core_noc(first, 0)
                    : rect_noc(core_, first, wide, high, grid_x, 0),
                others,
                one
            };
        }

        Core& core_;
        const Route& route_;
        const uint32_t lane_, total_;
        uint32_t next_, valid_ = 0, runs_ = 0;

        enum State : uint32_t { kNone, kData, kWord } state_ = kNone;

        Band bytes_ = {};  // of the part: where, and how many
        uint32_t at_ = 0, run_at_ = 0, word_ = 0;
        Run run_[kMostRuns];
    };

    // Makes a lane's parts by Fill (begin: its bytes or 0; issue until false; landed;
    // finish), and casts all of the lane's where this core is its caster.
    template <typename Core, typename Fill>
    class Maker {
    public:
        Maker(
            Core& core, const Route& route, Fill& fill, uint32_t lane, uint32_t total
        ) :
            core_(core),
            route_(route),
            fill_(fill),
            caster_(core, route, lane, total),
            lane_(lane),
            total_(total),
            each_(route.makers() * route.hands),
            alone_(route.group.count() == 1),
            staged_(route.stages != 0) {
            own_ = landed_ = total_;
            for (uint32_t i = 0; i < each_ && lane < route.hands; i += route.hands) {
                if (route.maker(i + lane) == core.args().me) {
                    own_ = landed_ = i + lane;
                }
            }
        }

        bool done() const {
            return landed_ >= total_ && caster_.done();
        }

        bool step() {
            if (done()) {
                return false;
            }
            invalidate_l1_cache();
            bool goes = false;
            while (landed_ != own_ && land()) {
                goes = true;
            }
            if (!caster_.done()) {
                goes |= caster_.step([&](uint32_t part) {
                    return Band{place_at(part), fill_.bytes(part)};
                });
            }
            return (own_ < total_ && issue()) || goes;
        }

        void clear() {
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return (
                done()
                    ? watch::kDone
                    : caster_.sending()
                        ? watch::kSends
                        : landed_ >= total_
                            ? watch::kArrival
                            : landed_ == own_ || state_ == kFull
                                ? watch::kPlace
                                : watch::kDram
            );
        }
#endif

    private:
        // Whether every core of the group has freed the place of `part`.
        bool free(uint32_t part) const {
            return (
                part < route_.places() ||
                *l1_words(route_.free_at(part)) == route_.group.count()
            );
        }

        void take(uint32_t part) {
            if (part >= route_.places()) {
                *l1_words(route_.free_at(part)) = 0;
            }
        }

        // Which of the parts this maker has under way: counted by its own, for places
        // may be more than it can keep apart.
        uint32_t which(uint32_t part) const {
            return part / each_ % route_.most();
        }

        // Where a part is made: a stage of this lane, or its place.
        uint32_t made_at(uint32_t part) const {
            const uint32_t stage = lane_ * route_.stages + which(part);
            return staged_ ? route_.stage + stage * route_.part_bytes : place_at(part);
        }

        uint32_t place_at(uint32_t part) const {
            const uint32_t chunk = part / route_.parts;
            return (
                route_.slots + chunk % route_.count * route_.bytes +
                fill_.offset(part - chunk * route_.parts, chunk)
            );
        }

        // Whether part own_ may be begun (several at once where a Fill reads whole
        // pages, kPages): as soon as it has a stage, or its place here is free.
        bool may_begin() const {
            if (
                own_ >= total_ || own_ - landed_ == route_.most() * each_ ||
                (!Fill::kPages && own_ != landed_ && state_ == kFilling)
            ) {
                return false;
            }
            return staged_ || own_ < cell(route_.cells, kUsed) + route_.places();
        }

        bool issue() {
            if (!issuing_) {
                if (!may_begin()) {
                    return false;
                }
                NN_EVENT(kBegun, own_);
                bytes_ = fill_.begin(own_, made_at(own_), which(own_));
                issuing_ = true;
            }
            if (bytes_ == 0 || !fill_.issue()) {
                filled_[which(own_)] = bytes_;
                issuing_ = false;
                own_ += each_;
            }
            return true;
        }

        // The oldest part under way: in L1, then with its caster.
        bool land() {
            const uint32_t at = which(landed_);
            if (state_ == kFilling) {
                if (filled_[at] != 0) {
                    if (!fill_.landed(at)) {
                        return false;
                    }
                    fill_.finish(at);
                }
                NN_EVENT(kLanded, landed_);
                state_ = kFull;
                return true;
            }
            if (state_ == kFull) {
                if (!free(landed_)) {
                    return false;
                }
                take(landed_);
                const uint32_t valid = kValid + route_.place(landed_);
                if (!staged_) {
                    const uint32_t word = landed_ + 1;
                    set_cell(route_.cells, valid, alone_ ? word : kHanded | word);
                } else {
                    hand(filled_[at], cell_at(route_.cells, valid));
                    state_ = kHanding;
                    return true;
                }
            } else if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                return false;
            }
            state_ = kFilling;
            landed_ += each_;
            return true;
        }

        // The part to the caster's place, then its word.
        void hand(uint32_t bytes, uint32_t valid) {
            const uint32_t to = route_.caster(landed_ % route_.lanes);
            if (bytes != 0) {
                noc_async_write(
                    made_at(landed_), core_.core_noc(to, place_at(landed_)), bytes
                );
            }
            const uint32_t word = kSend + lane_ + 2;
            set_cell(route_.cells, word, kHanded | (landed_ + 1));
            invalidate_l1_cache();
            static_cast<void>(cell(route_.cells, word));  // the store is in L1
            noc_async_write(cell_at(route_.cells, word), core_.core_noc(to, valid), 4);
        }

        enum State : uint32_t { kFilling, kFull, kHanding };

        Core& core_;
        const Route& route_;
        Fill& fill_;
        Caster<Core> caster_;
        const uint32_t lane_, total_, each_;
        const bool alone_, staged_;
        uint32_t own_, landed_;  // this maker's next part to begin, to give out
        uint32_t bytes_ = 0;
        uint32_t filled_[kMostSlots] = {};  // bytes made
        bool issuing_ = false;
        State state_ = kFilling;
    };

}  // namespace nn

#endif
