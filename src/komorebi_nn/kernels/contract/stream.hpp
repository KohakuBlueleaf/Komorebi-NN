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
        bool relays;            // Product::relays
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

        // Whether core `me` sends on what comes on a lane; its caster has it already.
        __attribute__((noinline)) bool sends_on(uint32_t lane, uint32_t me) const {
            return (
                relays && caster(lane) != me &&
                nn::sends_on(group, panels, grid_x, noc ^ lane, me)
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
        const Group group{small(x), small(strip.first), 0, 1, 1, small(strip.count)};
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
            false,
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
            const uint32_t me = core.args().me;
            for (uint32_t lane = 0; lane < route.lanes; ++lane) {
                const uint32_t caster = route.caster(lane);
                casters_[lane] = core.core_noc(caster, 0);
                passes_[lane] = route.sends_on(lane, me);
            }
        }

        bool done() const {
            return freed_ == total_;
        }

        bool step() {
            invalidate_l1_cache();
            return arrive() | release();
        }

        // The parts that have come.
        uint32_t came() const {
            return next_;
        }

        // After done(): no message to this core is under way.
        void clear() {
            for (uint32_t place = 0; place < route_.places(); ++place) {
                set_cell(route_.cells, kValid + place, 0);
            }
            set_cell(route_.cells, kUsed, 0);
            for (uint32_t lane = 0; route_.relays && lane < 2; ++lane) {
                set_cell(route_.cells, kPassed + lane, 0);
            }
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

        // Whether part `part` has left this core for the next rectangle, if it is to.
        bool passed(uint32_t part) const {
            const uint32_t lane = part % route_.lanes;
            return !passes_[lane] || cell(route_.cells, kPassed + lane) > part;
        }

        // Tells the maker of a place's next part that this core has freed it.
        __attribute__((noinline)) bool release() {
            const uint32_t used = next_ - unread(tokens_);
            const uint32_t before = freed_;
            for (; freed_ != used && passed(freed_); ++freed_) {
                const uint32_t later = freed_ + route_.places();
                if (later >= total_) {
                    continue;
                }
                const uint32_t word = route_.free_at(later);
                if (route_.group.count() == 1) {
                    *l1_words(word) = 1;
                } else if (route_.stages == 0) {
                    wake(casters_[later % route_.lanes] + word, 1);
                } else {
                    count_at(core_, route_.maker(later), word);
                }
            }
            if (freed_ == before) {
                return false;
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
        bool passes_[2] = {};  // whether this core sends on what comes on a lane
    };

    // Sends a lane's parts to other cores of the group, a broadcast for each run of
    // those that touch: its caster those that are with it, or a core of its rectangle
    // those that came, to the next one (each_cast). No other core's broadcast may meet
    // it on its way: the caster is the core where its NoC enters the group.
    template <typename Core>
    class Caster {
    public:
        Caster(Core& core, const Route& route, uint32_t lane, uint32_t total) :
            core_(core), route_(route), lane_(lane), total_(total), next_(lane) {
            const uint32_t me = core.args().me;
            if (lane < route.lanes && route.group.count() > 1) {
                first_ = route.caster(lane) == me;
                if (first_ || route.relays) {
                    each_cast(
                        route.group,
                        route.panels,
                        route.grid_x,
                        route.noc ^ lane,
                        route.relays,
                        [&](
                            uint32_t from, uint32_t first, uint32_t wide, uint32_t high
                        ) {
                            if (from == me) {
                                add_run(first, wide, high);
                            }
                        }
                    );
                }
            }
            if (!first_ && runs_ == 0) {
                next_ = total_;
            }
        }

        bool done() const {
            return next_ >= total_;
        }

        void clear() {
        }

        // The part to cast next, where it is here; else ~0.
        __attribute__((noinline)) uint32_t next() {
            if (state_ == kWord && ncrisc_noc_nonposted_writes_sent(noc_index)) {
                // Only now may compute use it here, or its place be given back.
                set_cell(route_.cells, first_ ? valid_ : kPassed + lane_, next_ + 1);
                NN_EVENT(kCast, next_);
                state_ = kNone;
                next_ += route_.lanes;
            }
            if (state_ != kNone || done()) {
                return ~0u;
            }
            valid_ = kValid + route_.place(next_);
            const uint32_t here = (first_ ? kHanded : 0) | (next_ + 1);
            return cell(route_.cells, valid_) == here ? next_ : ~0u;
        }

        // Begins to cast it, its bytes at `part`.
        __attribute__((noinline)) void begin(const Band& part) {
            bytes_ = part;
            set_cell(route_.cells, kSend + lane_, next_ + 1);
            invalidate_l1_cache();
            static_cast<void>(cell(route_.cells, kSend + lane_));  // it is in L1
            word_ = cell_at(route_.cells, kSend + lane_);
            at_ = run_at_ = 0;
            state_ = kData;
        }

        // Gives the NoC the part's packets, then its word, run after run, as it takes
        // them: the mover asks for pages meanwhile.
        __attribute__((noinline)) bool send() {
            bool goes = false;
            while (state_ == kData && noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
                const Run& run = run_[run_at_];
                goes = true;
                if (at_ < bytes_.count) {
                    const uint32_t from = bytes_.first + at_;
                    write(run, from, from, packet(at_));
                    at_ += kPacket;
                    continue;
                }
                write(run, word_, valid_at(), 4);
                at_ = 0;
                if (++run_at_ == runs_) {
                    state_ = kWord;
                }
            }
            return goes;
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

        static void write(const Run& run, uint32_t from, uint32_t to, uint32_t bytes) {
            if (run.one) {
                noc_async_write(from, run.noc + to, bytes);
            } else {
                broadcast(from, run.noc + to, bytes, run.others);
            }
        }

        uint32_t packet(uint32_t at) const {
            const uint32_t left = bytes_.count - at;
            return left < kPacket ? left : kPacket;
        }

        uint32_t valid_at() const {
            return cell_at(route_.cells, valid_);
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
        bool first_ = false;  // it is the lane's caster

        enum State : uint32_t { kNone, kData, kWord } state_ = kNone;

        Band bytes_ = {};  // of the part: where, and how many
        uint32_t at_ = 0, run_at_ = 0, word_ = 0;
        Run run_[kMostRuns];
    };

    // The parts of a lane that this core makes, in turns with the others of its group:
    // begun, in L1, then in their place, with their caster; and that caster, where it
    // is this core. What makes them is a Maker's.
    template <typename Core>
    class Parts {
    public:
        __attribute__((noinline)) Parts(
            Core& core, const Route& route, uint32_t lane, uint32_t total, bool several
        ) :
            core_(core),
            route_(route),
            caster_(core, route, lane, total),
            lane_(lane),
            total_(total),
            each_(route.makers() * route.hands),
            alone_(route.group.count() == 1),
            staged_(route.stages != 0),
            several_(several) {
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

    protected:
        // Which of the parts this maker has under way: counted by its own, for places
        // may be more than it can keep apart.
        uint32_t which(uint32_t part) const {
            return part / each_ % route_.most();
        }

        // Its stage.
        uint32_t stage_of(uint32_t part) const {
            const uint32_t stage = lane_ * route_.stages + which(part);
            return route_.stage + stage * route_.part_bytes;
        }

        // Whether part own_ may be begun (several at once where they are read alone):
        // as soon as it has a stage, or its place here is free.
        __attribute__((noinline)) bool may_begin() const {
            if (
                own_ >= total_ || own_ - landed_ == route_.most() * each_ ||
                (!several_ && own_ != landed_ && state_ == kFilling)
            ) {
                return false;
            }
            return staged_ || own_ < cell(route_.cells, kUsed) + route_.places();
        }

        // The oldest part under way, which is in L1, a step on: to its caster, at
        // `place`. False: a core has not freed the place, or the NoC has not sent it.
        __attribute__((noinline)) bool pass(uint32_t place) {
            if (state_ == kFilling) {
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
                if (staged_) {
                    hand(place, cell_at(route_.cells, valid));
                    state_ = kHanding;
                    return true;
                }
                const uint32_t word = landed_ + 1;
                set_cell(route_.cells, valid, alone_ ? word : kHanded | word);
            } else if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                return false;
            }
            state_ = kFilling;
            landed_ += each_;
            return true;
        }

        enum State : uint32_t { kFilling, kFull, kHanding };

        Core& core_;
        const Route& route_;
        Caster<Core> caster_;
        const uint32_t lane_, total_, each_;
        const bool alone_, staged_, several_;
        uint32_t own_, landed_;  // this maker's next part to begin, to give out
        uint32_t filled_[kMostSlots] = {};  // bytes made
        State state_ = kFilling;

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

        // The part to the caster's place, then its word.
        void hand(uint32_t place, uint32_t valid) {
            const uint32_t to = route_.caster(landed_ % route_.lanes);
            const uint32_t bytes = filled_[which(landed_)];
            if (bytes != 0) {
                noc_async_write(stage_of(landed_), core_.core_noc(to, place), bytes);
            }
            const uint32_t word = kSend + lane_ + 2;
            set_cell(route_.cells, word, kHanded | (landed_ + 1));
            invalidate_l1_cache();
            static_cast<void>(cell(route_.cells, word));  // the store is in L1
            noc_async_write(cell_at(route_.cells, word), core_.core_noc(to, valid), 4);
        }
    };

    // Makes a lane's parts by Fill (begin: its bytes or 0; issue until false; landed;
    // finish), and casts all of the lane's where this core is its caster.
    template <typename Core, typename Fill>
    class Maker : public Parts<Core> {
    public:
        Maker(
            Core& core, const Route& route, Fill& fill, uint32_t lane, uint32_t total
        ) :
            Parts<Core>(core, route, lane, total, fill.several()), fill_(fill) {
        }

        bool step() {
            if (this->done()) {
                return false;
            }
            invalidate_l1_cache();
            bool goes = false;
            while (this->landed_ != this->own_ && land()) {
                goes = true;
            }
            if (!this->caster_.done()) {
                const uint32_t part = this->caster_.next();
                if (part != ~0u) {
                    this->caster_.begin({place_at(part), fill_.bytes(part)});
                }
                goes |= this->caster_.send();
            }
            return (this->own_ < this->total_ && issue()) || goes;
        }

    private:
        uint32_t place_at(uint32_t part) const {
            const Route& route = this->route_;
            const uint32_t chunk = part / route.parts;
            return (
                route.slots + chunk % route.count * route.bytes +
                fill_.offset(part - chunk * route.parts, chunk)
            );
        }

        bool issue() {
            const uint32_t own = this->own_, which = this->which(own);
            if (!issuing_) {
                if (!this->may_begin()) {
                    return false;
                }
                NN_EVENT(kBegun, own);
                const uint32_t to = this->staged_ ? this->stage_of(own) : place_at(own);
                bytes_ = fill_.begin(own, to, which);
                issuing_ = true;
            }
            if (bytes_ == 0 || !fill_.issue()) {
                this->filled_[which] = bytes_;
                issuing_ = false;
                this->own_ += this->each_;
            }
            return true;
        }

        bool land() {
            const uint32_t at = this->which(this->landed_);
            if (this->state_ == this->kFilling && this->filled_[at] != 0) {
                if (!fill_.landed(at)) {
                    return false;
                }
                fill_.finish(at);
            }
            const bool goes = this->state_ == this->kFull && this->staged_;
            return this->pass(goes ? place_at(this->landed_) : 0);
        }

        Fill& fill_;
        uint32_t bytes_ = 0;
        bool issuing_ = false;
    };

}  // namespace nn

#endif
