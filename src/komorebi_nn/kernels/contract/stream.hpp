// An operand's way into the cores. A strip of cores holds the same chunks: its makers,
// one or both movers of each core, read or make them in turns and cast them to all.
#pragma once

#include <stdint.h>

#include "../common/watch.hpp"
#include "cells.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // The parts of a strip one multicast covers: the ranks past each part's last.
    struct Parts {
        uint32_t count;
        uint32_t ends[kPanels + 1];
    };

    struct Route {
        Strip strip;
        Parts parts;
        uint32_t first, step;   // the grid's core of rank 0, and from rank to rank
        uint32_t slots, count;  // address of slot 0, and how many
        uint32_t bytes;         // of a chunk at most
        uint32_t stage;   // where lane 0 makes chunks to be cast; lane 1 behind it
        uint32_t stages;  // of a lane
        uint32_t lanes;   // movers of a core that make chunks
        uint32_t cells;

        // The maker of a chunk: every core's lane 0 in turn, then every core's lane 1.
        uint32_t turn(uint32_t chunk) const {
            return chunk % (strip.count * lanes);
        }

        uint32_t slot(uint32_t chunk) const {
            return chunk % count;
        }
    };

    // Hands arrived chunks to compute, and used slots back to the makers.
    template <typename Core>
    class Receiver {
    public:
        Receiver(Core& core, const Route& route, uint32_t total, uint32_t tokens) :
            core_(core), route_(route), total_(total), tokens_(tokens) {
            core.produce(tokens);
            room_ = get_local_cb_interface(tokens).fifo_num_pages;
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
            for (uint32_t slot = 0; slot < route_.count; ++slot) {
                set_cell(route_.cells, kValid + slot, 0);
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
                cell(route_.cells, kValid + route_.slot(next_)) != next_ + 1
            ) {
                return false;
            }
            cb_push_back(tokens_, 1);
            NN_EVENT(kCame, next_);
            ++next_;
            return true;
        }

        // Tells the maker of a slot's next chunk that this core has freed it.
        bool release() {
            const uint32_t used = next_ - unread(tokens_);
            if (freed_ == used) {
                return false;
            }
            for (; freed_ != used; ++freed_) {
                const uint32_t later = freed_ + route_.count;
                if (later >= total_) {
                    continue;
                }
                const uint32_t turn = route_.turn(later);
                const uint32_t lane = turn / route_.strip.count;
                const uint32_t which = kFree + lane * kMostSlots + route_.slot(later);
                if (route_.strip.count == 1) {
                    set_cell(route_.cells, which, 1);
                } else {
                    const uint32_t rank = turn - lane * route_.strip.count;
                    count(
                        core_, route_.first + rank * route_.step, route_.cells, which
                    );
                }
            }
            return true;
        }

        Core& core_;
        const Route route_;
        const uint32_t total_, tokens_;
        uint32_t room_;
        uint32_t next_ = 0, freed_ = 0;  // chunks arrived, used by compute
    };

    // One maker of a route's `total` chunks. Fill makes one: begin(number, address,
    // place), its bytes or 0; issue() until false; landed(place); finish(place).
    template <typename Core, typename Fill>
    class Maker {
    public:
        Maker(
            Core& core,
            const Route& route,
            Fill& fill,
            uint32_t lane,
            uint32_t total,
            uint32_t ahead
        ) :
            core_(core),
            route_(route),
            fill_(fill),
            lane_(lane),
            total_(total),
            ahead_(ahead),
            each_(route.strip.count * route.lanes),
            cast_(route.strip.count > 1) {
            own_ = landed_ = route.strip.rank + lane * route.strip.count;
            if (lane >= route.lanes) {
                own_ = landed_ = total_;
            }
        }

        bool done() const {
            return landed_ >= total_;
        }

        bool step() {
            if (landed_ >= total_) {
                return false;
            }
            invalidate_l1_cache();
            return land() | issue();
        }

        void clear() {
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            const uint32_t before = kValid + route_.slot(landed_ + route_.count - 1);
            return (
                done()
                    ? watch::kDone
                    : state_ == kSending
                        ? watch::kSends
                        : landed_ == own_
                            ? (cast_ ? watch::kTurn : watch::kPlace)
                            : state_ == kFilling
                                ? watch::kDram
                                : !free(landed_)
                                    ? watch::kPlace
                                    : cell(route_.cells, before) < landed_
                                        ? watch::kTurn
                                        : watch::kSends
            );
        }
#endif

    private:
        // Whether every core of the strip has freed the slot of `chunk`.
        bool free(uint32_t chunk) const {
            return (
                chunk < route_.count ||
                cell(route_.cells, free_cell(chunk)) == route_.strip.count
            );
        }

        uint32_t free_cell(uint32_t chunk) const {
            return kFree + lane_ * kMostSlots + route_.slot(chunk);
        }

        void take(uint32_t chunk) {
            if (chunk >= route_.count) {
                set_cell(route_.cells, free_cell(chunk), 0);
            }
        }

        uint32_t slot_at(uint32_t chunk) const {
            return route_.slots + route_.slot(chunk) * route_.bytes;
        }

        // Where a chunk is made: a stage of this lane, or the slot itself without a
        // cast.
        uint32_t place(uint32_t chunk) const {
            return cast_ ? chunk / each_ % route_.stages : route_.slot(chunk);
        }

        uint32_t place_at(uint32_t chunk) const {
            const uint32_t stage = lane_ * route_.stages + place(chunk);
            return cast_ ? route_.stage + stage * route_.bytes : slot_at(chunk);
        }

        // Whether chunk own_ may be begun (several at once where a Fill reads whole
        // pages, kPages): as soon as it has a place, but pages to be
        // cast a little before their turn: those needed first come first out of the
        // DRAM.
        bool may_begin() const {
            if (
                own_ >= total_ ||
                (!Fill::kPages && own_ != landed_ && state_ == kFilling)
            ) {
                return false;
            }
            if (!cast_) {
                return free(own_);
            }
            if (own_ - landed_ == route_.stages * each_) {
                return false;
            }
            return (
                !Fill::kPages || own_ < ahead_ ||
                cell(route_.cells, kValid + route_.slot(own_ - ahead_)) > own_ - ahead_
            );
        }

        bool issue() {
            if (!issuing_) {
                if (!may_begin()) {
                    return false;
                }
                if (!cast_) {
                    take(own_);
                }
                NN_EVENT(kBegun, own_);
                bytes_ = fill_.begin(own_, place_at(own_), place(own_));
                issuing_ = true;
                return true;
            }
            if (bytes_ == 0 || !fill_.issue()) {
                filled_[place(own_)] = bytes_;
                issuing_ = false;
                own_ += each_;
            }
            return true;
        }

        // The oldest chunk under way: in L1, then given out.
        bool land() {
            if (landed_ == own_) {
                return false;
            }
            const uint32_t at = place(landed_);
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
                if (cast_) {
                    return send(filled_[at]);
                }
                set_cell(route_.cells, kValid + route_.slot(landed_), landed_ + 1);
            } else if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                return false;
            }
            NN_EVENT(kCast, landed_);
            state_ = kFilling;
            landed_ += each_;
            return true;
        }

        // Casts the chunk once the one before it is here: two casts into one strip at a
        // time hold each other up.
        bool send(uint32_t bytes) {
            const uint32_t before = kValid + route_.slot(landed_ + route_.count - 1);
            if (!free(landed_) || cell(route_.cells, before) < landed_) {
                return false;
            }
            take(landed_);
            if (bytes != 0) {
                write(place_at(landed_), slot_at(landed_), bytes);
            }
            const uint32_t word = kSend + lane_;
            set_cell(route_.cells, word, landed_ + 1);
            invalidate_l1_cache();
            static_cast<void>(cell(route_.cells, word));  // the store is in L1
            const uint32_t valid = kValid + route_.slot(landed_);
            write(cell_at(route_.cells, word), cell_at(route_.cells, valid), 4);
            state_ = kSending;
            return true;
        }

        // To every core of the strip, a multicast for each of its parts.
        void write(uint32_t from, uint32_t to, uint32_t bytes) {
            uint32_t first = 0;
            for (uint32_t i = 0; i < route_.parts.count; ++i) {
                const uint32_t end = route_.parts.ends[i], n = end - first;
                const uint32_t core = route_.first + first * route_.step;
                const bool own = route_.strip.rank >= first && route_.strip.rank < end;
                if (n == 1) {
                    noc_async_write(from, core_.core_noc(core, to), bytes);
                } else if (own) {
                    noc_async_write_multicast_loopback_src(
                        from, strip_noc(core_, core, route_.step, n, to), bytes, n
                    );
                } else {
                    noc_async_write_multicast(
                        from, strip_noc(core_, core, route_.step, n, to), bytes, n
                    );
                }
                first = end;
            }
        }

        enum State : uint32_t { kFilling, kFull, kSending };

        Core& core_;
        const Route route_;
        Fill& fill_;
        const uint32_t lane_, total_, ahead_, each_;
        const bool cast_;
        uint32_t own_, landed_;  // this maker's next chunk to begin, to give out
        uint32_t bytes_ = 0;
        uint32_t filled_[kMostSlots] = {};  // bytes made at a place
        bool issuing_ = false;
        State state_ = kFilling;
    };

}  // namespace nn

#endif
