// One operand's way into a core: the chunks of a strip of cores are read, or made, by
// the strip's cores in turns of a group of channels, and cast to all of them.
#pragma once

#include <stdint.h>

#include "cells.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    struct Route {
        Strip strip;
        uint32_t first, step;     // the grid's core of rank 0, and from rank to rank
        uint32_t slots, count;    // address of slot 0, and how many
        uint32_t bytes, stage;    // of a chunk at most; where one is made to be cast
        uint32_t tile;            // bytes of a tile
        uint32_t cells, tokens;   // this operand's cells, and compute's tokens
    };

    // Fill makes a chunk in L1: begin(chunk, address), then more() until false.
    template <typename Core, typename Fill>
    class Stream {
    public:
        Stream(
            Core& core, const Product& p, const Seat& here, const Route& route, Fill& fill
        )
            : core_(core), p_(p), here_(here), route_(route), fill_(fill) {
            total_ = chunks_of(p);
            own_ = route.strip.rank * p.pieces;
            core.produce(route.tokens);
            room_ = get_local_cb_interface(route.tokens).fifo_num_pages;
        }

        bool done() const {
            return own_ >= total_ && freed_ == total_;
        }

        // One step of what can go on; false: nothing could.
        bool step() {
            invalidate_l1_cache();
            return arrive() | release() | send();
        }

        // After done(): no message to this core is under way.
        void clear() {
            for (uint32_t slot = 0; slot < route_.count; ++slot) {
                set_cell(route_.cells, kValid + slot, 0);
            }
        }

    private:
        bool cast() const {
            return route_.strip.count > 1;
        }

        uint32_t slot(uint32_t chunk) const {
            return chunk % route_.count;
        }

        uint32_t slot_at(uint32_t chunk) const {
            return route_.slots + slot(chunk) * route_.bytes;
        }

        bool arrive() {
            if (next_ == total_ || unread(route_.tokens) == room_ ||
                cell(route_.cells, kValid + slot(next_)) != next_ + 1) {
                return false;
            }
            cb_push_back(route_.tokens, 1);
            ++next_;
            return true;
        }

        // Tells the core that sends a slot's next chunk that this core has freed it.
        bool release() {
            const uint32_t used = next_ - unread(route_.tokens);
            if (freed_ == used) {
                return false;
            }
            for (; freed_ != used; ++freed_) {
                const uint32_t later = freed_ + route_.count;
                if (cast() && later < total_) {
                    const uint32_t rank = later / p_.pieces % route_.strip.count;
                    count(
                        core_,
                        route_.first + rank * route_.step,
                        route_.cells,
                        kFree + slot(later)
                    );
                }
            }
            return true;
        }

        bool send() {
            switch (state_) {
                case kIdle:
                    if (own_ >= total_ || (!cast() && own_ >= freed_ + route_.count)) {
                        return false;
                    }
                    begin();
                    return true;
                case kFilling:
                    if (!fill_.more()) {
                        state_ = kFull;
                    }
                    return true;
                case kFull:
                    return give_out();
                default:
                    if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                        return false;
                    }
                    next_own();
                    return true;
            }
        }

        void begin() {
            const Chunk chunk(p_, here_, own_);
            bytes_ = 0;
            state_ = kFull;
            if (!chunk.empty()) {
                bytes_ = fill_.begin(chunk, cast() ? route_.stage : slot_at(own_));
                state_ = kFilling;
            }
        }

        bool give_out() {
            if (!cast()) {
                set_cell(route_.cells, kValid + slot(own_), own_ + 1);
                next_own();
                return true;
            }
            const uint32_t free = kFree + slot(own_);
            if (own_ >= route_.count) {
                if (cell(route_.cells, free) != route_.strip.count) {
                    return false;
                }
                set_cell(route_.cells, free, 0);
            }
            if (bytes_ != 0) {
                write(route_.stage, slot_at(own_), bytes_);
            }
            set_cell(route_.cells, kSend, own_ + 1);
            invalidate_l1_cache();
            static_cast<void>(cell(route_.cells, kSend));  // the store is in L1
            write(
                cell_at(route_.cells, kSend), cell_at(route_.cells, kValid + slot(own_)), 4
            );
            state_ = kSending;
            return true;
        }

        void write(uint32_t from, uint32_t to, uint32_t bytes) {
            noc_async_write_multicast_loopback_src(
                from,
                strip_noc(core_, route_.first, route_.step, route_.strip.count, to),
                bytes,
                route_.strip.count
            );
        }

        void next_own() {
            state_ = kIdle;
            ++own_;
            if (own_ % p_.pieces == 0) {
                own_ += (route_.strip.count - 1) * p_.pieces;
            }
        }

        enum State : uint32_t { kIdle, kFilling, kFull, kSending };

        Core& core_;
        const Product& p_;
        const Seat& here_;
        const Route route_;
        Fill& fill_;
        uint32_t total_, room_;
        uint32_t own_, next_ = 0, freed_ = 0;  // chunks sent, arrived, used by compute
        uint32_t bytes_ = 0;
        State state_ = kIdle;
    };

}  // namespace nn

#endif
