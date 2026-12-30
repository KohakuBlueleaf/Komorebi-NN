// How an attention is dealt to its cores, and whom each of them wakes. A line of cores
// has a run of rows of queries, counted through all heads, and each core of it a part
// of their head's keys. The lines that begin on one head hand its keys round in rings;
// the cores of a line join their rows' states up trees, row i's ending at core i.
#pragma once

#include <stdint.h>

#include "../contract/product.h"
#include "schedule.h"

namespace nn {

    using Flow = nn_flow;

    // A core may be in the eighth command after another's, and wakes it in words that
    // belong to a command: its number mod 8. The queue keeps no more of them open.
    constexpr uint32_t kFlowOpen = 8;
    constexpr uint32_t kFlowRounds = 6;  // of a tree: 64 cores of a line at most

    enum FlowWord : uint32_t {
        kFlowCame,    // blocks of keys the core before has handed on
        kFlowRoom,    // blocks the core after can take
        kFlowStates,  // by round: runs' states that came
        kFlowReady = kFlowStates + kFlowRounds,  // by round: runs the core can take
        // of the core's own movers: blocks of keys read by A; blocks freed by B
        kFlowOwn = kFlowReady + kFlowRounds,
        kFlowFreed,
        kFlowWords
    };

    constexpr uint32_t kFlowLine = 64;  // bytes of a command's words
    static_assert(4 * kFlowWords <= kFlowLine);

    // A core's rows of one head, and the ring its part of the head's keys goes round
    // in.
    struct FlowRun {
        uint32_t head, first, count;  // tile rows of the head
        uint32_t ring, place;         // cores of the ring, this one's place in it
        uint32_t sweeps;              // times that the ring goes round
        uint32_t before, after;       // the cores there; itself where it is alone
        bool kept;  // its keys are the one block that the run before it had
    };

    struct FlowSeat {
        bool in;
        Band rows;                            // of its line, counted through all heads
        Band keys;                            // its part of a head's
        uint16_t line, at;                    // of its line
        uint16_t ring, place, before, after;  // of the first run

        FlowSeat(const Flow& p, uint32_t core) {
            const nn_seat s = nn_seat_of(&p, core);
            in = s.rows != 0;
            rows = {s.first_row, s.rows};
            keys = {s.first_key, s.keys};
            line = s.line;
            at = s.at;
            ring = s.ring;
            place = s.place;
            before = s.before;
            after = s.after;
        }
    };

    // The runs of a core, one after the other; all cores of its line have the same.
    class FlowRuns {
    public:
        FlowRun run{};

        FlowRuns(const Flow& p, const FlowSeat& here) :
            p_(p), here_(here), next_(here.rows.first) {
        }

        __attribute__((noinline)) bool next() {
            const uint32_t end = here_.rows.first + here_.rows.count;
            if (next_ == end) {
                return false;
            }
            const uint32_t core = here_.line * p_.across + here_.at;
            const uint32_t head = next_ / p_.rows, row = next_ - head * p_.rows;
            const uint32_t left = nn_least(p_.rows - row, end - next_);
            const bool same = (
                run.ring * run.sweeps == 1 && run.head / p_.share == head / p_.share
            );
            run = {
                head, row, nn_least(left, p_.block_rows), 1, 0, 1, core, core, false
            };
            // later runs read their keys themselves: no ring waits for a core that is
            // busy with another head
            if (next_ == here_.rows.first) {
                run.ring = here_.ring;
                run.place = here_.place;
                run.before = here_.before;
                run.after = here_.after;
            }
            run.sweeps = nn_sweeps(&p_, here_.keys.count, run.ring);
            run.kept = same && run.ring * run.sweeps == 1;
            next_ += run.count;
            return true;
        }

    private:
        const Flow& p_;
        const FlowSeat& here_;
        uint32_t next_;
    };

    // The keys a core works at step `step` of a run: at the first of each sweep some of
    // its own, then those handed on.
    inline Band flow_block(const FlowSeat& here, const FlowRun& run, uint32_t step) {
        const uint32_t sweep = step / run.ring, back = step % run.ring;
        const uint32_t from = (run.place + run.ring - back) % run.ring;
        const Band part = (
            band(here.keys.count, run.ring * run.sweeps, sweep * run.ring + from)
        );
        return {here.keys.first + part.first, part.count};
    }

    // The trees of a line's rows. In round t a core has one it hands states to, 2^t
    // before it, and one it takes them from, 2^t after it, whatever the row.
    struct FlowTree {
        uint32_t across, at;

        uint32_t rounds() const {
            uint32_t n = 0;
            while ((1u << n) < across) {
                ++n;
            }
            return n;
        }

        // This core's place in the tree of row `row` of a run.
        uint32_t place(uint32_t row) const {
            return (at + across - row % across) % across;
        }

        bool ends(uint32_t row) const {
            return place(row) == 0;
        }

        bool gives(uint32_t row, uint32_t round) const {
            return (place(row) & ((2u << round) - 1)) == 1u << round;
        }

        bool takes(uint32_t row, uint32_t round) const {
            const uint32_t mine = place(row);
            return (mine & ((2u << round) - 1)) == 0 && mine + (1u << round) < across;
        }

        uint32_t to(uint32_t round) const {
            return (at + across - (1u << round)) % across;
        }

        uint32_t from(uint32_t round) const {
            return (at + (1u << round)) % across;
        }
    };

}  // namespace nn
