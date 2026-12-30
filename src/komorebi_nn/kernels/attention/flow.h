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
    constexpr uint32_t kGiven = 2;       // tokens of states that wait to be sent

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
    };

    struct FlowSeat {
        bool in;
        uint32_t line, at;  // of its line
        Band rows;          // of all heads'
        Band keys;          // its part of a head's

        FlowSeat(const Flow& p, uint32_t core) :
            in(core < uint32_t(p.lines) * p.across),
            line(core / p.across),
            at(core % p.across),
            rows{0, 0},
            keys{0, 0} {
            if (in) {
                rows.first = nn_first_row(&p, line);
                rows.count = nn_first_row(&p, line + 1) - rows.first;
                in = rows.count != 0;
                keys = band(p.keys, p.across, at);
            }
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
            run = {head, row, nn_least(left, p_.block_rows), 1, 0, 1, core, core};
            // later runs read their keys themselves: no ring waits for a core that is
            // busy with another head
            if (next_ == here_.rows.first) {
                join_ring(head / p_.share);
            }
            run.sweeps = nn_sweeps(&p_, here_.keys.count, run.ring);
            next_ += run.count;
            return true;
        }

    private:
        // The lines whose first row meets the keys of `head` follow one another.
        __attribute__((noinline)) void join_ring(uint32_t head) {
            uint32_t low = here_.line, high = here_.line + 1;
            while (low != 0 && begins(low - 1, head)) {
                --low;
            }
            while (high != p_.lines && begins(high, head)) {
                ++high;
            }
            const uint32_t lines = high - low, keys = here_.keys.count;
            const uint32_t rings = nn_up(lines, nn_least(keys, p_.ring));
            for (uint32_t i = 0; i < rings; ++i) {
                const Band some = band(lines, rings, i);
                const uint32_t first = low + some.first;
                if (here_.line - first < some.count) {
                    const uint32_t place = here_.line - first;
                    run.ring = some.count;
                    run.place = place;
                    run.before = (
                        (first + (place + some.count - 1) % some.count) * p_.across +
                        here_.at
                    );
                    run.after = (
                        (first + (place + 1) % some.count) * p_.across + here_.at
                    );
                }
            }
        }

        bool begins(uint32_t line, uint32_t head) const {
            const uint32_t first = nn_first_row(&p_, line);
            return (
                first / p_.rows / p_.share == head &&
                first != nn_first_row(&p_, line + 1)
            );
        }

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
