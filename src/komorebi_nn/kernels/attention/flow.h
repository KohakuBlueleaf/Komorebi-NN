// How an attention is dealt to its cores, and whom each of them wakes. A line of cores
// runs pieces of heads one after the other, each core of it with a part of their keys.
// Lines that run pieces of one head at the same time hand its keys on, from line to
// line; the cores of a line join their rows' states up trees, row i's ending at core i.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../contract/product.h"
#include "schedule.h"

namespace nn {

    using Flow = nn_flow;

    // A core may be in the eighth command after another's, and wakes it in words that
    // belong to a command: its number mod 8. The queue keeps no more of them open.
    constexpr uint32_t kFlowOpen = 8;
    constexpr uint32_t kFlowRounds = 6;  // of a tree: 64 cores of a line at most

    constexpr uint32_t kStep = 3;  // key tiles at once in Dst, the row's state a fourth
    constexpr uint32_t kKeySlots = 2;  // blocks of keys a core holds

    // A core's neighbours: its like in the line before, and in the one after.
    constexpr uint32_t kBefore = 0, kAfter = 1, kSides = 2;

    enum FlowWord : uint32_t {
        kFlowCame,                       // by side: steps of keys that came from there
        kFlowRoom = kFlowCame + kSides,  // blocks that the core there can take
        kFlowStates = kFlowRoom + kSides,        // by round: runs' states that came
        kFlowReady = kFlowStates + kFlowRounds,  // by round: runs the core can take
        // of the core's own movers: by A steps of keys read, by B blocks freed
        kFlowOwn = kFlowReady + kFlowRounds,
        kFlowFreed,
        kFlowWords,
    };

    // A command's words in L1, bytes.
    constexpr uint32_t kFlowLine = 80;
    static_assert(4 * kFlowWords <= kFlowLine);

    using FlowSeat = nn_seat;

    // A core's rows of a head for a while, and the lines that hand its keys on.
    struct FlowRun : nn_run {
        uint32_t number;

        // Whether that line has part in it.
        bool has(uint32_t line) const {
            return low <= line && line < high;
        }
    };

    // The runs of a line, one after the other.
    class FlowRuns {
    public:
        FlowRun run{};

        FlowRuns(const Flow& p, const FlowSeat& here) : FlowRuns(p, here.line) {
        }

        FlowRuns(const Flow& p, uint32_t line) : p_(p), line_(line) {
        }

        __attribute__((noinline)) bool next() {
            do {
                run.number = next_++;
                if (nn_run_of(&p_, line_, run.number, &run) == 0) {
                    return false;
                }
            } while (run.count == 0);
            return true;
        }

    private:
        const Flow& p_;
        const uint32_t line_;
        uint32_t next_ = 0;
    };

    // The keys of a column of cores: blocks that a core sums at once, of steps that are
    // read and handed on. All cores that share keys take the blocks in this order. A
    // core numbers those that its rows see, through all its runs, and a block's place
    // in L1 goes by that number: who hands it on works out the number it has there.
    struct FlowKeys {
        const Flow& p;
        const FlowSeat& here;

        Band block(uint32_t at) const {
            const uint32_t from = nn_block_from(&p, at);
            const uint32_t most = at == 0 ? p.first_keys : p.block_keys;
            return {here.keys.first + from, nn_least(here.keys.count - from, most)};
        }

        // The core's keys that rows [.., end) of a head see.
        uint32_t seen(uint32_t end) const {
            const uint32_t sees = nn_seen(&p, end - 1);
            return (
                sees > here.keys.first
                    ? nn_least(sees - here.keys.first, here.keys.count)
                    : 0
            );
        }
    };

    // A core's runs, and the keys that the lines beside it see of them. A mover's walks
    // over the steps share these: to work a run out takes longer than to take a step.
    class FlowSights {
    public:
        struct Sight {
            FlowRun run;
            uint32_t seen[kSides + 1];  // the key tiles that a side takes, and the core
            uint32_t uses[kSides + 1];  // the blocks each has of a run of this number
            bool is;                    // the core has this run
        };

        const FlowKeys keys;

        FlowSights(const Flow& p, const FlowSeat& here) : keys{p, here} {
        }

        const Sight& of(uint32_t number) {
            Sight& at = held_[number % kHeld];
            if (known_[number % kHeld] != number + 1) {
                known_[number % kHeld] = number + 1;
                look(number, at);
            }
            return at;
        }

    private:
        static constexpr uint32_t kHeld = 4;  // the walks are fewer runs apart

        __attribute__((noinline)) void look(uint32_t number, Sight& at) const {
            const Flow& p = keys.p;
            const uint32_t line = keys.here.line;
            at.run.number = number;
            at.is = nn_run_of(&p, line, number, &at.run) != 0;
            if (!at.is) {
                return;
            }
            const uint32_t seen = sees(at.run), uses = nn_blocks(&p, seen);
            at.seen[kSides] = seen;
            at.uses[kSides] = uses;
            for (uint32_t side = 0; side < kSides; ++side) {
                const uint32_t there = side == kBefore ? line - 1 : line + 1;
                uint32_t its = seen;  // where nothing is causal all see the same
                at.uses[side] = uses;
                if (p.causal && p.chain > 1) {
                    nn_run run;
                    const bool is = (
                        there < p.lines && nn_run_of(&p, there, number, &run)
                    );
                    its = is ? sees(run) : 0;
                    at.uses[side] = nn_blocks(&p, its);
                }
                at.seen[side] = at.run.has(there) ? its : 0;
            }
        }

        uint32_t sees(const nn_run& run) const {
            return run.count == 0 ? 0 : keys.seen(run.first + run.count);
        }

        Sight held_[kHeld];
        uint32_t known_[kHeld] = {};  // of each, its run's number and 1
    };

    // The steps of keys of a core's runs, one after the other, each run's queries
    // before them: who reads each, and which sides have it from this core.
    class FlowSteps {
    public:
        FlowRun run{};
        bool queries = true;     // it is the run's queries, no keys
        bool ends = true;        // the last of its run
        Band keys{};             // of the block
        uint32_t step = 0;       // of the block
        uint32_t block = 0;      // its number, those of the core's runs counted
        uint32_t number = 0;     // of the steps of keys before this one
        uint32_t own = 0;        // those the core read itself, this one counted
        bool mine = false;       // it is one of them
        bool from[kSides] = {};  // or comes from there
        bool to[kSides] = {};    // and goes there

        explicit FlowSteps(FlowSights& sights) : all_(sights) {
        }

        __attribute__((noinline)) bool next() {
            if (!queries) {
                ++number;
                at_ += kStep;
            }
            if (ends) {
                return take_run();
            }
            if (queries) {
                step = 0;
                keys = all_.keys.block(0);
            } else if (++step * kStep >= keys.count) {
                step = 0;
                ++block;
                turn_ = turn_ + 1 == run.high - run.low ? 0 : turn_ + 1;
                keys = all_.keys.block(block - first_[kSides]);
            }
            queries = false;
            ends = at_ + kStep >= seen_[kSides];
            find_reader();
            return true;
        }

        uint32_t place() const {
            return block % kKeySlots;
        }

        // The block's number at a side that has it from this core.
        uint32_t number_at(uint32_t side) const {
            return block - first_[kSides] + first_[side];
        }

    private:
        bool take_run() {
            const FlowSights::Sight* sight;
            do {
                sight = &all_.of(next_++);
                if (!sight->is) {
                    return false;
                }
                for (uint32_t i = 0; i <= kSides; ++i) {
                    first_[i] = after_[i];
                    after_[i] += sight->uses[i];
                }
            } while (sight->run.count == 0);
            block = first_[kSides];
            run = sight->run;
            for (uint32_t i = 0; i <= kSides; ++i) {
                seen_[i] = sight->seen[i];
            }
            queries = true;
            at_ = 0;
            turn_ = (run.high - run.low) / 2;
            ends = seen_[kSides] == 0;
            return true;
        }

        // One line of the chain reads a step. Of a causal head that whose rows see
        // most: all that need the step lie beside it. Else the steps of a block are
        // read all along the chain, by other lines in each block.
        void find_reader() {
            const Flow& p = all_.keys.p;
            const uint32_t many = run.high - run.low, line = all_.keys.here.line;
            uint32_t reader = run.low;
            if (p.causal) {
                reader = nn_falls(&p, run.number) ? run.low : run.high - 1;
            } else if (many > 1) {
                const uint32_t in = turn_ + nn_part(many, p.block_keys / kStep, step);
                reader += in < many ? in : in - many;
            }
            mine = reader == line;
            own += mine;
            from[kBefore] = reader < line;
            from[kAfter] = reader > line;
            to[kBefore] = !from[kBefore] && seen_[kBefore] > at_;
            to[kAfter] = !from[kAfter] && seen_[kAfter] > at_;
        }

        FlowSights& all_;
        uint32_t next_ = 0;  // run
        uint32_t turn_ = 0;  // the line of a chain that a block begins with
        uint32_t at_ = 0;    // key tile of the core's that the step begins
        uint32_t seen_[kSides + 1] = {};  // of them, by the sides and here
        // by the sides and here, the number of the run's first block, and the next's
        uint32_t first_[kSides + 1] = {}, after_[kSides + 1] = {};
    };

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
