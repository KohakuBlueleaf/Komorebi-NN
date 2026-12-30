// The waits of an attention's flow (attention/flow.h), run for whole grids and several
// commands behind one another with nothing between them: every core's movers and
// compute, their writes and wakes landing late, at random. Does everybody end, is no
// place written that is still in use, does no word come to a command that is over, and
// does every row meet every key it sees once? Argument: what to break, to see that this
// finds it.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include "attention/flow.h"

using namespace nn;

namespace {
    constexpr uint32_t kRounds = 7;

    enum Cell : uint32_t {
        kKeys,     // blocks of keys read by mover A
        kValues,   // and of values by mover B
        kQueries,  // runs whose queries are read
        kUsed,     // blocks compute is done with
        kFreed,    // and mover B, which hands them on
        kMade,     // rounds whose states compute has made for mover B
        kJoined,   // runs whose arrivals compute is done with
        kSent,     // and whose states have left
        kEnded,    // runs whose rows compute has divided
        kWritten,  // and mover B has written
        kLeft,     // roles that have ended the command
        kCame,     // from here on told by other cores: blocks of keys handed on
        kRoom,     // blocks the core after can take
        kStates,   // by round: runs' states that came
        kReady = kStates + kRounds,  // by round: runs the core there can take
        kCells = kReady + kRounds
    };

    // What a core does at once: compute, mover A, and what mover B goes round between.
    enum Role : uint32_t { kCompute, kReads, kReadsValues, kPasses, kWrites, kRoles };

    using State = std::vector<uint8_t>;  // of a row: how often it met each key

    struct Block {
        uint32_t command = ~0u, head = ~0u, first = 0, count = 0;
        uint32_t halves = 0;  // keys, values: 2 where it is whole; 0: free
    };

    struct Arrival {
        State state;
        bool busy = false;
    };

    struct Core {
        uint32_t cells[kFlowOpen][kCells] = {};
        uint32_t left = 0;  // commands it has ended
        Block slots[2];
        std::vector<State> states[2];          // rows * states, of two runs
        std::map<uint32_t, Arrival> arrivals;  // by round << 16 | row of the run
    };

    struct Step {
        std::function<bool()> ready;
        std::function<void()> act;
    };

    struct Actor {
        std::vector<Step> steps;
        size_t at = 0;
        std::deque<std::function<void()>> sent;  // in order, not there yet
    };

    const char* g_broken = "";

    bool broken(const char* what) {
        return std::strcmp(g_broken, what) == 0;
    }

    class Grid {
    public:
        Grid(const std::vector<Flow>& commands, uint32_t cores, uint32_t seed) :
            commands_(commands),
            open_(broken("words") ? 1 : kFlowOpen),
            random_(seed),
            cores_(cores),
            actors_(cores * kRoles),
            done_(commands.size()) {
            for (uint32_t n = 0; n < commands_.size(); ++n) {
                const Flow& p = commands_[n];
                ended_.emplace_back(p.heads * p.rows);
                for (uint32_t core = 0; core < cores; ++core) {
                    deal(n, core);
                }
            }
        }

        // What went wrong; nullptr where nothing did.
        const char* run() {
            size_t open = 0;
            for (const Actor& actor : actors_) {
                open += actor.steps.size();
            }
            for (uint32_t still = 0; open != 0;) {
                bool moved = false;
                const size_t first = random_() % actors_.size();
                for (size_t i = 0; i < actors_.size() && wrong_ == nullptr; ++i) {
                    Actor& actor = actors_[(first + i) % actors_.size()];
                    moved |= !actor.sent.empty();
                    if (!actor.sent.empty() && random_() % 3 == 0) {
                        actor.sent.front()();
                        actor.sent.pop_front();
                    }
                    if (
                        actor.at == actor.steps.size() || !actor.steps[actor.at].ready()
                    ) {
                        continue;
                    }
                    moved = true;
                    if (random_() % 4 != 0) {
                        actor.steps[actor.at++].act();
                        --open;
                    }
                }
                if (wrong_ != nullptr) {
                    return wrong_;
                }
                // a delivery of the last pass may have ended a wait
                still = moved ? 0 : still + 1;
                if (still == 3) {
                    return "they wait for one another";
                }
            }
            for (const std::vector<uint32_t>& rows : ended_) {
                for (const uint32_t times : rows) {
                    if (times != 1) {
                        return "a row is not ended once";
                    }
                }
            }
            return nullptr;
        }

    private:
        void wrong(const char* why) {
            wrong_ = wrong_ == nullptr ? why : wrong_;
        }

        // The steps of core `core` in command `n`.
        void deal(uint32_t n, uint32_t core) {
            const Flow& p = commands_[n];
            const FlowSeat here = nn_seat_of(&p, core);
            const uint32_t line = here.line * p.across, words = n % open_;
            Core& mine = cores_[core];
            uint32_t* const cells = mine.cells[words];
            const auto on =
                [this, core](
                    Role role, std::function<bool()> ready, std::function<void()> act
                ) {
                    actors_[core * kRoles + role].steps.push_back({
                        std::move(ready),
                        std::move(act)
                    });
                };
            const auto has = [cells](uint32_t cell, uint32_t count) {
                return [=] {
                    return cells[cell] >= count;
                };
            };
            const auto always = [] {
                return true;
            };
            const auto nothing = [] {};
            const auto later = [this, core](Role role, std::function<void()> lands) {
                actors_[core * kRoles + role].sent.push_back(std::move(lands));
            };
            const auto wake = [=, this](Role role, uint32_t to, uint32_t cell) {
                later(role, [=, this] {
                    if (cores_[to].left > n) {
                        wrong("a word comes to a command that is over");
                    }
                    ++cores_[to].cells[words][cell];
                });
            };
            for (uint32_t role = 0; role < kRoles; ++role) {
                // the queue keeps so many open; and a core's roles end together
                on(
                    Role(role),
                    [=, this, &mine] {
                        return mine.left == n && (n < kFlowOpen || over(n - kFlowOpen));
                    },
                    nothing
                );
            }
            // what other cores tell this one: all of it must have come at the end
            std::vector<uint32_t> told(kCells);
            if (here.rows.count != 0) {
                std::vector<FlowRun> runs;
                for (FlowRuns of(p, here); of.next();) {
                    runs.push_back(of.run);
                }
                if (runs[0].ring > 1) {  // this core is in the command: a slot is free
                    on(kPasses, always, [=] {
                        wake(kPasses, runs[0].before, kRoom);
                    });
                }
                const FlowTree tree{p.across, here.at};
                for (uint32_t t = 0; t < tree.rounds(); ++t) {
                    if (gives_any(tree, runs[0], t, tree.from(t))) {
                        on(kPasses, always, [=] {
                            wake(kPasses, line + tree.from(t), kReady + t);
                        });
                    }
                }
                uint32_t block = 0, own = 0, made = 0;
                for (uint32_t j = 0; j < runs.size(); ++j) {
                    const FlowRun run = runs[j];
                    const uint32_t place = j % 2;
                    on(kReads, has(kEnded, j < 2 ? 0 : j - 1), [=, this] {
                        later(kReads, [=] {
                            ++cells[kQueries];
                        });
                    });
                    on(kCompute, has(kQueries, j + 1), nothing);
                    // a run's states in the place of the run before last
                    on(kCompute, has(kSent, j < 2 ? 0 : j - 1), [=, &mine] {
                        mine.states[place].assign(run.count * p.states, State(p.keys));
                    });
                    const uint32_t steps = run.ring * run.sweeps;
                    for (uint32_t s = 0; s < steps; ++s, ++block) {
                        const Band keys = flow_block(here, run, s);
                        const uint32_t slot = block % 2;
                        const uint32_t freed = block < 2 ? 0 : block - 1;
                        const Block what{
                            n, run.head / p.share, keys.first, keys.count, 1
                        };
                        std::function<bool()> there;
                        if (s % run.ring == 0) {
                            ++own;
                            for (const Role role : {kReads, kReadsValues}) {
                                on(role, has(kFreed, freed), [=, this] {
                                    later(role, [=, this] {
                                        fill(core, slot, what);
                                        ++cells[role == kReads ? kKeys : kValues];
                                    });
                                });
                            }
                            there = [=] {
                                return cells[kKeys] >= own && cells[kValues] >= own;
                            };
                        } else {
                            there = has(kCame, ++told[kCame]);
                        }
                        on(kCompute, there, [=, this] {
                            work(p, core, slot, run, what, place, s);
                            ++cells[kUsed];
                        });
                        on(kPasses, there, nothing);
                        if ((s + 1) % run.ring != 0) {  // the core after has it next
                            ++told[kRoom];
                            const uint32_t room = broken("room") ? 0 : told[kRoom];
                            on(kPasses, has(kRoom, room), [=, this] {
                                later(kPasses, [=, this] {
                                    fill(run.after, (slot + 1) % 2, what);
                                    fill(run.after, (slot + 1) % 2, what);
                                });
                                wake(kPasses, run.after, kCame);
                            });
                        }
                        on(kPasses, has(kUsed, block + 1), [=, &mine] {
                            mine.slots[slot].halves = 0;
                            ++cells[kFreed];
                            if (s + 2 < steps && (s + 2) % run.ring != 0) {
                                wake(kPasses, run.before, kRoom);
                            }
                        });
                    }
                    if (p.states > 1) {
                        on(kCompute, always, [=, this] {
                            join_own(p, core, run, place);
                        });
                    }
                    for (uint32_t t = 0; t < tree.rounds(); ++t) {
                        std::vector<uint32_t> out, in;
                        for (uint32_t i = 0; i < run.count; ++i) {
                            if (tree.gives(i, t)) {
                                out.push_back(i);
                            }
                            if (tree.takes(i, t)) {
                                in.push_back(i);
                            }
                        }
                        const auto give = [&] {
                            if (out.empty()) {
                                return;
                            }
                            on(kCompute, always, [=] {
                                ++cells[kMade];
                            });
                            on(kPasses, has(kMade, ++made), nothing);
                            on(kPasses, has(kReady + t, ++told[kReady + t]), [=, this] {
                                for (const uint32_t i : out) {
                                    const State state = (
                                        cores_[core].states[place][i * p.states]
                                    );
                                    later(kPasses, [=, this] {
                                        arrive(line + tree.to(t), t << 16 | i, state);
                                    });
                                }
                                wake(kPasses, line + tree.to(t), kStates + t);
                            });
                        };
                        const auto take = [&] {
                            if (in.empty()) {
                                return;
                            }
                            on(kCompute,
                               has(kStates + t, ++told[kStates + t]),
                               [=, this] {
                                   for (const uint32_t i : in) {
                                       join(p, core, t << 16 | i, i, place);
                                   }
                               });
                        };
                        if (broken("order")) {  // takes before it gives
                            take();
                            give();
                        } else {
                            give();
                            take();
                        }
                    }
                    on(kCompute, always, [=] {
                        ++cells[kJoined];
                    });
                    on(kPasses, has(kJoined, broken("ready") ? 0 : j + 1), [=] {
                        ++cells[kSent];
                        for (
                            uint32_t t = 0; j + 1 < runs.size() && t < tree.rounds();
                            ++t
                        ) {
                            if (gives_any(tree, runs[j + 1], t, tree.from(t))) {
                                wake(kPasses, line + tree.from(t), kReady + t);
                            }
                        }
                    });
                    // the results' one place: of the run before, written
                    on(kCompute, has(kWritten, j), [=, this] {
                        for (uint32_t i = 0; i < run.count; ++i) {
                            if (tree.ends(i)) {
                                end(n, core, run, i, place);
                            }
                        }
                        ++cells[kEnded];
                    });
                    on(kWrites, has(kEnded, j + 1), [=] {
                        ++cells[kWritten];
                    });
                }
            }
            for (uint32_t role = 0; role < kRoles; ++role) {
                Actor& actor = actors_[core * kRoles + role];
                on(
                    Role(role),
                    [&actor] {
                        return actor.sent.empty();  // what it sent has landed
                    },
                    [=, this] {
                        if (++cells[kLeft] == kRoles) {
                            leave(n, core, told);
                        }
                    }
                );
            }
        }

        // Whether the core `at` of this one's line hands on states of `run` in round t.
        static bool gives_any(
            const FlowTree& tree, const FlowRun& run, uint32_t t, uint32_t at
        ) {
            const FlowTree there{tree.across, at};
            for (uint32_t i = 0; i < run.count; ++i) {
                if (there.gives(i, t)) {
                    return true;
                }
            }
            return false;
        }

        bool over(uint32_t n) const {
            return done_[n] == cores_.size();
        }

        void leave(uint32_t n, uint32_t core, const std::vector<uint32_t>& told) {
            Core& mine = cores_[core];
            uint32_t* const cells = mine.cells[n % open_];
            for (uint32_t cell = kCame; cell < kCells; ++cell) {
                if (cells[cell] != told[cell]) {
                    return (
                        wrong("a core leaves with a word still to come, or too many")
                    );
                }
            }
            for (const Block& slot : mine.slots) {
                if (slot.halves != 0) {
                    return wrong("a core leaves with keys in use");
                }
            }
            std::fill_n(cells, kCells, 0);
            ++mine.left;
            ++done_[n];
        }

        // Half a block lands: its keys, or its values.
        void fill(uint32_t core, uint32_t slot, const Block& half) {
            Block& at = cores_[core].slots[slot];
            const bool same = (
                at.command == half.command && at.head == half.head &&
                at.first == half.first && at.halves == 1
            );
            if (at.halves != 0 && !same) {
                return wrong("a block of keys lands on one still in use");
            }
            const uint32_t halves = at.halves + 1;
            at = half;
            at.halves = halves;
        }

        void work(
            const Flow& p,
            uint32_t core,
            uint32_t slot,
            const FlowRun& run,
            const Block& keys,
            uint32_t place,
            uint32_t step
        ) {
            const Block& at = cores_[core].slots[slot];
            if (
                at.halves != 2 || at.command != keys.command || at.head != keys.head ||
                at.first != keys.first || at.count != keys.count
            ) {
                return wrong("a core works on other keys than it means");
            }
            for (uint32_t i = 0; i < run.count; ++i) {
                const uint32_t end = nn_seen(&p, run.first + i);
                for (
                    uint32_t k = keys.first; k < keys.first + keys.count && k < end; ++k
                ) {
                    const uint32_t which = (step + k / NN_AT_ONCE) % p.states;
                    ++cores_[core].states[place][i * p.states + which][k];
                }
            }
        }

        static void add(State& to, const State& from) {
            for (size_t k = 0; k < to.size(); ++k) {
                to[k] += from[k];
            }
        }

        void join_own(
            const Flow& p, uint32_t core, const FlowRun& run, uint32_t place
        ) {
            std::vector<State>& states = cores_[core].states[place];
            for (uint32_t i = 0; i < run.count; ++i) {
                for (uint32_t which = 1; which < p.states; ++which) {
                    add(states[i * p.states], states[i * p.states + which]);
                }
            }
        }

        void arrive(uint32_t core, uint32_t place, const State& state) {
            Arrival& at = cores_[core].arrivals[place];
            if (at.busy) {
                wrong("a state lands on one not yet joined");
            }
            at = {state, true};
        }

        void join(
            const Flow& p, uint32_t core, uint32_t place, uint32_t row, uint32_t states
        ) {
            Arrival& at = cores_[core].arrivals[place];
            if (!at.busy) {
                return wrong("a core joins a state that did not come");
            }
            add(cores_[core].states[states][row * p.states], at.state);
            at.busy = false;
        }

        void end(
            uint32_t n, uint32_t core, const FlowRun& run, uint32_t row, uint32_t states
        ) {
            const Flow& p = commands_[n];
            const State& state = cores_[core].states[states][row * p.states];
            for (uint32_t k = 0; k < p.keys; ++k) {
                if (state[k] != (k < nn_seen(&p, run.first + row))) {
                    return wrong("a row did not meet each key it sees once");
                }
            }
            ++ended_[n][run.head * p.rows + run.first + row];
        }

        const std::vector<Flow> commands_;
        const uint32_t open_;
        std::mt19937 random_;
        std::vector<Core> cores_;
        std::vector<Actor> actors_;
        std::vector<std::vector<uint32_t>> ended_;
        std::vector<uint32_t> done_;  // cores that have left each command
        const char* wrong_ = nullptr;
    };
}  // namespace

int main(int count, char** given) {
    g_broken = count > 1 ? given[1] : "";
    std::mt19937 random(1);
    const auto up_to = [&](uint32_t n) {
        return 1 + uint32_t(random() % n);
    };
    uint32_t shapes = 0, rings = 0, trees = 0, several = 0, sweeps = 0, dealt = 0;
    for (int i = 0; i < 800; ++i) {
        const uint32_t cores = i % 4 == 0 ? 120 : up_to(30);
        std::vector<Flow> commands;
        for (uint32_t n = up_to(i % 6 == 0 ? 12 : 4); n != 0; --n) {
            nn_shapes s{};
            s.share = up_to(8) == 1 ? 2 : 1;
            s.heads = s.share * up_to(i % 3 == 0 ? 30 : i % 3 == 1 ? 12 : 2);
            s.rows = up_to(i % 4 == 1 ? 1 : 20);
            s.keys = up_to(i % 5 == 0 ? 60 : 16);
            s.head = s.value = 2;
            s.block = up_to(12);
            s.held = up_to(13);
            s.causal = random() % 2;
            s.cores = cores;
            Flow p = nn_schedule(&s);
            if (random() % 3 != 0) {  // any other deal has to be right too
                p.across = up_to(nn_least(nn_least(s.keys, cores), 40));
                p.lines = nn_least(cores / p.across, s.heads * s.rows);
                p.lines = random() % 2 ? p.lines : up_to(p.lines);
                p.ring = up_to(8);
                p.states = up_to(3);
            } else {
                ++dealt;
            }
            // Told first: what fails ends the program.
            std::printf(
                "%u heads (%u share keys), %u rows, %u keys%s: %u lines of %u, rings "
                "of "
                "%u, blocks of %u, %u rows held, %u states\n",
                p.heads,
                p.share,
                p.rows,
                p.keys,
                p.causal ? ", causal" : "",
                p.lines,
                p.across,
                p.ring,
                p.block_keys,
                p.block_rows,
                p.states
            );
            bool ring = false, runs = false, swept = false;
            for (uint32_t core = 0; core < uint32_t(p.lines) * p.across; ++core) {
                const FlowSeat here = nn_seat_of(&p, core);
                FlowRuns of(p, here);
                if (here.rows.count != 0 && of.next()) {
                    ring |= of.run.ring > 2;
                    swept |= of.run.ring > 1 && of.run.sweeps > 1;
                    runs |= of.next();
                }
            }
            ++shapes;
            rings += ring;
            sweeps += swept;
            several += runs;
            trees += p.across > 2;
            commands.push_back(p);
        }
        const char* wrong = Grid(commands, cores, i).run();
        std::printf(
            "%zu commands on %u cores: %s\n",
            commands.size(),
            cores,
            wrong != nullptr ? wrong : "right"
        );
        if (wrong != nullptr) {
            return 1;
        }
    }
    std::printf(
        "%u commands, %u as scheduled: %u with rings, %u of them swept, %u with trees, "
        "%u with several runs a core\n",
        shapes,
        dealt,
        rings,
        sweeps,
        trees,
        several
    );
    return rings < 50 || sweeps < 50 || trees < 50 || several < 50;
}
