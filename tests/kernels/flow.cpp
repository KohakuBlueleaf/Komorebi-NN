// The waits of an attention's flow (attention/flow.h), run for whole grids and several
// commands behind one another with nothing between them: every core's movers and
// compute, their writes and wakes landing late, at random. Does everybody end, is no
// place written that is still in use, does no word come to a command that is over, and
// does every row meet every key it sees once? Argument: what to break, to see that this
// finds it.
#include <algorithm>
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
    constexpr uint32_t kRounds = 7, kSteps = 4;  // of a block, at most

    enum Cell : uint32_t {
        kKeys,                     // steps of keys read by mover A
        kValues,                   // and of values by mover B
        kQueries,                  // runs whose queries are read
        kUsed,                     // steps compute is done with
        kFreed,                    // the block that mover B is not done with
        kHanded,                   // by side: steps handed on, and gone
        kMade = kHanded + kSides,  // rounds whose states compute has made for mover B
        kJoined,                   // runs whose arrivals compute is done with
        kSent,                     // and whose states have left
        kEnded,                    // runs whose rows compute has divided
        kWritten,                  // and mover B has written
        kLeft,                     // roles that have ended the command
        kCame,  // from here on told by other cores; by side: steps handed on
        kStates = kCame + kSides,    // by round: runs' states that came
        kReady = kStates + kRounds,  // by round: runs the core there can take
        kRoom = kReady + kRounds,    // by side: blocks that have a place there
        kCells = kRoom + kSides
    };

    // What a core does at once: compute, mover A, and what mover B goes round between.
    enum Role : uint32_t {
        kCompute,
        kReads,
        kReadsValues,
        kPasses,
        kWrites,
        kHands,  // by side
        kFrees = kHands + kSides,
        kTells,
        kRoles
    };

    using State = std::vector<uint8_t>;  // of a row: how often it met each key

    // A step of keys in its place.
    struct Keys {
        uint32_t command = ~0u, head = ~0u, first = 0;
        uint32_t halves = 0;  // keys, values: 2 where it is whole; 0: free
    };

    struct Arrival {
        State state;
        bool busy = false;
    };

    struct Core {
        uint32_t cells[kFlowOpen][kCells] = {};
        uint32_t left = 0;  // commands it has ended
        Keys slots[kKeySlots][kSteps];
        uint32_t told[kSides] = {};            // what the sides know of its places
        std::vector<State> states[2];          // of the rows of two runs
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
            const size_t slow = random_() % cores_.size();  // it seldom acts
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
                    const bool seldom = (
                        size_t(&actor - actors_.data()) / kRoles == slow
                    );
                    if (seldom ? random_() % 40 == 0 : random_() % 4 != 0) {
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
            const auto wake = [=, this](
                uint32_t role, uint32_t to, uint32_t cell, uint32_t by = 1
            ) {
                later(Role(role), [=, this] {
                    if (cores_[to].left > n) {
                        wrong("a word comes to a command that is over");
                    }
                    cores_[to].cells[words][cell] += by;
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
            if (here.keys.count != 0) {
                std::vector<FlowRun> runs;
                for (FlowRuns of(p, here); of.next();) {
                    runs.push_back(of.run);
                }
                std::vector<FlowSteps> steps;  // of keys
                std::vector<bool> closes;      // the last of its block
                FlowSights sights(p, here);
                for (FlowSteps at(sights); at.next();) {
                    if (!at.queries) {
                        steps.push_back(at);
                    }
                }
                for (size_t i = 0; i < steps.size(); ++i) {
                    closes.push_back(
                        i + 1 == steps.size() || steps[i + 1].block != steps[i].block
                    );
                }
                on(kFrees, always, [=] {
                    cells[kFreed] = steps.empty() ? 0 : steps[0].block;
                });
                share_keys(n, core, steps, closes, on, wake, told);
                const FlowTree tree{p.across, here.at};
                for (uint32_t t = 0; t < tree.rounds(); ++t) {
                    if (gives_any(tree, runs[0], t, tree.from(t))) {
                        on(kPasses, always, [=] {
                            wake(kPasses, line + tree.from(t), kReady + t);
                        });
                    }
                }
                uint32_t next = 0, made = 0;
                for (uint32_t j = 0; j < runs.size(); ++j) {
                    const FlowRun run = runs[j];
                    const uint32_t place = j % 2;
                    on(kCompute, has(kQueries, j + 1), nothing);
                    // a run's states in the place of the run before last
                    on(kCompute, has(kSent, j < 2 ? 0 : j - 1), [=, &mine] {
                        mine.states[place].assign(run.count, State(p.keys));
                    });
                    for (; next < steps.size(); ++next) {
                        const FlowSteps at = steps[next];
                        if (at.run.number != run.number) {
                            break;
                        }
                        const uint32_t slot = at.place();
                        on(kCompute, there(cells, steps, next), [=, this] {
                            work(n, core, at, slot, place);
                        });
                        if (closes[next]) {
                            on(kCompute, always, [=] {
                                cells[kUsed] = at.number + 1;
                            });
                        }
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
                                    const State state = cores_[core].states[place][i];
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
                                       join(core, t << 16 | i, i, place);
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

        // Step `i` of a core's lies there whole.
        static std::function<bool()> there(
            const uint32_t* cells, const std::vector<FlowSteps>& steps, uint32_t i
        ) {
            const FlowSteps& at = steps[i];
            if (at.mine) {
                return [cells, own = at.own] {
                    return cells[kKeys] >= own && cells[kValues] >= own;
                };
            }
            const uint32_t side = at.from[kBefore] ? kBefore : kAfter;
            uint32_t came = 0;
            for (uint32_t j = 0; j <= i; ++j) {
                came += steps[j].from[side];
            }
            return [=] {
                return cells[kCame + side] >= came;
            };
        }

        // What a core reads of keys, hands on to its sides and tells them of its
        // places.
        template <typename On, typename Wake>
        void share_keys(
            uint32_t n,
            uint32_t core,
            const std::vector<FlowSteps>& steps,
            const std::vector<bool>& closes,
            const On& on,
            const Wake& wake,
            std::vector<uint32_t>& told
        ) {
            const Flow& p = commands_[n];
            Core& mine = cores_[core];
            uint32_t* const cells = mine.cells[n % open_];
            const uint32_t held = kKeySlots + broken("early");
            uint32_t handed[kSides] = {};

            struct Hand {
                uint32_t key;  // the order in which a mover standing at one goes
                uint32_t step, side;
            };

            std::vector<Hand> hands;
            uint32_t runs = 0;

            struct There {
                uint32_t own = 0, came[kSides] = {};
            };

            There all, before;  // the steps so far, and those of the blocks before
            uint32_t block = 0;
            const FlowSeat here = nn_seat_of(&p, core);
            FlowSights sights(p, here);
            for (FlowSteps at(sights); at.next();) {
                const uint32_t slot = at.place();
                if (at.block != block) {
                    block = at.block;
                    before = all;
                }
                for (const Role role : {kReads, kReadsValues}) {
                    if (at.queries ? role != kReads : !at.mine) {
                        continue;
                    }
                    const uint32_t ended = runs < 2 ? 0 : runs - 1;
                    on(
                        role,
                        [=] {
                            const uint32_t own = (
                                role == kReads ? cells[kKeys] : cells[kValues]
                            );
                            return (
                                (
                                    own >= before.own &&
                                    cells[kCame + kBefore] >= before.came[kBefore] &&
                                    cells[kCame + kAfter] >= before.came[kAfter]
                                ) &&
                                (
                                    at.queries
                                        ? cells[kEnded] >= ended
                                        : at.block < held ||
                                            cells[kFreed] > at.block - held
                                )
                            );
                        },
                        [=, this] {
                            actors_[core * kRoles + role].sent.push_back([=, this] {
                                if (!at.queries) {
                                    fill(n, core, at, slot);
                                }
                                ++cells
                                    [
                                        at.queries
                                            ? kQueries
                                            : role == kReads
                                                ? kKeys
                                                : kValues
                                    ];
                            });
                        }
                    );
                }
                if (!at.queries) {
                    all.own = at.own;
                    all.came[kBefore] += at.from[kBefore];
                    all.came[kAfter] += at.from[kAfter];
                }
                runs += at.queries;
            }
            for (uint32_t i = 0; i < steps.size(); ++i) {
                const FlowSteps at = steps[i];
                for (uint32_t side = 0; side < kSides; ++side) {
                    if (at.to[side]) {
                        // two that stand each at the other
                        const bool other = (core / p.across + side) % 2 != 0;
                        hands.push_back({
                            at.block + (other ? kKeySlots + 1 : 0),
                            i,
                            side
                        });
                    }
                    told[kCame + side] += at.from[side];
                }
            }
            if (broken("stands")) {  // one mover, at a side until that has its step
                std::stable_sort(
                    hands.begin(), hands.end(), [](const Hand& a, const Hand& b) {
                        return a.key < b.key;
                    }
                );
            }
            for (const Hand& hand : hands) {
                const FlowSteps at = steps[hand.step];
                const uint32_t side = hand.side;
                const uint32_t to = side == kBefore ? core - p.across : core + p.across;
                const Role role = Role(broken("stands") ? kHands : kHands + side);
                const uint32_t number = number_at(n, core, at, side);
                const uint32_t slot = (
                    (broken("places") ? at.block : number) % kKeySlots
                );
                const uint32_t room = broken("numbers") ? at.block : number;
                const auto has = there(cells, steps, hand.step);
                on(
                    role,
                    [=] {
                        return has() && (cells[kRoom + side] > room || broken("room"));
                    },
                    [=, this] {
                        actors_[core * kRoles + role].sent.push_back([=, this] {
                            fill(n, to, at, slot);
                            fill(n, to, at, slot);
                            ++cells[kHanded + side];
                        });
                        wake(role, to, kCame + (side == kBefore ? kAfter : kBefore), 1);
                    }
                );
            }
            for (uint32_t i = 0; i < steps.size(); ++i) {
                const FlowSteps at = steps[i];
                const uint32_t slot = at.place();
                handed[kBefore] += at.to[kBefore];
                handed[kAfter] += at.to[kAfter];
                on(
                    kFrees,
                    [=, before = handed[kBefore], after = handed[kAfter]] {
                        return (
                            cells[kUsed] > at.number &&
                            cells[kHanded + kBefore] >= before &&
                            cells[kHanded + kAfter] >= after
                        );
                    },
                    [
                        =,
                        &mine,
                        next = closes[i] && i + 1 < steps.size()
                            ? steps[i + 1].block
                            : at.block
                    ] {
                        mine.slots[slot][at.step].halves = (
                            0
                        );
                        cells[kFreed] = next;
                    }
                );
                if (at.mine) {
                    continue;
                }
                const uint32_t side = at.from[kBefore] ? kBefore : kAfter;
                const uint32_t to = side == kBefore ? core - p.across : core + p.across;
                on(
                    kTells,
                    [=, &mine] {
                        return (
                            mine.told[side] > at.block ||
                            cells[kFreed] + kKeySlots > at.block
                        );
                    },
                    [=, this, &mine] {
                        const uint32_t now = cells[kFreed] + kKeySlots;
                        if (mine.told[side] <= at.block) {
                            const uint32_t word = side == kBefore ? kAfter : kBefore;
                            wake(kTells, to, kRoom + word, now - mine.told[side]);
                            mine.told[side] = now;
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
            for (uint32_t cell = kCame; cell < kRoom; ++cell) {
                if (cells[cell] != told[cell]) {
                    return (
                        wrong("a core leaves with a word still to come, or too many")
                    );
                }
            }
            for (const auto& slot : mine.slots) {
                for (const Keys& step : slot) {
                    if (step.halves != 0) {
                        return wrong("a core leaves with keys in use");
                    }
                }
            }
            std::fill_n(mine.told, kSides, 0);
            std::fill_n(cells, kCells, 0);
            ++mine.left;
            ++done_[n];
        }

        // Half a step of keys lands: k, or v.
        void fill(uint32_t n, uint32_t core, const FlowSteps& step, uint32_t slot) {
            Keys& at = cores_[core].slots[slot][step.step];
            const Keys half{
                n,
                step.run.head / commands_[n].share,
                step.keys.first + step.step * kStep,
                1
            };
            const bool same = (
                at.command == half.command && at.head == half.head &&
                at.first == half.first && at.halves == 1
            );
            if (at.halves != 0 && !same) {
                return wrong("a step of keys lands on one still in use");
            }
            at = {half.command, half.head, half.first, at.halves + 1};
        }

        // The number that the block of `step` has at a side of core `core`.
        uint32_t number_at(
            uint32_t n, uint32_t core, const FlowSteps& step, uint32_t side
        ) const {
            if (!broken("chains")) {
                return step.number_at(side);
            }
            // counted only where the two hand keys on to one another
            const Flow& p = commands_[n];
            const FlowSeat here = nn_seat_of(&p, core);
            const uint32_t there = side == kBefore ? here.line - 1 : here.line + 1;
            FlowSights sights(p, here);
            uint32_t blocks = step.number_at(side);
            for (uint32_t number = 0; number < step.run.number; ++number) {
                const FlowSights::Sight& at = sights.of(number);
                blocks -= at.run.has(there) ? 0 : at.uses[side];
            }
            return blocks;
        }

        void work(
            uint32_t n,
            uint32_t core,
            const FlowSteps& step,
            uint32_t slot,
            uint32_t place
        ) {
            const Flow& p = commands_[n];
            const Keys& at = cores_[core].slots[slot][step.step];
            const uint32_t first = step.keys.first + step.step * kStep;
            if (
                at.halves != 2 || at.command != n ||
                at.head != step.run.head / p.share || at.first != first
            ) {
                return wrong("a core works on other keys than it means");
            }
            const uint32_t last = step.keys.first + step.keys.count;
            for (uint32_t i = 0; i < step.run.count; ++i) {
                const uint32_t end = nn_least(nn_seen(&p, step.run.first + i), last);
                for (uint32_t k = first; k < first + kStep && k < end; ++k) {
                    ++cores_[core].states[place][i][k];
                }
            }
        }

        static void add(State& to, const State& from) {
            for (size_t k = 0; k < to.size(); ++k) {
                to[k] += from[k];
            }
        }

        void arrive(uint32_t core, uint32_t place, const State& state) {
            Arrival& at = cores_[core].arrivals[place];
            if (at.busy) {
                wrong("a state lands on one not yet joined");
            }
            at = {state, true};
        }

        void join(uint32_t core, uint32_t place, uint32_t row, uint32_t states) {
            Arrival& at = cores_[core].arrivals[place];
            if (!at.busy) {
                return wrong("a core joins a state that did not come");
            }
            add(cores_[core].states[states][row], at.state);
            at.busy = false;
        }

        void end(
            uint32_t n, uint32_t core, const FlowRun& run, uint32_t row, uint32_t states
        ) {
            const Flow& p = commands_[n];
            const State& state = cores_[core].states[states][row];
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
    uint32_t shapes = 0, chains = 0, trees = 0, several = 0, unlike = 0, dealt = 0;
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
            s.block = kStep * up_to(kSteps);
            // rows that fit: fewer with a tree, or none
            s.held[0] = up_to(13);
            for (uint32_t t = 1; t <= NN_MOST_ROUNDS; ++t) {
                s.held[t] = random() % (s.held[t - 1] + 1);
            }
            s.causal = random() % 2;
            s.cores = cores;
            uint64_t time;
            Flow p = nn_schedule(&s, &time);
            if (random() % 3 != 0) {  // any other deal has to be right too
                p.pairs = s.causal && random() % 2 != 0;
                const auto cut = [&] {
                    const uint32_t some = up_to(s.rows);
                    return p.pairs && some > 1 ? some / 2 * 2 : some;
                };
                p.pieces = cut();
                p.others = cut();
                p.full = random() % (s.heads / s.share + 1) * s.share;
                p.block_rows = nn_up(s.rows, nn_least(p.pieces, p.others));
                p.across = up_to(nn_least(nn_least(s.keys, cores), 40));
                const uint32_t units = (
                    p.full * nn_units(&p, p.pieces) +
                    (p.heads - p.full) * nn_units(&p, p.others)
                );
                p.lines = nn_least(cores / p.across, units);
                p.lines = random() % 2 ? p.lines : up_to(p.lines);
                p.chain = up_to(12);
                p.one_reads = !s.causal && random() % 2 != 0;
                p.first_keys = kStep * up_to(p.block_keys / kStep);
            } else {
                ++dealt;
            }
            // Told first: what fails ends the program.
            std::printf(
                "%u heads (%u share keys), %u rows, %u keys%s: %u lines of %u, chains "
                "of %u%s, %u pieces of %u heads, %u of others, blocks of %u, then %u\n",
                p.heads,
                p.share,
                p.rows,
                p.keys,
                p.pairs
                    ? ", causal in pairs"
                    : p.causal
                        ? ", causal"
                        : "",
                p.lines,
                p.across,
                p.chain,
                p.one_reads ? " with a reader each" : "",
                p.pieces,
                p.full,
                p.others,
                p.first_keys,
                p.block_keys
            );
            bool chain = false, runs = false, differs = false;
            for (uint32_t line = 0; line < p.lines; ++line) {
                uint32_t some = 0;
                for (FlowRuns of(p, line); of.next(); ++some) {
                    chain |= of.run.high - of.run.low > 2;
                    nn_run next;
                    if (line + 1 < of.run.high) {
                        nn_run_of(&p, line + 1, of.run.number, &next);
                        differs |= (
                            nn_seen(&p, of.run.first + of.run.count - 1) !=
                            nn_seen(&p, next.first + next.count - 1)
                        );
                    }
                }
                runs |= some > 1;
            }
            ++shapes;
            chains += chain;
            unlike += differs;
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
    // Every deal of small shapes, three in a row, on few cores and on a whole grid.
    uint32_t small = 0;
    for (const uint32_t cores : {1u, 2u, 3u, 5u, 12u, 120u}) {
        for (uint32_t at = 0; at < 2 * 5 * 5 * 5 * kSteps; ++at) {
            nn_shapes s{};
            s.share = 1;
            s.causal = at % 2;
            s.rows = 1 + at / 2 % 5;
            s.keys = 1 + at / 10 % 5;
            s.heads = 1 + at / 50 % 5;
            s.block = kStep * (1 + at / 250);
            s.head = s.value = 2;
            std::fill(std::begin(s.held), std::end(s.held), 13);
            s.cores = cores;
            uint64_t time;
            const Flow p = nn_schedule(&s, &time);
            const char* wrong = Grid({p, p, p}, cores, at).run();
            ++small;
            if (wrong != nullptr) {
                std::printf(
                    "%u heads, %u x %u%s on %u cores, blocks of %u: %u lines of %u, %u "
                    "pieces: %s\n",
                    s.heads,
                    s.rows,
                    s.keys,
                    s.causal ? ", causal" : "",
                    cores,
                    s.block,
                    p.lines,
                    p.across,
                    p.pieces,
                    wrong
                );
                return 1;
            }
        }
    }
    std::printf("%u small deals, all right\n", small);
    std::printf(
        "%u commands, %u as scheduled: %u with chains, %u whose lines see other keys, "
        "%u with trees, %u with several runs a core\n",
        shapes,
        dealt,
        chains,
        unlike,
        trees,
        several
    );
    return chains < 50 || unlike < 50 || trees < 50 || several < 50;
}
