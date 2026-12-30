// The waits of an attention's flow (attention/flow.h), run for whole grids: mover A,
// mover B and compute of every core, their writes and wakes landing late, at random.
// Does everybody end, is no place written that is still in use, and does every row
// meet every key it sees once? Argument: what to break, to see that this finds it.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <vector>

#include "attention/flow.h"

using namespace nn;

namespace {
    constexpr uint32_t kRounds = 7;

    enum Cell : uint32_t {
        kOwn,                        // blocks of keys read by mover A
        kCame,                       // and handed on by the core before
        kRoom,                       // blocks the core after can take
        kUsed,                       // blocks compute is done with
        kFreed,                      // and mover B, which hands them on
        kMade,                       // rounds whose states compute has made for mover B
        kSent,                       // runs whose states have left
        kJoined,                     // runs whose arrivals compute is done with
        kStates,                     // by round: runs' states that came
        kReady = kStates + kRounds,  // by round: runs the core there can take
        kCells = kReady + kRounds
    };

    using State = std::vector<uint8_t>;  // of a row: how often it met each key

    struct Block {
        uint32_t head = ~0u, first = 0, count = 0;
        bool busy = false;
    };

    struct Arrival {
        State state;
        bool busy = false;
    };

    struct Core {
        uint32_t cells[kCells] = {};
        Block slots[2];
        std::vector<State> states[2];
        std::map<uint32_t, Arrival> arrivals;  // by round << 16 | row of the run
    };

    // A step of a CPU: once `cell` of its core has counted to `count`, it acts.
    struct Step {
        uint32_t cell, count;
        std::function<void()> act;
    };

    struct Cpu {
        uint32_t core;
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
        Grid(const Flow& p, uint32_t seed) :
            p_(p), random_(seed), cores_(p.lines * p.across), ended_(p.heads * p.rows) {
            for (uint32_t core = 0; core < cores_.size(); ++core) {
                deal(core);
            }
        }

        // What went wrong; nullptr where nothing did.
        const char* run() {
            size_t open = 0;
            for (const Cpu& cpu : cpus_) {
                open += cpu.steps.size();
            }
            while (open != 0) {
                bool moved = false;
                const size_t first = random_() % cpus_.size();
                for (size_t i = 0; i < cpus_.size() && wrong_ == nullptr; ++i) {
                    Cpu& cpu = cpus_[(first + i) % cpus_.size()];
                    if (!cpu.sent.empty() && random_() % 3 == 0) {
                        cpu.sent.front()();
                        cpu.sent.pop_front();
                    }
                    moved |= !cpu.sent.empty();
                    if (cpu.at == cpu.steps.size()) {
                        continue;
                    }
                    const Step& step = cpu.steps[cpu.at];
                    if (cores_[cpu.core].cells[step.cell] < step.count) {
                        continue;
                    }
                    moved = true;
                    if (random_() % 4 != 0) {
                        step.act();
                        ++cpu.at;
                        --open;
                    }
                }
                if (wrong_ != nullptr) {
                    return wrong_;
                }
                if (!moved && open != 0) {
                    // a delivery of this pass may have ended a wait
                    if (++still_ == 3) {
                        return "they wait for one another";
                    }
                } else {
                    still_ = 0;
                }
            }
            for (uint32_t row = 0; row < ended_.size(); ++row) {
                if (ended_[row] != 1) {
                    return "a row is not ended once";
                }
            }
            return nullptr;
        }

    private:
        void wrong(const char* why) {
            wrong_ = wrong_ == nullptr ? why : wrong_;
        }

        void deal(uint32_t core) {
            const FlowSeat here(p_, core);
            if (!here.in) {
                return;
            }
            const FlowTree tree{p_.across, here.at};
            const uint32_t line = here.line * p_.across;
            Core& mine = cores_[core];
            const size_t a = cpus_.size(), b = a + 1, c = a + 2;
            for (uint32_t i = 0; i < 3; ++i) {
                cpus_.push_back({core, {}, 0, {}});
            }
            const auto on =
                [this](
                    size_t cpu, uint32_t cell, uint32_t count, std::function<void()> act
                ) {
                    cpus_[cpu].steps.push_back({cell, count, std::move(act)});
                };
            const auto later = [this](size_t cpu, std::function<void()> lands) {
                cpus_[cpu].sent.push_back(std::move(lands));
            };
            const auto wake = [this, later](size_t cpu, uint32_t to, uint32_t cell) {
                later(cpu, [this, to, cell] {
                    ++cores_[to].cells[cell];
                });
            };
            const auto nothing = [] {};

            std::vector<FlowRun> runs;
            for (FlowRuns of(p_, here); of.next();) {
                runs.push_back(of.run);
            }
            if (runs[0].ring > 1) {  // this core is in the command: a slot is free
                on(b, kOwn, 0, [=] {
                    wake(b, runs[0].before, kRoom);
                });
            }
            for (uint32_t t = 0; t < tree.rounds(); ++t) {
                on(b, kOwn, 0, [=] {
                    wake(b, line + tree.from(t), kReady + t);
                });
            }
            uint32_t block = 0, came = 0, made = 0;
            uint32_t states[kRounds] = {};
            for (uint32_t j = 0; j < runs.size(); ++j) {
                const FlowRun run = runs[j];
                // mover A: its own part of the keys, into the slot two blocks back
                const Band own = flow_block(here, run, 0);
                const uint32_t slot = block % 2, need = block < 2 ? 0 : block - 1;
                on(a, kFreed, need, [=, this] {
                    later(a, [=, this] {
                        fill(core, slot, {run.head, own.first, own.count, true});
                        ++cores_[core].cells[kOwn];
                    });
                });
                // compute: a run's states in the place of the run before last
                on(c, kSent, j < 2 ? 0 : j - 1, [=, this, &mine] {
                    mine.states[j % 2].assign(run.count, State(p_.keys));
                });
                for (uint32_t s = 0; s < run.ring; ++s, ++block) {
                    const uint32_t cell = s == 0 ? kOwn : kCame;
                    const uint32_t count = s == 0 ? j + 1 : ++came;
                    const Band keys = flow_block(here, run, s);
                    const uint32_t from = block % 2;
                    on(c, cell, count, [=, this] {
                        work(core, from, run, keys, j % 2);
                        ++cores_[core].cells[kUsed];
                    });
                    on(b, cell, count, nothing);
                    if (s + 1 < run.ring) {
                        const uint32_t room = broken("room") ? 0 : s + 1;
                        on(b, kRoom, room, [=, this] {
                            const Block all = cores_[core].slots[from];
                            later(b, [=, this] {
                                fill(run.after, (from + 1) % 2, all);
                            });
                            wake(b, run.after, kCame);
                        });
                    }
                    on(b, kUsed, block + 1, [=, this] {
                        cores_[core].slots[from].busy = false;
                        ++cores_[core].cells[kFreed];
                        if (s + 2 < run.ring) {
                            wake(b, run.before, kRoom);
                        }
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
                        on(c, kOwn, 0, [this, core] {
                            ++cores_[core].cells[kMade];
                        });
                        ++made;
                        on(b, kMade, made, nothing);
                        on(b, kReady + t, j + 1, [=, this] {
                            for (const uint32_t i : out) {
                                const State state = cores_[core].states[j % 2][i];
                                later(b, [=, this] {
                                    arrive(line + tree.to(t), t << 16 | i, state);
                                });
                            }
                            wake(b, line + tree.to(t), kStates + t);
                        });
                    };
                    const auto take = [&] {
                        if (!in.empty()) {
                            on(c, kStates + t, ++states[t], [=, this] {
                                for (const uint32_t i : in) {
                                    join(core, t << 16 | i, i, j % 2);
                                }
                            });
                        }
                    };
                    if (broken("order")) {  // takes before it gives
                        take();
                        give();
                    } else {
                        give();
                        take();
                    }
                }
                on(c, kOwn, 0, [=, this] {
                    for (uint32_t i = 0; i < run.count; ++i) {
                        if (tree.ends(i)) {
                            end(core, run, i, j % 2);
                        }
                    }
                    ++cores_[core].cells[kJoined];
                });
                on(b, kJoined, broken("ready") ? 0 : j + 1, [=, this] {
                    ++cores_[core].cells[kSent];
                    for (
                        uint32_t t = 0; j + 1 < runs.size() && t < tree.rounds(); ++t
                    ) {
                        wake(b, line + tree.from(t), kReady + t);
                    }
                });
            }
        }

        void fill(uint32_t core, uint32_t slot, Block with) {
            Block& at = cores_[core].slots[slot];
            if (at.busy) {
                wrong("a block of keys lands on one still in use");
            }
            at = with;
            at.busy = true;
        }

        void work(
            uint32_t core, uint32_t slot, const FlowRun& run, Band keys, uint32_t place
        ) {
            const Block& at = cores_[core].slots[slot];
            if (
                !at.busy || at.head != run.head || at.first != keys.first ||
                at.count != keys.count
            ) {
                return wrong("a core works on other keys than it means");
            }
            for (uint32_t i = 0; i < run.count; ++i) {
                const uint32_t end = p_.seen(run.first + i);
                for (
                    uint32_t k = keys.first; k < keys.first + keys.count && k < end; ++k
                ) {
                    ++cores_[core].states[place][i][k];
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

        void join(uint32_t core, uint32_t place, uint32_t row, uint32_t states) {
            Arrival& at = cores_[core].arrivals[place];
            if (!at.busy) {
                return wrong("a core joins a state that did not come");
            }
            State& to = cores_[core].states[states][row];
            for (uint32_t k = 0; k < p_.keys; ++k) {
                to[k] += at.state[k];
            }
            at.busy = false;
        }

        void end(uint32_t core, const FlowRun& run, uint32_t row, uint32_t states) {
            const State& state = cores_[core].states[states][row];
            for (uint32_t k = 0; k < p_.keys; ++k) {
                if (state[k] != (k < p_.seen(run.first + row))) {
                    return wrong("a row did not meet each key it sees once");
                }
            }
            ++ended_[run.head * p_.rows + run.first + row];
        }

        const Flow p_;
        std::mt19937 random_;
        std::vector<Core> cores_;
        std::vector<Cpu> cpus_;
        std::vector<uint32_t> ended_;
        const char* wrong_ = nullptr;
        int still_ = 0;
    };
}  // namespace

int main(int count, char** given) {
    g_broken = count > 1 ? given[1] : "";
    std::mt19937 random(1);
    const auto up_to = [&](uint32_t n) {
        return 1 + uint32_t(random() % n);
    };
    uint32_t rings = 0, trees = 0, many = 0;
    for (int i = 0; i < 600; ++i) {
        Flow p{};
        p.heads = up_to(i % 3 == 0 ? 40 : i % 3 == 1 ? 12 : 2);
        p.rows = up_to(i % 4 == 0 ? 1 : 20);
        p.keys = up_to(i % 5 == 0 ? 60 : 16);
        p.across = up_to(p.keys < 12 ? p.keys : 12);
        const uint32_t most = 120 / p.across, all = p.heads * p.rows;
        p.lines = all < most ? all : most;  // as the plan does
        if (i % 2) {
            p.lines = up_to(p.lines);
        }
        p.ring = up_to(8);
        p.causal = random() % 2;
        // Told first: what fails ends the program.
        std::printf(
            "%u heads, %u rows, %u keys%s: %u lines of %u, rings of %u: ",
            p.heads,
            p.rows,
            p.keys,
            p.causal ? ", causal" : "",
            p.lines,
            p.across,
            p.ring
        );
        const char* wrong = Grid(p, i).run();
        std::puts(wrong != nullptr ? wrong : "right");
        if (wrong != nullptr) {
            return 1;
        }
        bool ring = false, several = false;
        for (uint32_t core = 0; core < uint32_t(p.lines) * p.across; ++core) {
            const FlowSeat here(p, core);
            FlowRuns runs(p, here);
            if (here.in && runs.next()) {
                ring |= runs.run.ring > 2;
                several |= runs.next();
            }
        }
        rings += ring;
        many += several;
        trees += p.across > 2;
    }
    std::printf(
        "%u with rings, %u with trees, %u with several heads a core\n",
        rings,
        trees,
        many
    );
    return rings < 50 || trees < 50 || many < 50;
}
