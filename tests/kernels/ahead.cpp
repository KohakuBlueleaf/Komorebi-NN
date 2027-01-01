// Cores whose movers and compute each go on to the next command when their own part is
// done (common/ahead.h), run off the card for many commands in a row on groups that
// overlap: reads, writes and words from other cores land late, in any order, commands
// are given up in the middle, programs change. Does everybody end, does nobody touch
// room that is still in use, and does every command read what the ones before it wrote?
// Argument: what to break, to see that this finds it.
#include <coroutine>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <vector>

#include "common/ahead.h"

using namespace nn;

namespace {
    const char* g_broken = "";

    bool broken(const char* what) {
        return std::strcmp(g_broken, what) == 0;
    }

    constexpr uint32_t kArena = 64;   // units of the arena
    constexpr uint32_t kSlots = 6;    // of a command: pages in L1 at once
    constexpr uint32_t kNone = ~0u;
    constexpr uint32_t kCastAt = 1 + 2 * kSlots, kCastSlots = 2;  // of casts, in a core
    constexpr uint32_t kOperandAt = kCastAt + kCastSlots;  // from here to the end

    // ahead: as common/ahead.h has it. whole: that, and compute has no part in it.
    // meets: a kernel not changed; its movers end together and it takes all the arena.
    // casts: such a one whose cores write into one another's arena, in a ring: it waits
    // for every command before it.
    // change: the runtime changes the program, which needs every buffer even. served:
    // the runtime's too, a copy from or to the host: it touches no buffer of ours.
    enum Kind : uint32_t { kAhead, kWhole, kMeets, kCasts, kChange, kServed };

    constexpr bool takes_all(Kind kind) {
        return kind == kMeets || kind == kCasts;
    }

    struct Command {
        Kind kind;
        uint32_t first, cores, pages;  // a core's
        uint32_t need;                 // of the arena: the block, then `slots` pairs
        uint32_t slots;
        uint32_t from;                // the command whose pages it reads; kNone: none
        std::vector<uint32_t> after;  // those every core must have left before
        // One of them, or none: a page of its is read once that one is left, before the
        // rest of `after` (nn::wait_early), by mover B where it takes all the arena.
        uint32_t operand = kNone;
        bool by_b = false;
        bool stands = false;          // compute stops in it: it is given up
        bool spoilt = false;          // it or what it reads was given up
    };

    struct Ring {
        uint32_t pages;
        std::vector<uint32_t> words;
        uint32_t received = 0, acked = 0;  // of the buffer's life
        uint32_t ends[2] = {};             // received at a command's end, by its parity

        explicit Ring(uint32_t n) : pages(n), words(n) {
        }

        uint32_t unread() const {
            return received - acked;
        }
    };

    enum Role : uint32_t { kMoverA, kCompute, kMoverB, kRoles };

    struct Unit {  // what lies in a unit of the arena
        uint32_t command = kNone, page = 0, what = 0;
    };

    enum What : uint32_t { kBlock = 1, kSource, kMade, kCast, kOperand };

    struct Core {
        Ring job_c{1}, job_b{1}, work{8}, ready{8}, done{8}, freed{12}, drained{4},
            left_a{1}, left_b{1};
        std::vector<Unit> arena = std::vector<Unit>(kArena);
        Behind behind{};
        uint32_t finished[kRoles] = {};     // commands each has ended
        std::vector<bool> told;             // commands left everywhere, as known here
        std::vector<std::function<void()>> flying[kRoles];
        uint32_t reading = 0;  // A's reads under way
        uint32_t bringing = 0, brought = 0;  // B's, and the last command + 1 it read for
        uint32_t casting = 0;  // A's writes to other cores under way
        uint32_t came = 0, emptied = 0;  // words that others count up; 0 between commands
        uint32_t leaving = 0, landing = 0;  // B's writes not sent, not landed
        bool parked[kRoles] = {};
        bool loaded = false;  // mover A has begun nothing of ours since a load
    };

    struct Task {
        struct promise_type {
            std::function<bool()> ready;
            Task get_return_object() {
                return {std::coroutine_handle<promise_type>::from_promise(*this)};
            }
            std::suspend_always initial_suspend() {
                return {};
            }
            std::suspend_always final_suspend() noexcept {
                return {};
            }
            void return_void() {
            }
            void unhandled_exception() {
                std::terminate();
            }
        };
        std::coroutine_handle<promise_type> at;
    };

    struct When {
        std::function<bool()> ready;
        bool await_ready() {
            return false;
        }
        void await_suspend(std::coroutine_handle<Task::promise_type> at) {
            at.promise().ready = std::move(ready);
        }
        void await_resume() {
        }
    };

    struct Counts {
        uint32_t ahead = 0, beside = 0, waited = 0, stood = 0, changes = 0, early = 0;
    };

    class Grid {
    public:
        Grid(
            std::vector<Command> commands, uint32_t cores, uint32_t seed, Counts& counts
        ) :
            commands_(std::move(commands)),
            random_(seed),
            counts_(counts),
            cores_(cores),
            dram_(commands_.size()),
            out_(commands_.size()),
            abort_(commands_.size()) {
            for (uint32_t n = 0; n < commands_.size(); ++n) {
                dram_[n].assign(commands_[n].cores * commands_[n].pages, kNone);
            }
            for (uint32_t c = 0; c < cores; ++c) {
                cores_[c].told.assign(commands_.size(), false);
                tasks_.push_back(mover_a(c));
                tasks_.push_back(compute(c));
                tasks_.push_back(mover_b(c));
            }
        }

        ~Grid() {
            for (Task& task : tasks_) {
                task.at.destroy();
            }
        }

        const char* run() {
            for (uint32_t still = 0;;) {
                bool moved = false, all = true;
                const size_t first = random_() % tasks_.size();
                for (size_t i = 0; i < tasks_.size(); ++i) {
                    const size_t k = (first + i) % tasks_.size();
                    auto& flying = cores_[k / kRoles].flying[k % kRoles];
                    if (!flying.empty()) {
                        moved = true;
                        if (random_() % 4 == 0) {  // any of them may be the next
                            std::swap(flying[random_() % flying.size()], flying.back());
                            const auto lands = std::move(flying.back());
                            flying.pop_back();
                            lands();
                        }
                    }
                    auto at = tasks_[k].at;
                    if (at.done()) {
                        continue;
                    }
                    all = false;
                    if (at.promise().ready && !at.promise().ready()) {
                        continue;
                    }
                    moved = true;
                    if (random_() % 3 != 0) {
                        at.promise().ready = nullptr;
                        at.resume();
                    }
                    if (wrong_ != nullptr) {
                        return wrong_;
                    }
                }
                if (all && !moved) {
                    break;
                }
                still = moved ? 0 : still + 1;
                if (still == 3 && !give_up()) {
                    return "they wait for one another";
                }
            }
            for (uint32_t n = 0; n < commands_.size(); ++n) {
                for (uint32_t i = 0; i < dram_[n].size(); ++i) {
                    if (!commands_[n].spoilt && dram_[n][i] != n) {
                        return "a command's page is not written";
                    }
                }
            }
            return nullptr;
        }

    private:
        void wrong(const char* why) {
            wrong_ = wrong_ == nullptr ? why : wrong_;
        }

        // The dispatcher: the oldest command still open passes its deadline.
        bool give_up() {
            for (uint32_t n = 0; n < commands_.size(); ++n) {
                if (out_[n] != commands_[n].cores && !abort_[n]) {
                    if (!commands_[n].stands) {
                        return false;
                    }
                    ++counts_.stood;
                    abort_[n] = true;
                    return true;
                }
            }
            return false;
        }

        bool mine(uint32_t n, uint32_t core) const {
            const Command& p = commands_[n];
            return core >= p.first && core < p.first + p.cores;
        }

        // A wait of command n: over when it is ready, or the command is given up.
        When until(uint32_t n, std::function<bool()> ready) {
            return {[this, n, ready = std::move(ready)] {
                return abort_[n] || ready();
            }};
        }

        void push(Ring& ring, uint32_t word) {
            if (ring.unread() == ring.pages) {
                wrong("a token goes where one still lies");
            }
            ring.words[ring.received++ % ring.pages] = word;
        }

        uint32_t pop(Ring& ring) {
            if (ring.unread() == 0) {
                wrong("a token is taken that is not there");
            }
            return ring.words[ring.acked++ % ring.pages];
        }

        static bool has_room(const Ring& ring) {
            return ring.unread() < ring.pages;
        }

        // The runtime at a command's end on one role: the counts of what it fills, the
        // number it has ended; a command given up has its buffers cleared.
        void ends(Core& core, Role role, std::initializer_list<Ring*> fills) {
            const uint32_t index = core.finished[role] + 1;
            for (Ring* ring : fills) {
                ring->ends[index & 1] = ring->received;
            }
            core.finished[role] = index;
        }

        void put(Core& core, uint32_t at, Unit what) {
            if (at >= kArena) {
                return wrong("a page lies over the arena's end");
            }
            core.arena[at] = what;
        }

        void look(const Core& core, uint32_t at, uint32_t n, uint32_t page, What what) {
            const Unit& unit = core.arena[at % kArena];
            if (unit.command != n || unit.page != page || unit.what != what) {
                wrong("room is overwritten that is still in use");
            }
        }

        // One buffer as common/ahead.h asks for it.
        struct Side {
            Grid* grid;
            Core* core;
            Ring* ring;
            Role from;

            uint32_t unread() const {
                return ring->unread();
            }
            uint32_t pages() const {
                return broken("fits") ? ~0u : ring->pages;
            }
            bool out() const {
                return (
                    broken("compute") ||
                    (broken("met") && core->behind.bytes == 0) ||
                    core->finished[kCompute] >= core->finished[kMoverA]
                );
            }
            bool over() const {
                return (
                    !broken("ends") && core->finished[from] >= core->finished[kMoverA]
                );
            }
            uint32_t left() const {
                return ring->ends[core->finished[kMoverA] & 1] - ring->acked;
            }
            void pop() {
                // broken: all that is there at once
                const bool last = ring->acked % ring->pages == ring->pages - 1;
                if (broken("pieces") && last && ring->unread() > 1) {
                    grid->wrong("tokens are taken over the ring's end");
                }
                grid->pop(*ring);
            }
        };

        // Where a command with its room at `at` has the last of its operand.
        static uint32_t operand_at(const Command& p, uint32_t at) {
            return takes_all(p.kind) ? kArena - 1 : at + 1 + 2 * p.slots;
        }

        // Mover `role` asks for the page of its operand.
        void bring(
            Core& core, Role role, uint32_t n, uint32_t at, uint32_t& under_way
        ) {
            const Command& p = commands_[n];
            ++under_way;
            core.flying[role].push_back([=, this, &core, &p, &under_way] {
                const std::vector<uint32_t>& of = dram_[p.operand];
                if (!p.spoilt && of[n % of.size()] != p.operand) {
                    wrong("an operand is read before it is written");
                }
                const uint32_t last = operand_at(p, at);
                const uint32_t first = takes_all(p.kind) ? kOperandAt : last;
                for (uint32_t i = first; i <= last; ++i) {
                    put(core, i, {n, 0, kOperand});
                }
                core.brought = n + 1;
                --under_way;
            });
        }

        struct NoWait {};  // Ahead::told's: here a wait is co_await's

        Task mover_a(uint32_t c) {
            NoWait none;
            Core& core = cores_[c];
            for (uint32_t n = 0; n < commands_.size(); ++n) {
                if (!mine(n, c)) {
                    continue;
                }
                const Command& p = commands_[n];
                co_await When{[&core] {
                    return has_room(core.job_c) && has_room(core.job_b);
                }};
                push(core.job_c, n);
                push(core.job_b, n);
                if (p.kind == kChange) {
                    ++counts_.changes;
                    core.parked[kMoverA] = true;
                    // the others there, every buffer even: else the load gives up
                    co_await When{[&core] {
                        return core.parked[kCompute] && core.parked[kMoverB];
                    }};
                    for (Ring* ring : {
                        &core.work, &core.ready, &core.done, &core.freed, &core.drained
                    }) {
                        if (ring->unread() != 0) {
                            wrong("a program changes with tokens in a buffer");
                        }
                        ring->received = ring->acked = 0;
                        ring->ends[0] = ring->ends[1] = 0;
                    }
                    std::fill_n(core.parked, kRoles, false);
                    core.loaded = true;
                    ends(core, kMoverA, {&core.work, &core.ready});
                    continue;
                }
                if (p.kind == kServed) {
                    ends(core, kMoverA, {&core.work, &core.ready});
                    continue;
                }
                // now and then a core is late: others may have begun long before it
                for (uint32_t turn = random_() % 8 == 0 ? 60 : 0; turn != 0; --turn) {
                    co_await When{nullptr};
                }
                const Side of_drained{this, &core, &core.drained, kCompute};
                Ahead<NoWait, Side> way(
                    none, core.behind, {this, &core, &core.freed, kMoverB}, of_drained
                );
                const Behind before = core.behind;
                // the command before has left its room: all told of, all three of
                // compute out of it
                const auto over = [&] {
                    return way.settled() && of_drained.out();
                };
                // a token of this command, where one is there
                const auto next = [&, this](Ring& ring) {
                    if (!way.settled() || ring.unread() == 0) {
                        return false;
                    }
                    pop(ring);
                    return true;
                };
                counts_.ahead += (
                    core.finished[kMoverB] < core.finished[kMoverA] ||
                    core.finished[kCompute] < core.finished[kMoverA]
                );
                bool fine = true;
                uint32_t at = 0;
                const uint32_t need = takes_all(p.kind) ? kArena : p.need;
                bool here = false;
                if (broken("begins")) {  // takes nothing back before it must
                    at = room_beside(before, need, kArena);
                    here = (
                        before.bytes == 0 ? of_drained.out()
                                          : at != kNoRoom && need != kArena
                    );
                    at = here ? at : 0;
                } else {
                    // a load is a command to compute too: out of it, all is free
                    const bool out = of_drained.out();
                    here = way.room(need, kArena, at);
                    if (core.loaded && out && !here) {
                        wrong("a command after a load waits");
                    }
                }
                core.loaded = false;
                const bool brings = p.operand != kNone && !p.by_b;
                const bool unclaimed = brings && takes_all(p.kind) && broken("claims");
                if (unclaimed) {  // into room that the command before may still use
                    co_await until(n, [&core, &p] {
                        return bool(core.told[p.operand]);
                    });
                    bring(core, kMoverA, n, 0, core.reading);
                }
                const uint32_t end = before.at + before.bytes;
                if (broken("piece") && !takes_all(p.kind) && at != end && end < kArena) {
                    at = end;
                } else if (
                    !here && !broken(takes_all(p.kind) ? "meets" : "room")
                ) {
                    ++counts_.waited;
                    co_await until(n, over);
                } else if (before.bytes != 0) {
                    ++counts_.beside;
                }
                core.behind = {};  // given up in here: the runtime takes all there is
                fine &= !abort_[n];
                uint32_t out = 0, unread = 0;  // slots to come back, pages to be read
                if (fine) {
                    put(core, at, {n, 0, kBlock});
                    co_await until(n, [&core] {
                        return has_room(core.work);
                    });
                    fine = !abort_[n];
                }
                if (fine) {
                    push(core.work, p.kind == kWhole ? 0 : at + 1);
                }
                if (fine) {
                    co_await until(n, [&core] {
                        return has_room(core.ready);
                    });
                    fine = !abort_[n];
                }
                if (fine) {
                    push(core.ready, at + 1);
                }
                if (broken("clears")) {  // a word of others', which may count already
                    core.came = 0;
                }
                // All above is in the core's own L1: it needs no other core. What the
                // commands before write is read, and other cores are written to, once
                // those have left; one operand once its own writer has.
                if (brings && !unclaimed) {
                    co_await until(n, [&core, &p] {
                        return broken("operand") || core.told[p.operand];
                    });
                    fine &= !abort_[n];
                    if (fine) {
                        bring(core, kMoverA, n, at, core.reading);
                    }
                }
                for (const uint32_t m : p.after) {
                    const bool early = (
                        broken("early") || (broken("casts") && m != p.from)
                    );
                    co_await until(n, [&core, m, early] {
                        return early || core.told[m];
                    });
                    fine &= !abort_[n];
                }
                if (p.operand != kNone) {
                    co_await until(n, [&core, n] {
                        return core.brought == n + 1;
                    });
                    fine &= !abort_[n];
                }
                const bool whole = p.kind == kWhole;
                Ring& given = whole ? core.ready : core.work;
                for (uint32_t i = 0; fine && i < p.pages; ++i) {
                    const auto takes = [&] {
                        out -= next(core.freed);
                        if (!whole && unread != 0) {
                            unread -= next(core.drained);
                        }
                        return out < p.slots;
                    };
                    if (broken("own")) {  // whosever token it is
                        co_await until(n, [&] {
                            if (out == p.slots && core.freed.unread() != 0) {
                                pop(core.freed);
                                --out;
                            }
                            return out < p.slots;
                        });
                    } else {
                        co_await until(n, [&] {
                            return out < p.slots || takes();
                        });
                    }
                    if (!(fine = !abort_[n])) {
                        break;
                    }
                    const uint32_t to = at + 1 + 2 * (i % p.slots);
                    ++core.reading;
                    core.flying[kMoverA].push_back([=, this, &core] {
                        if (p.from != kNone) {
                            const std::vector<uint32_t>& of = dram_[p.from];
                            const uint32_t k = (c * 7 + i) % of.size();
                            if (!p.spoilt && of[k] != p.from) {
                                wrong("a page is read before it is written");
                            }
                        }
                        put(core, to, {n, i, kSource});
                        --core.reading;
                    });
                    co_await When{[&core] {
                        return core.reading == 0;
                    }};
                    co_await until(n, [&given] {
                        return has_room(given);
                    });
                    if (!(fine = !abort_[n])) {
                        break;
                    }
                    push(given, i + kArena + 1);
                    ++out;
                    unread += !whole;
                    if (p.kind != kCasts || p.cores == 1) {
                        continue;
                    }
                    // a page to the core after, once that has emptied its place, and
                    // behind the one before
                    co_await until(n, [&core, i] {
                        return i < core.emptied + kCastSlots && core.casting == 0;
                    });
                    Core& after = cores_[p.first + (c - p.first + 1) % p.cores];
                    Core& before = cores_[p.first + (c - p.first + p.cores - 1) % p.cores];
                    const uint32_t place = kCastAt + i % kCastSlots;
                    ++core.casting;
                    core.flying[kMoverA].push_back([=, this, &core, &after] {
                        put(after, place, {n, i, kCast});
                        core.flying[kMoverA].push_back([&core, &after] {
                            ++after.came;
                            --core.casting;
                        });
                    });
                    co_await until(n, [&core, i] {
                        return core.came > i;
                    });
                    if (!(fine = !abort_[n])) {
                        break;
                    }
                    look(core, place, n, i, kCast);
                    if (i + kCastSlots < p.pages) {  // the core before waits for it
                        ++core.casting;
                        core.flying[kMoverA].push_back([&core, &before] {
                            ++before.emptied;
                            --core.casting;
                        });
                    }
                }
                if (fine && p.kind == kCasts && p.cores > 1) {
                    // all that others count for this command has come, and is taken back
                    // here: at a command's begin they may count already
                    core.came -= p.pages;
                    core.emptied = 0;
                    co_await When{[&core] {
                        return core.casting == 0;
                    }};
                }
                if (fine) {
                    co_await until(n, [&given] {
                        return has_room(given);
                    });
                    fine = !abort_[n];
                }
                if (fine) {
                    push(given, 0);
                    if (takes_all(p.kind)) {  // all of it, then mover B
                        co_await until(n, [&] {
                            out -= out != 0 && next(core.freed);
                            unread -= unread != 0 && next(core.drained);
                            return out == 0 && unread == 0;
                        });
                        co_await until(n, [&core] {
                            return core.left_b.unread() != 0;
                        });
                        if (!abort_[n]) {
                            pop(core.left_b);
                            push(core.left_a, n);
                            core.behind = {};
                        }
                    } else {
                        ++out;  // mover B's last, once it is out of the block
                        // as a map: so few that they fit whatever is behind
                        const bool few = whole && p.slots <= 2;
                        co_await until(n, [&] {
                            if (few) {
                                return true;
                            }
                            way.settled();
                            out -= out > 1 && next(core.freed);
                            unread -= unread != 0 && next(core.drained);
                            return way.fits(out, unread);
                        });
                        if (!abort_[n]) {
                            way.leave(at, p.need, out, unread);
                        }
                    }
                }
                co_await When{[&core] {
                    return core.reading == 0;
                }};
                co_await given_up(
                    core,
                    n,
                    kMoverA,
                    {&core.work, &core.ready},
                    {&core.freed, &core.drained}
                );
                if (abort_[n]) {
                    take_all(core, kMoverA, {&core.freed, &core.drained});
                    core.behind = {};
                }
            }
        }

        // The end of a command on a role. Given up: what it drains is waited for.
        When given_up(
            Core& core,
            uint32_t n,
            Role role,
            std::initializer_list<Ring*> fills,
            std::initializer_list<Ring*>
        ) {
            ends(core, role, fills);
            const uint32_t index = core.finished[role];
            return {[this, &core, n, role, index] {
                if (!abort_[n]) {
                    return true;
                }
                for (uint32_t other = 0; other < kRoles; ++other) {
                    if (other != role && core.finished[other] < index) {
                        return false;
                    }
                }
                return true;
            }};
        }

        void take_all(Core& core, Role role, std::initializer_list<Ring*> drains) {
            for (Ring* ring : drains) {
                ring->acked = ring->ends[core.finished[role] & 1];
            }
        }

        Task compute(uint32_t c) {
            Core& core = cores_[c];
            for (uint32_t k = 0; k < commands_.size(); ++k) {
                if (!mine(k, c)) {
                    continue;
                }
                co_await When{[&core] {
                    return core.job_c.unread() != 0;
                }};
                const uint32_t n = pop(core.job_c);
                const Command& p = commands_[n];
                if (p.kind == kChange) {
                    core.parked[kCompute] = true;
                    co_await When{[&core] {
                        return !core.parked[kCompute];
                    }};
                    ends(core, kCompute, {&core.done, &core.drained});
                    continue;
                }
                if (p.kind == kServed) {
                    ends(core, kCompute, {&core.done, &core.drained});
                    continue;
                }
                co_await until(n, [&core] {
                    return core.work.unread() != 0;
                });
                const uint32_t at = abort_[n] ? 0 : pop(core.work);
                for (uint32_t i = 0; at != 0; ++i) {
                    look(core, at - 1, n, 0, kBlock);
                    co_await until(n, [&core] {
                        return core.work.unread() != 0;
                    });
                    if (abort_[n]) {
                        break;
                    }
                    const uint32_t word = pop(core.work);
                    if (word == 0) {
                        break;
                    }
                    if (p.stands && c == p.first && i == p.pages / 2) {
                        co_await When{[this, n] {
                            return bool(abort_[n]);
                        }};
                        break;
                    }
                    const uint32_t from = at + 2 * (i % p.slots);
                    if (p.operand != kNone) {
                        look(core, operand_at(p, at - 1), n, 0, kOperand);
                    }
                    look(core, from, n, i, kSource);
                    co_await When{nullptr};
                    look(core, from, n, i, kSource);
                    put(core, from + 1, {n, i, kMade});
                    co_await until(n, [&core] {
                        return has_room(core.drained);
                    });
                    if (abort_[n]) {
                        break;
                    }
                    push(core.drained, 1);
                    co_await until(n, [&core] {
                        return has_room(core.done);
                    });
                    if (abort_[n]) {
                        break;
                    }
                    push(core.done, i + kArena + 1);
                }
                if (at != 0 && !abort_[n]) {
                    co_await until(n, [&core] {
                        return has_room(core.done);
                    });
                    if (!abort_[n]) {
                        push(core.done, 0);
                    }
                    for (uint32_t turn = random_() % 6; turn != 0; --turn) {
                        co_await When{nullptr};  // unpack and math, in the block still
                        look(core, at - 1, n, 0, kBlock);
                    }
                }
                co_await given_up(
                    core, n, kCompute, {&core.done, &core.drained}, {&core.work}
                );
                if (abort_[n]) {
                    take_all(core, kCompute, {&core.work});
                }
            }
        }

        Task mover_b(uint32_t c) {
            Core& core = cores_[c];
            for (uint32_t k = 0; k < commands_.size(); ++k) {
                if (!mine(k, c)) {
                    continue;
                }
                co_await When{[&core] {
                    return core.job_b.unread() != 0;
                }};
                const uint32_t n = pop(core.job_b);
                const Command& p = commands_[n];
                if (p.kind == kChange) {
                    core.parked[kMoverB] = true;
                    co_await When{[&core] {
                        return !core.parked[kMoverB];
                    }};
                    ends(core, kMoverB, {&core.freed});
                    tell(n);
                    continue;
                }
                if (p.kind == kServed) {
                    co_await When{[&core] {
                        const uint32_t index = core.finished[kMoverB] + 1;
                        return (
                            core.finished[kMoverA] >= index &&
                            core.finished[kCompute] >= index
                        );
                    }};
                    ends(core, kMoverB, {&core.freed});
                    tell(n);
                    continue;
                }
                bool fine = true;
                if (p.operand != kNone && p.by_b) {
                    co_await until(n, [&core, &p] {
                        return broken("operand") || core.told[p.operand];
                    });
                    if (!abort_[n]) {
                        bring(core, kMoverB, n, 0, core.bringing);
                    }
                }
                for (const uint32_t m : p.after) {
                    co_await until(n, [&core, m] {
                        return bool(core.told[m]);
                    });
                }
                co_await until(n, [&core] {
                    return core.ready.unread() != 0;
                });
                fine = !abort_[n];
                const uint32_t at = fine ? pop(core.ready) : 0;
                Ring& made = p.kind == kWhole ? core.ready : core.done;
                while (fine) {
                    co_await until(n, [&made] {
                        return made.unread() != 0;
                    });
                    if (!(fine = !abort_[n])) {
                        break;
                    }
                    const uint32_t word = pop(made);
                    if (word == 0) {
                        break;
                    }
                    look(core, at - 1, n, 0, kBlock);
                    const uint32_t i = word - kArena - 1;
                    const uint32_t from = (
                        at + 2 * (i % p.slots) + (p.kind == kWhole ? 0 : 1)
                    );
                    const What what = p.kind == kWhole ? kSource : kMade;
                    ++core.leaving;
                    ++core.landing;
                    core.flying[kMoverB].push_back([=, this, &core] {
                        look(core, from, n, i, what);  // as it leaves
                        --core.leaving;
                        core.flying[kMoverB].push_back([=, this, &core] {
                            dram_[n][(c - p.first) * p.pages + i] = n;
                            --core.landing;
                        });
                    });
                    co_await until(n, [&core] {
                        return (
                            has_room(core.freed) &&
                            (core.leaving == 0 || broken("sent"))
                        );
                    });
                    if (!(fine = !abort_[n])) {
                        break;
                    }
                    push(core.freed, 1);
                }
                if (fine && takes_all(p.kind)) {
                    push(core.left_b, n);
                    co_await until(n, [&core] {
                        return core.left_a.unread() != 0;
                    });
                    if (!abort_[n]) {
                        pop(core.left_a);
                    }
                } else if (fine) {
                    look(core, at - 1, n, 0, kBlock);
                    co_await until(n, [&core] {
                        return has_room(core.freed);
                    });
                    if (!abort_[n]) {
                        push(core.freed, 1);
                    }
                }
                // The report: a wake goes its own way, so what was written lands first.
                co_await When{[&core] {
                    return core.landing == 0 || broken("overtakes");
                }};
                co_await When{[&core] {
                    return core.bringing == 0;
                }};
                // mover A may be in the next one by then; broken: then so may this one,
                // with compute still in the room that it reads into
                co_await until(n, [&core] {
                    if (broken("joins")) {
                        return true;
                    }
                    const uint32_t index = core.finished[kMoverB] + 1;
                    return (
                        core.finished[kMoverA] >= index &&
                        core.finished[kCompute] >= index
                    );
                });
                ends(core, kMoverB, {&core.freed});
                if (abort_[n]) {
                    co_await When{[&core] {
                        const uint32_t index = core.finished[kMoverB];
                        return (
                            core.finished[kMoverA] >= index &&
                            core.finished[kCompute] >= index
                        );
                    }};
                    take_all(core, kMoverB, {&core.ready, &core.done});
                    core.left_a.acked = core.left_a.received;
                }
                tell(n);
            }
        }

        // A core is out of command n; the last one's word reaches every core late.
        void tell(uint32_t n) {
            if (++out_[n] != commands_[n].cores) {
                return;
            }
            for (Core& core : cores_) {
                core.flying[kMoverB].push_back([&core, n] {
                    core.told[n] = true;
                });
            }
        }

        const std::vector<Command> commands_;
        std::mt19937 random_;
        Counts& counts_;
        std::vector<Core> cores_;
        std::vector<Task> tasks_;
        std::vector<std::vector<uint32_t>> dram_;  // by command, who wrote each page
        std::vector<uint32_t> out_;                // cores out of each command
        std::vector<char> abort_;
        const char* wrong_ = nullptr;
    };
}  // namespace

int main(int count, char** given) {
    g_broken = count > 1 ? given[1] : "";
    std::mt19937 random(1);
    const auto up_to = [&](uint32_t n) {
        return 1 + uint32_t(random() % n);
    };
    Counts counts;
    for (uint32_t round = 0; round < 3000; ++round) {
        const uint32_t cores = up_to(5);
        std::vector<Command> commands;
        const uint32_t many = 4 + up_to(12);
        while (commands.size() < many) {
            Command p{};
            constexpr Kind kKinds[] = {
                kAhead, kAhead, kAhead, kAhead, kAhead, kWhole, kWhole, kWhole, kMeets,
                kCasts, kCasts, kChange, kServed
            };
            p.kind = kKinds[random() % std::size(kKinds)];
            p.cores = up_to(cores);
            p.first = random() % (cores - p.cores + 1);
            p.pages = random() % 8;
            p.slots = up_to(kSlots);
            p.need = 1 + 2 * p.slots + (random() % 3 == 0 ? up_to(50) : up_to(8));
            p.from = kNone;
            if (round % 7 == 1) {  // small ones alone: mover A never waits for room
                p.kind = kWhole;
                p.slots = up_to(2);
                p.pages = random() % 3;
                p.need = 1 + 2 * p.slots + up_to(4);
            }
            const uint32_t n = commands.size();
            if (p.kind == kChange) {
                p.first = 0;
                p.cores = cores;
                p.pages = 0;
                if (!broken("settle")) {  // a command of ours first: it owes nothing
                    Command settles{};
                    settles.kind = kMeets;
                    settles.cores = cores;
                    settles.slots = 1;
                    settles.need = kArena;
                    settles.from = kNone;
                    commands.push_back(settles);
                }
                commands.push_back(p);
                continue;
            }
            if (p.kind == kServed) {
                p.pages = 0;
            } else if (n != 0 && random() % 2) {
                const uint32_t from = n - 1 - random() % std::min(n, 4u);
                if (commands[from].kind != kChange && commands[from].pages != 0) {
                    p.from = from;
                    p.after.push_back(from);
                    p.spoilt = commands[from].spoilt;
                }
            }
            // an operand of an older command, or of none of those it waits for else
            const uint32_t older = n != 0 ? random() % n : 0;
            if (
                n != 0 && p.kind != kServed && random() % 2 &&
                commands[older].kind != kChange && commands[older].pages != 0
            ) {
                p.operand = older;
                p.after.push_back(older);
                p.spoilt = p.spoilt || commands[older].spoilt;
                p.by_b = takes_all(p.kind) && random() % 2;
                ++p.need;
                counts.early += 1;
            }
            if (p.kind == kCasts) {
                for (uint32_t m = 0; m < n; ++m) {
                    p.after.push_back(m);
                }
            }
            const bool few = round % 5 == 0 && random() % 6 == 0;
            if (few && p.kind == kAhead && p.pages != 0) {
                p.stands = p.spoilt = true;
            }
            commands.push_back(p);
        }
        const char* wrong = Grid(commands, cores, round, counts).run();
        if (wrong != nullptr) {
            std::printf("round %u: %s\n", round, wrong);
            return 1;
        }
    }
    std::printf(
        "%u commands begun with the one before still open, %u beside it, %u waited for "
        "its room; %u given up, %u changes of program, %u read an operand first\nright\n",
        counts.ahead,
        counts.beside,
        counts.waited,
        counts.stood,
        counts.changes,
        counts.early
    );
    return (
        counts.ahead < 1000 || counts.beside < 1000 || counts.waited < 1000 ||
        counts.stood < 50 || counts.changes < 500 || counts.early < 1000
    );
}
