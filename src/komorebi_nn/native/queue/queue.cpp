#include "queue/queue.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sys/syscall.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <utility>

#include "bridge/bridge.hpp"
#include "bridge/crossings.hpp"
#include "komorebi/abi/km_abi.h"
#include "queue/recording.hpp"

namespace knn {

    namespace {

        using Clock = std::chrono::steady_clock;

        constexpr uint32_t kTransferCores = 16;
        constexpr uint64_t kTransferBytes = 16 << 20;  // of one call, at most
        constexpr double kQuietSeconds = 0.25;  // before a wait asks whether a run ended
        constexpr double kLookSeconds = 0.02;  // between a wait's looks at the cards
        constexpr double kWordSeconds = 5;  // a done push's last bytes on their way

        double seconds_since(Clock::time_point from) {
            return std::chrono::duration<double>(Clock::now() - from).count();
        }

        uint32_t load(const volatile uint8_t* at) {
            return *reinterpret_cast<const volatile uint32_t*>(at);
        }

        // What sched_getattr and sched_setattr take (linux/sched/types.h, which not
        // every libc can be included beside).
        struct Scheduling {
            uint32_t size = sizeof(Scheduling), policy = 0;
            uint64_t flags = 0;
            int32_t nice = 0;
            uint32_t priority = 0;
            uint64_t runtime = 0, deadline = 0, period = 0;
            uint32_t least = 0, most = 0;  // utilization, of 1024
        };

        static_assert(sizeof(Scheduling) == 56);

        // Has the kernel clock the CPU for this thread as if it were at least `least`
        // of 1024 busy. The threads that give a step's calls take turns, so each is
        // idle half the time, and by its load alone the clock sinks while calls are
        // given. Once a thread; refused, all goes on as without. One that has as much
        // already is left alone, and policy and nice stay. Threads and processes it
        // starts do not inherit it: that takes RESET_ON_FORK, which the kernel heeds
        // only with the policy given.
        void ask_clock(int least) {
            thread_local bool asked = false;
            if (least == 0 || asked) {
                return;
            }
            asked = true;
            constexpr uint64_t kResetOnFork = 0x01, kKeepParams = 0x10, kLeast = 0x20;
            Scheduling now;
            if (
                syscall(SYS_sched_getattr, 0, &now, sizeof now, 0) != 0 ||
                static_cast<int>(now.least) >= least
            ) {
                return;
            }
            Scheduling wanted;
            wanted.policy = now.policy;
            wanted.flags = kResetOnFork | kKeepParams | kLeast;
            wanted.least = static_cast<uint32_t>(least);
            syscall(SYS_sched_setattr, 0, &wanted, 0);
        }

        // Spins, then yields, then sleeps, the longer a wait lasts. By the clock and not
        // by turns: beside a thread that never sleeps a yield is a whole time slice, ms.
        class Pause {
        public:
            void operator()() {
                const double waited = seconds_since(from_);
                if (waited < 100e-6) {
                    __builtin_ia32_pause();
                } else if (waited < 1e-3) {
                    std::this_thread::yield();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }

        private:
            const Clock::time_point from_ = Clock::now();
        };

        std::string described(DType dtype, const Dims& shape) {
            return std::string(name(dtype)) + shape.str();
        }

        // The lines of an entry whose block has so many words.
        constexpr uint32_t lines_of(uint32_t block) {
            constexpr uint32_t kWords = KNQ_ENTRY_LINES * KNQ_PAYLOAD;
            return (KNQ_E_BODY + block + kWords - 1) / kWords * KNQ_ENTRY_LINES;
        }

        // Rank `rank` of `count`'s share of `items`, as the cores divide a transfer.
        uint64_t share(uint64_t items, uint64_t rank, uint64_t count) {
            return items / count + (rank < items % count);
        }

    }  // namespace

    CardStorage::CardStorage(std::shared_ptr<Queue> queue) :
        banks(queue->banks()),
        queue_(std::move(queue)),
        fate_(std::make_shared<Fate>()) {
        fate_->storage = this;
    }

    uint64_t CardStorage::next_id() {
        static std::atomic<uint64_t> last = 0;
        return ++last;
    }

    CardStorage::~CardStorage() {
        queue_->release(*this);
    }

    class Queue::Lent {
    public:
        Lent() : mine_(std::exchange(kept(), {})) {
        }

        ~Lent() {
            kept() = std::move(mine_);
        }

        Lent(const Lent&) = delete;
        Lent& operator=(const Lent&) = delete;

        Scratch* operator->() {
            return &mine_;
        }

    private:
        static Scratch& kept() {
            thread_local Scratch scratch;
            return scratch;
        }

        Scratch mine_;
    };

    Queue::Queue(QueueSpec spec) :
        status_(spec.status),
        banks_(spec.banks),
        limit_(spec.limit),
        host_clock_(spec.host_clock),
        next_(spec.first_call),
        reaped_(spec.first_call - 1),
        open_(KNQ_LINES),
        log_(spec.log.empty() ? "" : "; the log: " + spec.log),
        waiting_(std::move(spec.waiting)),
        aside_(std::move(spec.aside)),
        waited_(std::move(spec.waited)),
        ended_(std::move(spec.ended)),
        said_(std::move(spec.said)),
        deadline_(spec.deadline) {
        if (spec.cards.empty() || spec.cards.size() > KNQ_CARDS) {
            throw Error("a queue is over 1 to 32 cards");
        }
        if (spec.first_line % KNQ_ENTRY_LINES != 0) {
            throw Error("a queue's first line begins no entry");
        }
        for (auto& card : spec.cards) {
            cards_.emplace_back(std::move(card), spec.first_line);
        }
    }

    Queue::~Queue() = default;

    // ---- memory ----

    std::shared_ptr<CardStorage> Queue::allocate(std::span<const uint64_t> bytes) {
        auto storage = std::make_shared<CardStorage>(shared_from_this());
        storage->parts.resize(cards_.size());
        Lock lock(mutex_);
        take(*storage, bytes, lock);
        return storage;
    }

    // With no room it throws, the lock let go; the storage keeps the parts it has.
    void Queue::take(
        CardStorage& storage, std::span<const uint64_t> bytes, Lock& lock
    ) {
        for (size_t c = 0; c < cards_.size(); ++c) {
            Card& card = cards_[c];
            auto& part = storage.parts[c];
            if (bytes[c] == 0) {
                continue;
            }
            const auto address = card.arena.take(bytes[c], storage.reads_);
            if (!address) {
                const std::string message = (
                    "card " + std::to_string(c) + " has no room for " +
                    std::to_string(bytes[c] * banks_) +
                    " bytes: " + std::to_string(card.arena.free() * banks_) +
                    " are free, the longest run of them " +
                    std::to_string(card.arena.largest() * banks_) + ", of " +
                    std::to_string(card.spec.arena_bytes * banks_)
                );
                lock.unlock();
                throw OutOfMemory(message);
            }
            part = {*address, Arena::rounded(bytes[c])};
            card.allocated += part.bytes;
            card.peak = std::max(card.peak, card.allocated);
        }
    }

    bool Queue::leaves_little(std::span<const uint64_t> bytes) const {
        constexpr uint64_t kSpare = 8;  // of the memory: one part stays free
        for (size_t c = 0; c < cards_.size(); ++c) {
            const Card& card = cards_[c];
            const uint64_t asked = Arena::rounded(bytes[c]) + card.promised;
            if (card.arena.free() < asked + card.spec.arena_bytes / kSpare) {
                return true;
            }
        }
        return false;
    }

    bool Queue::is_tight(std::span<const uint64_t> bytes) {
        const Lock lock(mutex_);
        return leaves_little(bytes);
    }

    std::shared_ptr<CardStorage> Queue::promise(
        std::span<const uint64_t> bytes, size_t behind
    ) {
        {
            Lock lock(mutex_);
            if (
                closed_ || timing_ || !lost_.empty() ||
                next_ - 1 - arrived() < behind || leaves_little(bytes)
            ) {
                return nullptr;
            }
            for (size_t c = 0; c < cards_.size(); ++c) {
                cards_[c].promised += Arena::rounded(bytes[c]);
            }
        }
        auto storage = std::make_shared<CardStorage>(shared_from_this());
        for (const uint64_t some : bytes) {
            storage->parts.push_back({0, some == 0 ? 0 : Arena::rounded(some)});
        }
        storage->promised = true;
        return storage;
    }

    bool Queue::is_behind(size_t calls) {
        const Lock lock(mutex_);
        return !closed_ && next_ - 1 - arrived() >= calls;
    }

    void Queue::place(CardStorage& storage) {
        std::vector<uint64_t> bytes;
        for (const CardStorage::Part& part : storage.parts) {
            bytes.push_back(part.bytes);
        }
        // whole or not at all: another holds what is taken until then
        const std::shared_ptr<CardStorage> taken = allocate(bytes);
        Lock lock(mutex_);
        std::swap(storage.parts, taken->parts);
        std::swap(storage.reads_, taken->reads_);
        for (CardStorage::Part& part : taken->parts) {
            part = {};
        }
        for (size_t c = 0; c < cards_.size(); ++c) {
            cards_[c].promised -= bytes[c];
        }
        storage.promised = false;
        lock.unlock();  // before `taken` goes
    }

    void Queue::release(CardStorage& storage) {
        Lock lock(mutex_);
        storage.fate_->storage = nullptr;
        Uses uses = storage.reads_;
        uses.merge(storage.writes_);
        for (size_t c = 0; c < storage.parts.size(); ++c) {
            const auto& part = storage.parts[c];
            if (storage.promised) {
                cards_[c].promised -= part.bytes;
            } else if (part.bytes != 0) {
                cards_[c].arena.give(part.address, part.bytes, uses);
                cards_[c].allocated -= part.bytes;
            }
        }
    }

    Memory Queue::memory() {
        Lock lock(mutex_);
        Memory most;
        for (const Card& card : cards_) {
            const auto whole = [&](uint64_t bytes) {
                return static_cast<int64_t>(bytes * banks_);
            };
            most.allocated = std::max(most.allocated, whole(card.allocated));
            most.peak = std::max(most.peak, whole(card.peak));
            most.total = std::max(most.total, whole(card.spec.arena_bytes));
        }
        return most;
    }

    void Queue::reset_peak() {
        Lock lock(mutex_);
        for (Card& card : cards_) {
            card.peak = card.allocated;
        }
    }

    // ---- times ----

    std::vector<Timed> Queue::time(bool on) {
        Lock lock(mutex_);
        reap();
        timing_ = on;
        clocks_.assign(cards_.size(), 0);
        return std::exchange(times_, {});
    }

    void Queue::read_times(uint64_t call, const Open& open) {
        for (size_t c = 0; c < cards_.size(); ++c) {
            const auto [first, cores] = open.cores[c];
            if (cores == 0) {
                continue;
            }
            const CardSpec& card = cards_[c].spec;
            const volatile uint8_t* line = (
                card.channel + card.records + KNQ_TIMES(static_cast<uint32_t>(call))
            );
            std::array<uint64_t, 3> at{};
            const auto from = Clock::now();
            Pause pause;
            for (uint32_t i = 0; i < at.size(); ++i) {
                while ((at[i] = load(line + 4 * i)) == 0) {
                    if (seconds_since(from) > kWordSeconds) {
                        return;
                    }
                    pause();
                }
            }
            // the clock's upper bits, from the last end read: calls end in any order
            uint64_t& clock = clocks_[c];
            if (clock == 0) {
                clock = uint64_t{1} << 32 | at[0];
            }
            for (uint64_t& ticks : at) {
                ticks = (
                    clock +
                    static_cast<int32_t>(
                        static_cast<uint32_t>(ticks) - static_cast<uint32_t>(clock)
                    )
                );
            }
            clock = at[2];
            const auto seconds = [](uint64_t ticks) {
                return static_cast<double>(ticks) / KNQ_TICKS_PER_SECOND;
            };
            times_.push_back({
                open.op,
                open.name,
                call,
                static_cast<int>(c),
                first,
                cores,
                seconds(at[0]),
                seconds(at[1]),
                seconds(at[2]),
                open.exchange
            });
        }
    }

    // ---- calls ----

    std::span<const Queue::Named> Queue::name_all(
        std::span<const Tensor> from, std::vector<Named>& named
    ) {
        named.clear();
        for (const Tensor& tensor : from) {
            if (tensor) {
                named.push_back({
                    static_cast<CardStorage*>(tensor.storage.get()),
                    tensor.dtype,
                    &tensor.shape
                });
            }
        }
        return named;
    }

    void Queue::require_alive() const {
        if (!lost_.empty()) {
            throw Error("the cards take no more calls: " + lost_);
        }
        if (closed_) {
            throw Error("the device is closed");
        }
    }

    uint64_t Queue::call(
        const char* name,
        std::span<const Tensor> reads,
        std::span<const Tensor> writes,
        std::span<const std::optional<Command>> commands,
        bool crosses
    ) {
        Lent room;
        const auto from = name_all(reads, room->reads);
        const auto to = name_all(writes, room->writes);
        Lock lock(mutex_);
        std::optional<Uses> after;
        return give(name, from, to, commands, crosses, after, lock);
    }

    uint64_t Queue::together(
        const char* name,
        std::span<const Tensor> reads,
        std::span<const Tensor> writes,
        std::span<const std::vector<std::optional<Command>>> calls,
        bool crosses
    ) {
        Lent room;
        const auto from = name_all(reads, room->reads);
        const auto to = name_all(writes, room->writes);
        Lock lock(mutex_);
        std::optional<Uses> after;
        for (const auto& commands : calls) {
            give(name, from, to, commands, crosses, after, lock);
        }
        return next_ - 1;
    }

    uint64_t Queue::alone(
        const char* name,
        std::span<const Tensor> reads,
        std::span<const Tensor> writes,
        std::span<const std::vector<std::optional<Command>>> calls
    ) {
        Lent room;
        const auto from = name_all(reads, room->reads);
        const auto to = name_all(writes, room->writes);
        Lock lock(mutex_);
        // here for all of them: no later wait lets another thread's call in
        make_room(calls.size(), true, lock);
        const bool several = cards_.size() > 1;
        uint32_t bits = ~0u;
        for (const auto& commands : calls) {
            const uint64_t before = next_ - 1;
            std::optional<Uses> after = Uses{before, bits, several ? before : 0};
            const uint64_t number = (
                give(name, from, to, commands, several, after, lock)
            );
            barrier_ = {number, 1, several ? number : 0};
            bits = 1;
        }
        return barrier_.last;
    }

    uint64_t Queue::own(
        const char* name,
        std::span<const Tensor> reads,
        std::span<const Tensor> writes,
        Turn::Commands run,
        const std::function<Turn()>& turn
    ) {
        Lent room;
        const auto from = name_all(reads, room->reads);
        const auto to = name_all(writes, room->writes);
        Lock lock(mutex_);
        make_room(3, true, lock);  // for all it gives: no other call comes between
        const auto next = [&](const Turn::Commands& commands, Uses behind, bool wide) {
            std::optional<Uses> after = behind;
            const uint64_t number = (
                give(name, from, to, commands, wide, after, lock, true)
            );
            open_[number % KNQ_LINES].programs = standing_->programs;
            barrier_ = {number, 1, 0};
        };
        // By its cores a command waits for the one before: a load behind another class,
        // and the class behind itself. Not a load behind settle, which has waited for
        // all, nor the class behind a load: what its cores tell one another bears the
        // command's number.
        const auto wait = [](Turn::Commands& commands) {
            for (auto& command : commands) {
                if (command) {
                    command->flags |= KM_FLAG_AFTER;
                }
            }
        };
        const auto same = [](const auto& command, uint32_t program) {
            return !command || command->program == program;
        };
        if (
            standing_ &&
            std::equal(run.begin(), run.end(), standing_->programs.begin(), same)
        ) {
            wait(run);
        } else {
            Turn made = turn();
            const uint64_t before = next_ - 1;
            const bool first = !standing_;
            if (!first && made.clear.empty()) {  // what another left to clear
                made.clear = std::move(standing_->clear);
            }
            wait(made.back);
            standing_ = {
                name, current_op(), {}, std::move(made.back), std::move(made.clear)
            };
            for (const auto& command : made.load) {
                standing_->programs.push_back(command->program);
            }
            if (first) {  // on every card: what crosses writes into other cards' cores
                const bool several = cards_.size() > 1;
                next(made.settle, {before, ~0u, several ? before : 0}, several);
                for (auto& command : made.load) {
                    command->args[1] = KM_LOAD_AT_ONCE;
                }
            } else {
                wait(made.load);
            }
            next(made.load, barrier_, false);
        }
        next(run, barrier_, false);
        return barrier_.last;
    }

    void Queue::put_back(Lock& lock) {
        const Standing last = std::move(*standing_);
        standing_.reset();
        const char* const op = std::exchange(current_op(), last.op);
        const auto next = [&](const Turn::Commands& commands) {
            std::optional<Uses> after = barrier_;
            const uint64_t number = give(
                last.name, {}, {}, commands, false, after, lock, true
            );
            open_[number % KNQ_LINES].programs = last.programs;
            // what crosses, of any card, waits for it on every one
            barrier_ = {number, 1, cards_.size() > 1 ? number : 0};
        };
        next(last.back);
        if (!last.clear.empty()) {
            next(last.clear);
        }
        current_op() = op;
    }

    void Queue::hold(bool on) {
        Lock lock(mutex_);
        if (!on) {
            holder_.reset();
            freed_.notify_all();
            return;
        }
        gate(lock);
        holder_ = std::this_thread::get_id();  // first: else others go on giving calls
        try {
            // the session's commands are the device's
            if (standing_ && lost_.empty()) {
                make_room(2, true, lock);
                put_back(lock);
            }
            until(lock, [&] {
                return reaped_ == next_ - 1;
            });
        } catch (...) {  // an interrupt
            holder_.reset();
            freed_.notify_all();
            throw;
        }
        if (!lost_.empty()) {
            holder_.reset();
            freed_.notify_all();
            require_alive();
        }
    }

    void Queue::gate(Lock& lock) {
        freed_.wait(lock, [&] {
            return !holder_ || *holder_ == std::this_thread::get_id();
        });
    }

    uint64_t Queue::replay(
        const Recording& list,
        std::span<const std::shared_ptr<Storage>> outside,
        std::span<const uint32_t> words
    ) {
        for (const auto& storage : outside) {
            if (storage && static_cast<const CardStorage&>(*storage).promised) {
                throw Error("a list is given a result that is still held");
            }
        }
        std::shared_ptr<CardStorage> inner;  // all that lies inside
        if (std::any_of(list.inside.begin(), list.inside.end(), [](uint64_t bytes) {
            return bytes != 0;
        })) {
            inner = allocate(list.inside);
        }
        const auto held = [&](uint32_t slot) {
            const Recording::Slot& at = list.slots[slot];
            return (
                at.inside()
                    ? inner.get()
                    : static_cast<CardStorage*>(
                          (at.fixed ? at.fixed : outside[at.outside]).get()
                      )
            );
        };
        const auto part_of = [&](uint32_t slot, size_t card) {
            const Recording::Slot& at = list.slots[slot];
            const uint64_t inside = at.inside() ? at.offset[card] : 0;
            return held(slot)->parts[card].address + inside;
        };
        const size_t cards = cards_.size();
        Lent room;
        auto& [reads, writes, numbers, blocks, commands, early] = *room.operator->();
        numbers.resize(list.steps.size());
        blocks.resize(cards);
        commands.resize(cards);
        early.resize(cards);
        const auto name_all = [&](
            const std::vector<Recording::Named>& from, std::vector<Named>& named
        ) {
            named.clear();
            for (const Recording::Named& one : from) {
                named.push_back({held(one.slot), one.dtype, &one.shape});
            }
        };
        Lock lock(mutex_);
        notice(lock);
        // what the memory inside was used for before: its first calls wait for that
        const Uses before = inner ? inner->reads_ : Uses{};
        const char* const op = current_op();
        for (size_t i = 0; i < list.steps.size(); ++i) {
            const Recording::Step& step = list.steps[i];
            for (size_t c = 0; c < cards; ++c) {
                commands[c].reset();
                if (!step.parts[c]) {
                    continue;
                }
                const Recording::Part& part = *step.parts[c];
                blocks[c] = part.block;
                for (const Recording::Place& place : part.places) {
                    blocks[c][place.word] += part_of(place.slot, c);
                }
                for (const Recording::Place& place : part.given) {
                    blocks[c][place.word] += words[place.slot];
                }
                commands[c] = part.command;
                commands[c]->block = blocks[c];
            }
            name_all(step.reads, reads);
            name_all(step.writes, writes);
            const auto steps_before = [&](const std::vector<uint8_t>& backs, Uses& to) {
                for (const uint8_t back : backs) {
                    Uses one;
                    one.add(numbers[i - back], false);
                    to.merge(one);
                }
            };
            std::optional<Uses> after = barrier_;
            after->merge(before);
            steps_before(step.after, *after);
            for (size_t c = 0; c < cards; ++c) {
                early[c] = {};
                if (commands[c] && commands[c]->early >= 0) {
                    const size_t k = commands[c]->early;
                    steps_before(step.parts[c]->early, early[c]);
                    if (!list.slots[step.reads[k].slot].inside()) {
                        early[c].merge(reads[k].storage->writes_);
                    }
                }
            }
            for (size_t k = 0; k < reads.size(); ++k) {
                if (!list.slots[step.reads[k].slot].inside()) {
                    after->merge(reads[k].storage->writes_);
                }
            }
            for (size_t k = 0; k < writes.size(); ++k) {
                if (!list.slots[step.writes[k].slot].inside()) {
                    after->merge(writes[k].storage->writes_);
                    after->merge(writes[k].storage->reads_);
                }
            }
            current_op() = step.op;
            try {
                numbers[i] = (
                    give(
                        step.name, reads, writes, commands, false, after, lock, false, early
                    )
                );
            } catch (...) {
                current_op() = op;
                throw;
            }
        }
        current_op() = op;
        return next_ - 1;
    }

    void Queue::make_room(size_t calls, bool look, Lock& lock) {
        ask_clock(host_clock_);
        do {
            gate(lock);
            require_alive();
        } while (reap() && look && !explaining_ && explain(lock));
        constexpr uint32_t kMost = lines_of(KNQ_BLOCK_WORDS);
        const auto room = [&] {  // in the list, and for the calls' records
            const uint64_t taken = next_ - 1 - reaped_;
            uint32_t used = 0;
            if (taken != 0) {
                const Open& oldest = open_[(reaped_ + 1) % KNQ_LINES];
                used = cards_[0].line - oldest.line;
            }
            return used + calls * kMost <= KNQ_LINES;
        };
        while (!room()) {  // until() lets go of the lock at times
            until(lock, room);
            gate(lock);
            require_alive();
        }
    }

    uint64_t Queue::give(
        const char* name,
        std::span<const Named> reads,
        std::span<const Named> writes,
        std::span<const std::optional<Command>> commands,
        bool crosses,
        std::optional<Uses>& after,
        Lock& lock,
        bool of_turn,
        std::span<const Uses> early
    ) {
        for (const auto& command : commands) {
            if (command && command->early >= static_cast<int>(reads.size())) {
                throw Error(
                    std::string(name) + ": it reads early what it does not name"
                );
            }
            if (command && command->block.size() > KNQ_BLOCK_WORDS) {
                throw Error(
                    std::string(name) + ": a block of " +
                    std::to_string(command->block.size()) + " words, the most is " +
                    std::to_string(KNQ_BLOCK_WORDS)
                );
            }
        }
        size_t room = 0;
        do {  // the first of a group: the lock may be let go, and a class come to stand
            room = standing_ && !of_turn ? 3 : 1;
            make_room(room, !after, lock);
        } while (standing_ && !of_turn && room == 1);
        if (standing_ && !of_turn) {
            put_back(lock);
            if (after) {
                after->merge(barrier_);
            }
        }
        const uint64_t number = next_++;
        const bool first = !after;  // of those that go together
        if (first) {
            after = barrier_;
            for (const Named& one : reads) {
                after->merge(one.storage->writes_);
            }
            for (const Named& one : writes) {
                after->merge(one.storage->writes_);
                after->merge(one.storage->reads_);
            }
        }
        const bool over_cards = (
            cards_.size() > 1 &&
            (after->crossed > reaped_ || (crosses && after->last > reaped_))
        );
        const uint32_t cards = over_cards ? ~0u >> (32 - cards_.size()) : 0;
        const auto masked = [&](const Uses& uses) {
            return uses.last > reaped_ ? uses.before(number) : 0;
        };
        const uint32_t mask = masked(*after);
        // by card, from what the operand's writers are before this call is one of them
        std::array<uint32_t, KNQ_CARDS> early_of{};
        for (size_t c = 0; c < cards_.size(); ++c) {
            if (commands[c] && commands[c]->early >= 0) {
                Uses uses = barrier_;
                if (first) {
                    uses.merge(reads[commands[c]->early].storage->writes_);
                } else {
                    uses.merge(early.empty() ? *after : early[c]);
                }
                early_of[c] = masked(uses);
            }
        }

        Open& open = open_[number % KNQ_LINES];
        open.name = name;
        open.op = current_op();
        open.line = cards_[0].line;
        open.span_card = -1;
        open.timed = timing_;
        open.exchange = timing_ ? crossings::Exchange::current() : 0;
        open.cores.clear();
        open.programs.clear();
        for (const auto& command : commands) {
            open.programs.push_back(command ? command->program : 0);
        }
        open.reads.clear();
        open.writes.clear();
        for (const Named& one : reads) {
            one.storage->reads_.add(number, crosses);
            open.reads.push_back({one.storage->fate_, one.dtype, *one.shape});
        }
        for (const Named& one : writes) {
            if (first) {  // it waits for all before it: later calls wait for it alone
                one.storage->reads_ = {};
                one.storage->writes_ = {};
            }
            one.storage->writes_.add(number, crosses);
            open.writes.push_back({one.storage->fate_, one.dtype, *one.shape});
        }
        // the same lines on every card, so that one count says what is free
        uint32_t lines = KNQ_ENTRY_LINES;
        for (const auto& command : commands) {
            if (command) {
                lines = std::max(lines, lines_of(command->block.size()));
            }
        }
        const bool idle = reaped_ + 1 == number;
        for (size_t c = 0; c < cards_.size(); ++c) {
            const Command* const command = commands[c] ? &*commands[c] : nullptr;
            Stand stand;
            if (command) {
                stand = place(static_cast<int>(c), *command, number, mask, idle);
            }
            if (open.timed) {
                open.cores.push_back({stand.first, stand.cores});
            }
            store(
                static_cast<int>(c),
                lines,
                number,
                mask,
                early_of[c],
                cards,
                command,
                stand,
                open.timed
            );
        }
        return number;
    }

    Queue::Before Queue::before(
        const Card& card, uint64_t call, uint32_t after, bool all
    ) {
        Before before;
        for (uint32_t back = 1; back < KNQ_WINDOW && back < call; ++back) {
            const uint32_t place = (call - back) % KNQ_WINDOW;
            const Card::Part& part = card.parts[place];
            if (part.turn != 0) {
                // cores that write into one another's memory: all must have left it
                const auto turn = static_cast<uint32_t>(card.commands + 1 - part.turn);
                if ((all || after >> place & 1) && !(before.behind >> turn & 1)) {
                    before.turns |= 1u << turn;
                    before.behind |= 1u << turn | part.behind << turn;
                }
            } else if (after >> place & 1) {  // no core did it: what it waited for
                after |= part.after;
            }
        }
        return before;
    }

    // The first core of `count` side by side in number, from `at` on, none of them in
    // `taken`; `cores`: there are none.
    static uint32_t free_run(
        const std::array<uint32_t, 32>& taken,
        uint32_t columns,
        uint32_t cores,
        uint32_t at,
        uint32_t count
    ) {
        for (uint32_t begin = at; at < cores;) {
            const uint32_t x = at % columns, row = taken[at / columns] >> x;
            if (row & 1) {
                at += std::countr_one(row);
                begin = at;
                continue;
            }
            at = std::min(at + (row ? std::countr_zero(row) : columns - x), cores);
            if (at - begin >= count) {
                return begin;
            }
        }
        return cores;
    }

    // The core that ends a command is late in the next, in each again where it has a
    // part, and small commands that all begin at core 0 wait there for one another. So
    // one that may moves to cores that the last one leaves free. Those that stay:
    //   - any whose planner does not say `anywhere` or give a rectangle, as attention:
    //     its cores may go by their own number and would write into strangers;
    //   - an exclusive one without a rectangle, whatever is said: its cores do write to
    //     one another;
    //   - one with a first core of its own: the cores beside the links;
    //   - a small one given to an idle card, or that waits for the last one: it would
    //     not begin sooner elsewhere, and core 0 hears first that a command has ended.
    Queue::Stand Queue::place(
        int at, const Command& command, uint64_t call, uint32_t after, bool idle
    ) {
        Card& card = cards_[at];
        Stand stand{command.first, command.cores, 0};
        const uint32_t columns = card.spec.columns, all = workers(at);  // not all cores
        const uint32_t rows = columns == 0 ? 0 : all / columns;
        if (columns > 32 || rows == 0 || rows > card.taken.size()) {
            return stand;
        }
        const auto last = std::exchange(card.taken, {});
        const uint64_t before = std::exchange(card.last, call);
        if (command.wide != 0 && command.high <= rows) {
            const uint32_t right = columns - command.wide, low = rows - command.high;
            const uint32_t cores = ~0u >> (32 - command.wide);
            const auto free = [&](uint32_t x, uint32_t y) {
                uint32_t met = 0;
                for (uint32_t row = y; row < y + command.high; ++row) {
                    met |= last[row] & cores << x;
                }
                return met == 0;
            };
            uint32_t x = right, y = 0;
            if (
                !free(x, y) && !free(x = 0, y) && !free(x = right, y = low) &&
                !free(x = 0, y)
            ) {
                x = card.moved ? 0 : right;
                y = 0;
            }
            for (uint32_t row = y; row < y + command.high; ++row) {
                card.taken[row] = cores << x;
            }
            card.moved = x + y != 0;
            stand.cores += y * columns + x;  // those in front have no part
            stand.place = x | y << 8;
            return stand;
        }
        const uint32_t count = command.cores;
        const bool waits = (
            call - before < KNQ_WINDOW && after >> before % KNQ_WINDOW & 1
        );
        const bool small = (
            command.anywhere && !(command.flags & KM_FLAG_EXCLUSIVE) &&
            command.first == 0 && 2 * count <= all
        );
        if (small && idle) {
            card.cursor = count;
        } else if (small && !waits) {
            uint32_t first = free_run(last, columns, all, card.cursor, count);
            if (first == all) {
                first = free_run(last, columns, all, 0, count);
            }
            if (first == all) {
                first = card.cursor + count <= all ? card.cursor : 0;
            }
            stand.first = first;
            card.cursor = first + count;
        }
        uint32_t row = stand.first / columns, x = stand.first % columns;
        for (uint32_t left = count; left != 0; x = 0) {
            const uint32_t many = std::min(left, columns - x);
            card.taken[row++] = ~0u >> (32 - many) << x;
            left -= many;
        }
        return stand;
    }

    void Queue::store(
        int at,
        uint32_t lines,
        uint64_t call,
        uint32_t after,
        uint32_t early,
        uint32_t cards,
        const Command* command,
        const Stand& stand,
        bool timed
    ) {
        Card& card = cards_[at];
        std::array<uint32_t, 16 * lines_of(KNQ_BLOCK_WORDS)> words;
        std::fill_n(words.begin(), 16 * lines, 0u);
        const auto put = [&](uint32_t payload, uint32_t value) {
            words[payload / KNQ_PAYLOAD * 16 + KNQ_WORD(payload % KNQ_PAYLOAD)] = value;
        };
        uint32_t kind = command ? KNQ_COMMAND : KNQ_NOTHING;
        if (command && command->indexed) {
            kind |= KNQ_INDEXED;
        }
        const bool flows = command && command->flows;
        const uint32_t flow = card.flows % KNQ_FLOWS;
        if (flows) {
            const uint64_t before = card.flow_calls[flow];
            if (before != 0 && call - before < KNQ_WINDOW) {
                after |= 1u << before % KNQ_WINDOW;
            }
            card.flow_calls[flow] = call;
            ++card.flows;
        }
        const bool chained = command && command->chained;
        const bool exclusive = command && command->flags & KM_FLAG_EXCLUSIVE;
        Before before;
        uint32_t sooner = 0;  // as KNQ_A_EARLY
        if (chained) {
            before = Queue::before(card, call, after, exclusive);
            if (command->early >= 0) {
                sooner = Queue::before(card, call, early, false).turns | 1;
            }
            kind |= KNQ_CHAINED;
        } else if (exclusive) {
            after = ~0u;
        }
        card.commands += command != nullptr;
        card.parts[call % KNQ_WINDOW] = {
            command ? card.commands : 0, after, before.behind
        };
        if (command && timed) {
            kind |= KNQ_TIMED;
            std::memset(
                card.spec.channel + card.spec.records +
                    KNQ_TIMES(static_cast<uint32_t>(call)),
                0,
                16
            );
        }
        put(KNQ_E_KIND, kind | lines << 8);
        put(KNQ_E_NUMBER, static_cast<uint32_t>(call));
        put(KNQ_E_AFTER, after);
        put(KNQ_E_CARDS, cards);
        if (command) {
            put(KNQ_E_HEADER,
                command->handler |
                    (command->flags & ~uint32_t{KM_FLAG_EXCLUSIVE}) << 8 |
                    command->program << 24);
            put(KNQ_E_GROUP, (card.spec.first_core + stand.first) | stand.cores << 16);
            put(KNQ_E_BLOCK, static_cast<uint32_t>(command->block.size()));
            for (uint32_t i = 0; i < command->args.size(); ++i) {
                put(KNQ_E_ARGUMENTS + i, command->args[i]);
            }
            if (command->wide != 0) {
                put(KNQ_E_ARGUMENTS + KNQ_A_PLACE, stand.place);
            }
            if (chained && !command->bare) {
                put(KNQ_E_ARGUMENTS + KNQ_A_BEFORE, before.turns);
                if (sooner != 0) {
                    put(KNQ_E_ARGUMENTS + KNQ_A_EARLY, sooner);
                }
            }
            if (flows) {
                put(KNQ_E_ARGUMENTS + KNQ_A_FLOW, flow);
            }
            for (uint32_t i = 0; i < command->block.size(); ++i) {
                put(KNQ_E_BODY + i, command->block[i]);
            }
        }
        for (uint32_t line = 0; line < lines; ++line) {
            uint32_t* first = words.data() + 16 * line;
            first[0] = first[4] = first[8] = first[12] = card.line + line;
        }
        card.spec.port->lines(card.line, words.data(), lines);
        card.line += lines;
    }

    // ---- completions ----

    uint64_t Queue::arrived() const {
        uint64_t done = next_ - 1;
        for (size_t c = 0; c < cards_.size(); ++c) {
            const uint32_t low = load(status_ + KNQ_S_DONE(c));
            const auto ahead = (
                static_cast<int32_t>(low - static_cast<uint32_t>(reaped_))
            );
            done = std::min(done, reaped_ + static_cast<uint64_t>(std::max(ahead, 0)));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return done;
    }

    bool Queue::reap() {
        if (closed_) {  // all are done, and the status page may be gone
            return false;
        }
        const uint64_t done = arrived();
        while (reaped_ < done) {
            const uint64_t next = reaped_ + 1;
            if (waited_ && explained_ != next && late_on(next) >= 0) {
                return true;
            }
            settle(reaped_ + 1);
            ++reaped_;
        }
        return false;
    }

    int Queue::late_on(uint64_t call) const {
        for (size_t c = 0; c < cards_.size(); ++c) {
            const CardSpec& card = cards_[c].spec;
            const auto low = static_cast<uint32_t>(call);
            const volatile uint8_t*
                record = (card.channel + card.records + KNQ_RECORD(low));
            if ((load(record + 4) & 0xFF) == KNQ_LATE && load(record) == low) {
                return static_cast<int>(c);
            }
        }
        return -1;
    }

    bool Queue::explain(Lock& lock) {
        const uint64_t call = reaped_ + 1;
        if (!waited_ || closed_ || explained_ == call || call > arrived()) {
            return false;
        }
        const int card = late_on(call);
        if (card < 0) {
            return false;
        }
        if (explaining_) {  // another thread asks
            lock.unlock();
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            lock.lock();
            return true;
        }
        explaining_ = true;
        const uint32_t program = open_[call % KNQ_LINES].programs.at(card);
        const auto waited = waited_, ended = ended_;  // close() lets go of its own
        lock.unlock();
        std::string text, why;
        try {
            text = waited(card, program);
            why = ended ? ended(card, program) : "";  // a load's end with the run
        } catch (...) {                               // an interrupt
            lock.lock();
            explaining_ = false;
            throw;
        }
        lock.lock();
        explaining_ = false;
        if (!why.empty()) {
            const Open& open = open_[call % KNQ_LINES];
            lose(
                "card " + std::to_string(card) + "'s run ended: " + why +
                    "; the oldest call not done is " + described(open),
                lock
            );
            return true;
        }
        explanation_ = std::move(text);
        explained_ = call;
        say(failure_of(call, open_[call % KNQ_LINES]) + log_, lock);
        return true;
    }

    void Queue::say(const std::string& text, Lock& lock) {
        if (const auto said = said_) {
            lock.unlock();
            said(text);
            lock.lock();
        }
    }

    void Queue::notice(Lock& lock) {
        while (reap() && !explaining_ && explain(lock)) {
        }  // explaining_: another thread sees to it
    }

    std::string Queue::ended(Lock& lock) {
        std::string why;
        const std::vector<uint32_t> programs = (
            open_[(reaped_ + 1) % KNQ_LINES].programs
        );
        const auto ended = ended_;
        lock.unlock();
        for (int c = 0; c < cards() && why.empty(); ++c) {
            why = ended(c, programs.at(c));
            if (!why.empty()) {
                why = "card " + std::to_string(c) + "'s run ended: " + why;
            }
        }
        lock.lock();
        return why;
    }

    std::string Queue::oldest() const {
        return described(open_[(reaped_ + 1) % KNQ_LINES]);
    }

    std::string Queue::described(const Open& open) {
        std::string text = open.op != nullptr ? open.op : open.name;
        text += "(";
        for (size_t i = 0; i < open.reads.size(); ++i) {
            text += i ? ", " : "";
            text += knn::described(open.reads[i].dtype, open.reads[i].shape);
        }
        text += ") -> ";
        for (size_t i = 0; i < open.writes.size(); ++i) {
            text += i ? ", " : "";
            text += knn::described(open.writes[i].dtype, open.writes[i].shape);
        }
        return text;
    }

    // A call is done on every card: its error, or one of what it read, is its results'.
    void Queue::settle(uint64_t call) {
        Open& open = open_[call % KNQ_LINES];
        if (open.timed) {
            read_times(call, open);
        }
        std::string failure = failure_of(call, open);
        const bool late = !failure.empty() && late_on(call) >= 0;
        if (!failure.empty()) {
            failure += log_;
            if (late && unsaid_.empty()) {
                unsaid_ = failure;
            }
            for (const Card& card : cards_) {  // read: the number comes again, 2^32 on
                uint8_t* const records = card.spec.channel + card.spec.records;
                const auto low = static_cast<uint32_t>(call);
                volatile uint8_t* const record = records + KNQ_RECORD(low);
                *reinterpret_cast<volatile uint32_t*>(record + 4) = 0;
            }
        }
        for (const Operand& read : open.reads) {
            if (failure.empty()) {
                failure = read.fate->failure;
            }
        }
        if (!failure.empty()) {
            fail(open, failure);
        }
        if (late) {
            pass_on(call);
        }
        if (open.span_card >= 0) {
            unstage(open.span_card, open.span);
        }
        open.reads.clear();
        open.writes.clear();
    }

    // What the open calls after `call` make of its results fails with them now: a read
    // of it is told without their being done, which a card in trouble may never do.
    void Queue::pass_on(uint64_t call) {
        for (uint64_t next = call + 1; next < next_; ++next) {
            const Open& open = open_[next % KNQ_LINES];
            for (const Operand& read : open.reads) {
                if (!read.fate->failure.empty()) {
                    fail(open, read.fate->failure);
                    break;
                }
            }
        }
    }

    void Queue::fail(const Open& open, const std::string& failure) {
        for (const Operand& write : open.writes) {
            if (write.fate->failure.empty()) {
                write.fate->failure = failure;
                if (write.fate->storage != nullptr) {
                    write.fate->storage->fail(failure);
                }
            }
        }
    }

    std::string Queue::failure_of(uint64_t call, const Open& open) const {
        for (size_t c = 0; c < cards_.size(); ++c) {
            const auto low = static_cast<uint32_t>(call);
            const CardSpec& card = cards_[c].spec;
            const volatile uint8_t*
                record = (card.channel + card.records + KNQ_RECORD(low));
            const uint32_t what = load(record + 4);
            if (what == 0 || load(record) != low) {
                continue;
            }
            std::string text = described(open);
            text += " failed on card " + std::to_string(c) + " in " + open.name + ": ";
            const std::string detail = std::to_string(what >> 8);
            const std::string word = std::to_string(load(record + 8));
            switch (what & 0xFF) {
                case KNQ_REFUSED:
                    return (
                        text + "the card refused the command (reason " + detail + ")"
                    );
                case KNQ_LATE:
                    text += "it was not done ";
                    text += (
                        deadline_ > 0
                            ? "in " + std::to_string(std::lround(deadline_)) + " s"
                            : "by its deadline"
                    );
                    text += " and was given up";
                    if (explained_ == call && !explanation_.empty()) {
                        text += ": " + explanation_;
                    }
                    return text;
                case KNQ_OUTSIDE:
                    return (
                        text +
                        outside(
                            static_cast<int32_t>(load(record + 8)), load(record + 12)
                        )
                    );
                default:
                    return text + "the kernel reported error " + word;
            }
        }
        return {};
    }

    void Queue::lose(std::string why) {
        lost_ = std::move(why) + log_;
        for (uint64_t call = reaped_ + 1; call < next_; ++call) {
            fail(open_[call % KNQ_LINES], lost_);
        }
        reaped_ = next_ - 1;
    }

    void Queue::lose(std::string why, Lock& lock) {
        lose(std::move(why));
        say(std::string(lost_), lock);
    }

    template <class Ready>
    void Queue::until(Lock& lock, Ready ready) {
        Pause pause;
        uint64_t seen = reaped_;
        auto since = Clock::now();
        auto looked = since;
        double asked = 0;
        while (lost_.empty()) {
            reap();
            if (explain(lock)) {
                continue;
            }
            if (ready()) {
                return;
            }
            if (reaped_ != seen || reaped_ == next_ - 1) {
                seen = reaped_;
                since = Clock::now();
                asked = 0;
            }
            if (seconds_since(looked) > kLookSeconds) {
                looked = Clock::now();
                if (waiting_) {
                    lock.unlock();
                    waiting_();
                    lock.lock();
                }
                for (size_t c = 0; c < cards_.size(); ++c) {
                    const volatile uint8_t* state = status_ + KNQ_S_STATE(c);
                    const uint32_t said = load(state);
                    if (said == KNQ_STATE_BROKEN) {
                        lose(
                            "card " + std::to_string(c) + "'s queue stopped (cause " +
                                std::to_string(load(state + 4)) + ", word " +
                                std::to_string(load(state + 8)) + ")",
                            lock
                        );
                        return;
                    }
                    // not by close(), which waits before it ends the lists
                    if (said == KNQ_STATE_ENDED && !closed_) {
                        lose(
                            "card " + std::to_string(c) +
                                "'s queue ended: its run was stopped",
                            lock
                        );
                        return;
                    }
                }
                if (ended_ && seconds_since(since) > asked + kQuietSeconds) {
                    const std::string first = oldest();
                    const std::string why = ended(lock);
                    if (!lost_.empty() || closed_) {  // another thread's wait was first
                        return;
                    }
                    if (!why.empty()) {
                        lose(why + "; the oldest call not done is " + first, lock);
                        return;
                    }
                    asked = seconds_since(since);
                }
                if (seconds_since(since) > limit_) {
                    lose(
                        std::string("no call was done for ") +
                            std::to_string(static_cast<int>(limit_)) +
                            " s; the oldest is " + oldest(),
                        lock
                    );
                    return;
                }
            }
            lock.unlock();
            pause();
            lock.lock();
        }
    }

    uint64_t Queue::last() {
        Lock lock(mutex_);
        return next_ - 1;
    }

    bool Queue::done(uint64_t call) {
        Lock lock(mutex_);
        notice(lock);
        return reaped_ >= call;
    }

    void Queue::look() const {
        if (waiting_) {
            waiting_();
        }
    }

    void Queue::aside(const std::function<void()>& wait) const {
        aside_ ? aside_(wait) : wait();
    }

    void Queue::wait(uint64_t call) {
        Lock lock(mutex_);
        until(lock, [&] {
            return reaped_ >= call;
        });
    }

    void Queue::synchronize() {
        Lock lock(mutex_);
        const uint64_t call = next_ - 1;
        until(lock, [&] {
            return reaped_ >= call || !unsaid_.empty();
        });
        if (const std::string& why = lost_.empty() ? unsaid_ : lost_; !why.empty()) {
            const std::string told = why;
            unsaid_.clear();
            throw Error(told);
        }
    }

    std::string Queue::lost() {
        Lock lock(mutex_);
        return lost_;
    }

    void Queue::close() {
        Lock lock(mutex_);
        if (closed_) {
            return;
        }
        std::exception_ptr interrupted;
        try {
            if (standing_ && lost_.empty()) {
                make_room(2, true, lock);
                put_back(lock);
            }
            until(lock, [&] {
                return reaped_ == next_ - 1;
            });
        } catch (...) {  // a signal's: the cards are stopped with the calls they have
            interrupted = std::current_exception();
            if (!lock.owns_lock()) {
                lock.lock();
            }
            lose("closed before its calls were done");
        }
        closed_ = true;
        for (Card& card : cards_) {
            if (lost_.empty()) {
                std::array<uint32_t, 16> words{};
                words[0] = words[4] = words[8] = words[12] = card.line;
                words[KNQ_WORD(KNQ_E_KIND)] = KNQ_END | 1u << 8;
                words[KNQ_WORD(KNQ_E_NUMBER)] = static_cast<uint32_t>(next_);
                card.spec.port->lines(card.line++, words.data(), 1);
            }
            card.spec.port.reset();  // the card may close before the last storage goes
        }
        // They hold the session, which a storage that stays would keep to the end.
        const auto gone = std::tuple(
            std::exchange(waited_, {}),
            std::exchange(ended_, {}),
            std::exchange(said_, {})
        );
        lock.unlock();
        if (interrupted) {
            std::rethrow_exception(interrupted);
        }
    }

    // ---- the host channel ----

    uint64_t Queue::give_staged(
        const char* name,
        std::span<const Tensor> reads,
        std::span<const Tensor> writes,
        std::span<const std::optional<Command>> commands,
        int at,
        uint64_t span,
        Lock& lock
    ) {
        Lent room;
        const auto from = name_all(reads, room->reads);
        const auto to = name_all(writes, room->writes);
        try {
            std::optional<Uses> after;
            return give(name, from, to, commands, false, after, lock);
        } catch (...) {
            if (!lock.owns_lock()) {
                lock.lock();
            }
            unstage(at, span);
            throw;
        }
    }

    std::optional<Queue::Staging> Queue::stage(int at, uint64_t bytes) {
        Card& card = cards_[at];
        auto& spans = card.spans;
        const uint64_t begin = card.spec.staging, end = card.spec.channel_bytes;
        uint64_t offset = begin;
        if (!spans.empty()) {
            const uint64_t oldest = spans.front().begin;
            offset = spans.back().end;
            if (spans.back().begin >= oldest) {
                if (offset + bytes > end) {
                    offset = begin;  // the rest of the channel is left out
                    if (offset + bytes > oldest) {
                        return std::nullopt;
                    }
                }
            } else if (offset + bytes > oldest) {
                return std::nullopt;
            }
        } else if (offset + bytes > end) {
            return std::nullopt;
        }
        spans.push_back({offset, offset + bytes, false});
        return Staging{card.span_id + spans.size() - 1, offset};
    }

    void Queue::unstage(int at, uint64_t id) {
        Card& card = cards_[at];
        card.spans[id - card.span_id].free = true;
        while (!card.spans.empty() && card.spans.front().free) {
            card.spans.pop_front();
            ++card.span_id;
        }
    }

    Command Queue::transfer(
        bool to_card,
        const Tensor& tensor,
        int at,
        uint64_t first,
        uint64_t pages,
        uint64_t offset
    ) const {
        const CardSpec& card = cards_[at].spec;
        const auto page = static_cast<uint32_t>(bytes_of(tensor.dtype, kPageElements));
        const uint32_t chunk = std::max(card.chunk / page, 1u) * page;
        const uint64_t chunks = (pages * page + chunk - 1) / chunk;
        Command command;
        command.handler = to_card ? KM_HANDLER_PULL : KM_HANDLER_PUSH;
        command.cores = static_cast<uint32_t>(
            std::min<uint64_t>({chunks, kTransferCores, card.cores})
        );
        command.args[KM_TRANSFER_ADDRESS] = address(tensor, at);
        command.args[KM_TRANSFER_PAGE] = page;
        command.args[KM_TRANSFER_FIRST] = static_cast<uint32_t>(first);
        command.args[KM_TRANSFER_PAGES] = static_cast<uint32_t>(pages);
        command.args[KM_TRANSFER_OFFSET] = static_cast<uint32_t>(offset);
        command.args[KM_TRANSFER_WORDS] = static_cast<uint32_t>(offset + pages * page);
        command.args[KM_TRANSFER_REGION] = static_cast<uint32_t>(card.channel_bytes);
        command.args[KM_TRANSFER_NONCE] = static_cast<uint32_t>(next_) | 1u;
        command.args[KM_TRANSFER_BUFFER] = card.buffer;
        command.args[KM_TRANSFER_CHUNK] = chunk;
        return command;
    }

    void Queue::pull(const Tensor& out, int at, uint64_t pages, const Fill& fill) {
        const auto page = static_cast<uint64_t>(bytes_of(out.dtype, kPageElements));
        const uint64_t words = kTransferCores * KM_TRANSFER_WORD_BYTES;
        const uint64_t most = kTransferBytes / page;
        for (uint64_t first = 0; first < pages; first += most) {
            const uint64_t count = std::min(most, pages - first);
            std::optional<Staging> room;
            {
                Lock lock(mutex_);
                require_alive();
                until(lock, [&] {
                    room = stage(at, count * page + words);
                    return room.has_value();
                });
                require_alive();
            }
            fill(cards_[at].spec.channel + room->offset, first, count);
            Lock lock(mutex_);
            std::vector<std::optional<Command>> commands(cards_.size());
            commands[at] = transfer(true, out, at, first, count, room->offset);
            const uint64_t call = give_staged(
                "upload", {}, {&out, 1}, commands, at, room->id, lock
            );
            open_[call % KNQ_LINES].span_card = at;
            open_[call % KNQ_LINES].span = room->id;
        }
    }

    void Queue::push(const Tensor& in, int at, uint64_t pages, const Use& use) {
        struct Piece {
            uint64_t call, first, pages;
            Staging room;
            Command command;
        };

        const auto page = static_cast<uint64_t>(bytes_of(in.dtype, kPageElements));
        const uint64_t slots = kTransferCores * KM_TRANSFER_WORD_BYTES;
        const uint64_t most = kTransferBytes / page;
        uint8_t* channel = cards_[at].spec.channel;
        std::deque<Piece> pieces;
        const auto start = [&](Lock& lock, uint64_t first) {
            const uint64_t count = std::min(most, pages - first);
            const auto room = stage(at, count * page + slots);
            if (!room) {
                return false;
            }
            std::memset(channel + room->offset + count * page, 0, slots);
            std::vector<std::optional<Command>> commands(cards_.size());
            commands[at] = transfer(false, in, at, first, count, room->offset);
            const Command command = *commands[at];
            const uint64_t call = give_staged(
                "download", {&in, 1}, {}, commands, at, room->id, lock
            );
            pieces.push_back({call, first, count, *room, command});
            return true;
        };
        // every word a core writes after its pages, there once its pages are
        const auto landed = [&](const Piece& piece) {
            const volatile uint8_t*
                word = (channel + piece.command.args[KM_TRANSFER_WORDS]);
            const uint32_t nonce = piece.command.args[KM_TRANSFER_NONCE];
            for (uint32_t rank = 0; rank < piece.command.cores; ++rank) {
                const uint64_t bytes = (
                    share(piece.pages, rank, piece.command.cores) * page
                );
                if (
                    load(word) != nonce || load(word + 4) != bytes ||
                    load(word + 8) != rank ||
                    load(word + 12) != (KM_TRANSFER_MARK ^ nonce)
                ) {
                    return false;
                }
                word += KM_TRANSFER_WORD_BYTES;
            }
            return true;
        };

        // A download left early (a signal's exception): a piece's span goes back
        // once its call is done.
        struct Left {
            Queue& queue;
            std::deque<Piece>& pieces;
            int at;

            ~Left() {
                if (pieces.empty()) {
                    return;
                }
                const Lock lock(queue.mutex_);
                for (const Piece& piece : pieces) {
                    if (piece.call > queue.reaped_) {
                        queue.open_[piece.call % KNQ_LINES].span_card = at;
                        queue.open_[piece.call % KNQ_LINES].span = piece.room.id;
                    } else {
                        queue.unstage(at, piece.room.id);
                    }
                }
            }
        } const left{*this, pieces, at};

        uint64_t next = 0;
        while (next < pages || !pieces.empty()) {
            {
                Lock lock(mutex_);
                require_alive();
                while (next < pages && pieces.size() < 4 && start(lock, next)) {
                    next += pieces.back().pages;
                }
                if (pieces.empty()) {  // others hold the channel
                    until(lock, [&] {
                        return start(lock, next);
                    });
                    require_alive();
                    next += pieces.back().pages;
                }
                const auto& from = static_cast<const CardStorage&>(*in.storage);
                const std::string& failure = from.fate_->failure;
                until(lock, [&] {
                    return reaped_ >= pieces.front().call || !failure.empty();
                });
                require_alive();
                if (!failure.empty()) {  // no values come; the storage tells why
                    return;
                }
            }
            const Piece piece = pieces.front();
            pieces.pop_front();
            const auto done = Clock::now();
            Pause pause;
            bool there = landed(piece);
            while (!there && seconds_since(done) < kWordSeconds) {
                pause();
                there = landed(piece);
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (there) {
                use(channel + piece.room.offset, piece.first, piece.pages);
            }
            Lock lock(mutex_);
            unstage(at, piece.room.id);
            if (!there) {
                throw Error(
                    "a download from card " + std::to_string(at) +
                    " did not arrive: the call is done but its last bytes are not "
                    "here" +
                    log_
                );
            }
        }
    }

}  // namespace knn
