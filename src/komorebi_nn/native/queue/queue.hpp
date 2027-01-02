// The queue: calls given by the host, run by the cards in the order of the memory they
// share (docs/internals/queue.md). Plain C++: the cards are behind Port.
#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "bridge/device.hpp"
#include "bridge/waiting.hpp"
#include "queue/abi.h"
#include "queue/arena.hpp"
#include "queue/uses.hpp"

namespace knn {

    // Stores lines (16 words each, numbered) into a card's list, line n at place
    // n % KNQ_LINES, in any order and all on their way when it returns.
    class Port {
    public:
        virtual ~Port() = default;
        virtual void lines(uint32_t first, const uint32_t* words, uint32_t count) = 0;
    };

    // One card, as the session that loaded the programs describes it.
    struct CardSpec {
        std::unique_ptr<Port> port;
        uint32_t first_core = 0, cores = 0;   // its ranks in the run
        uint64_t arena = 0, arena_bytes = 0;  // bank address, bytes in every bank
        uint8_t* channel = nullptr;           // the host channel's region, mapped here
        uint64_t records = 0;                 // its error records there (abi.h), zeroed
        uint64_t channel_bytes = 0;           // the region, as the transfers name it
        uint64_t staging = 0;                 // from here to its end is the queue's
        uint32_t buffer = 0, chunk = 0;       // the cores' transfer buffer in L1
        uint32_t columns = 0;                 // cores of a row of its grid
        std::vector<uint32_t> panels;  // first columns of the multicast rectangles
        uint32_t core_arena = 0;       // bytes of L1 that the kernels' commands lay out
    };

    struct QueueSpec {
        std::vector<CardSpec> cards;
        volatile uint8_t* status = nullptr;  // the status page (abi.h), zeroed
        uint32_t banks = 0;  // of DRAM on every card: page p is in bank p % banks
        // seconds without any call done, with calls given, after which the cards are
        // taken as lost: above twice the run's command deadline
        double limit = 60;
        double deadline = 0;  // a command's, for the error of one given up; 0: not told
        // As the threads were told. Calls are given only once every thread says it
        // serves: until then its done word is 0, which can read as calls that are done.
        uint64_t first_call = 1;
        uint32_t first_line = KNQ_ENTRY_LINES;
        // The least utilization, of 1024, that a thread which gives calls asks the
        // kernel to take it for when it sets the clock of its CPU. 0: none asks.
        int host_clock = 0;
        std::string log;  // the log file a card's failure names; empty: none
        // Called now and then while a wait goes on, the queue unlocked; what it
        // throws ends the wait.
        std::function<void()> waiting;
        // Runs what it is given, a wait for a lock, without whatever a thread that
        // holds the lock may need for `waiting`.
        std::function<void(const std::function<void()>&)> aside;
        // Asked with the queue unlocked, of a card and its call's program: where the
        // cores of a call given up waited; why the card's run ended, empty: it runs.
        std::function<std::string(int, uint32_t)> waited, ended;
        // Given, with the queue unlocked, each call given up as soon as the queue sees
        // it, and why the cards are lost: for the user to read before any error.
        std::function<void(const std::string&)> said;
    };

    // What one card runs for a call: a handler of a program on `cores` of its cores.
    struct Command {
        uint32_t handler = 0, program = 0;
        uint32_t first = 0, cores = 1;  // counted from the card's first core
        uint32_t flags = 0;             // KM_FLAG_*
        bool indexed = false;           // it tells an index outside its dim
        bool flows = false;             // its cores wake one another (KNQ_A_FLOW)
        // Its cores wait for those of the commands before it (nn::enter), not the
        // thread.
        bool chained = false;
        // Chained, and its arguments are all its own: its cores wait by the runtime
        // (KM_FLAG_AFTER), or for nothing.
        bool bare = false;
        // The sides of the rectangle from core 0 on that has every core with a part, of
        // a kernel that takes it anywhere: the queue says where (KNQ_A_PLACE). 0: here.
        uint8_t wide = 0, high = 0;
        // Its cores go by their rank in it alone and write to no other core: a small
        // one may begin at any core. Only for a kernel that says so (plan::Command).
        bool anywhere = false;
        // Which of the call's reads its cores read before the rest of what they wait
        // for is done (KNQ_A_EARLY). -1: none.
        int early = -1;
        std::array<uint32_t, 10> args{};
        // at most KNQ_BLOCK_WORDS words the cores read as the command's block, whose
        // address and length take the place of args 7 and 8
        std::span<const uint32_t> block;
    };

    // What brings a class of the user's own on the cores of each card and the device's
    // program back.
    struct Turn {
        using Commands = std::vector<std::optional<Command>>;
        // the device's, before the load of another program: takes what is owed
        Commands settle;
        Commands load, back;  // the class's, the device's
        // Behind it, where the class had the place of words that commands leave for
        // the next; else empty.
        Commands clear;
    };

    class CardStorage;
    struct Recording;

    // What becomes of a storage's values, for the calls that read them: it outlives the
    // storage. Under the queue's lock.
    struct Fate {
        CardStorage* storage = nullptr;  // null once the storage is gone
        std::string failure;             // empty: none
    };

    class Queue : public std::enable_shared_from_this<Queue> {
    public:
        explicit Queue(QueueSpec spec);
        ~Queue();

        int cards() const {
            return static_cast<int>(cards_.size());
        }

        uint32_t banks() const {
            return banks_;
        }

        uint32_t cores(int card) const {
            return cards_[card].spec.cores;
        }

        // Those of them that calls compute on, its first ones: of several cards the
        // last core is kept for what crosses the links.
        uint32_t workers(int card) const {
            return cores(card) - (cards() > 1 ? 1 : 0);
        }

        const CardSpec& spec(int card) const {
            return cards_[card].spec;
        }

        // Memory of `bytes[c]` bytes in every bank of card c (0: none there).
        std::shared_ptr<CardStorage> allocate(std::span<const uint64_t> bytes);

        // The same without an address until place(), for the result of a call that is
        // given later; null: now is no time for it. behind: the calls that have to be
        // open at least.
        std::shared_ptr<CardStorage> promise(
            std::span<const uint64_t> bytes, size_t behind
        );
        // Whether so much more leaves less than promise() leaves free.
        bool is_tight(std::span<const uint64_t> bytes);
        // Whether so many calls are open.
        bool is_behind(size_t calls);
        // Gives a promised storage its memory; OutOfMemory: it stays promised.
        void place(CardStorage& storage);

        // Queues a call, commands[c] on card c, or nothing there; returns its number.
        // crosses: it works on other cards' parts of them. A tensor may be null.
        uint64_t call(
            const char* name,
            std::span<const Tensor> reads,
            std::span<const Tensor> writes,
            std::span<const std::optional<Command>> commands,
            bool crosses = false
        );

        // Calls on the same tensors that do not wait for each other, only for those
        // before the first: no two work on one page. Returns the last one's number.
        uint64_t together(
            const char* name,
            std::span<const Tensor> reads,
            std::span<const Tensor> writes,
            std::span<const std::vector<std::optional<Command>>> calls,
            bool crosses
        );

        // Calls one after the other with no other call beside or between them: each
        // waits for all before it, and every later call for the last one.
        uint64_t alone(
            const char* name,
            std::span<const Tensor> reads,
            std::span<const Tensor> writes,
            std::span<const std::vector<std::optional<Command>>> calls
        );

        // A call of a class of the user's own, behind all before it. Its program takes
        // the place of the device's on the cores and stays until a call of the device's
        // own: `turn` is asked unless the last call left it there. Returns its number.
        uint64_t own(
            const char* name,
            std::span<const Tensor> reads,
            std::span<const Tensor> writes,
            Turn::Commands run,
            const std::function<Turn()>& turn
        );

        // The calls of a list kept, in their order, each as call() gives it. outside:
        // the storages of its slots that have a number there; words: its blocks' given
        // ones. The last one's number.
        uint64_t replay(
            const Recording& list,
            std::span<const std::shared_ptr<Storage>> outside,
            std::span<const uint32_t> words = {}
        );

        // on: every call is done, and those of other threads wait until hold(false), so
        // that the session's own commands do not come between the queue's.
        void hold(bool on);

        // Fills pages [first, first + pages) of `out` on `card`: `fill` writes
        // them into the memory it is given before this returns.
        using Fill = std::function<void(uint8_t* to, uint64_t first, uint64_t pages)>;
        void pull(const Tensor& out, int card, uint64_t pages, const Fill& fill);
        // Hands `use` the pages of `in` on `card`, after the calls that write them.
        using Use = std::function<
            void(const uint8_t* from, uint64_t first, uint64_t pages)>;
        void push(const Tensor& in, int card, uint64_t pages, const Use& use);

        uint64_t last();
        // Waits for every call given so far, or until one is given up.
        void synchronize();
        bool done(uint64_t call);
        void wait(uint64_t call);
        // For work of the host's that goes on for long: QueueSpec::waiting, and a wait
        // for a lock under which that is called.
        void look() const;
        void aside(const std::function<void()>& wait) const;

        Memory memory();
        void reset_peak();
        // As Device::time.
        std::vector<Timed> time(bool on);

        // Every call done, then the threads' lists ended. No call after it.
        void close();
        // Why the cards take no more calls; empty while they do.
        std::string lost();

    private:
        friend class CardStorage;

        // Memory of the host channel handed out in order, given back in any.
        struct Span {
            uint64_t begin = 0, end = 0;
            bool free = false;
        };

        struct Card {
            Card(CardSpec given, uint32_t first_line) :
                spec(std::move(given)),
                arena(spec.arena, spec.arena_bytes),
                line(first_line) {
            }

            CardSpec spec;
            Arena arena;
            uint32_t line;           // the next line
            uint64_t allocated = 0;  // bytes in every bank
            uint64_t promised = 0;   // and those to come
            uint64_t peak = 0;
            std::deque<Span> spans;
            uint64_t span_id = 0;   // the first of `spans`
            uint64_t commands = 0;  // given to this card
            uint32_t flows = 0;     // of them, those whose cores wake one another
            uint64_t flow_calls[KNQ_FLOWS] = {};  // the last calls of these

            // What this card did in call n, at n % KNQ_WINDOW.
            struct Part {
                uint64_t turn = 0;   // which of its commands; 0: none
                uint32_t after = 0;  // none: the calls it waited for, as KNQ_E_AFTER
                // bit d: the card's d-th command before it is left by all its cores
                // once this one is (0 where the thread waited: not known here)
                uint32_t behind = 0;
            };

            std::array<Part, KNQ_WINDOW> parts{};

            // The last command: its call, and its cores, a word a row, a bit a column.
            uint64_t last = 0;
            std::array<uint32_t, 32> taken{};
            bool moved = false;   // the last product stands elsewhere than at 0
            uint32_t cursor = 0;  // behind the last small command that chose a place
        };

        // Where a command stands: its first core and how many the card gives it to, and
        // where a product's rectangle begins among them, as KNQ_A_PLACE.
        struct Stand {
            uint32_t first = 0, cores = 0, place = 0;
        };

        struct Operand {
            std::shared_ptr<Fate> fate;
            DType dtype;
            Dims shape;
        };

        // A call given and not known to be done.
        struct Open {
            const char* name = nullptr;
            const char* op = nullptr;
            std::vector<Operand> reads, writes;
            uint32_t line = 0;  // its first
            bool timed = false;
            uint64_t exchange = 0;  // of a timed call: crossings::Exchange
            // a timed call's first core and cores on each card; no cores: nothing
            std::vector<std::pair<uint32_t, uint32_t>> cores;
            std::vector<uint32_t> programs;  // on each card; of a Turn: the class's
            int span_card = -1;              // the staging to give back when it is done
            uint64_t span = 0;
        };

        struct Staging {
            uint64_t id = 0, offset = 0;
        };

        using Lock = std::unique_lock<std::mutex>;

        // A tensor that a call names, whose holder outlives the giving.
        struct Named {
            CardStorage* storage;
            DType dtype;
            const Dims* shape;
        };

        // What the giving of calls needs room for, kept by each thread for the next.
        struct Scratch {
            std::vector<Named> reads, writes;
            std::vector<uint64_t> numbers;
            std::vector<std::vector<uint32_t>> blocks;
            std::vector<std::optional<Command>> commands;
            std::vector<Uses> early;
        };

        // A thread's Scratch, its own as long as this lives: a wait inside may run
        // Python, which may give a call.
        class Lent;
        // The tensors among `from` that are there, into `named`.
        static std::span<const Named> name_all(
            std::span<const Tensor> from, std::vector<Named>& named
        );

        // The device's own program is back on the cores before the call, unless it is
        // `of_turn`, of own() or put_back(). early: with `after` given, what each
        // card's command waits for with the operand it reads early; none: with `after`.
        uint64_t give(
            const char* name,
            std::span<const Named> reads,
            std::span<const Named> writes,
            std::span<const std::optional<Command>> commands,
            bool crosses,
            std::optional<Uses>& after,
            Lock& lock,
            bool of_turn = false,
            std::span<const Uses> early = {}
        );
        // Gives the load of the device's own program, where a class's stands.
        void put_back(Lock& lock);
        // Waits while another thread holds the queue.
        void gate(Lock& lock);
        // Waits until `calls` more fit in the list, whatever they are.
        void make_room(size_t calls, bool look, Lock& lock);
        // Where call `call`'s command stands, the next of card `at`; it waits for the
        // calls of `after` (KNQ_E_AFTER). `idle`: every call before it is done.
        Stand place(
            int at, const Command& command, uint64_t call, uint32_t after, bool idle
        );
        void store(
            int card,
            uint32_t lines,
            uint64_t call,
            uint32_t after,
            uint32_t early,
            uint32_t cards,
            const Command* command,
            const Stand& stand,
            bool timed
        );

        struct Before {
            uint32_t turns = 0;   // bit d: the d-th command before it
            uint32_t behind = 0;  // these, and those they waited for themselves
        };

        // What the cores of the card's next command wait for, for `after`; all: for
        // every command before it. What other cards do the thread waits for.
        static Before before(const Card& card, uint64_t call, uint32_t after, bool all);
        Command transfer(
            bool to_card,
            const Tensor& tensor,
            int card,
            uint64_t first,
            uint64_t pages,
            uint64_t offset
        ) const;

        void require_alive() const;
        uint64_t arrived() const;  // every call up to it is done on every card
        // Settles what is done, up to a call given up that explain() has yet to ask
        // about: then true.
        bool reap();
        // The card that gave `call` up, or -1.
        int late_on(uint64_t call) const;
        // Whether the next call was given up and `waited` is asked about it now: the
        // caller looks again.
        bool explain(Lock& lock);
        // `ended`'s answer for the first card whose run ended, the lock let go
        // meanwhile.
        std::string ended(Lock& lock);
        static std::string described(const Open& open);  // its operator and shapes
        std::string oldest() const;                      // the oldest open call
        void settle(uint64_t call);
        void pass_on(uint64_t call);
        static void fail(const Open& open, const std::string& failure);
        void lose(std::string why);
        void lose(std::string why, Lock& lock);  // and says it
        void say(const std::string& text, Lock& lock);
        // reap() and explain(). A new call does both too (make_room's `look`), so that
        // a loop which reads nothing is told.
        void notice(Lock& lock);
        // A timed call's times, once they are here.
        void read_times(uint64_t call, const Open& open);
        std::string failure_of(uint64_t call, const Open& open) const;
        // give() for a call that fills a staged span, given back when it throws.
        uint64_t give_staged(
            const char* name,
            std::span<const Tensor> reads,
            std::span<const Tensor> writes,
            std::span<const std::optional<Command>> commands,
            int at,
            uint64_t span,
            Lock& lock
        );
        // Waits until `ready()` or the cards are lost, looking with the lock held.
        template <class Ready>
        void until(Lock& lock, Ready ready);
        std::optional<Staging> stage(int card, uint64_t bytes);
        void unstage(int card, uint64_t id);
        void release(CardStorage& storage);
        bool leaves_little(std::span<const uint64_t> bytes) const;
        void take(CardStorage& storage, std::span<const uint64_t> bytes, Lock& lock);

        std::mutex mutex_;
        std::optional<std::thread::id> holder_;
        std::condition_variable freed_;  // of its holder
        std::vector<Card> cards_;
        volatile uint8_t* status_;
        uint32_t banks_;
        double limit_;
        const int host_clock_;
        uint64_t next_;    // the next call's number
        uint64_t reaped_;  // every call up to it is done and settled
        Uses barrier_;     // of alone() and own(), the last: every later call waits

        // The class whose program the cores hold, by its last call.
        struct Standing {
            const char* name;
            const char* op;
            std::vector<uint32_t> programs;  // a card
            Turn::Commands back, clear;
        };

        std::optional<Standing> standing_;  // none: the device's own
        std::vector<Open> open_;
        std::string lost_;
        std::string log_;  // "; the log: FILE" after what a card failed with, or empty
        std::function<void()> waiting_;
        std::function<void(const std::function<void()>&)> aside_;
        std::function<std::string(int, uint32_t)> waited_, ended_;
        std::function<void(const std::string&)> said_;
        double deadline_;
        bool explaining_ = false;
        uint64_t explained_ = 0;   // the call that `explanation_` is of
        std::string explanation_;  // what its cores waited for
        std::string unsaid_;       // the first call given up, until synchronize() tells
        bool closed_ = false;
        bool timing_ = false;
        // a card's clock beyond the 32 bits a call tells: the last time read
        std::vector<uint64_t> clocks_;
        std::vector<Timed> times_;
    };

    // A storage on the cards. Its memory goes back when it is destroyed, for calls
    // given after that.
    class CardStorage : public Storage {
    public:
        struct Part {
            uint64_t address = 0;  // its bank address
            uint64_t bytes = 0;    // in every bank; 0: nothing on this card
        };

        explicit CardStorage(std::shared_ptr<Queue> queue);
        ~CardStorage() override;

        std::vector<Part> parts;
        const uint32_t banks;
        const uint64_t id = next_id();  // of this storage alone, ever
        // Its parts have bytes and no address yet (Queue::promise).
        std::atomic<bool> promised{false};

    private:
        friend class Queue;
        static uint64_t next_id();
        std::shared_ptr<Queue> queue_;
        std::shared_ptr<Fate> fate_;
        Uses reads_, writes_;
    };

    // The bank address of a tensor's first page on a card (its offset: a whole number
    // of pages in every bank).
    inline uint32_t address(const Tensor& tensor, int card) {
        const auto& storage = static_cast<const CardStorage&>(*tensor.storage);
        if (storage.promised.load(std::memory_order_acquire)) {
            ++waiting::late;
            waiting::give(false);
            if (storage.promised) {
                throw Error("a result is asked for while it is being given");
            }
        }
        return (
            static_cast<uint32_t>(
                storage.parts[card].address +
                static_cast<uint64_t>(tensor.offset) / storage.banks
            )
        );
    }

}  // namespace knn
