// The queue as Python drives it in the tests: tensors of whole pages of 1024 elements
// on every card, the test's kernels (kernels/calls.h), on simulated cards or real ones.
#include <dlfcn.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>

#include "bridge/bridge.hpp"
#include "kernels/calls/calls.h"
#include "komorebi/abi/km_abi.h"
#include "queue/arena.cpp"
#include "queue/places.cpp"
#include "queue/queue.cpp"
#include "queue/recording.cpp"
#include "random_calls.hpp"
#include "random_early.hpp"
#include "random_lists.hpp"
#include "through_host.hpp"
#include "whole.cpp"
#include "sim/card.hpp"

namespace nb = nanobind;
using namespace knn;
using namespace nb::literals;

namespace {
    using Bytes = nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    // Stores lines as the write-combined window does: the 16 B parts of the lines in
    // any order.
    class SimPort : public Port {
    public:
        explicit SimPort(uint8_t* list) : list_(list) {
        }

        void lines(uint32_t first, const uint32_t* words, uint32_t count) override {
            if (first % KNQ_ENTRY_LINES != 0) {
                throw std::runtime_error("an entry begins between two fours of lines");
            }
            for (uint32_t part = 0; part < 4 * count; ++part) {
                const uint32_t at = (part * 7 + turn_) % (4 * count);
                const uint32_t from = std::gcd(7u, 4 * count) == 1 ? at : part;
                const uint32_t line = (first + from / 4) % KNQ_LINES;
                auto* to = (
                    reinterpret_cast<volatile uint64_t*>(
                        list_ + line * KNQ_LINE_BYTES + from % 4 * 16
                    )
                );
                uint64_t half[2];
                std::memcpy(half, words + 4 * from, 16);
                to[1] = half[1];
                std::atomic_thread_fence(std::memory_order_seq_cst);
                to[0] = half[0];
            }
            ++turn_;
        }

    private:
        uint8_t* list_;
        uint32_t turn_ = 0;
    };

    struct Sim {
        std::vector<std::vector<uint8_t>> memory;
        std::vector<SimCard> cards;
        std::vector<std::thread> threads;
        volatile uint32_t stop = 0;
        std::mutex saying;
        std::vector<std::string> said;  // by the queue, of calls given up

        uint8_t* room(size_t bytes) {
            auto& at = memory.emplace_back(bytes + 4096);
            const auto address = reinterpret_cast<uintptr_t>(at.data());
            return at.data() + (4096 - address % 4096) % 4096;
        }

        ~Sim() {
            stop = 1;
            for (auto& thread : threads) {
                thread.join();
            }
        }
    };

    struct Calls {
        std::shared_ptr<Sim> sim;  // null on real cards
        std::shared_ptr<Queue> queue;
        uint32_t program = 0;           // its field
        uint32_t exchange = 0x101;      // the handler of a send, its program << 8
        std::vector<uint32_t> cores;    // a call's cores, one of these in turn
        std::vector<uint32_t> kernels;  // the moves', as CardDevice takes them
        size_t turn = 0;
        bool chains = false;  // two calls of three are chained: simulated cards wait
        int named = 1;        // the one of its reads that take() says it reads early

        uint32_t share() {
            return cores[turn++ % cores.size()];
        }

        Tensor empty(int64_t pages, bool floats) {
            const std::vector<uint64_t> bytes(
                queue->cards(), (pages + 7) / 8 * CALL_PAGE
            );
            Tensor t;
            t.dtype = floats ? DType::fp32 : DType::i32;
            t.shape = {pages * kPageElements};
            t.storage = queue->allocate(bytes);
            return t;
        }

        // args may name tensors by the address of their part: made a card at a time
        template <class Args>
        uint64_t call(
            const char* name,
            uint32_t handler,
            std::vector<Tensor> reads,
            const Tensor& out,
            Args args,
            uint32_t flags = 0,
            bool crosses = false,
            std::vector<uint32_t> block = {},
            std::optional<uint32_t> other = {}
        ) {
            std::vector<std::optional<Command>> commands;
            const uint32_t count = share();
            for (int c = 0; c < queue->cards(); ++c) {
                Command command;
                command.handler = handler;
                command.program = other.value_or(program);
                command.cores = count;
                command.flags = flags;
                command.chained = chains && !crosses && turn % 3 != 0;
                command.args = args(c);
                command.block = block;
                commands.push_back(command);
            }
            nb::gil_scoped_release release;
            if (crosses && !sim) {
                // as the library's: on cards nothing may run beside what crosses
                const std::vector<std::vector<std::optional<Command>>> one{commands};
                return queue->alone(name, reads, {&out, 1}, one);
            }
            return queue->call(name, reads, {&out, 1}, commands, crosses);
        }

        // The process is gone, as the driver's word tells every card: whether the
        // threads ended and wrote nothing into the status page any more.
        bool gone() {
            const uint8_t* status = sim->cards[0].status;
            const std::vector<uint8_t> before(status, status + KNQ_STATUS_BYTES);
            for (SimCard& card : sim->cards) {
                const uint32_t word = KNQ_GONE;
                std::memcpy(card.list + KNQ_LIST_BYTES, &word, sizeof(word));
            }
            for (auto& thread : sim->threads) {
                thread.join();
            }
            sim->threads.clear();
            return std::equal(before.begin(), before.end(), status);
        }

        // What the session's own transfers leave: what they have of the channels is
        // written, and the dispatcher has counted their commands.
        void session_writes() {
            for (SimCard& card : sim->cards) {
                auto* words = reinterpret_cast<uint32_t*>(card.channel);
                std::fill(words, words + (1 << 20) / 4, 0x11F00u);
                card.others += 3;
            }
        }

        void hold(bool on) {
            nb::gil_scoped_release release;
            queue->hold(on);
        }

        // `out` filled by a program of its own, of two (`which`), as a class's call
        uint64_t own(const Tensor& out, uint32_t word, uint32_t which, bool clears) {
            const auto of = [&](uint32_t handler, uint32_t field, uint32_t count) {
                Turn::Commands commands;
                for (int c = 0; c < queue->cards(); ++c) {
                    Command command;
                    command.handler = handler;
                    command.program = field;
                    command.chained = true;
                    command.bare = field != program || handler == KM_HANDLER_LOAD;
                    command.args = {address(out, c), count, word};
                    commands.push_back(command);
                }
                return commands;
            };
            const auto turn = [&] {
                Turn made{
                    of(CALL_FILL, program, 0),
                    of(KM_HANDLER_LOAD, CALL_OWN + which, 0),
                    of(KM_HANDLER_LOAD, program, 0),
                    clears ? of(CALL_FILL, program, 0) : Turn::Commands{}
                };
                for (auto& command : made.settle) {
                    command->flags = KM_FLAG_EXCLUSIVE;
                }
                return made;
            };
            auto run = of(CALL_FILL, CALL_OWN + which, pages(out));
            nb::gil_scoped_release release;
            return queue->own("own", {}, {&out, 1}, std::move(run), turn);
        }

        static uint32_t pages(const Tensor& t) {
            return static_cast<uint32_t>(t.count() / kPageElements);
        }

        uint64_t fill(const Tensor& out, uint32_t word) {
            return call("fill", CALL_FILL, {}, out, [&](int c) {
                return std::array<uint32_t, 10>{address(out, c), pages(out), word};
            });
        }

        uint64_t add(const Tensor& out, const Tensor& a, const Tensor& b) {
            return call("add", CALL_ADD, {a, b}, out, [&](int c) {
                return std::array<uint32_t, 10>{
                    address(out, c), pages(out), address(a, c), address(b, c)
                };
            });
        }

        // add, whose cores read b before they wait for what else the call waits for
        uint64_t take(const Tensor& out, const Tensor& a, const Tensor& b) {
            std::vector<std::optional<Command>> commands(queue->cards());
            std::vector<std::array<uint32_t, 4>> blocks(queue->cards());
            const uint32_t count = share();
            for (int c = 0; c < queue->cards(); ++c) {
                blocks[c] = {address(out, c), pages(out), address(a, c), address(b, c)};
                Command& command = commands[c].emplace();
                command.handler = CALL_TAKE;
                command.program = program;
                command.cores = count;
                command.chained = true;
                command.early = named;
                command.args[1] = pages(out);
                command.block = blocks[c];
            }
            const Tensor reads[] = {a, b};
            nb::gil_scoped_release release;
            return queue->call("take", reads, {&out, 1}, commands);
        }

        // Of take() on simulated cards: how often b was read with commands before it
        // under way, and with one of them still to write it.
        std::pair<uint32_t, uint32_t> sooner() const {
            std::pair<uint32_t, uint32_t> all;
            for (const SimCard& card : sim->cards) {
                all.first += card.sooner;
                all.second += card.unwritten;
            }
            return all;
        }

        // out = a on card `card`; the others have no part in it
        uint64_t copy_on(int card, const Tensor& out, const Tensor& a) {
            std::vector<std::optional<Command>> commands(queue->cards());
            Command& command = commands.at(card).emplace();
            command.handler = CALL_ADD;
            command.program = program;
            command.cores = share();
            command.chained = chains;
            command.args = {
                address(out, card), pages(out), address(a, card), address(a, card)
            };
            nb::gil_scoped_release release;
            return queue->call("copy_on", {&a, 1}, {&out, 1}, commands);
        }

        // a call whose cores write into one another's memory: an error where another
        // command is under way
        uint64_t exclusive(const Tensor& out, const Tensor& in) {
            return call(
                "exclusive",
                CALL_ALONE,
                {in},
                out,
                [&](int c) {
                    return std::array<uint32_t, 10>{address(out, c), pages(out)};
                },
                KM_FLAG_RESULT | KM_FLAG_EXCLUSIVE
            );
        }

        // card c's part of `out` is card c + 1's of `in`
        uint64_t send(const Tensor& out, const Tensor& in) {
            const int cards = queue->cards();
            return call(
                "send",
                exchange & 0xFF,
                {in},
                out,
                [&](int c) {
                    const int to = (c + cards - 1) % cards;
                    return std::array<uint32_t, 10>{
                        address(in, c),
                        pages(out),
                        address(out, to),
                        static_cast<uint32_t>(to),
                        CALL_PAGE,
                        0,
                        0,
                        pages(out),
                        0,
                        0
                    };
                },
                0,
                true,
                {},
                exchange >> 8
            );
        }

        uint64_t fail(const Tensor& out, const Tensor& in, uint32_t word) {
            return call(
                "fail",
                CALL_FAIL,
                {in},
                out,
                [&](int c) {
                    return std::array<uint32_t, 10>{address(out, c), word};
                },
                KM_FLAG_RESULT
            );
        }

        uint64_t hang(const Tensor& out, uint32_t deaf) {
            return call("hang", CALL_HANG, {}, out, [&](int c) {
                return std::array<uint32_t, 10>{address(out, c), deaf};
            });
        }

        // a call that does nothing with its block of `words`, timed (kernels/times.c)
        uint64_t stamp(
            const Tensor& out,
            uint32_t index,
            uint32_t tile,
            uint32_t reading,
            bool save,
            uint32_t words
        ) {
            return call(
                "stamp",
                CALL_STAMP,
                {},
                out,
                [&](int c) {
                    return std::array<uint32_t, 10>{
                        index, tile, save ? address(out, c) : 0, reading
                    };
                },
                0,
                false,
                std::vector<uint32_t>(words)
            );
        }

        uint64_t sum(const Tensor& out, std::vector<uint32_t> block) {
            return call(
                "sum",
                CALL_SUM,
                {},
                out,
                [&](int c) {
                    return std::array<uint32_t, 10>{address(out, c), pages(out)};
                },
                0,
                false,
                block
            );
        }

        void upload(const Tensor& out, int card, Bytes data) {
            const uint8_t* from = data.data();
            nb::gil_scoped_release release;
            queue->pull(
                out, card, pages(out), [&](uint8_t* to, uint64_t p, uint64_t n) {
                    std::memcpy(to, from + p * CALL_PAGE, n * CALL_PAGE);
                }
            );
        }

        void download(const Tensor& in, int card, Bytes data) {
            uint8_t* to = data.data();
            nb::gil_scoped_release release;
            queue->push(
                in, card, pages(in), [&](const uint8_t* from, uint64_t p, uint64_t n) {
                    std::memcpy(to + p * CALL_PAGE, from, n * CALL_PAGE);
                }
            );
        }
    };

    // Simulated cards: `libraries` one copy of the simulated card's library a card.
    Calls simulated(
        std::vector<std::string> libraries,
        uint64_t bank_bytes,
        uint64_t channel_bytes,
        uint32_t most,
        uint64_t seed,
        uint64_t first_call,
        uint32_t first_line,
        double limit
    ) {
        auto sim = std::make_shared<Sim>();
        const auto count = static_cast<uint32_t>(libraries.size());
        QueueSpec spec;
        std::vector<uint8_t*> channels;
        for (uint32_t c = 0; c < count; ++c) {
            channels.push_back(sim->room(channel_bytes));
        }
        uint8_t* status = channels[0] + KNQ_CHANNEL_AT;
        spec.status = status;
        spec.limit = limit;
        // what a session reads of the cores and of the dispatcher (session.Cards)
        spec.waited = [](int card, uint32_t program) {
            return (
                "cores of card " + std::to_string(card) + " wait in program " +
                std::to_string(program)
            );
        };
        spec.ended = [at = sim.get()](int card, uint32_t program) {
            return (
                at->cards[card].failed
                    ? "a load in program " + std::to_string(program)
                    : std::string()
            );
        };
        spec.said = [at = sim.get()](const std::string& text) {
            const std::lock_guard lock(at->saying);
            at->said.push_back(text);
        };
        spec.banks = 8;
        spec.first_call = first_call;
        spec.first_line = first_line;
        sim->cards.resize(count);
        // as a session's: it gives no call before every card's thread has said this
        for (uint32_t c = 0; c < count; ++c) {
            const auto done = static_cast<uint32_t>(first_call - 1);
            std::memcpy(status + KNQ_S_DONE(c), &done, sizeof(done));
        }
        for (uint32_t c = 0; c < count; ++c) {
            SimCard& card = sim->cards[c];
            card.card = c;
            card.cards = count;
            card.banks = 8;
            card.bank_bytes = bank_bytes;
            card.channel = channels[c];
            card.status = status;
            card.list = sim->room(KNQ_LIST_BYTES + 64);
            card.most = most;
            card.first_call = static_cast<uint32_t>(first_call);
            card.first_line = first_line;
            card.first_number = card.first_call + 5;
            card.seed = seed + c;
            card.stop = &sim->stop;
            sim->cards[0].dram[c] = sim->room(8 * bank_bytes);
            CardSpec made;
            made.port = std::make_unique<SimPort>(card.list);
            made.cores = 120;
            made.arena_bytes = bank_bytes;
            made.core_arena = nn::kArenaLeast;
            made.channel = card.channel;
            made.channel_bytes = channel_bytes;
            card.records = card.channel + KNQ_RECORDS_AT;
            made.records = KNQ_RECORDS_AT;
            made.staging = KNQ_STAGING_AT;
            made.buffer = 1 << 20;
            made.chunk = 16384;
            spec.cards.push_back(std::move(made));
        }
        for (uint32_t c = 0; c < count; ++c) {
            std::copy_n(sim->cards[0].dram, count, sim->cards[c].dram);
            void* library = dlopen(libraries[c].c_str(), RTLD_NOW | RTLD_LOCAL);
            if (library == nullptr) {
                throw Error(dlerror());
            }
            const auto run = (
                reinterpret_cast<uint32_t (*)(SimCard*)>(dlsym(library, "sim_card"))
            );
            sim->threads.emplace_back(run, &sim->cards[c]);
        }
        // the moves' kernels, those of program 2, by plan.hpp's Kernel; 0: none
        using Kernel = nn::plan::Kernel;
        std::vector<uint32_t> kernels(static_cast<size_t>(Kernel::move_uneven) + 1);
        for (
            const Kernel one :
            {
                Kernel::move_copy,
                Kernel::move_blocks,
                Kernel::move_pages,
                Kernel::move_uneven
            }
        ) {
            const auto at = static_cast<uint32_t>(one);
            kernels[at] = (at + 1) | 2 << 8;
        }
        return {
            sim,
            std::make_shared<Queue>(std::move(spec)),
            0,
            1 | 1 << 8,  // a send: handler 1 of program 1
            {1},
            kernels,
            0,
            true
        };
    }

}  // namespace

NB_MODULE(probe, m) {
    nb::exception<Error>(m, "Error");
    nb::exception<OutOfMemory>(m, "OutOfMemory");
    nb::class_<Tensor>(m, "Tensor")
        .def(
            "failure",
            [](const Tensor& t) -> std::optional<std::string> {
                const std::string* text = t.storage->failure();
                return text ? std::optional(*text) : std::nullopt;
            }
        ).def_prop_ro("pages", &Calls::pages);
    nb::class_<Calls>(m, "Calls")
        .def_rw("cores", &Calls::cores)
        .def_rw("program", &Calls::program)
        .def_rw("kernels", &Calls::kernels)
        .def_prop_ro(
            "cards",
            [](Calls& c) {
                return c.queue->cards();
            }
        ).def("empty", &Calls::empty).def("fill", &Calls::fill).def("add", &Calls::add)
        .def("take", &Calls::take)
        .def("sooner", &Calls::sooner)
        .def_rw("named", &Calls::named)
        .def("own", &Calls::own, "out"_a, "word"_a, "which"_a = 0, "clears"_a = false)
        .def("session_writes", &Calls::session_writes)
        .def("hold", &Calls::hold)
        .def("gone", &Calls::gone)
        .def("send", &Calls::send)
        .def("copy_on", &Calls::copy_on)
        .def("exclusive", &Calls::exclusive)
        .def("fail", &Calls::fail)
        .def("hang", &Calls::hang)
        .def("sum", &Calls::sum)
        .def("stamp", &Calls::stamp)
        .def("upload", &Calls::upload)
        .def("download", &Calls::download)
        .def(
            "last",
            [](Calls& c) {
                return c.queue->last();
            }
        ).def(
            "done",
            [](Calls& c, uint64_t n) {
                return c.queue->done(n);
            }
        ).def(
            "wait",
            [](Calls& c, uint64_t n) {
                nb::gil_scoped_release release;
                c.queue->wait(n);
            }
        ).def(
            "stop",
            [](Calls& c) {
                c.sim->stop = 1;
            }
        ).def(
            "synchronize",
            [](Calls& c) {
                nb::gil_scoped_release release;
                c.queue->synchronize();
            }
        ).def(
            "stuck",  // the next load of the device's program does not end
            [](Calls& c) {
                for (SimCard& card : c.sim->cards) {
                    card.stuck = 1;
                }
            }
        ).def(
            "said",
            [](Calls& c) {
                const std::lock_guard lock(c.sim->saying);
                return c.sim->said;
            }
        ).def(
            "lost",
            [](Calls& c) {
                return c.queue->lost();
            }
        ).def(
            "allocated",
            [](Calls& c) {
                return c.queue->memory().allocated;
            }
        ).def(
            "time",  // (call, number, card, cores, came, started, ended) of each
            [](Calls& c, bool on) {
                std::vector<std::tuple<
                    std::string,
                    uint64_t,
                    int,
                    uint32_t,
                    double,
                    double,
                    double>>
                    rows;
                for (const Timed& t : c.queue->time(on)) {
                    rows.emplace_back(
                        t.call, t.number, t.card, t.cores, t.came, t.started, t.ended
                    );
                }
                return rows;
            }
        ).def("close", [](Calls& c) {
            nb::gil_scoped_release release;
            c.queue->close();
        });
    m.def("simulated", &simulated);
    m.attr("OWN") = static_cast<uint32_t>(CALL_OWN);
    // what komorebi_nn.session.Cards.queue holds, and the programs' numbers
    m.def(
        "on_cards",
        [](
            std::vector<std::array<uint64_t, kPlaces>> places,
            uint32_t banks,
            double limit,
            uint32_t exchange,
            std::vector<uint32_t> kernels
        ) {
            auto queue = std::make_shared<Queue>(queue_spec(places, banks, limit));
            return Calls{nullptr, queue, 0, exchange, {1}, kernels};
        }
    );
    m.def("moves", [](Calls& c, uint64_t seed, int count) {
        nb::gil_scoped_release release;
        CardDevice device(c.queue, c.exchange, c.kernels);
        return Moves(device, seed).run(count);
    });
    m.def("lists", [](Calls& c, uint64_t seed, int calls, int times) {
        nb::gil_scoped_release release;
        CardDevice device(c.queue, c.exchange, c.kernels);
        return Lists(device, seed).run(calls, times);
    });
    m.def("takes", [](Calls& c, uint64_t seed, int calls, int times, bool forgets) {
        nb::gil_scoped_release release;
        return EarlySums(c.queue, c.exchange, seed).run(calls, times, forgets);
    });
    m.def("combines", [](Calls& c, uint64_t seed, int count) {
        nb::gil_scoped_release release;
        if (c.kernels.empty()) {
            ThroughHost device(c.queue, c.exchange);
            return combines(device, seed, count);
        }
        CardDevice device(c.queue, c.exchange, c.kernels);
        return combines(device, seed, count);
    });
    m.def("exchanges", [](Calls& c, uint64_t seed, int count, bool partial) {
        nb::gil_scoped_release release;  // no kernels: the moves run on the host
        if (c.kernels.empty()) {
            ThroughHost device(c.queue, c.exchange);
            return exchanges(device, seed, count, true, partial);
        }
        CardDevice device(c.queue, c.exchange, c.kernels);
        return exchanges(device, seed, count, false, partial);
    });
}
