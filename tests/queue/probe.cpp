// The queue as Python drives it in the tests: tensors of whole pages of 1024 elements
// on every card, the test's kernels (kernels/calls.h), on simulated cards or real ones.
#include <dlfcn.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <numeric>
#include <random>
#include <thread>

#include "bridge/bridge.hpp"
#include "kernels/calls/calls.h"
#include "../../src/komorebi_nn/kernels/exchange/exchange.h"
#include "komorebi/abi/km_abi.h"
#include "queue/arena.cpp"
#include "queue/queue.cpp"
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
        uint32_t program = 0, exchange = 1;  // their fields
        std::vector<uint32_t> cores;         // a call's cores, one of these in turn
        size_t turn = 0;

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
                command.args = args(c);
                command.block = block;
                commands.push_back(command);
            }
            nb::gil_scoped_release release;
            return queue->call(name, reads, {&out, 1}, commands, crosses);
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

        // card c's part of `out` is card c + 1's of `in`
        uint64_t fetch(const Tensor& out, const Tensor& in) {
            const int cards = queue->cards();
            return call(
                "fetch",
                EXCHANGE_FETCH,
                {in},
                out,
                [&](int c) {
                    const int from = (c + 1) % cards;
                    return std::array<uint32_t, 10>{
                        address(out, c),
                        pages(out),
                        address(in, from),
                        static_cast<uint32_t>(from),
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
                exchange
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
        uint8_t* status = sim->room(KNQ_STATUS_BYTES);
        spec.status = status;
        spec.limit = limit;
        spec.banks = 8;
        spec.first_call = first_call;
        spec.first_line = first_line;
        sim->cards.resize(count);
        for (uint32_t c = 0; c < count; ++c) {
            SimCard& card = sim->cards[c];
            card.card = c;
            card.cards = count;
            card.banks = 8;
            card.bank_bytes = bank_bytes;
            card.channel = sim->room(channel_bytes);
            card.status = status;
            card.list = sim->room(KNQ_LIST_BYTES);
            card.most = most;
            card.first_call = static_cast<uint32_t>(first_call);
            card.first_line = first_line;
            card.seed = seed + c;
            card.stop = &sim->stop;
            sim->cards[0].dram[c] = sim->room(8 * bank_bytes);
            CardSpec made;
            made.port = std::make_unique<SimPort>(card.list);
            made.cores = 120;
            made.arena_bytes = bank_bytes;
            made.channel = card.channel;
            made.channel_bytes = channel_bytes;
            card.records = card.channel + 4096;
            made.records = 4096;
            made.staging = 64 << 10;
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
                reinterpret_cast<uint32_t (*)(const SimCard*)>(
                    dlsym(library, "sim_card")
                )
            );
            sim->threads.emplace_back(run, &sim->cards[c]);
        }
        return {sim, std::make_shared<Queue>(std::move(spec)), 0, 1, {1}};
    }

}  // namespace

#ifdef KNN_CARD
#include "queue/metal_port.cpp"

namespace {
    void bind_cards(nb::module_& m) {
        nb::class_<CardPlace>(m, "CardPlace")
            .def(
                "__init__",
                [](
                    CardPlace * to,
                    uint32_t bus,
                    uint32_t x,
                    uint32_t y,
                    uint64_t arguments,
                    uint64_t list,
                    uint64_t channel,
                    uint64_t channel_bytes,
                    uint32_t first_core,
                    uint32_t cores,
                    uint64_t arena,
                    uint64_t arena_bytes,
                    uint32_t buffer,
                    uint32_t chunk
                ) {
                    new (to) CardPlace{
                        bus,
                        x,
                        y,
                        arguments,
                        list,
                        reinterpret_cast<uint8_t*>(channel),
                        channel_bytes,
                        first_core,
                        cores,
                        arena,
                        arena_bytes,
                        buffer,
                        chunk
                    };
                },
                nb::kw_only(),
                "bus"_a,
                "x"_a,
                "y"_a,
                "arguments"_a,
                "list"_a,
                "channel"_a,
                "channel_bytes"_a,
                "first_core"_a,
                "cores"_a,
                "arena"_a,
                "arena_bytes"_a,
                "buffer"_a,
                "chunk"_a
            ).def_ro("bus", &CardPlace::bus).def_ro("x", &CardPlace::x)
            .def_ro("y", &CardPlace::y)
            .def_ro("arguments", &CardPlace::arguments);
        nb::class_<Queue>(m, "Queue").def("close", [](Queue& q) {
            nb::gil_scoped_release release;
            q.close();
        });
        nb::class_<CardsOpen>(m, "CardsOpen")
            .def_ro("queue", &CardsOpen::queue)
            .def_ro("serve", &CardsOpen::serve);
        m.def("open_cards", &open_cards);
        m.def("serving", &serving);
        nb::class_<EndWrite>(m, "EndWrite")
            .def_ro("x", &EndWrite::x)
            .def_ro("y", &EndWrite::y)
            .def_ro("address", &EndWrite::address)
            .def_ro("word", &EndWrite::word);
        m.def("router_ends", &router_ends);
        m.def("on_cards", [](std::shared_ptr<Queue> queue) {
            return Calls{nullptr, std::move(queue), 0, 1, {1}};
        });
    }
}  // namespace
#endif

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
        .def_prop_ro(
            "cards",
            [](Calls& c) {
                return c.queue->cards();
            }
        ).def("empty", &Calls::empty).def("fill", &Calls::fill).def("add", &Calls::add)
        .def("fetch", &Calls::fetch)
        .def("fail", &Calls::fail)
        .def("hang", &Calls::hang)
        .def("sum", &Calls::sum)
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
            "lost",
            [](Calls& c) {
                return c.queue->lost();
            }
        ).def(
            "allocated",
            [](Calls& c) {
                return c.queue->memory().allocated;
            }
        ).def("close", [](Calls& c) {
            nb::gil_scoped_release release;
            c.queue->close();
        });
    m.def("simulated", &simulated);
    m.def("exchanges", [](Calls& c, uint64_t seed, int count) {
        nb::gil_scoped_release release;
        ThroughHost device(c.queue, c.exchange);
        return exchanges(device, seed, count);
    });
#ifdef KNN_CARD
    bind_cards(m);
#endif
}
