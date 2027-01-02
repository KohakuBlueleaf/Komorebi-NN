// The device as torch knows it (hooks, guard, autocast, what is not implemented), and
// komorebi_nn._C, what the Python package calls.
#include <map>
#include <string>

#include <ATen/autocast_mode.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/CPUFallback.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <sys/syscall.h>
#include <torch/csrc/autograd/function.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>
#include <unistd.h>

#include "bridge/card/device.hpp"
#include "bridge/card/pages.hpp"
#include "bridge/hints.hpp"
#include "bridge/host/host.hpp"
#include "bridge/numerics.hpp"
#include "face/formula.hpp"
#include "face/op.hpp"
#include "face/packed.hpp"
#include "face/random.hpp"
#include "face/recorded.hpp"
#include "face/whose.hpp"
#include "queue/places.hpp"

namespace knn::face {

    std::string naming::in_backward() {
        const auto node = torch::autograd::get_current_node();
        return (
            node ? c10::str(
                " (in the backward, for ",
                node->name(),
                "; torch.autograd.set_detect_anomaly(True) shows its forward "
                "call)"
            )
                 : ""
        );
    }

    void naming::raise(
        const char* op, const std::string& tensors, const Error& error, bool memory
    ) {
        const std::string text = (
            c10::str("aten::", op, "(", tensors, ")", in_backward(), ": ", error.what())
        );
        if (memory) {
            TORCH_CHECK_WITH(OutOfMemoryError, false, text);
        }
        TORCH_CHECK(false, text);
    }

    namespace {

        namespace py = pybind11;
        using T = at::Tensor;

        // ---- hooks and guard ----

        // What pin_memory() gives: ordinary memory, since an upload copies it before it
        // returns, that is_pinned() knows.
        struct Pinned final : c10::Allocator {
            static std::map<uintptr_t, size_t>& blocks() {
                static auto* all = new std::map<uintptr_t, size_t>;  // by address
                return *all;
            }

            static std::mutex& lock() {
                static auto* one = new std::mutex;
                return *one;
            }

            static bool holds(const void* data) {
                const auto at = reinterpret_cast<uintptr_t>(data);
                std::lock_guard<std::mutex> hold(lock());
                const auto next = blocks().upper_bound(at);
                if (next == blocks().begin()) {
                    return false;
                }
                const auto& [first, bytes] = *std::prev(next);
                return at < first + bytes;
            }

            static void free(void* data) {
                {
                    std::lock_guard<std::mutex> hold(lock());
                    blocks().erase(reinterpret_cast<uintptr_t>(data));
                }
                at::getCPUAllocator()->raw_deallocate(data);
            }

            at::DataPtr allocate(size_t bytes) override {
                void* data = at::getCPUAllocator()->raw_allocate(bytes);
                if (data) {
                    std::lock_guard<std::mutex> hold(lock());
                    blocks()[reinterpret_cast<uintptr_t>(data)] = bytes;
                }
                return {data, data, &free, at::kCPU};
            }

            at::DeleterFnPtr raw_deleter() const override {
                return &free;
            }

            void copy_data(void* to, const void* from, size_t bytes) const override {
                default_copy_data(to, from, bytes);
            }
        };

        struct Hooks final : at::PrivateUse1HooksInterface {
            bool isBuilt() const override {
                return true;
            }

            bool isAvailable() const override {
                return true;
            }

            const at::Generator& getDefaultGenerator(c10::DeviceIndex) const override {
                return default_generator();
            }

            at::Generator getNewGenerator(c10::DeviceIndex index) const override {
                only_device(index);
                return at::make_generator<Generator>();
            }

            at::Device getDeviceFromPtr(void*) const override {
                return {c10::DeviceType::PrivateUse1, 0};
            }

            bool hasPrimaryContext(c10::DeviceIndex) const override {
                return bridge_if_open() != nullptr;
            }

            c10::DeviceIndex deviceCount() const override {
                return 1;
            }

            c10::DeviceIndex getCurrentDevice() const override {
                return 0;
            }

            void setCurrentDevice(c10::DeviceIndex) const override {
            }

            c10::DeviceIndex exchangeDevice(c10::DeviceIndex) const override {
                return 0;
            }

            c10::DeviceIndex maybeExchangeDevice(c10::DeviceIndex) const override {
                return 0;
            }

            at::Allocator* getPinnedMemoryAllocator() const override {
                static Pinned pinned;
                return &pinned;
            }

            bool isPinnedPtr(const void* data) const override {
                return Pinned::holds(data);
            }

            void resizePrivateUse1Bytes(
                const c10::Storage& storage, size_t bytes
            ) const override {
                resize_storage(storage.unsafeGetStorageImpl(), bytes);
            }
        };

        // One device with one queue: calls run in the order they are made.
        struct Guard final : c10::impl::DeviceGuardImplInterface {
            static constexpr auto kind = c10::DeviceType::PrivateUse1;

            c10::DeviceType type() const override {
                return kind;
            }

            c10::Device exchangeDevice(c10::Device) const override {
                return {kind, 0};
            }

            c10::Device getDevice() const override {
                return {kind, 0};
            }

            void setDevice(c10::Device d) const override {
                only_device(d.index());
            }

            void uncheckedSetDevice(c10::Device) const noexcept override {
            }

            c10::Stream getStream(c10::Device d) const noexcept override {
                return c10::Stream(c10::Stream::DEFAULT, d);
            }

            c10::Stream getNewStream(c10::Device d, int) const override {
                return c10::Stream(c10::Stream::DEFAULT, d);
            }

            c10::Stream exchangeStream(c10::Stream s) const noexcept override {
                return s;
            }

            c10::DeviceIndex deviceCount() const noexcept override {
                return 1;
            }

            bool queryStream(const c10::Stream&) const override {
                return true;
            }

            void synchronizeStream(const c10::Stream&) const override {
                synchronizeDevice(0);
            }

            void synchronizeDevice(const c10::DeviceIndex) const override {
                if (const auto b = bridge_if_open()) {
                    b->synchronize();
                }
            }

            // An event is a point in the one queue: nothing to record.
            void record(
                void**, const c10::Stream&, const c10::DeviceIndex, const c10::EventFlag
            ) const override {
            }

            void block(void*, const c10::Stream&) const override {
            }

            bool queryEvent(void*) const override {
                return true;
            }

            void synchronizeEvent(void*) const override {
                synchronizeDevice(0);
            }

            void destroyEvent(void*, const c10::DeviceIndex) const noexcept override {
            }
        };

        C10_REGISTER_GUARD_IMPL(PrivateUse1, Guard)

        // ---- what is not implemented ----

        bool g_cpu_fallback = false;
        std::map<std::string, int64_t> g_fallbacks;
        std::mutex g_fallbacks_lock;

    }  // namespace

    void naming::missing(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
        const std::string name = c10::toString(op.operator_name());
        TORCH_CHECK_NOT_IMPLEMENTED(
            name.find("sparse") == std::string::npos,
            "KomorebiNNUnsupportedOperator: ",
            name,
            ": tt holds no sparse tensors, also not with KOMOREBI_NN_CPU_FALLBACK=1. "
            "Compute it on the CPU yourself (x.cpu())."
        );
        TORCH_CHECK_NOT_IMPLEMENTED(
            g_cpu_fallback,
            "KomorebiNNUnsupportedOperator: ",
            name,
            " has no kernel on tt",
            in_backward(),
            ". Compute it on the CPU yourself (x.cpu()), or let every missing operator "
            "run there with KOMOREBI_NN_CPU_FALLBACK=1."
        );
        fell_back(name);
        at::native::cpu_fallback(op, stack);
    }

    // Counts a call of operator `name`, which has no kernel; true for its first.
    static bool first_without(const std::string& name) {
        std::lock_guard<std::mutex> hold(g_fallbacks_lock);
        return g_fallbacks[name]++ == 0;
    }

    void naming::fell_back(const std::string& name) {
        if (first_without(name)) {
            TORCH_WARN(
                name,
                " runs on the CPU, as the device has no kernel for it",
                in_backward(),
                "; komorebi_nn.fallback_counts() counts the calls"
            );
        }
    }

    void naming::card_raises() {
        const std::string op = current_op();
        const std::string name = op.starts_with("komorebi_nn") ? op : "aten::" + op;
        if (first_without(name)) {
            TORCH_WARN(
                name,
                " has no kernel on a card",
                in_backward(),
                ": it runs here, on the host device, and raises there unless "
                "KOMOREBI_NN_CPU_FALLBACK=1; komorebi_nn.fallback_counts() counts the "
                "calls"
            );
        }
    }

    namespace {

        // ---- placement ----

        // "same", the dim of `t` it is split on, or "partial": a term on each card.
        std::string placement(const T& t) {
            if (bridge().has_terms(storage_of(t).lies().base)) {
                return "partial";
            }
            const Input in = t.is_complex() ? elements(t) : factor(t);
            const Placement p = in.base.placement;
            if (bridge().cards() == 1 || p == Placement::same()) {
                return "same";
            }
            // The base's dim as the dim of the view that steps along it.
            const Dims steps = in.base.shape.strides();
            for (int i = 0; i < in.view.sizes.size(); ++i) {
                if (p == Placement::split(i) && in.view.sizes == in.base.shape) {
                    return c10::str("split(", i, ")");
                }
                for (int d = 0; d < steps.size(); ++d) {
                    if (
                        p == Placement::split(d) && in.view.strides[i] == steps[d] &&
                        in.view.sizes[i] == in.base.shape[d]
                    ) {
                        return c10::str("split(", i, ")");
                    }
                }
            }
            return p.str() + " of its storage " + in.base.shape.str();
        }

        T placed(const T& t, std::optional<int64_t> dim) {
            const Placement p = (
                dim
                    ? Placement::split(
                        static_cast<int>(at::maybe_wrap_dim(*dim, t.dim()))
                    )
                    : Placement::same()
            );
            const auto role = dim ? Storage::Role::placed : Storage::Role::data;
            const Tensor made = bridge().place(elements(t), p, role);
            return make(made, t.sizes(), t.scalar_type());
        }

        // Puts `t`'s own storage at a placement, for good: where the user wants it, or
        // where the library has room for it.
        void place_(const T& t, std::optional<int64_t> dim, bool placed) {
            if (dim) {
                const auto at = static_cast<int>(at::maybe_wrap_dim(*dim, t.dim()));
                keep_split(t, {at, placed});
            } else {
                keep_everywhere(t, true);
            }
        }

        int64_t on_card(const Tensor& base) {
            const int64_t pages = Pages(base, bridge().cards(), 0).count();
            return pages * bytes_of(base.dtype, kPageElements);
        }

        // Bytes that the fullest card holds of it, without copies kept beside it; 0
        // until something is written.
        int64_t held_bytes(const T& t) {
            const Tensor base = storage_of(t).lies().base.base;
            if (!base) {
                return 0;
            }
            return on_card(base);
        }

        // What a new tensor will take of the fullest card, split on `dim` or whole.
        int64_t bytes_on_card(
            const std::vector<int64_t>& sizes,
            at::ScalarType dtype,
            const std::string& format,
            std::optional<int> dim
        ) {
            const DType held = (
                format == "bfp8"   ? DType::bfp8
                : format == "bfp4" ? DType::bfp4
                                   : held_as(dtype)
            );
            Dims shape = dims(sizes);
            if (dtype == at::kComplexFloat) {
                shape.push_back(2);
            }
            const Placement at = dim ? Placement::split(*dim) : Placement::same();
            return on_card({held, layout_on_cards(held, shape), at, shape, nullptr});
        }

        // ---- block floats ----

        void block_float_(const T& t, const std::string& format) {
            TORCH_CHECK(
                t.is_floating_point() && covers(t) &&
                    storage_of(t).dtype == t.scalar_type(),
                "block_float_ takes a whole floating point tensor, not a view of one"
            );
            const DType to = format == "bfp8" ? DType::bfp8 : DType::bfp4;
            TtStorage& st = storage_of(t);
            const auto role = st.base ? st.base.base.storage->role.load()
                                      : Storage::Role::data;
            st.base = cast(t, to);
            st.base.base.storage->role = role;
        }

        std::string format_of(const T& t) {
            const DType held = storage_of(t).lies().base.dtype();
            return name(is_block_float(held) ? held : input(t).dtype());
        }

    }  // namespace

    TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
        m.fallback(torch::CppFunction::makeFromBoxedFunction<&naming::missing>());
    }

    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
        static Hooks hooks;
        at::RegisterPrivateUse1HooksInterface(&hooks);
        const auto free = py::call_guard<py::gil_scoped_release>();

        // the headers it shares with the kernels, as they were (matched.py)
        m.def("headers", [] {
            return std::map<std::string, std::string>{
#include "matched_headers.inc"
            };
        });
        // the host reference as the device: `cards` pretended ones of `memory` bytes
        m.def(
            "open_host",
            [](int cards, int64_t split_from, int64_t memory) {
                open_bridge(
                    host_device(cards, memory, &naming::card_raises), split_from
                );
            },
            free
        );
        // the cards: what komorebi_nn.session.Cards.queue holds, the handler of
        // the exchange, and those of nn::plan::Kernel
        m.def(
            "open_cards",
            [](
                int64_t split_from,
                int host_clock,
                const std::vector<std::array<uint64_t, kPlaces>>& places,
                uint32_t banks,
                double limit,
                double deadline,
                uint32_t send,
                std::vector<uint32_t> kernels,
                const std::string& log,
                py::function waited,
                py::function ended,
                py::function said
            ) {
                auto spec = queue_spec(places, banks, limit);
                spec.host_clock = host_clock;
                spec.log = log;
                spec.deadline = deadline;
                const auto held_by = [](py::function& given) {
                    return std::shared_ptr<py::function>(
                        new py::function(std::move(given)), [](py::function* old) {
                            if (Py_IsInitialized()) {  // else the process ends
                                const py::gil_scoped_acquire gil;
                                delete old;
                            }
                        }
                    );
                };
                // Any thread's wait asks them; what they raise is their answer.
                const auto asked = [&](py::function& given) {
                    return [held = held_by(given)](
                        int card, uint32_t program
                    ) -> std::string {
                        const py::gil_scoped_acquire gil;
                        try {
                            return (*held)(card, program).cast<std::string>();
                        } catch (py::error_already_set& error) {
                            if (!error.matches(PyExc_Exception)) {  // an interrupt
                                throw;
                            }
                            return std::string("(not read: ") + error.what() + ")";
                        }
                    };
                };
                spec.waited = asked(waited);
                spec.ended = asked(ended);
                spec.said = [held = held_by(said)](const std::string& text) {
                    const py::gil_scoped_acquire gil;
                    try {
                        (*held)(text);
                    } catch (py::error_already_set& error) {
                        if (!error.matches(PyExc_Exception)) {  // an interrupt
                            throw;
                        }  // else: stderr is closed, and the error comes all the same
                    }
                };
                // Python runs a signal's handler between bytecodes only: a wait of
                // the main thread's lets it run, and what it raises ends the wait.
                spec.waiting = [] {
                    if (syscall(SYS_gettid) == getpid()) {
                        const py::gil_scoped_acquire held;
                        if (PyErr_CheckSignals() != 0) {
                            throw py::error_already_set();
                        }
                    }
                };
                spec.aside = [](const std::function<void()>& wait) {
                    std::optional<py::gil_scoped_release> without;
                    if (PyGILState_Check()) {
                        without.emplace();
                    }
                    wait();
                };
                auto queue = std::make_shared<Queue>(std::move(spec));
                open_bridge(
                    std::make_unique<CardDevice>(queue, send, std::move(kernels)),
                    split_from
                );
            },
            free
        );
        m.def("close", &close_bridge, free);
        m.def("leave", &leave_bridge);
        m.def("cards", [] {
            const auto b = bridge_if_open();
            return b ? b->cards() : 0;
        });
        m.def("kind", [] {
            return std::string(bridge().device().kind());
        });
        m.def(
            "synchronize",
            [] {
                if (const auto b = bridge_if_open()) {
                    b->synchronize();
                }
            },
            free
        );
        m.def(
            "hold",
            [](bool on) {
                bridge().hold(on);
            },
            free
        );
        bind_recorded(m);
        m.def("memory", [] {
            const Memory x = bridge().device().memory();
            return std::make_tuple(x.allocated, x.peak, x.total);
        });
        m.def("reset_peak", [] {
            bridge().device().reset_peak();
        });
        // (operator or None, call, number, card, first core, cores, came, started,
        // ended, exchange or 0) of every command timed since the last
        m.def("time", [](bool on) {
            std::vector<Timed> all;
            {
                const py::gil_scoped_release free;
                all = bridge().device().time(on);
            }
            py::list rows;
            for (const Timed& t : all) {
                rows.append(
                    py::make_tuple(
                        t.op ? py::object(py::str(t.op)) : py::object(py::none()),
                        t.call,
                        t.number,
                        t.card,
                        t.first,
                        t.cores,
                        t.came,
                        t.started,
                        t.ended,
                        t.exchange
                    )
                );
            }
            return rows;
        });
        // a word and a command's number, or None: Device::poison
        m.def("poison", [](std::optional<uint32_t> word, std::optional<int64_t> only) {
            bridge().device().poison(word, only);
        });
        m.def("counters", [] {
            const auto& c = bridge().counters();
            std::map<std::string, int64_t> all{
                {"calls", c.calls},
                {"uploads", c.uploads},
                {"downloads", c.downloads},
                {"exchanges", c.exchanges},
                {"exchanged_bytes", c.exchanged_bytes},
                {"copies_used", c.copies_used}
            };
            return all;
        });
        m.def("device_counts", [] {
            std::map<std::string, int64_t> all;
            for (const auto& [what, n] : bridge().device().counts()) {
                all[what] = n;
            }
            return all;
        });
        numerics::set_backward([] {
            return torch::autograd::get_current_graph_task_id() != -1;
        });
        m.def("numerics", [] {
            const Numerics now = numerics::current();
            return std::make_tuple(int(now.fidelity), now.approx, now.strict);
        });
        m.def("numerics_push", [](int fidelity, bool approx, bool strict) {
            if (fidelity < 0 || fidelity > int(Fidelity::hifi4)) {
                throw std::invalid_argument("no such fidelity");
            }
            numerics::push({Fidelity(fidelity), approx, strict});
        });
        m.def("numerics_pop", &numerics::pop);
        m.def("default_generator", [] {
            return default_generator();
        });
        m.def("set_cpu_fallback", [](bool on) {
            g_cpu_fallback = on;
        });
        m.def("fallback_counts", [] {
            std::lock_guard<std::mutex> hold(g_fallbacks_lock);
            return g_fallbacks;
        });
        m.def("reset_fallback_counts", [] {
            std::lock_guard<std::mutex> hold(g_fallbacks_lock);
            g_fallbacks.clear();
        });
        m.def("everywhere_scope", [](bool on) {
            return std::exchange(TtStorage::everywhere_scope(), on);
        });
        // New storages of this thread are split along `dim`, by the user's choice or
        // for want of room; None: no longer.
        m.def("along_scope", [](std::optional<int> dim, bool placed) {
            TtStorage::along_scope() = {dim.value_or(-1), placed};
        });
        m.def("keep_everywhere", &keep_everywhere, free);
        m.def("held_bytes", &held_bytes, free);
        m.def("bytes_on_card", &bytes_on_card, free);
        m.def("enter_module", &enter_module);
        // (exchange, operator or None, kind, of a weight, module or -1, bytes) of each
        // tensor that crossed since the last
        m.def("note_crossings", [](bool on) {
            py::list rows;
            for (const auto& c : note_crossings(on)) {
                const py::object op = c.op ? py::object(py::str(c.op)) : py::none();
                rows.append(
                    py::make_tuple(c.exchange, op, c.kind, c.weight, c.module, c.bytes)
                );
            }
            return rows;
        });
        m.def("placement", &placement, free);
        m.def("placed", &placed, free);
        m.def("place_", &place_, free);
        m.def("block_float_", &block_float_, free);
        m.def("format_of", &format_of, free);
        m.def("matmul_plus", &matmul_plus, free);
        m.def("asserted", &asserted, free);
        m.def("linear_gradients", &linear_gradients, free);
        m.def(
            "convolution_gradients",
            [](
                const at::Tensor& grad,
                const at::Tensor& x,
                const at::Tensor& w,
                const std::vector<int64_t>& stride,
                const std::vector<int64_t>& padding,
                const std::vector<int64_t>& dilation,
                bool transposed,
                int64_t groups,
                std::array<bool, 3> wanted,
                at::ScalarType type
            ) {
                return (
                    convolution_gradients(
                        grad,
                        x,
                        w,
                        stride,
                        padding,
                        dilation,
                        transposed,
                        groups,
                        wanted,
                        type
                    )
                );
            },
            free
        );
        m.def(
            "product",
            [](
                const at::Tensor& a,
                const at::Tensor& b,
                const std::optional<at::Tensor>& bias,
                const std::optional<at::Tensor>& plus,
                std::optional<at::ScalarType> dtype,
                const std::optional<at::Tensor>& scale
            ) {
                return product(a, b, bias, plus, dtype, scale);
            },
            py::arg("a"),
            py::arg("b"),
            py::arg("bias") = py::none(),
            py::arg("plus") = py::none(),
            py::arg("dtype") = py::none(),
            py::arg("scale") = py::none(),
            free
        );
        m.def(
            "conv_plus",
            [](
                const at::Tensor& x,
                const at::Tensor& w,
                const std::optional<at::Tensor>& bias,
                const at::Tensor& plus,
                const std::vector<int64_t>& stride,
                const std::vector<int64_t>& padding,
                const std::vector<int64_t>& dilation,
                int64_t groups,
                std::optional<at::ScalarType> type
            ) {
                return (
                    conv_plus(
                        x, w, bias, plus, stride, padding, dilation, groups, type
                    )
                );
            },
            free
        );
        m.def(
            "group_norm",
            [](
                const at::Tensor& x,
                int64_t groups,
                const std::optional<at::Tensor>& weight,
                const std::optional<at::Tensor>& bias,
                double eps,
                int tail
            ) {
                if (tail < 0 || tail > int(nn::Tail::Relu)) {
                    throw std::invalid_argument("no such tail");
                }
                const naming::Scope scope("group_norm");
                return group_norm(x, groups, weight, bias, eps, nn::Tail(tail));
            },
            free
        );
        // Sets the calling thread's hints and gives those that were set.
        m.def("hint", [](bool shortens, bool heads_first) {
            const Hints before = hints();
            hints() = {shortens, heads_first};
            return std::pair(before.shortens, before.heads_first);
        });
        m.def(
            "norm_of_rows",
            [](
                const at::Tensor& x,
                const std::optional<at::Tensor>& weight,
                const std::optional<at::Tensor>& bias,
                double eps,
                at::ScalarType type,
                bool ones,
                bool center,
                bool keep
            ) {
                const naming::Scope scope("layer_norm");
                return norm_of_rows(x, weight, bias, eps, type, ones, center, keep);
            },
            free
        );
        bind_formula(m);
        // a class of the user's own in Komorebi: komorebi_nn/own.py
        using OwnWords = std::tuple<
            std::array<uint32_t, 4>,
            std::array<uint32_t, 4>,
            std::vector<int64_t>>;

        // Its call for tensors of some shapes, as each card is given it: made once.
        struct OwnMade {
            const char* name;
            std::vector<OwnCall> cards;
            std::vector<Dims> shapes;  // a result
            at::ScalarType dtype;
        };

        py::class_<OwnMade>(m, "OwnCall")
            .def(
                py::init([](
                    const std::string& name,
                    const std::vector<std::vector<int64_t>>& sizes,  // a result
                    at::ScalarType dtype,
                    std::vector<OwnWords> given  // a card
                ) {
                    OwnMade made{lasting(name), {}, {}, dtype};
                    for (const std::vector<int64_t>& each : sizes) {
                        made.shapes.push_back(dims(each));
                    }
                    for (auto& [own, device, arguments] : given) {
                        made.cards.push_back({
                            {own[0], own[1]},
                            {device[0], device[1]},
                            own[2],
                            own[3],
                            device[2],
                            device[3],
                            std::move(arguments),
                        });
                    }
                    return made;
                })
            );
        m.def(
            "own",
            [](const OwnMade& made, const std::vector<at::Tensor>& tensors) {
                const naming::Scope scope(made.name);
                std::vector<Input> in;
                for (const at::Tensor& t : tensors) {
                    in.push_back(input(t));
                }
                const auto dtype = held_as(made.dtype);
                std::vector<at::Tensor> outs;
                for (Tensor& out : bridge().own(made.cards, in, dtype, made.shapes)) {
                    outs.push_back(make(Input(std::move(out)), made.dtype));
                }
                return outs;
            },
            free
        );
        m.def("packed_attention", &packed_attention, free);
        m.def("packed_attention_backward", &packed_attention_backward, free);
    }

}  // namespace knn::face

// torch.autocast("tt"): torch's own lists of what runs narrow and what in fp32.
namespace at::autocast {

    TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) {
        m.fallback(torch::CppFunction::makeFallthrough());
    }

    TORCH_LIBRARY_IMPL(aten, AutocastPrivateUse1, m) {
#define NARROW(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, lower_precision_fp)
#define WIDE(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32)
#define WIDE_DTYPE(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32_set_opt_dtype)
#define WIDEST(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, promote)
        AT_FORALL_LOWER_PRECISION_FP(NARROW)
        AT_FORALL_FP32(WIDE)
        AT_FORALL_FP32_SET_OPT_DTYPE(WIDE_DTYPE)
        AT_FORALL_DIFFERENT_REDISPATCH_SIGNATURE(
            KERNEL_DIFFERENT_REDISPATCH_SIGNATURE_PRIVATEUSEONE
        )
        AT_FORALL_PROMOTE(WIDEST)
    }

}  // namespace at::autocast
