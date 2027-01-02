#include "face/tensor.hpp"

#include <atomic>
#include <mutex>
#include <thread>

#include <ATen/native/Resize.h>
#include <c10/core/CPUAllocator.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/util/accumulate.h>
#include <torch/csrc/utils/pybind.h>

#include "bridge/placing.hpp"
#include "bridge/recorder.hpp"
#include "face/kept.hpp"
#include "face/line.hpp"
#include "face/random.hpp"

namespace knn::face {
    View view_of(const at::Tensor& t) {
        View v{dims(t.sizes()), dims(t.strides()), t.storage_offset()};
        if (t.is_complex()) {
            for (int i = 0; i < v.strides.size(); ++i) {
                v.strides[i] *= 2;
            }
            v.sizes.push_back(2);
            v.strides.push_back(1);
            v.offset *= 2;
        }
        return v;
    }

    Tensor laid_as(const Dims& shape, const Input& in) {
        const DType held = in.dtype();
        const View whole = View::whole(in.shape());
        if (shape == in.shape()) {
            return bridge().move(in);
        }
        const Placement at = bridge().place_beside(shape, held, whole, in);
        if (at == Placement::same() && bridge().parts(in)) {
            return bridge().move(in);  // no dim of `shape` keeps it on its cards
        }
        const Tensor out = bridge().empty(held, shape, at);
        return bridge().write(WriteOp::put, out, whole, in);
    }

    namespace {

        std::shared_ptr<Bridge> g_bridge;
        std::atomic<const Bridge*> g_open{nullptr};  // g_bridge.get()
        std::mutex g_lock;
        bool g_left = false;  // leave_bridge()

        c10::Device tt() {
            return {c10::DeviceType::PrivateUse1, 0};
        }

        void drop(void* ctx) {
            if (!g_left) {
                delete static_cast<TtStorage*>(ctx);
            }
        }

        // Storages by size alone: what they hold is decided at their first use.
        struct Allocator final : c10::DeviceAllocator {
            c10::DataPtr allocate(size_t) override {
                auto* ctx = new TtStorage;
                return {ctx, ctx, &drop, tt()};
            }

            c10::DeleterFnPtr raw_deleter() const override {
                return nullptr;
            }

            void copy_data(void*, const void*, size_t) const override {
                TORCH_CHECK(false, "tt: a storage on tt has no host address");
            }

            // What torch.accelerator asks. Nothing is cached: memory is given back
            // when a tensor dies.
            bool initialized() override {
                return bridge_if_open() != nullptr;
            }

            void emptyCache(c10::MempoolId_t) override {
            }

            void recordStream(const c10::DataPtr&, c10::Stream) override {
            }

            c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
                c10::DeviceIndex
            ) override {
                const Memory held = memory();
                c10::CachingAllocator::Stat bytes;
                bytes.current = held.allocated;
                bytes.peak = held.peak;
                c10::CachingDeviceAllocator::DeviceStats stats;
                stats.allocated_bytes[0] = stats.reserved_bytes[0] = bytes;
                stats.active_bytes[0] = stats.requested_bytes[0] = bytes;
                return stats;
            }

            void resetAccumulatedStats(c10::DeviceIndex) override {
            }

            void resetPeakStats(c10::DeviceIndex) override {
                if (const auto open = bridge_if_open()) {
                    open->device().reset_peak();
                }
            }

            std::pair<size_t, size_t> getMemoryInfo(c10::DeviceIndex) override {
                if (!bridge_if_open()) {  // it is told without opening one
                    pybind11::gil_scoped_acquire gil;
                    const pybind11::dict told = (
                        pybind11::module_::import("komorebi_nn.device")
                            .attr("memory_stats")()
                    );
                    return {told["free"].cast<size_t>(), told["total"].cast<size_t>()};
                }
                const Memory held = memory();
                return {held.total - held.allocated, held.total};
            }

        private:
            // Over all cards.
            static Memory memory() {
                Device& device = bridge().device();
                Memory m = device.memory();
                m.allocated *= device.cards();
                m.peak *= device.cards();
                m.total *= device.cards();
                return m;
            }
        };

        Allocator g_allocator;

        // The dtype a storage is typed with for tensors of `dtype`.
        at::ScalarType element_type(at::ScalarType dtype) {
            return dtype == at::kComplexFloat ? at::kFloat : dtype;
        }

        // Every element of its base once, in some order of its dims.
        bool is_dense(const Input& in) {
            const View v = permuted(in, order_of(in.view)).view;
            return in_order(v, in.base.shape);
        }

        // The view `v` of a storage's elements as a view of what they lie in; nothing
        // when a dim of it does not step evenly there.
        std::optional<Input> composed(const Input& base, const View& v) {
            const View& lie = base.view;
            if (lie == View::whole(base.base.shape)) {
                return Input(base.base, v);
            }
            // The storage's dims, neighbours that also lie side by side as one.
            Dims sizes, steps;
            for (int i = 0; i < lie.sizes.size(); ++i) {
                if (lie.sizes[i] == 1) {
                    continue;
                }
                const int last = sizes.size() - 1;
                if (last >= 0 && steps[last] == lie.strides[i] * lie.sizes[i]) {
                    sizes[last] *= lie.sizes[i];
                    steps[last] = lie.strides[i];
                } else {
                    sizes.push_back(lie.sizes[i]);
                    steps.push_back(lie.strides[i]);
                }
            }
            // A place as a coordinate along each of them, and where that is.
            const Dims plain = sizes.strides();
            Dims reach = Dims::filled(sizes.size(), 0);
            const auto there = [&](int64_t place, int64_t times) {
                int64_t at = 0;
                for (int i = 0; i < sizes.size(); ++i) {
                    const int64_t x = place / plain[i];
                    place -= x * plain[i];
                    reach[i] += x * times;
                    at += x * steps[i];
                }
                return at;
            };
            Input out(base.base, v);
            out.view.offset = lie.offset + there(v.offset, 1);
            for (int i = 0; i < v.sizes.size(); ++i) {
                out.view.strides
                    [i] = (v.sizes[i] > 1 ? there(v.strides[i], v.sizes[i] - 1) : 0);
            }
            for (int i = 0; i < sizes.size(); ++i) {
                if (reach[i] >= sizes[i]) {
                    return std::nullopt;
                }
            }
            return out;
        }

        // The shape a storage that `t` fills has: t's in the order its dims lie, an
        // image's channels last as a matrix of its pixels.
        Dims stored_shape(const View& v) {
            return (
                channels_last(v)
                    ? pixel_rows(permuted(v.sizes, image_order(v.sizes.size())))
                    : permuted(v.sizes, order_of(v))
            );
        }

        // The elements of a storage laid in row-major order; when `t` covers it, in the
        // shape `t` lies in, so that `t` is read as it is from then on.
        Tensor laid(const at::Tensor& t, const Input& base) {
            return laid_as(fills(t) ? stored_shape(view_of(t)) : base.shape(), base);
        }

        // The view of `t` in `base`, which its storage's elements lie in; they are laid
        // in row-major order when it has none. own: `base` is the storage's own.
        Input lying(const at::Tensor& t, const Input& base, bool own) {
            const View v = view_of(t);
            if (const auto in = composed(base, v)) {
                return *in;
            }
            const Input made = laid(t, base);
            if (own) {  // laid by another meanwhile: this one is as good to read
                storage_of(t).relay(base, made, true);
            }
            return {made.base, v};
        }

        std::atomic<uint64_t> g_laid{0};

        uint64_t& laid_here() {
            thread_local uint64_t count = 0;
            return count;
        }

        void count_laid() {
            ++laid_here();
            g_laid.fetch_add(1, std::memory_order_relaxed);
        }

        // Gives the storage of `t` a base: its pending bytes, or undefined values, in
        // the shape `t` lies in when it covers the storage.
        void ensure_base(const at::Tensor& t) {
            TtStorage& st = storage_of(t);
            std::optional<double> constant;
            at::Tensor pending;
            at::ScalarType element = at::kByte;
            {
                const std::lock_guard hold(st.latch);
                if (st.base) {
                    return;
                }
                constant = st.constant;
                pending = st.pending;
                element = st.dtype;
            }
            Bridge& b = bridge();
            Input made;
            if (constant) {
                const DType held = held_as(element);
                Dims shape{int64_t(t.storage().nbytes() / c10::elementSize(element))};
                if (fills(t) && element_type(t.scalar_type()) == element) {
                    shape = stored_shape(view_of(t));
                }
                made = b.filled(held, shape, *constant, place_for(t, held, shape));
            } else {
                const at::ScalarType logical = t.scalar_type();
                element = element_type(logical);
                const View v = view_of(t);
                Dims shape{int64_t(t.storage().nbytes() / c10::elementSize(element))};
                if (fills(t)) {
                    shape = stored_shape(v);
                }
                const DType held = held_as(logical);
                const Placement place = place_for(t, held, shape);
                if (pending.defined()) {
                    at::Tensor host = pending.view(logical);
                    host = logical == at::kComplexFloat ? at::view_as_real(host) : host;
                    host = host.to(host_type(held)).contiguous();
                    made = b.upload(host.data_ptr(), held, shape, place);
                } else {
                    made = b.empty(held, shape, place);
                }
            }
            auto owner = bridge_if_open();
            const std::lock_guard hold(st.latch);
            if (st.base) {  // another thread's read came first
                return;
            }
            std::swap(st.owner, owner);
            std::swap(st.base, made);
            st.dtype = element;
            st.constant.reset();
            st.pending = at::Tensor();  // `pending` holds it still
            count_laid();
        }

        // What `t` lies in, once it lies in something and its terms are summed.
        Lies settled(const at::Tensor& t) {
            for (;;) {
                Lies now = closed(t).lies();
                if (now.base) {
                    return now;
                }
                ensure_base(t);
            }
        }

        // The dims of a storage of `count` elements that a view goes along: with them
        // the view's dims are dims of it. None where they do not divide it.
        std::optional<Dims> dims_along(const View& v, int64_t count) {
            const Dims order = order_of(v);
            std::vector<int64_t> found;
            int64_t left = count;  // elements for one step of the dims before
            for (int k = 0; k < order.size(); ++k) {
                const int d = static_cast<int>(order[k]);
                if (v.sizes[d] == 1) {
                    continue;
                }
                const int64_t step = v.strides[d], whole = step * v.sizes[d];
                if (step <= 0 || left % step != 0) {
                    return std::nullopt;
                }
                if (left % whole == 0 && v.offset % whole < step) {
                    found.insert(found.end(), {left / whole, v.sizes[d]});
                } else {
                    found.push_back(left / step);
                }
                left = step;
            }
            found.push_back(left);
            std::erase(found, 1);
            if (found.empty() || found.size() > size_t{kMaxRank}) {
                return std::nullopt;
            }
            return Dims(found.begin(), found.end());
        }

        // Stores the constant under `t` so that `value`, about to be written through
        // `t`, stays on its card.
        void place_constant(const at::Tensor& t, const Input& value) {
            TtStorage& st = storage_of(t);
            if (
                !st.constant || t.numel() == 0 ||
                element_type(t.scalar_type()) != st.dtype
            ) {
                return;
            }
            const auto count = (
                static_cast<int64_t>(t.storage().nbytes() / c10::elementSize(st.dtype))
            );
            const View v = view_of(t);
            const DType held = held_as(st.dtype);
            if (const auto shape = dims_along(v, count)) {
                const Placement at = bridge().place_beside(*shape, held, v, value);
                st.base = bridge().filled(held, *shape, *st.constant, at);
                st.constant.reset();
                return;
            }
            const auto made = static_cast<double>(bytes_of(held, count));
            if (!bridge().parts(value) && bridge().stays_whole(value, made)) {
                st.base = bridge().filled(
                    held, {count}, *st.constant, Placement::same()
                );
                st.constant.reset();
            }
        }

        // The base of a storage read as another dtype of the same width.
        Input reinterpreted(const Lies& st, at::ScalarType dtype) {
            const DType to = held_as(dtype), from = st.base.dtype();
            const bool bits = (
                c10::elementSize(dtype) == 4 && c10::elementSize(st.dtype) == 4 &&
                !(is_float(to) && is_float(from))
            );
            const bool bytes = to == DType::u8 && from == DType::u8;
            if (bytes || (bits && to == from)) {
                return st.base;
            }
            if (!bits) {
                unsupported(
                    c10::str(
                        "reading a ",
                        st.dtype,
                        " tensor's memory as ",
                        dtype,
                        ": only float32 and int32 can be read as one another"
                    )
                );
            }
            Expr e;
            const Value v = e.input(from);
            e.output(is_float(to) ? bits_f(v) : bits_i(v));
            return bridge().map(e, {&st.base, 1}, {&to, 1})[0];
        }

    }  // namespace

    REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_allocator);

    c10::Allocator* allocator() {
        return &g_allocator;
    }

    // ---- the open device ----

    std::shared_ptr<Bridge> bridge_if_open() {
        std::lock_guard<std::mutex> hold(g_lock);
        return g_bridge;
    }

    const Bridge* which_is_open() {
        return g_open.load(std::memory_order_acquire);
    }

    void open_bridge(std::unique_ptr<Device> device, int64_t split_from) {
        std::lock_guard<std::mutex> hold(g_lock);
        TORCH_CHECK(
            !g_bridge,
            "komorebi_nn: tt is open with ",
            g_bridge ? g_bridge->cards() : 0,
            " cards; call komorebi_nn.close() before opening it with ",
            device->cards()
        );
        g_bridge = std::make_shared<Bridge>(std::move(device), split_from);
        g_bridge->forget_calls = &kept::forget;
        g_open = g_bridge.get();
    }

    void close_bridge() {
        std::shared_ptr<Bridge> last;
        std::lock_guard<std::mutex> hold(g_lock);
        last.swap(g_bridge);
        g_open = nullptr;
        if (last) {
            last->device().close();
        }
    }

    bool leave_bridge() {
        new (&g_lock) std::mutex;  // another thread of the parent may have held it
        line::leave();
        if (g_bridge) {
            new std::shared_ptr<Bridge>(std::move(g_bridge));
            g_open = nullptr;
            g_left = true;
        }
        return g_left;
    }

    Bridge& bridge() {
        auto open = bridge_if_open();
        if (!open) {
            pybind11::gil_scoped_acquire gil;
            pybind11::module_::import("komorebi_nn.device").attr("open_default")();
            open = bridge_if_open();
        }
        return *open;
    }

    // ---- dtypes and sizes ----

    void only_device(c10::DeviceIndex index) {
        TORCH_CHECK(
            index <= 0,
            "tt has one device, tt:0; got tt:",
            static_cast<int>(index),
            ". Several cards work as that one: open them with "
            "komorebi_nn.mesh([0, 1])"
        );
    }

    void unsupported(const std::string& what) {
        TORCH_CHECK_NOT_IMPLEMENTED(false, "KomorebiNNUnsupportedOperator: ", what);
    }

    void check_fits(int64_t v) {
        if (
            v < std::numeric_limits<int32_t>::min() ||
            v > std::numeric_limits<int32_t>::max()
        ) {
            throw Error(
                "the integer " + std::to_string(v) +
                " does not fit: tt holds int64 as 32 bits (-2147483648 to 2147483647)"
            );
        }
    }

    DType held_as(at::ScalarType dtype) {
        switch (dtype) {
            case at::kHalf:
                TORCH_WARN_ONCE(
                    "float16 is held as bfloat16 on tt: 8 significant bits where "
                    "float16 "
                    "has 11, over float32's range. The dtype torch shows stays float16."
                );
                return DType::bf16;
            case at::kBFloat16:
                return DType::bf16;
            case at::kDouble:
                TORCH_WARN_ONCE(
                    "float64 is held as float32 on tt: 24 significant bits where "
                    "float64 "
                    "has 53, and float32's range. The dtype torch shows stays float64."
                );
                return DType::fp32;
            case at::kFloat:
            case at::kComplexFloat:
                return DType::fp32;
            case at::kInt:
            case at::kLong:
            case at::kShort:
            case at::kChar:
                return DType::i32;
            case at::kByte:
            case at::kBool:
                return DType::u8;
            default:
                unsupported(
                    c10::str(
                        "dtype ",
                        dtype,
                        " is not held on tt. There are bfloat16, float32, int32, uint8 "
                        "and "
                        "bool; float16, float64, int64, int16 and int8 in those; "
                        "complex64."
                    )
                );
        }
    }

    at::ScalarType host_type(DType dtype) {
        switch (dtype) {
            case DType::bf16:
                return at::kBFloat16;
            case DType::i32:
                return at::kInt;
            case DType::u8:
                return at::kByte;
            default:
                return at::kFloat;
        }
    }

    Dims dims(at::IntArrayRef sizes) {
        return Dims(sizes.begin(), sizes.end());
    }

    std::vector<int64_t> sizes_of(const Dims& d) {
        return {d.begin(), d.end()};
    }

    uint32_t dim_bits(at::OptionalIntArrayRef dim, int64_t rank) {
        uint32_t bits = 0;
        if (!dim || dim->empty()) {
            return (1u << rank) - 1;
        }
        for (int64_t d : *dim) {
            d = at::maybe_wrap_dim(d, rank);
            bits |= rank ? 1u << d : 0;
        }
        return bits;
    }

    std::optional<at::Scalar> number(const at::Tensor& t) {
        if (t.dim() == 0 && t.is_cpu()) {
            return t.item();
        }
        return std::nullopt;
    }

    // ---- tensors ----

    TtStorage& storage_of(const at::Tensor& t) {
        TORCH_CHECK(t.defined(), "komorebi_nn: an operator was given no tensor");
        TORCH_CHECK(
            t.is_privateuseone(),
            "Expected all tensors to be on the same device, but found one on ",
            t.device(),
            " beside tensors on tt; move it with .to(\"tt\")"
        );
        auto* held = (
            t.has_storage()
                ? static_cast<TtStorage*>(t.storage().data_ptr().get_context())
                : nullptr
        );
        TORCH_CHECK(
            held != nullptr,
            "komorebi_nn: an operator was given a tensor that holds nothing, as "
            "torch.compile's tracing makes them"
        );
        TtStorage& st = *held;
        if (st.base) {
            if (g_left) {
                bridge();  // raises for it
            }
            const auto is_open = [&] {
                return st.owner.get() == which_is_open();
            };
            const auto is_now = [&] {  // another thread may just give it its base
                const std::lock_guard hold(st.latch);
                return is_open();
            };
            TORCH_CHECK(
                is_open() || is_now(),
                "komorebi_nn: this tensor was on a device that has been closed; make "
                "it "
                "again on the open one"
            );
        }
        return st;
    }

    bool& TtStorage::everywhere_scope() {
        thread_local bool on = false;
        return on;
    }

    TtStorage::Along& TtStorage::along_scope() {
        thread_local Along along;
        return along;
    }

    namespace {

        bool same(const Input& a, const Input& b) {
            return (
                a.base.storage == b.base.storage && a.base.shape == b.base.shape &&
                a.view == b.view
            );
        }

    }  // namespace

    void Latch::wait() {
        for (int k = 0; k < 64; ++k) {
            if (!taken_.exchange(true, std::memory_order_acquire)) {
                return;
            }
        }
        std::optional<pybind11::gil_scoped_release> release;
        if (Py_IsInitialized() && PyGILState_Check()) {
            release.emplace();
        }
        while (taken_.exchange(true, std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    Lies TtStorage::lies() const {
        const std::lock_guard hold(latch);
        return {base, dtype, plain, shared.use_count() > 1};
    }

    bool TtStorage::relay(const Input& was, Input next, bool as_plain, bool alone) {
        std::shared_ptr<bool> with;  // freed, as what it lay in, after the latch is
        const std::lock_guard hold(latch);
        if (!same(base, was)) {
            return false;
        }
        std::swap(base, next);
        plain = plain || as_plain;
        if (alone) {
            std::swap(shared, with);
        }
        count_laid();
        return true;
    }

    uint64_t TtStorage::laid_by_others() {
        return g_laid.load(std::memory_order_relaxed) - laid_here();
    }

    TtStorage& closed(const at::Tensor& t) {
        TtStorage& st = storage_of(t);
        if (Bridge::any_open()) {
            if (const Input was = st.lies().base; Bridge::is_open(was)) {
                st.relay(was, bridge().closed(was));
            }
        }
        return st;
    }

    void overwritten(const at::Tensor& t) {
        TtStorage& st = storage_of(t);
        if (!fills(t)) {
            return;
        }
        Input was;
        std::shared_ptr<bool> with;
        const std::lock_guard hold(st.latch);
        st.constant.reset();
        if (Bridge::is_open(st.base)) {
            std::swap(st.base, was);
            std::swap(st.shared, with);
        }
    }

    bool hold_constant(const at::Tensor& t, double value) {
        Bridge& b = bridge();
        TtStorage& st = storage_of(t);
        if (
            b.cards() == 1 || st.everywhere || !t.is_floating_point() || !fills(t) ||
            Recorder::current() != nullptr
        ) {
            return false;
        }
        const auto held = host_type(held_as(t.scalar_type()));
        TtStorage next;
        next.constant = at::scalar_tensor(value, held).item<double>();
        next.owner = bridge_if_open();
        next.dtype = element_type(t.scalar_type());
        const std::lock_guard hold(st.latch);
        std::swap(st, next);
        return true;
    }

    std::optional<double> constant_of(const at::Tensor& t) {
        const TtStorage& st = storage_of(t);
        const std::lock_guard hold(st.latch);
        return st.dtype == t.scalar_type() ? st.constant : std::nullopt;
    }

    bool on_terms(
        const at::Tensor& out,
        const at::Tensor& a,
        const at::Tensor* b,
        const std::function<Value(Value, Value)>& f
    ) {
        std::vector<Input> from;
        for (const at::Tensor* t : {&a, b}) {
            if (t == nullptr) {
                continue;
            }
            if (!t->is_privateuseone() || t->scalar_type() != out.scalar_type()) {
                return false;
            }
            const Lies st = storage_of(*t).lies();
            if (
                !Bridge::is_open(st.base) || !fills(*t) || t->sizes() != a.sizes() ||
                st.dtype != t->scalar_type()
            ) {
                return false;
            }
            const auto in = composed(st.base, view_of(*t));
            const bool alike = (
                in &&
                (
                    from.empty() ||
                    (in->view == from[0].view && in->base.shape == from[0].base.shape)
                )
            );
            if (!alike) {
                return false;
            }
            from.push_back(*in);
        }
        const bool room = is_blank(out) || Bridge::is_open(storage_of(out).base);
        if (out.sizes() != a.sizes() || !fills(out) || !room) {
            return false;
        }
        Expr e;
        const Value x = e.input(DType::fp32);
        e.output(f(x, from.size() > 1 ? e.input(DType::fp32) : x));
        const Tensor made = bridge().on_terms(e, from);
        if (!made) {
            return false;
        }
        settle(out, Input(made, from[0].view));
        return true;
    }

    bool widened(const at::Tensor& out, const at::Tensor& in) {
        const Lies st = storage_of(in).lies();
        const bool wider = (
            in.scalar_type() == at::kBFloat16 &&
            held_as(out.scalar_type()) == DType::fp32
        );
        if (
            !wider || !Bridge::is_open(st.base) || st.dtype != in.scalar_type() ||
            !fills(in) || !is_blank(out) || !fills(out) || out.sizes() != in.sizes()
        ) {
            return false;
        }
        const auto from = composed(st.base, view_of(in));
        const Tensor made = from ? bridge().widened(*from) : Tensor{};
        if (!made) {
            return false;
        }
        settle(out, Input(made, from->view));
        return true;
    }

    Placement place_for(const at::Tensor& t, DType dtype, const Dims& shape) {
        if (storage_of(t).everywhere) {
            return Placement::same();
        }
        const int along = storage_of(t).along.dim;
        if (along >= 0 && bridge().cards() > 1 && shape == dims(t.sizes())) {
            return Placement::split(along);
        }
        const bool image = shape.size() == 3 && channels_last(view_of(t));
        const Placement at = bridge().placement_for(dtype, shape);
        // one image's pixels stay together: its channels are split
        return image && at == Placement::split(1) ? Placement::split(2) : at;
    }

    void keep_everywhere(const at::Tensor& t, bool on) {
        TtStorage& st = on ? closed(t) : storage_of(t);
        st.everywhere = on;
        st.along = {};
        if (!on || !st.base) {
            return;
        }
        if (!(st.base.base.placement == Placement::same())) {
            st.base.base = bridge().place(st.base.base, Placement::same());
        }
        st.base.base.storage->role = Storage::Role::weight;
    }

    void keep_split(const at::Tensor& t, TtStorage::Along along) {
        TORCH_CHECK(
            fills(t), "only a whole tensor can be split over the cards, not a view of one"
        );
        TtStorage& st = closed(t);
        st.everywhere = false;
        st.along = along;
        Bridge& b = bridge();
        if (!st.base && !st.pending.defined()) {
            return;
        }
        const bool block = is_block_float(st.base.dtype());
        const int64_t each = (t.size(along.dim) + b.cards() - 1) / b.cards();
        TORCH_CHECK(
            !block || along.dim != t.dim() - 1 || each % 32 == 0,
            "a ",
            name(st.base.dtype()),
            " weight of ",
            t.size(along.dim),
            " columns is not split along them: 16 neighbours share an exponent, and a "
            "card's part has to be a multiple of 32. Split another dim, or store it as a "
            "block float unsplit"
        );
        if (b.cards() == 1) {
            return;
        }
        const auto role = along.placed ? Storage::Role::placed : Storage::Role::spread;
        const Input in = block ? factor(t) : elements(t);
        const auto now = lies(in, b.cards());
        if (now.kept && now.at == Placement::split(along.dim)) {
            st.base.base.storage->role = role;
            return;
        }
        const Tensor made = b.place(in, Placement::split(along.dim), role);
        st.base = permuted(Input(made), order_of(view_of(t)));
        st.shared.reset();
    }

    namespace {

        // Where its storage says the values of `t` are kept, now that it has some.
        void keep(const at::Tensor& t) {
            const TtStorage& st = storage_of(t);
            if (st.along.dim >= 0 && fills(t)) {
                keep_split(t, st.along);
            } else if (st.everywhere) {
                keep_everywhere(t, true);
            }
        }

    }  // namespace

    void resize_storage(c10::StorageImpl* storage, size_t bytes) {
        auto& st = *static_cast<TtStorage*>(storage->data_ptr().get_context());
        const size_t held = storage->nbytes();
        if (bytes > held && st.dtype != at::kByte) {  // else raw bytes, of any dtype
            check_room(
                static_cast<int64_t>(bytes / c10::elementSize(st.dtype)), st.dtype
            );
        }
        if (st.constant && bytes > held) {
            const Dims all{static_cast<int64_t>(held / c10::elementSize(st.dtype))};
            const DType dtype = held_as(st.dtype);
            st.base = bridge().filled(dtype, all, *st.constant, Placement::same());
            st.constant.reset();
        }
        if (bytes == 0) {
            st.constant.reset();
            st.base = Input{};
            st.pending = at::Tensor();
        } else if (bytes > held && st.pending.defined()) {
            st.pending = at::cat({
                st.pending,
                at::zeros({static_cast<int64_t>(bytes - held)}, at::kByte)
            });
        } else if (bytes > held && st.base) {
            const auto count = static_cast<int64_t>(bytes / c10::elementSize(st.dtype));
            st.base = bridge().closed(st.base);
            if (is_block_float(st.base.dtype())) {
                st.base = bridge().cast(st.base, held_as(st.dtype));
            }
            const Tensor old = bridge().dense(st.base);
            const Dims shape{count};
            const Tensor next = bridge().empty(old.dtype, shape, Placement::same());
            const View front{{old.count()}, {1}, 0};
            const Input value(old, View::whole({old.count()}));
            st.base = bridge().write(WriteOp::put, next, front, value);
        }
        storage->set_nbytes(bytes);
    }

    void check_room(int64_t count, at::ScalarType dtype) {
        constexpr int64_t kLeast = int64_t{1} << 30;  // smaller ones a card refuses
        if (count < kLeast) {
            return;
        }
        const int64_t total = bridge().device().memory().total * bridge().cards();
        const int64_t bytes = (
            bytes_of(held_as(dtype), dtype == at::kComplexFloat ? 2 * count : count)
        );
        if (bytes > total) {
            throw OutOfMemory(
                "no room for " + std::to_string(bytes) + " bytes: the " +
                std::to_string(bridge().cards()) + " card(s) hold " +
                std::to_string(total)
            );
        }
    }

    at::Tensor blank(at::IntArrayRef sizes, at::ScalarType dtype) {
        check_room(c10::multiply_integers(sizes), dtype);
        return unchecked(sizes, dtype);
    }

    at::Tensor unchecked(at::IntArrayRef sizes, at::ScalarType dtype) {
        auto* ctx = new TtStorage;
        ctx->dtype = element_type(dtype);
        c10::Storage storage(
            c10::Storage::use_byte_size_t(),
            c10::multiply_integers(sizes) * c10::elementSize(dtype),
            c10::DataPtr(ctx, ctx, &drop, tt()),
            &g_allocator,
            true
        );
        auto t = (
            at::detail::make_tensor<c10::TensorImpl>(
                std::move(storage),
                c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
                caffe2::TypeMeta::fromScalarType(dtype)
            )
        );
        t.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
        return t;
    }

    at::Tensor make(const Input& t, at::IntArrayRef sizes, at::ScalarType dtype) {
        const at::Tensor out = unchecked(sizes, dtype);
        settle(out, t);
        return out;
    }

    at::Tensor make(const Input& t, at::ScalarType dtype) {
        return make(t, sizes_of(t.shape()), dtype);
    }

    bool is_blank(const at::Tensor& t) {
        const TtStorage& st = storage_of(t);
        const std::lock_guard hold(st.latch);
        return !st.base && !st.pending.defined() && !st.constant;
    }

    bool covers(const at::Tensor& t) {
        return (
            t.storage_offset() == 0 && t.is_contiguous() &&
            static_cast<size_t>(t.numel()) * t.element_size() == t.storage().nbytes()
        );
    }

    bool fills(const at::Tensor& t) {
        return (
            t.storage_offset() == 0 && t.is_non_overlapping_and_dense() &&
            static_cast<size_t>(t.numel()) * t.element_size() == t.storage().nbytes()
        );
    }

    bool lies_as(const at::Tensor& a, const at::Tensor& b) {
        if (
            a.scalar_type() != b.scalar_type() || !(view_of(a) == view_of(b)) ||
            !fills(a) || !fills(b)
        ) {
            return false;
        }
        const Lies x = storage_of(a).lies(), y = storage_of(b).lies();
        if (!x.base || !y.base || Bridge::is_open(x.base) || Bridge::is_open(y.base)) {
            return false;
        }
        const Tensor &p = x.base.base, &q = y.base.base;
        return (
            x.dtype == y.dtype && x.base.view == y.base.view && is_dense(y.base) &&
            p.dtype == q.dtype && p.layout == q.layout && p.placement == q.placement &&
            p.shape == q.shape && p.offset == q.offset
        );
    }

    Input input(const at::Tensor& t) {
        if (t.is_complex()) {
            unsupported("this operator on complex64");
        }
        return elements(t);
    }

    Input factor(const at::Tensor& t) {
        const Lies st = closed(t).lies();
        if (is_block_float(st.base.dtype()) && st.dtype == t.scalar_type()) {
            if (const auto in = composed(st.base, view_of(t)); in && t.numel() != 0) {
                return *in;
            }
        }
        return input(t);
    }

    Input elements(const at::Tensor& t) {
        if (t.numel() == 0) {
            closed(t);
            const View v = view_of(t);
            const DType held = held_as(t.scalar_type());
            return {bridge().empty(held, v.sizes, {}), View::whole(v.sizes)};
        }
        const Lies st = settled(t);
        if (is_block_float(st.base.dtype())) {  // which stays as it is
            Lies full;
            full.dtype = st.dtype;
            full.base = bridge().cast(st.base, held_as(st.dtype));
            const auto type = element_type(t.scalar_type());
            full.base = st.dtype == type ? full.base : reinterpreted(full, type);
            const View v = view_of(t);
            const auto in = composed(full.base, v);
            return in ? *in : Input(laid(t, full.base), v);
        }
        if (st.dtype == element_type(t.scalar_type())) {
            return lying(t, st.base, true);
        }
        return lying(t, reinterpreted(st, element_type(t.scalar_type())), false);
    }

    Input image(const at::Tensor& t) {
        const Input in = input(t);
        const Lies st = settled(t);
        if (
            t.is_contiguous() || !fills(t) || st.dtype != t.scalar_type() ||
            is_block_float(st.base.dtype())
        ) {
            return in;
        }
        const Input own = permuted(in, order_of(view_of(t)));
        if (in_pixel_rows(in) || own.view == View::whole(own.base.shape)) {
            return in;
        }
        storage_of(t).relay(st.base, laid(t, st.base));
        return elements(t);
    }

    std::optional<Tensor> patches(const at::Tensor& w) {
        const Input in = input(w);
        const Lies st = settled(w);
        if (by_patches(in)) {
            return in.base;
        }
        const Dims shape = in.shape(), order = image_order(shape.size());
        if (
            st.plain || !fills(w) || st.dtype != w.scalar_type() ||
            in.dtype() != held_as(w.scalar_type()) || is_block_float(st.base.dtype()) ||
            bridge().parts(in)
        ) {
            return std::nullopt;
        }
        const Tensor made = bridge().empty(
            in.dtype(), {shape[0], shape.count() / shape[0]}, Placement::same()
        );
        made.storage->role = in.base.storage->role.load();
        const View whole = View::whole(permuted(shape, order));
        const Input from = permuted(in, order);
        const Tensor laid = bridge().write(WriteOp::put, made, whole, from);
        const Input next = permuted(of_patches(laid, shape), order_of(view_of(w)));
        if (!storage_of(w).relay(st.base, next, false, true)) {
            return patches(w);  // another thread has laid it anew
        }
        return laid;
    }

    Input place_of(const at::Tensor& t) {
        Lies st = settled(t);
        if (st.shared) {
            const Dims order = order_of(st.base.view);
            st.base = seen(bridge().move(permuted(st.base, order)), order);
        }
        if (is_block_float(st.base.dtype())) {
            st.base = bridge().cast(st.base, held_as(st.dtype));
        }
        if (
            st.dtype != element_type(t.scalar_type()) &&
            held_as(t.scalar_type()) != st.base.dtype()
        ) {
            // Everything in the storage is written by bits from now on.
            st.base = reinterpreted(st, t.scalar_type());
            st.dtype = t.scalar_type();
        }
        const View v = view_of(t);
        auto in = composed(st.base, v);
        if (!in) {
            st.plain = true;
            st.base = laid(t, st.base);
            in = Input(st.base.base, v);
        }
        TtStorage& to = storage_of(t);
        std::shared_ptr<bool> with;
        const std::lock_guard hold(to.latch);
        std::swap(to.base, st.base);
        std::swap(to.shared, with);
        to.dtype = st.dtype;
        to.plain = st.plain;
        return *in;
    }

    void write_into(const at::Tensor& t, WriteOp op, const Input& value) {
        place_constant(t, value);
        const Input to = place_of(t);
        storage_of(t).base.base = bridge().write(op, to.base, to.view, value);
    }

    void share(TtStorage& from, TtStorage& to) {
        std::shared_ptr<bool> with;
        {
            const std::lock_guard hold(from.latch);
            from.shared = from.shared ? from.shared : std::make_shared<bool>(true);
            with = from.shared;
        }
        const std::lock_guard hold(to.latch);
        std::swap(to.shared, with);
    }

    void copy_whole(const at::Tensor& dst, const at::Tensor& src) {
        if (const auto n = constant_of(src); n && hold_constant(dst, *n)) {
            return;
        }
        // an open gradient in another order of its dims: the same terms, still open
        if (Bridge::any_open()) {
            const Input open = storage_of(src).lies().base;
            if (Bridge::is_open(open) && fills(src)) {
                if (const auto lie = composed(open, view_of(src))) {
                    share(storage_of(src), storage_of(dst));
                    settle(dst, *lie);
                    return;
                }
            }
        }
        Input from = elements(src);
        const Input now = storage_of(src).lies().base;
        if (is_dense(from) && from.base.storage == now.base.storage) {
            share(storage_of(src), storage_of(dst));
        } else {
            // It lies in memory as the source does.
            const Dims order = order_of(from.view);
            from = seen(bridge().move(permuted(from, order)), order);
        }
        settle(dst, from);
    }

    void copy_storage(const at::Tensor& dst, const at::Tensor& src) {
        TtStorage& to = storage_of(dst);
        share(storage_of(src), to);
        const TtStorage from = [&] {
            const TtStorage& all = storage_of(src);
            const std::lock_guard hold(all.latch);
            return all;
        }();
        to.base = from.base;
        to.owner = from.owner;
        to.dtype = from.dtype;
        to.pending = from.pending;
        to.constant = from.constant;
        to.everywhere = from.everywhere;
        to.along = from.along;
    }

    void check_holds(at::ScalarType type, const at::Scalar& v) {
        if (type == at::kByte) {
            v.to<uint8_t>();
        } else if (type == at::kChar) {
            v.to<int8_t>();
        } else if (type == at::kShort) {
            v.to<int16_t>();
        }
    }

    void settle(const at::Tensor& dst, const Input& given) {
        if (dst.numel() == 0) {
            return;
        }
        Bridge& b = bridge();
        if (dst.is_complex() && given.shape().count() == dst.numel()) {
            // a real result: pairs with 0
            Input real = b.closed(given);
            const View wanted = View::whole(dims(dst.sizes()));
            if (!(real.shape() == wanted.sizes)) {
                const auto other = composed(real, wanted);
                real = other ? *other : Input(b.move(real), wanted);
            }
            Map m(dst);
            m.to(dst, m(real));
            m.run();
            return;
        }
        const DType held = held_as(dst.scalar_type());
        Input value = given;
        if (
            Bridge::is_open(value) && value.dtype() == DType::bf16 &&
            held == DType::fp32
        ) {
            if (const Tensor wide = b.widened(value)) {
                value.base = wide;
            }
        }
        overwritten(dst);
        const bool stays =
            (  // an open value, here as it is
                value.dtype() == held && !storage_of(dst).everywhere &&
                storage_of(dst).along.dim < 0 && is_blank(dst) &&
                fills(dst) && composed(value, View::whole(dims(dst.sizes())))
            );
        Input from = stays ? value : b.closed(value);
        if (value.dtype() != held) {
            Expr e;
            e.output(stored(e.input(value.dtype()), dst.scalar_type()));
            from = b.map(e, {&from, 1}, {&held, 1})[0];
        }
        TtStorage& st = storage_of(dst);
        const View wanted = view_of(dst);
        if (!(from.shape() == wanted.sizes)) {
            const auto other = composed(from, View::whole(wanted.sizes));
            from = other ? *other : Input(b.move(from), View::whole(wanted.sizes));
        }
        if (!is_blank(dst) || !fills(dst)) {
            write_into(dst, WriteOp::put, from);
            return;
        }
        from = is_dense(from) ? from : Input(b.move(from));
        st.base = permuted(from, order_of(wanted));
        st.owner = bridge_if_open();
        st.dtype = element_type(dst.scalar_type());
        keep(dst);
    }

    Reads& current_reads() {
        thread_local Reads reads;
        return reads;
    }

    void fit(
        const at::Tensor& out, at::IntArrayRef sizes, std::optional<at::ScalarType> type
    ) {
        TORCH_CHECK(
            !type || at::canCast(*type, out.scalar_type()),
            "result type ",
            *type,
            " can't be cast to the desired output type ",
            out.scalar_type()
        );
        const Reads& reads = current_reads();
        if (
            out.sizes() != sizes && reads.among != nullptr &&
            reads.among(reads.args, out)
        ) {
            throw InputResized{};
        }
        at::native::resize_output(out, sizes);
    }

    Input cast(const at::Tensor& t, DType dtype) {
        return bridge().cast(input(t), dtype);
    }

    // ---- Map ----

    Value stored(Value v, at::ScalarType dtype) {
        switch (dtype) {
            case at::kBool:
                return v.truth ? v : v != 0;
            case at::kChar:
                return (to_i(v) << 24) >> 24;
            case at::kShort:
                return (to_i(v) << 16) >> 16;
            default:
                return is_float(held_as(dtype)) ? to_f(v) : to_i(v);
        }
    }

    Map::Map(at::IntArrayRef sizes, bool complex) :
        sizes_(sizes.vec()), complex_(complex), shape_(dims(sizes)) {
        if (complex) {
            shape_.push_back(2);
        }
    }

    Map::Map(const at::Tensor& out) : Map(out.sizes(), out.is_complex()) {
    }

    // An input of the map's sizes or fewer; expanded dims are given as size 1, for the
    // device to broadcast.
    Value Map::read(const Input& in) {
        const int rank = static_cast<int>(sizes_.size());
        const int lead = rank - in.shape().size();
        TORCH_CHECK(lead >= 0, "an operand has more dimensions than the result");
        Input turned = in;
        turned.view.sizes = Dims::filled(shape_.size(), 1);
        turned.view.strides = Dims::filled(shape_.size(), 0);
        for (int i = 0; i < in.shape().size(); ++i) {
            if (in.view.strides[i] != 0) {
                turned.view.sizes[lead + i] = in.view.sizes[i];
                turned.view.strides[lead + i] = in.view.strides[i];
            }
        }
        inputs_.push_back(turned);
        return expr_.input(in.dtype());
    }

    Value Map::operator()(const at::Tensor& t) {
        if (const auto n = face::number(t)) {
            return number(*n, t.scalar_type());
        }
        if (const auto n = constant_of(t)) {
            return f(*n);
        }
        for (const auto& [known, v] : seen_) {
            if (known.is_same(t)) {
                return v;
            }
        }
        Value v = read(input(t));
        v.truth = t.scalar_type() == at::kBool;
        seen_.emplace_back(t, v);
        return v;
    }

    Value Map::operator()(const Input& t) {
        return read(t);
    }

    Value Map::f(const at::Tensor& t) {
        if (const auto n = face::number(t)) {
            return f(n->toDouble());
        }
        return to_f((*this)(t));
    }

    Value Map::as(const at::Tensor& t, at::ScalarType common) {
        if (const auto n = face::number(t)) {
            return number(*n, common);
        }
        return c10::isIntegralType(common, true) ? (*this)(t) : f(t);
    }

    std::pair<Value, Value> Map::pair(const at::Tensor& t) {
        if (const auto n = face::number(t)) {
            const auto z = n->toComplexDouble();
            return {f(z.real()), f(z.imag())};
        }
        if (!t.is_complex()) {
            return {f(t), f(0.0)};
        }
        Input part = elements(t);
        const int last = part.view.sizes.size() - 1;
        // not side by side where the storage lies in another order, as an image's does
        const int64_t apart = part.view.strides[last];
        part.view.sizes.erase(last);
        part.view.strides.erase(last);
        const Value re = read(part);
        part.view.offset += apart;
        return {re, read(part)};
    }

    Value Map::number(const at::Scalar& s, at::ScalarType common) {
        if (c10::isIntegralType(common, true)) {
            check_fits(s.toLong());
            return i(static_cast<double>(s.toLong()));
        }
        return f(s.toDouble());
    }

    Value Map::f(double v) {
        return expr_.scalar(v, Kind::f);
    }

    Value Map::f(const Changing& some, size_t k) {
        const auto* const pair = some.seeds()[k / 2].data_ptr<int64_t>();
        const auto* const none = Changing::offset().data_ptr<int64_t>();
        return expr_.changing(pair, told(pair, none).seed, k % 2 != 0);
    }

    Value Map::i(double v) {
        return expr_.scalar(v, Kind::i);
    }

    Value Map::index(int64_t dim) {
        if (sizes_.empty()) {
            return i(0);
        }
        dim = at::maybe_wrap_dim(dim, static_cast<int64_t>(sizes_.size()));
        return expr_.index(static_cast<int>(dim));
    }

    Value Map::draw(RandomKind kind, const Draw& how) {
        return expr_.draw(kind, how);
    }

    Input Map::laid_for(const at::Tensor& dst) const {
        const TtStorage& st = storage_of(dst);
        const DType held = held_as(dst.scalar_type());
        if (
            (form_ != Form::taps && form_ != Form::patches) || st.plain ||
            !fills(dst) || is_blank(dst) || st.pending.defined() ||
            st.dtype != dst.scalar_type()
        ) {
            return {};
        }
        if (st.base) {
            const auto now = composed(st.base, view_of(dst));
            if (now && (by_taps(*now) || by_patches(*now) || bridge().parts(*now))) {
                return {};
            }
        }
        const Dims order = taps_order(shape_.size());
        const bool patches = form_ == Form::patches;
        const Dims lies = patches ? Dims{shape_[0], shape_.count() / shape_[0]}
                                  : permuted(shape_, order);
        const Tensor made = bridge().empty(held, lies, Placement::same());
        made.storage->role = Storage::Role::weight;
        return patches ? of_patches(made, shape_) : seen(made, order);
    }

    void Map::whole(const at::Tensor& dst, Value v) {
        TORCH_CHECK(
            dst.sizes() == at::IntArrayRef(sizes_),
            "a result of sizes ",
            at::IntArrayRef(sizes_),
            " into a tensor of sizes ",
            dst.sizes()
        );
        // all of memory that another holds too is not copied first: it gets its own
        bool apart = fills(dst) && storage_of(dst).shared.use_count() > 1;
        if (const Input& base = storage_of(dst).base; targets_.empty() && base) {
            const bool weight = (
                base.base.storage->role == Storage::Role::weight &&
                !bridge().parts(base)
            );
            const auto any = [&](bool (*lies)(const Input&)) {
                return std::any_of(
                    inputs_.begin(), inputs_.end(), [&](const Input& in) {
                        return in.shape() == shape_ && lies(in);
                    }
                );
            };
            const bool taps = any(by_taps), patches = !taps && any(by_patches);
            const auto now = composed(base, view_of(dst));
            const bool follows = weight || (now && by_patches(*now));
            const Recorder* const recorder = Recorder::current();
            if (follows && (taps || patches) && recorder && recorder->eager) {
                const bool lies = now && (by_taps(*now) || by_patches(*now));
                if (!lies || storage_of(dst).plain) {
                    Recorder::breaks("an output that its inputs lay anew");
                }
            }
            // a graph's list writes where the tensors it is given lie
            if (follows && (taps || patches) && recorder == nullptr) {
                form_ = (
                    storage_of(dst).plain
                        ? Form::plain
                        : taps
                            ? Form::taps
                            : Form::patches
                );
            }
        }
        const Input laid = laid_for(dst);
        if (form_ == Form::plain && fills(dst) && storage_of(dst).base) {
            const auto now = composed(storage_of(dst).base, view_of(dst));
            // it is made new, as the first
            apart = apart || (now && (by_taps(*now) || by_patches(*now)));
        }
        if (constant_of(dst) && fills(dst)) {  // its number is read already
            storage_of(dst).constant.reset();
        } else if (!inputs_.empty()) {
            place_constant(dst, inputs_[0]);
        }
        const bool fresh = apart || dst.numel() == 0 || (is_blank(dst) && fills(dst));
        expr_.output(stored(v, dst.scalar_type()));
        const Input into = laid ? laid : fresh ? Input{} : place_of(dst);
        targets_.push_back({dst, into, held_as(dst.scalar_type()), bool(laid)});
    }

    void Map::to(const at::Tensor& dst, Value v) {
        dst.is_complex() ? to(dst, to_f(v), f(0.0)) : whole(dst, v);
    }

    void Map::to(const at::Tensor& dst, Value re, Value im) {
        if (!dst.is_complex()) {
            whole(dst, re);
            return;
        }
        TORCH_CHECK(complex_, "a complex result of a map over real ones");
        // One element of the pair each along the last dim.
        const Value first = expr_.index(shape_.size() - 1) == 0;
        whole(dst, where(first, re, im));
    }

    at::Tensor Map::make(at::ScalarType dtype, Value v) {
        const at::Tensor out = blank(sizes_, dtype);
        to(out, v);
        return out;
    }

    void Map::run() {
        std::vector<DType> dtypes;
        std::vector<Input> into;
        for (const Target& t : targets_) {
            dtypes.push_back(t.dtype);
            into.push_back(t.into);
        }
        const auto results = (bridge().map(expr_, inputs_, dtypes, &shape_, into));
        for (size_t k = 0; k < results.size(); ++k) {
            const at::Tensor& dst = targets_[k].dst;
            if (dst.numel() == 0) {
                continue;
            }
            if (targets_[k].anew) {
                TtStorage& st = storage_of(dst);
                const Input lies(results[k].base, into[k].view);
                st.base = permuted(lies, order_of(view_of(dst)));
                st.shared.reset();
                st.owner = bridge_if_open();
                st.dtype = element_type(dst.scalar_type());
                keep(dst);
            } else if (into[k]) {
                storage_of(dst).base.base = results[k].base;
            } else {
                if (TtStorage& st = storage_of(dst); st.base) {
                    st.base = Input{};
                    st.shared.reset();
                }
                settle(dst, results[k]);
            }
        }
    }

    at::Tensor Map::result(at::ScalarType dtype, Value v) {
        const at::Tensor out = make(dtype, v);
        run();
        return out;
    }

    Input Map::held(DType dtype, Value v) {
        expr_.output(is_float(dtype) ? to_f(v) : to_i(v));
        return bridge().map(expr_, inputs_, {&dtype, 1}, &shape_)[0];
    }

}  // namespace knn::face
