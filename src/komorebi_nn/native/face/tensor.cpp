#include "face/tensor.hpp"

#include <numeric>

#include <ATen/native/Resize.h>
#include <c10/core/CPUAllocator.h>
#include <c10/util/accumulate.h>

namespace knn::face {
    namespace {

        std::shared_ptr<Bridge> g_bridge;
        std::mutex g_lock;

        c10::Device tt() {
            return {c10::DeviceType::PrivateUse1, 0};
        }

        void drop(void* ctx) {
            delete static_cast<TtStorage*>(ctx);
        }

        // Storages by size alone: what they hold is decided at their first use.
        struct Allocator final : c10::Allocator {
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
        };

        Allocator g_allocator;

        // The dtype a storage is typed with for tensors of `dtype`.
        at::ScalarType element_type(at::ScalarType dtype) {
            return dtype == at::kComplexFloat ? at::kFloat : dtype;
        }

        int64_t elements(const at::Tensor& t, at::ScalarType element) {
            return static_cast<int64_t>(t.storage().nbytes() / c10::elementSize(element));
        }

        // The dims of `t` by falling stride; those of size 1 stay where they are.
        std::vector<int> stride_order(const at::Tensor& t) {
            std::vector<int> order(t.dim());
            std::iota(order.begin(), order.end(), 0);
            for (size_t k = 1; k < order.size(); ++k) {
                for (size_t j = k; j > 0; --j) {
                    const int a = order[j - 1], b = order[j];
                    if (t.size(a) == 1 || t.size(b) == 1 || t.stride(a) >= t.stride(b)) {
                        break;
                    }
                    std::swap(order[j - 1], order[j]);
                }
            }
            return order;
        }

        // Gives the storage of `t` a base: its pending bytes, or undefined values in
        // the shape `t` lies in when it covers the storage.
        void ensure_base(const at::Tensor& t) {
            TtStorage& st = storage_of(t);
            if (st.base) {
                return;
            }
            const at::ScalarType element = element_type(t.scalar_type());
            const int64_t count = elements(t, element);
            Bridge& b = bridge();
            st.owner = bridge_if_open();
            if (st.pending.defined()) {
                const at::ScalarType logical = t.scalar_type();
                at::Tensor host = st.pending.view(logical);
                if (logical == at::kComplexFloat) {
                    host = at::view_as_real(host).flatten();
                }
                const DType held = held_as(logical);
                host = host.to(host_type(held)).contiguous();
                const Dims shape{host.numel()};
                st.base =
                    b.upload(host.data_ptr(), held, shape, place_for(t, held, shape));
                st.pending = at::Tensor();
            } else {
                Dims shape{count};
                const at::Tensor lying = t.permute([&] {
                    const auto order = stride_order(t);
                    return std::vector<int64_t>(order.begin(), order.end());
                }());
                if (covers(lying)) {
                    shape = dims(lying.sizes());
                    if (t.is_complex()) {
                        shape.push_back(2);
                    }
                }
                const DType held = held_as(t.scalar_type());
                st.base = b.empty(held, shape, place_for(t, held, shape));
            }
            st.dtype = element;
        }

        // The base of a storage read as another dtype of the same width.
        Tensor reinterpreted(const TtStorage& st, at::ScalarType dtype) {
            const DType to = held_as(dtype), from = st.base.dtype;
            const bool bits = c10::elementSize(dtype) == 4 &&
                c10::elementSize(st.dtype) == 4 && !(is_float(to) && is_float(from));
            const bool bytes = to == DType::u8 && from == DType::u8;
            if (bytes || (bits && to == from)) {
                return st.base;
            }
            if (!bits) {
                unsupported(c10::str(
                    "reading a ", st.dtype, " tensor's memory as ", dtype,
                    ": only float32 and int32 can be read as one another"
                ));
            }
            Expr e;
            const Value v = e.input(from);
            e.output(is_float(to) ? bits_f(v) : bits_i(v));
            const Input in(st.base);
            return bridge().map(e, {&in, 1}, {&to, 1})[0];
        }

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

    void open_bridge(
        const std::string& kind, int cards, int64_t split_from, int64_t memory
    ) {
        TORCH_CHECK_VALUE(
            kind == "host",
            "komorebi_nn: no device kind '", kind, "' is built; there is 'host'"
        );
        TORCH_CHECK_VALUE(cards >= 1, "komorebi_nn: ", cards, " cards asked for");
        std::lock_guard<std::mutex> hold(g_lock);
        if (g_bridge && g_bridge->cards() == cards) {
            return;
        }
        TORCH_CHECK(
            !g_bridge, "komorebi_nn: tt is open with ", g_bridge ? g_bridge->cards() : 0,
            " cards; call komorebi_nn.close() before opening it with ", cards
        );
        g_bridge = std::make_shared<Bridge>(host_device(cards, memory), split_from);
    }

    void close_bridge() {
        std::shared_ptr<Bridge> last;
        std::lock_guard<std::mutex> hold(g_lock);
        last.swap(g_bridge);
        if (last) {
            last->wait();
        }
    }

    // A setting from the environment, for the device opened by itself.
    int64_t setting(const char* name, int64_t none) {
        const char* text = std::getenv(name);
        return text ? std::stoll(text) : none;
    }

    Bridge& bridge() {
        auto open = bridge_if_open();
        if (!open) {
            open_bridge(
                "host", static_cast<int>(setting("KOMOREBI_NN_CARDS", 1)),
                setting("KOMOREBI_NN_SPLIT_FROM", 1 << 20),
                setting("KOMOREBI_NN_MEMORY", int64_t{32} << 30)
            );
            open = bridge_if_open();
        }
        return *open;
    }

    // ---- dtypes and sizes ----

    void unsupported(const std::string& what) {
        TORCH_CHECK_NOT_IMPLEMENTED(false, "KomorebiNNUnsupportedOperator: ", what);
    }

    DType held_as(at::ScalarType dtype) {
        switch (dtype) {
            case at::kHalf:
                TORCH_WARN_ONCE(
                    "float16 is held as bfloat16 on tt: 8 significant bits where float16 "
                    "has 11, over float32's range. The dtype torch shows stays float16."
                );
                return DType::bf16;
            case at::kBFloat16:
                return DType::bf16;
            case at::kDouble:
                TORCH_WARN_ONCE(
                    "float64 is held as float32 on tt: 24 significant bits where float64 "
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
                unsupported(c10::str(
                    "dtype ", dtype,
                    " is not held on tt. There are bfloat16, float32, int32, uint8 and "
                    "bool; float16, float64, int64, int16 and int8 in those; complex64."
                ));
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
        TORCH_CHECK(
            t.is_privateuseone(),
            "Expected all tensors to be on the same device, but found one on ",
            t.device(), " beside tensors on tt; move it with .to(\"tt\")"
        );
        auto& st = *static_cast<TtStorage*>(t.storage().data_ptr().get_context());
        if (st.base) {
            TORCH_CHECK(
                st.owner == bridge_if_open(),
                "komorebi_nn: this tensor was on a device that has been closed; make it "
                "again on the open one"
            );
        }
        return st;
    }

    bool& TtStorage::everywhere_scope() {
        thread_local bool on = false;
        return on;
    }

    Placement place_for(const at::Tensor& t, DType dtype, const Dims& shape) {
        return storage_of(t).everywhere ? Placement::same()
                                        : bridge().placement_for(dtype, shape);
    }

    void keep_everywhere(const at::Tensor& t, bool on) {
        TtStorage& st = storage_of(t);
        st.everywhere = on;
        if (on && st.base && !(st.base.placement == Placement::same())) {
            st.base = bridge().place(st.base, Placement::same());
        }
    }

    void resize_storage(c10::StorageImpl* storage, size_t bytes) {
        auto& st = *static_cast<TtStorage*>(storage->data_ptr().get_context());
        const size_t held = storage->nbytes();
        if (bytes == 0) {
            st.base = Tensor{};
            st.pending = at::Tensor();
        } else if (bytes > held && st.pending.defined()) {
            st.pending = at::cat(
                {st.pending, at::zeros({static_cast<int64_t>(bytes - held)}, at::kByte)}
            );
        } else if (bytes > held && st.base) {
            const auto count = static_cast<int64_t>(bytes / c10::elementSize(st.dtype));
            const Tensor old = bridge().dense(
                {st.base, View::whole({st.base.count()})}
            );
            const Dims shape{count};
            const Tensor next = bridge().empty(old.dtype, shape, old.placement);
            View front = View::whole(shape);
            front.sizes[0] = old.count();
            st.base = bridge().write(WriteOp::put, next, front, old);
        }
        storage->set_nbytes(bytes);
    }

    at::Tensor blank(at::IntArrayRef sizes, at::ScalarType dtype) {
        auto* ctx = new TtStorage;
        ctx->dtype = element_type(dtype);
        c10::Storage storage(
            c10::Storage::use_byte_size_t(),
            c10::multiply_integers(sizes) * c10::elementSize(dtype),
            c10::DataPtr(ctx, ctx, &drop, tt()),
            &g_allocator,
            true
        );
        auto t = at::detail::make_tensor<c10::TensorImpl>(
            std::move(storage),
            c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
            caffe2::TypeMeta::fromScalarType(dtype)
        );
        t.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
        return t;
    }

    at::Tensor make(Tensor t, at::IntArrayRef sizes, at::ScalarType dtype) {
        at::Tensor out = blank(sizes, dtype);
        auto& st = *static_cast<TtStorage*>(out.storage().data_ptr().get_context());
        st.base = std::move(t);
        st.owner = bridge_if_open();
        return out;
    }

    at::Tensor make(Tensor t, at::ScalarType dtype) {
        const auto sizes = sizes_of(t.shape);
        return make(std::move(t), sizes, dtype);
    }

    bool is_blank(const at::Tensor& t) {
        const TtStorage& st = storage_of(t);
        return !st.base && !st.pending.defined();
    }

    bool covers(const at::Tensor& t) {
        return t.storage_offset() == 0 && t.is_contiguous() &&
            static_cast<size_t>(t.numel()) * t.element_size() == t.storage().nbytes();
    }

    Input input(const at::Tensor& t) {
        TtStorage& st = storage_of(t);
        const View v = view_of(t);
        if (t.numel() == 0) {
            const DType held = held_as(t.scalar_type());
            return {bridge().empty(held, v.sizes, {}), View::whole(v.sizes)};
        }
        ensure_base(t);
        if (st.dtype == element_type(t.scalar_type())) {
            return {st.base, v};
        }
        return {reinterpreted(st, element_type(t.scalar_type())), v};
    }

    Input place_of(const at::Tensor& t) {
        TtStorage& st = storage_of(t);
        ensure_base(t);
        if (st.dtype != element_type(t.scalar_type()) &&
            held_as(t.scalar_type()) != st.base.dtype) {
            // Everything in the storage is written by bits from now on.
            st.base = reinterpreted(st, t.scalar_type());
            st.dtype = t.scalar_type();
        }
        return {st.base, view_of(t)};
    }

    void settle(const at::Tensor& dst, const Tensor& value) {
        if (dst.numel() == 0) {
            return;
        }
        const DType held = held_as(dst.scalar_type());
        Input from(value);
        if (value.dtype != held) {
            Expr e;
            Value v = e.input(value.dtype);
            e.output(stored(v, dst.scalar_type()));
            from = bridge().map(e, {&from, 1}, {&held, 1})[0];
        }
        TtStorage& st = storage_of(dst);
        if (is_blank(dst) && covers(dst)) {
            st.base = from.base;
            st.owner = bridge_if_open();
            st.dtype = element_type(dst.scalar_type());
            keep_everywhere(dst, st.everywhere);
            return;
        }
        const Input to = place_of(dst);
        from.view = View::whole(to.view.sizes);
        st.base = bridge().write(WriteOp::put, to.base, to.view, from);
    }

    void fit(const at::Tensor& out, at::IntArrayRef sizes) {
        at::native::resize_output(out, sizes);
    }

    Tensor cast(const at::Tensor& t, DType dtype) {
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

    Map::Map(at::IntArrayRef sizes, bool complex)
        : sizes_(sizes.vec()),
          order_(sizes.size()),
          complex_(complex),
          shape_(dims(sizes)) {
        std::iota(order_.begin(), order_.end(), 0);
        if (complex) {
            shape_.push_back(2);
        }
    }

    Map::Map(const at::Tensor& out) : Map(out.sizes(), out.is_complex()) {
        if (!out.is_contiguous() && is_blank(out)) {
            order_ = stride_order(out);
            for (size_t k = 0; k < order_.size(); ++k) {
                shape_[static_cast<int>(k)] = sizes_[order_[k]];
            }
        }
    }

    // An input of the map's sizes or fewer, turned to the map's order; expanded dims
    // are given as size 1, for the device to broadcast.
    Value Map::read(const Input& in) {
        const int rank = static_cast<int>(sizes_.size()), lead = rank - in.shape().size();
        TORCH_CHECK(lead >= 0, "an operand has more dimensions than the result");
        Input turned = in;
        turned.view.sizes = Dims::filled(shape_.size(), 1);
        turned.view.strides = Dims::filled(shape_.size(), 0);
        for (int k = 0; k < rank; ++k) {
            const int from = order_[k] - lead;
            if (from >= 0 && in.view.strides[from] != 0) {
                turned.view.sizes[k] = in.view.sizes[from];
                turned.view.strides[k] = in.view.strides[from];
            }
        }
        inputs_.push_back(turned);
        return expr_.input(in.dtype());
    }

    Value Map::operator()(const at::Tensor& t) {
        if (const auto n = face::number(t)) {
            return number(*n, t.scalar_type());
        }
        if (t.is_complex()) {
            unsupported("this operator on complex64");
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

    Value Map::operator()(const Tensor& t) {
        return read(Input(t));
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
        Input part = input(t);
        const int last = part.view.sizes.size() - 1;
        part.view.sizes.erase(last);
        part.view.strides.erase(last);
        const Value re = read(part);
        part.view.offset += 1;
        return {re, read(part)};
    }

    Value Map::number(const at::Scalar& s, at::ScalarType common) {
        if (c10::isIntegralType(common, true)) {
            return i(static_cast<double>(s.toLong()));
        }
        return f(s.toDouble());
    }

    Value Map::f(double v) {
        return expr_.scalar(v, Kind::f);
    }

    Value Map::i(double v) {
        return expr_.scalar(v, Kind::i);
    }

    Value Map::index(int64_t dim) {
        if (sizes_.empty()) {
            return i(0);
        }
        dim = at::maybe_wrap_dim(dim, static_cast<int64_t>(sizes_.size()));
        for (size_t k = 0; k < order_.size(); ++k) {
            if (order_[k] == dim) {
                return expr_.index(static_cast<int>(k));
            }
        }
        return i(0);
    }

    void Map::write(const Input& to, Value v, at::ScalarType dtype) {
        Input turned = to;
        for (size_t k = 0; k < order_.size(); ++k) {
            const int at = static_cast<int>(k);
            turned.view.sizes[at] = to.view.sizes[order_[k]];
            turned.view.strides[at] = to.view.strides[order_[k]];
        }
        expr_.output(stored(v, dtype));
        targets_.push_back({{}, turned, held_as(dtype)});
    }

    void Map::to(const at::Tensor& dst, Value v) {
        TORCH_CHECK(
            dst.sizes() == at::IntArrayRef(sizes_),
            "a result of sizes ", at::IntArrayRef(sizes_), " into a tensor of sizes ",
            dst.sizes()
        );
        if (dst.numel() && is_blank(dst)) {
            const std::vector<int64_t> order(order_.begin(), order_.end());
            if (covers(dst.permute(order))) {
                expr_.output(stored(v, dst.scalar_type()));
                targets_.push_back({dst, {}, held_as(dst.scalar_type())});
                return;
            }
        }
        write(dst.numel() ? place_of(dst) : input(dst), v, dst.scalar_type());
        targets_.back().whole = dst;
    }

    void Map::to(const at::Tensor& dst, Value re, Value im) {
        if (!complex_) {
            to(dst, re);
            return;
        }
        // One element of the pair each along the last dim.
        const Value first = expr_.index(shape_.size() - 1) == 0;
        to(dst, where(first, re, im));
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
        const auto results = bridge().map(expr_, inputs_, dtypes, &shape_, into);
        for (size_t k = 0; k < results.size(); ++k) {
            const at::Tensor& dst = targets_[k].whole;
            if (!dst.defined() || dst.numel() == 0) {
                continue;
            }
            TtStorage& st = storage_of(dst);
            const Tensor before = st.base;
            st.base = results[k];
            st.owner = bridge_if_open();
            if (!before) {
                st.dtype = element_type(dst.scalar_type());
                keep_everywhere(dst, st.everywhere);
            }
        }
    }

    at::Tensor Map::result(at::ScalarType dtype, Value v) {
        const at::Tensor out = make(dtype, v);
        run();
        return out;
    }

    Tensor Map::held(DType dtype, Value v) {
        expr_.output(is_float(dtype) ? to_f(v) : to_i(v));
        return bridge().map(expr_, inputs_, {&dtype, 1}, &shape_)[0];
    }

}  // namespace knn::face
