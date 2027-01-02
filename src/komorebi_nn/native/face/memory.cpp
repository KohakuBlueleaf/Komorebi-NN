// Making, copying, viewing and joining tensors.
#include <limits>
#include <numeric>

#include <ATen/ExpandUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/native/TensorFactories.h>
#include <ATen/native/TypeProperties.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/_to_copy_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/constant_pad_nd_compositeexplicitautograd_dispatch.h>
#include <ATen/ops/is_set_to_native.h>
#include <ATen/ops/set_native.h>
#include <ATen/ops/unfold_native.h>
#include <ATen/ops/view_as_complex_native.h>
#include <ATen/ops/view_as_real_native.h>
#include <ATen/ops/view_native.h>

#include "bridge/placing.hpp"
#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;

        // ---- factories ----

        T empty(
            Ints sizes,
            std::optional<at::ScalarType> dtype,
            std::optional<at::Layout> layout,
            std::optional<at::Device> device,
            std::optional<bool>,
            std::optional<at::MemoryFormat> format
        ) {
            TORCH_CHECK_NOT_IMPLEMENTED(
                layout.value_or(at::kStrided) == at::kStrided,
                "tt holds strided tensors only"
            );
            only_device(device ? device->index() : 0);
            const auto type = dtype.value_or(at::get_default_dtype_as_scalartype());
            if (c10::multiply_integers(sizes)) {
                held_as(type);
            }
            T t = blank(sizes, type);
            if (format && *format != at::MemoryFormat::Preserve) {
                t.unsafeGetTensorImpl()->empty_tensor_restride(*format);
            }
            return t;
        }

        T empty_strided(
            Ints sizes,
            Ints strides,
            std::optional<at::ScalarType> dtype,
            std::optional<at::Layout>,
            std::optional<at::Device> device,
            std::optional<bool>
        ) {
            only_device(device ? device->index() : 0);
            const auto type = dtype.value_or(at::get_default_dtype_as_scalartype());
            int64_t span = 1;
            for (size_t i = 0; i < sizes.size(); ++i) {
                span = sizes[i] == 0 ? 0 : span;
                span += span ? (sizes[i] - 1) * strides[i] : 0;
            }
            T t = blank({span}, type);
            t.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides);
            return t;
        }

        // The bytes of a storage as host memory of its logical dtype.
        T host_bytes(const T& any) {
            const TtStorage& now = closed(any);
            now.latch.lock();
            const TtStorage st = now;
            now.latch.unlock();
            if (st.pending.defined()) {
                return st.pending;
            }
            const int64_t bytes = static_cast<int64_t>(any.storage().nbytes());
            if (st.constant) {
                const auto count = (
                    bytes / static_cast<int64_t>(c10::elementSize(st.dtype))
                );
                return at::full({count}, *st.constant, st.dtype).view(at::kByte);
            }
            if (!st.base) {
                return at::zeros({bytes}, at::kByte);
            }
            const Input& held = st.base;
            const bool block = is_block_float(held.dtype());
            const Input full = block ? bridge().cast(held, held_as(st.dtype)) : held;
            T host = at::empty({full.shape().count()}, host_type(full.dtype()));
            bridge().download(full, host.data_ptr());
            return host.to(st.dtype).contiguous().view(at::kByte);
        }

        const T& resize_(
            const T& self, Ints size, std::optional<at::MemoryFormat> format
        ) {
            if (self.sizes() == size) {
                return self;
            }
            const auto bytes = (
                static_cast<size_t>(
                    (self.storage_offset() + c10::multiply_integers(size)) *
                    self.element_size()
                )
            );
            if (bytes > self.storage().nbytes()) {
                resize_storage(self.storage().unsafeGetStorageImpl(), bytes);
            }
            self.unsafeGetTensorImpl()->set_sizes_contiguous(size);
            if (format && *format != at::MemoryFormat::Preserve) {
                self.unsafeGetTensorImpl()->empty_tensor_restride(*format);
            }
            return self;
        }

        T& fill_scalar_(T& self, const at::Scalar& value) {
            if (self.numel() == 0) {
                return self;
            }
            check_holds(self.scalar_type(), value);
            overwritten(self);
            if (!self.is_complex() && hold_constant(self, value.toDouble())) {
                return self;
            }
            Map m(self);
            if (self.is_complex()) {
                const auto z = value.toComplexDouble();
                m.to(self, m.f(z.real()), m.f(z.imag()));
            } else if (self.scalar_type() == at::kBool) {
                m.to(self, m.i(value.toBool()));
            } else {
                m.to(self, m.number(value, self.scalar_type()));
            }
            m.run();
            return self;
        }

        T& fill_tensor_(T& self, const T& value) {
            TORCH_CHECK(
                value.dim() == 0,
                "fill_ only supports 0-dimension value tensor but got tensor with ",
                value.dim(),
                " dimensions."
            );
            return (
                value.is_cpu() ? fill_scalar_(self, value.item()) : self.copy_(value)
            );
        }

        T& zero_(T& self) {
            return fill_scalar_(self, 0);
        }

        T& arange_out(
            const at::Scalar& start,
            const at::Scalar& end,
            const at::Scalar& step,
            T& out
        ) {
            const bool whole = c10::isIntegralType(out.scalar_type(), true);
            const double a = start.toDouble(), b = end.toDouble(), s = step.toDouble();
            TORCH_CHECK(s != 0, "step must be nonzero");
            TORCH_CHECK(
                s > 0 ? b >= a : b <= a,
                "upper bound and lower bound inconsistent with step sign"
            );
            const auto count = static_cast<int64_t>(std::ceil((b - a) / s));
            if (out.numel() != count) {
                out.resize_({count});
            }
            if (count) {
                const T line = out.dim() == 1 ? out : out.view({count});
                Map m(line);
                const Value i = m.index(0);
                m.to(
                    line,
                    whole
                        ? i * static_cast<double>(step.toLong()) +
                            static_cast<double>(start.toLong())
                        : to_f(i) * step.toDouble() + start.toDouble()
                );
                m.run();
            }
            return out;
        }

        T& range_out(
            const at::Scalar& start,
            const at::Scalar& end,
            const at::Scalar& step,
            T& out
        ) {
            const double n = (
                std::floor((end.toDouble() - start.toDouble()) / step.toDouble())
            );
            return (
                arange_out(
                    start, start.toDouble() + (n + 0.5) * step.toDouble(), step, out
                )
            );
        }

        // As torch, a result of `count` elements keeps the shape it was given.
        void fit_count(const T& out, int64_t count) {
            if (out.numel() != count) {
                fit(out, {count});
            }
        }

        // From the nearer end, as torch: the last element is `end` itself.
        T& linspace_out(
            const at::Scalar& a, const at::Scalar& b, int64_t steps, T& out
        ) {
            TORCH_CHECK(steps >= 0, "number of steps must be non-negative");
            fit_count(out, steps);
            if (steps && (!out.is_floating_point() || out.dim() != 1)) {
                const T line = at::linspace(a, b, steps, out.scalar_type());
                return out.copy_(line.view(out.sizes()));
            }
            if (steps) {
                const double from = a.toDouble(), to = b.toDouble();
                const double by = (
                    steps > 1 ? (to - from) / static_cast<double>(steps - 1) : 0
                );
                Map m(out);
                const Value i = m.index(0), left = static_cast<double>(steps - 1) - i;
                m.to(
                    out,
                    where(
                        i < static_cast<double>(steps / 2 + (steps == 1)),
                        to_f(i) * by + from,
                        to - to_f(left) * by
                    )
                );
                m.run();
            }
            return out;
        }

        T& logspace_out(
            const at::Scalar& a, const at::Scalar& b, int64_t steps, double base, T& out
        ) {
            fit_count(out, steps);
            // A power is the product of two that the host makes in float64: of its
            // block of 1,024, and of its place there.
            constexpr int64_t kBlock = 1024;
            const double low = a.toDouble(), high = b.toDouble(), bits = std::log2(base);
            if (
                out.is_floating_point() && steps > 4 * kBlock && base > 0 &&
                std::max(std::abs(low), std::abs(high)) * std::abs(bits) < 60
            ) {
                const double by = (high - low) / static_cast<double>(steps - 1);
                const int64_t blocks = (steps + kBlock - 1) / kBlock;
                const auto powers = [&](double from, double step, int64_t count) {
                    const T at = at::arange(count, at::kDouble) * step + from;
                    return at::pow(at::Scalar(base), at).to(at::kFloat).to(out.device());
                };
                const T block = powers(low, by * kBlock, blocks).unsqueeze(1);
                const T all = (block * powers(0, by, kBlock)).reshape({-1});
                return out.copy_(all.narrow(0, 0, steps).view(out.sizes()));
            }
            // On the host: float32 powers of large exponents lose digits.
            const auto type = out.is_floating_point() ? at::kDouble : out.scalar_type();
            return out.copy_(at::logspace(a, b, steps, base, type).view(out.sizes()));
        }

        T& eye_m_out(int64_t n, int64_t k, T& out) {
            fit(out, {n, k});
            if (out.numel()) {
                Map m(out);
                m.to(out, to_f(m.index(0) == m.index(1)));
                m.run();
            }
            return out;
        }

        // Written out: tt has no tensors that are zero by their kind.
        T efficient_zeros(
            Ints sizes,
            std::optional<at::ScalarType> dtype,
            std::optional<at::Layout>,
            std::optional<at::Device> device,
            std::optional<bool>
        ) {
            return at::zeros(sizes, at::TensorOptions().device(device).dtype(dtype));
        }

        T& eye_out(int64_t n, T& out) {
            return eye_m_out(n, n, out);
        }

        // Row then column of each element of a matrix's lower or upper triangle.
        T triangle_indices(
            int64_t rows,
            int64_t columns,
            int64_t offset,
            std::optional<at::ScalarType> dtype,
            const std::optional<at::Device>& device,
            bool lower
        ) {
            const int64_t below = (
                at::native::get_tril_size(rows, columns, lower ? offset : offset - 1)
            );
            const int64_t count = lower ? below : rows * columns - below;
            check_room(2 * count, dtype.value_or(at::kLong));
            if (count > 65536 && rows * columns < int64_t(1) << 30) {
                // the places of a mask that is not 0, which come in this order
                const auto on = at::TensorOptions().device(
                    device.value_or(at::Device(at::kPrivateUse1, 0))
                );
                const T down = at::arange(rows, on.dtype(at::kInt)).unsqueeze(1);
                const T along = at::arange(columns, on.dtype(at::kInt));
                const T mask = (
                    lower ? along <= down + offset : along >= down + offset
                );
                return (
                    at::nonzero(mask).t().contiguous().to(dtype.value_or(at::kLong))
                );
            }
            const T host = (
                lower
                    ? at::tril_indices(rows, columns, offset, at::kLong)
                    : at::triu_indices(rows, columns, offset, at::kLong)
            );
            return (
                host.to(
                    at::TensorOptions()
                        .dtype(dtype.value_or(at::kLong))
                        .device(device.value_or(at::Device(at::kPrivateUse1, 0)))
                )
            );
        }

        template <bool lower>
        T triangle(
            int64_t rows,
            int64_t columns,
            int64_t offset,
            std::optional<at::ScalarType> dtype,
            std::optional<at::Layout>,
            std::optional<at::Device> device,
            std::optional<bool>
        ) {
            return triangle_indices(rows, columns, offset, dtype, device, lower);
        }

        // ---- copies ----

        // Elements of a CPU tensor in the dtype they are held in; an int64 outside
        // int32 raises, by value.
        T for_upload(const T& host, at::ScalarType dtype) {
            T values = host.to(dtype);
            if (dtype == at::kLong && values.numel()) {
                const auto [low, high] = at::aminmax(values);
                check_fits(low.item<int64_t>());
                check_fits(high.item<int64_t>());
            }
            if (dtype == at::kComplexFloat) {
                values = at::view_as_real(values.resolve_conj());
            }
            return values.resolve_neg().to(host_type(held_as(dtype))).contiguous();
        }

        void from_host(const T& dst, const T& src) {
            Bridge& b = bridge();
            const DType held = held_as(dst.scalar_type());
            const auto send = [&](const T& from, const Dims& shape) {
                const T host = for_upload(from, dst.scalar_type());
                return (
                    b.upload(host.data_ptr(), held, shape, place_for(dst, held, shape))
                );
            };
            const T from = src.expand_as(dst);
            const View lies = view_of(dst);  // a complex element is two, its last dim
            if (!fills(dst) || !channels_last(lies)) {
                settle(dst, send(from, lies.sizes));
                return;
            }
            // an image is laid as it stays: a row a pixel
            const Dims last = image_order(lies.sizes.size());
            const Dims shape = permuted(lies.sizes, last);
            const Tensor made = send(from.permute(sizes_of(last)), pixel_rows(shape));
            settle(dst, permuted(Input(made, View::whole(shape)), inverse(last)));
        }

        // Up to so many elements a view's whole tensor is read, with no move.
        constexpr int64_t kSmall = 1024;

        T to_host(const T& src) {
            const Input in = elements(src);
            T host;
            if (
                !(in.view == View::whole(in.base.shape)) &&
                in.base.shape.count() <= kSmall
            ) {
                const Dims& all = in.base.shape;
                host = at::empty(sizes_of(all), host_type(in.dtype()));
                bridge().download(in.base, host.data_ptr());
                host = (
                    host.as_strided(
                        sizes_of(in.view.sizes), sizes_of(in.view.strides), in.view.offset
                    )
                );
            } else {
                // In the order it lies in, turned on the host.
                const Dims order = order_of(in.view);
                const Input lying = permuted(in, order);
                host = at::empty(sizes_of(lying.shape()), host_type(in.dtype()));
                bridge().download(lying, host.data_ptr());
                host = host.permute(sizes_of(inverse(order)));
            }
            return (
                src.is_complex()
                    ? at::view_as_complex(host.contiguous())
                    : host.to(src.scalar_type())
            );
        }

        bool is_bytes(const T& t) {
            const Lies st = storage_of(t).lies();
            return (
                t.scalar_type() == at::kByte && st.dtype != at::kByte &&
                !(st.base && st.base.dtype() == DType::u8)
            );
        }

        T& copy_(T& self, const T& src, bool) {
            if (self.is_same(src) || self.numel() == 0) {
                TORCH_CHECK(
                    self.numel() || at::is_expandable_to(src.sizes(), self.sizes()),
                    "The size of tensor a ",
                    self.sizes(),
                    " must match the size of tensor b ",
                    src.sizes()
                );
                return self;
            }
            at::assert_no_internal_overlap(self);
            if (self.is_conj() || self.is_neg()) {
                T plain = self.is_conj() ? self.conj() : self._neg_view();
                plain.copy_(self.is_conj() ? src.conj() : src.neg());
                return self;
            }
            if (src.is_privateuseone() && (src.is_conj() || src.is_neg())) {
                const T plain = (
                    src.is_conj()
                        ? at::conj_physical(src.conj())
                        : at::neg(src._neg_view())
                );
                return self.copy_(plain);
            }
            if (!self.is_privateuseone()) {
                const T bytes = (
                    is_bytes(src)
                        ? host_bytes(src).narrow(0, src.storage_offset(), src.numel())
                        : T()
                );
                self.copy_(bytes.defined() ? bytes.view(src.sizes()) : to_host(src));
                return self;
            }
            if (!src.is_privateuseone()) {
                TORCH_CHECK(
                    src.is_cpu(),
                    "a copy from ",
                    src.device(),
                    " to tt goes through the CPU"
                );
                TtStorage& st = storage_of(self);
                if (
                    self.scalar_type() == at::kByte && covers(self) &&
                    (is_bytes(self) || (!st.base && st.dtype == at::kByte))
                ) {
                    // Raw bytes, e.g. of torch.load: typed at their first use.
                    st.base = Input{};
                    st.dtype = at::kByte;
                    st.pending = (
                        src.to(at::kByte).expand_as(self).contiguous().clone().flatten()
                    );
                    return self;
                }
                from_host(self, src);
                return self;
            }
            if (
                self.scalar_type() == at::kByte && src.scalar_type() == at::kByte &&
                covers(self) && covers(src) && self.numel() == src.numel() &&
                is_blank(self)
            ) {
                copy_storage(self, src);
                return self;
            }
            if (src.is_complex() && !self.is_complex()) {
                TORCH_WARN_ONCE(
                    "Casting complex values to real discards the imaginary part"
                );
                return self.copy_(at::view_as_real(src).select(-1, 0));
            }
            // x[i] += y ends by writing the view it changed onto itself
            if (self.scalar_type() == src.scalar_type() && self.is_set_to(src)) {
                return self;
            }
            if (is_blank(src)) {
                elements(src);
            }
            if (!src.is_complex() && !self.is_complex() && widened(self, src)) {
                return self;
            }
            if (!self.is_alias_of(src)) {
                overwritten(self);  // a constant, or an open sum, is blank from here on
            }
            if (
                is_blank(self) && fills(self) &&
                self.scalar_type() == src.scalar_type() && self.sizes() == src.sizes()
            ) {
                copy_whole(self, src);
                return self;
            }
            if (lies_as(self, src)) {  // it holds the source's memory until a write
                TtStorage& st = storage_of(self);
                st.base = Input{};
                st.shared.reset();
                copy_whole(self, src);
                return self;
            }
            if (self.scalar_type() == src.scalar_type()) {  // moved, not computed
                settle(self, elements(src.expand(self.sizes())));
                return self;
            }
            Map m(self);
            if (self.is_complex()) {
                const auto [re, im] = m.pair(src);
                m.to(self, re, im);
            } else {
                m.to(self, m(src));
            }
            m.run();
            return self;
        }

        // As torch has it, a new tensor and a copy into it: here so that both are one
        // call, which is kept.
        T to_copy(
            const T& self,
            std::optional<at::ScalarType> dtype,
            std::optional<at::Layout> layout,
            std::optional<at::Device> device,
            std::optional<bool> pin,
            bool non_blocking,
            std::optional<at::MemoryFormat> format
        ) {
            return (
                at::native::_to_copy(
                    self, dtype, layout, device, pin, non_blocking, format
                )
            );
        }

        T copy_from(const T& self, const T& dst, bool non_blocking) {
            T out = dst;
            return copy_(out, self, non_blocking);
        }

        T copy_from_and_resize(const T& self, const T& dst) {
            T out = dst;
            out.resize_(self.sizes());
            return copy_(out, self, false);
        }

        at::Scalar item(const T& self) {
            TORCH_CHECK(
                self.numel() == 1, "item() of a tensor with ", self.numel(), " elements"
            );
            return to_host(self).item();
        }

        // x.data = y between tt and the CPU, as module.to() and offloading assign it.
        bool may_become(const T& x, const T& from) {
            const auto dense = [](const T& t) {
                return (
                    t.layout() == at::kStrided && (t.is_cpu() || t.is_privateuseone())
                );
            };
            return dense(x) && dense(from);
        }

        // One queue in order: a tensor given back is reused only by later calls.
        void record_stream(T&, c10::Stream) {
        }

        // ---- views ----

        T& set_storage_(
            T& self,
            c10::Storage source,
            c10::SymInt offset,
            c10::SymIntArrayRef size,
            c10::SymIntArrayRef stride
        ) {
            TORCH_CHECK(
                source.device() == self.device(),
                "set_: the storage is on ",
                source.device()
            );
            const auto sizes = C10_AS_INTARRAYREF_SLOW(size);
            Dims steps = dims(sizes).strides();
            const auto strides = (
                stride.empty()
                    ? at::IntArrayRef(steps.begin(), steps.end())
                    : C10_AS_INTARRAYREF_SLOW(stride)
            );
            int64_t last = offset.expect_int();
            for (size_t i = 0; i < sizes.size(); ++i) {
                last += (sizes[i] - 1) * strides[i];
            }
            TORCH_CHECK(
                c10::multiply_integers(sizes) == 0 ||
                    (last + 1) * static_cast<int64_t>(self.element_size()) <=
                        static_cast<int64_t>(source.nbytes()),
                "set_: sizes ",
                sizes,
                " do not fit a storage of ",
                source.nbytes(),
                " bytes"
            );
            auto* impl = self.unsafeGetTensorImpl();
            impl->set_storage_keep_dtype(std::move(source));
            impl->set_sizes_and_strides(sizes, strides, offset.expect_int());
            return self;
        }

        T& set_whole_(T& self, c10::Storage source) {
            const auto count = (
                static_cast<int64_t>(source.nbytes() / self.element_size())
            );
            return set_storage_(self, std::move(source), 0, {count}, {});
        }

        T& set_empty_(T& self) {
            const T none = blank({0}, self.scalar_type());
            return set_storage_(self, none.storage(), 0, {0}, {});
        }

        // The gradient of unfold: windows summed back to where they came from.
        T unfold_backward(
            const T& grad, Ints sizes, int64_t dim, int64_t size, int64_t step
        ) {
            T out = at::zeros(sizes, grad.options());
            write_into(out.unfold(dim, size, step), WriteOp::add, elements(grad));
            return out;
        }

        T flip(const T& self, Ints flipped) {
            Input in = elements(self);
            for (int64_t d : flipped) {
                const int i = static_cast<int>(at::maybe_wrap_dim(d, self.dim()));
                if (self.dim() && self.size(i)) {
                    in.view.offset += (in.view.sizes[i] - 1) * in.view.strides[i];
                    in.view.strides[i] *= -1;
                }
            }
            return make(bridge().move(in), self.sizes(), self.scalar_type());
        }

        T repeat(const T& self, Ints repeats) {
            TORCH_CHECK(
                static_cast<int64_t>(repeats.size()) >= self.dim(),
                "Number of dimensions of repeat dims can not be smaller than number of "
                "dimensions of tensor"
            );
            // Each repeated dim: a new one before it, of stride 0.
            std::vector<int64_t> wide, sizes;
            T t = self;
            for (
                int64_t k = self.dim(); k < static_cast<int64_t>(repeats.size()); ++k
            ) {
                t = t.unsqueeze(0);
            }
            const auto own = t.sizes().vec();
            for (int64_t i = t.dim() - 1; i >= 0; --i) {
                TORCH_CHECK(
                    repeats[i] >= 0, "Trying to create tensor with negative dimension"
                );
                if (repeats[i] != 1 && own[i] != 1) {
                    t = t.unsqueeze(i);
                }
            }
            for (size_t i = 0; i < own.size(); ++i) {
                if (repeats[i] != 1 && own[i] != 1) {
                    wide.push_back(repeats[i]);
                    wide.push_back(own[i]);
                } else {
                    wide.push_back(own[i] == 1 ? repeats[i] : own[i]);
                }
                sizes.push_back(repeats[i] * own[i]);
            }
            const Input in = elements(t.expand(wide));
            Dims shape = dims(sizes);
            if (self.is_complex()) {
                shape.push_back(2);
            }
            return make(laid_as(shape, in), sizes, self.scalar_type());
        }

        T constant_pad(const T& self, Ints pad, const at::Scalar& value) {
            const auto type = self.scalar_type();
            const int64_t n = self.dim(), given = pad.size() / 2;
            // a value the type holds, and of the types that a storage holds as they are
            const bool kept = (
                type == at::kBFloat16 || type == at::kFloat || type == at::kBool ||
                (
                    type == at::kInt && value.isIntegral(true) &&
                    std::abs(value.toDouble()) <= INT32_MAX
                ) ||
                (
                    type == at::kByte && value.isIntegral(true) &&
                    value.toDouble() >= 0 && value.toDouble() <= 255
                )
            );
            if (kept && !value.isComplex() && pad.size() % 2 == 0 && given <= n &&
                std::all_of(
                    pad.begin(),
                    pad.end(),
                    [](int64_t p) {
                        return p >= 0;
                    }
                ) &&
                self.suggest_memory_format() == at::MemoryFormat::Contiguous) {
                std::vector<int64_t> before(n), sizes = self.sizes().vec();
                for (int64_t i = 0; i < given; ++i) {
                    before[n - 1 - i] = pad[2 * i];
                    sizes[n - 1 - i] += pad[2 * i] + pad[2 * i + 1];
                }
                const double v = type == at::kBool ? value.toBool() : value.toDouble();
                if (const Tensor out = (bridge().pad(
                    elements(self), dims(before), dims(sizes), v
                ))) {
                    return make(out, sizes, type);
                }
            }
            return at::compositeexplicitautograd::constant_pad_nd(self, pad, value);
        }

        T roll(const T& self, Ints shifts, Ints rolled) {
            if (rolled.empty()) {
                TORCH_CHECK(shifts.size() == 1, "shifts and dimensions must align");
                return self.flatten().roll(shifts[0], 0).view(self.sizes());
            }
            TORCH_CHECK(
                shifts.size() == rolled.size(), "shifts and dimensions must align"
            );
            T t = self;
            for (size_t k = 0; k < rolled.size(); ++k) {
                const int64_t n = t.size(rolled[k]);
                const int64_t s = n ? ((shifts[k] % n) + n) % n : 0;
                if (s) {
                    t = at::cat(
                        {t.narrow(rolled[k], n - s, s), t.narrow(rolled[k], 0, n - s)},
                        rolled[k]
                    );
                }
            }
            return t.is_same(self) ? self.clone() : t;
        }

        // The sizes of these joined along `dim`.
        std::vector<int64_t> joined_sizes(const std::vector<T>& tensors, int64_t dim) {
            if (tensors.empty()) {
                return {0};
            }
            for (size_t k = 0; k < tensors.size(); ++k) {
                TORCH_CHECK(
                    tensors[k].dim() > 0,
                    "zero-dimensional tensor (at position ",
                    k,
                    ") cannot be concatenated"
                );
            }
            std::vector<int64_t> sizes = tensors[0].sizes().vec();
            dim = at::maybe_wrap_dim(dim, tensors[0].dim());
            sizes[dim] = 0;
            for (const T& t : tensors) {
                sizes[dim] += t.size(dim);
            }
            return sizes;
        }

        T& cat_out(const at::ITensorListRef& tensors, int64_t dim, T& out) {
            std::vector<T> kept;
            std::vector<Input> parts;
            for (const T& t : tensors) {
                // torch skips the old empty tensors of one dim.
                if (!(t.dim() == 1 && t.numel() == 0)) {
                    kept.push_back(
                        t.scalar_type() == out.scalar_type()
                            ? t
                            : t.to(out.scalar_type())
                    );
                }
            }
            fit(out, joined_sizes(kept, dim));
            if (kept.empty() || out.numel() == 0) {
                return out;
            }
            for (const T& t : kept) {
                parts.push_back(elements(t));
            }
            dim = at::maybe_wrap_dim(dim, kept[0].dim());
            const Input all = bridge().concat(parts, static_cast<int>(dim));
            if (all.base.storage == storage_of(kept[0]).base.base.storage) {
                share(storage_of(kept[0]), storage_of(out));  // the pieces of a whole
            }
            settle(out, all);
            return out;
        }

        // The strides of torch's stack: it joins the tensors along `dim`, in the memory
        // format they have in common, and views the result in `sizes`.
        std::vector<int64_t> stacked_strides(
            at::TensorList tensors, int64_t dim, at::IntArrayRef sizes
        ) {
            auto format = tensors[0].suggest_memory_format();
            for (const T& t : tensors) {
                if (t.suggest_memory_format() != format) {
                    format = at::MemoryFormat::Contiguous;
                }
            }
            std::vector<int64_t> joined = tensors[0].sizes().vec();
            joined[dim] *= static_cast<int64_t>(tensors.size());
            const auto on = at::TensorOptions(at::kMeta).memory_format(format);
            return at::empty(joined, on).view(sizes).strides().vec();
        }

        // Not joined as torch does it: on several cards the first dim is mostly the one
        // they are split on.
        T stack(at::TensorList tensors, int64_t dim) {
            TORCH_CHECK(!tensors.empty(), "stack expects a non-empty TensorList");
            std::vector<T> parts;
            for (const T& t : tensors) {
                TORCH_CHECK(
                    t.sizes() == tensors[0].sizes(),
                    "stack expects each tensor to be equal size, but got ",
                    tensors[0].sizes(),
                    " and ",
                    t.sizes()
                );
                parts.push_back(t.unsqueeze(dim));
            }
            dim = at::maybe_wrap_dim(dim, parts[0].dim());
            if (dim == tensors[0].dim()) {
                return at::cat(parts, dim);
            }
            std::vector<int64_t> sizes = parts[0].sizes().vec();
            sizes[dim] = static_cast<int64_t>(tensors.size());
            T out = blank(sizes, at::native::result_type(tensors));
            out.unsafeGetTensorImpl()->set_sizes_and_strides(
                sizes, stacked_strides(tensors, dim, sizes)
            );
            return cat_out(parts, dim, out);
        }

        // ---- as the bridge's dtypes ----

        // Reads the bits as another dtype of the same size; the view of other sizes is
        // PyTorch's, over the storage.
        T view_dtype(const T& self, at::ScalarType dtype) {
            TORCH_CHECK_NOT_IMPLEMENTED(
                static_cast<int64_t>(c10::elementSize(dtype)) == self.element_size(),
                "tt: view(dtype) between dtypes of different sizes (",
                self.scalar_type(),
                " as ",
                dtype,
                ") is not supported"
            );
            T out = (
                at::detail::make_tensor<c10::TensorImpl>(
                    c10::Storage(self.storage()),
                    self.key_set(),
                    caffe2::TypeMeta::fromScalarType(dtype)
                )
            );
            out.unsafeGetTensorImpl()->set_sizes_and_strides(
                self.sizes(), self.strides(), self.storage_offset()
            );
            return out;
        }

    }  // namespace

    KNN_OPS(m) {
        op(m, "empty.memory_format", &empty);
        op(m, "empty_strided", &empty_strided);
        op(m, "resize_", &resize_);
        op(m, "fill_.Scalar", &fill_scalar_);
        op(m, "fill_.Tensor", &fill_tensor_);
        op(m, "zero_", &zero_);
        op(m, "arange.start_out", &arange_out);
        op(m, "range.out", &range_out);
        op(m, "linspace.out", &linspace_out);
        op(m, "logspace.out", &logspace_out);
        op(m, "_efficientzerotensor", &efficient_zeros);
        op(m, "eye.out", &eye_out);
        op(m, "eye.m_out", &eye_m_out);
        op(m, "tril_indices", &triangle<true>);
        op(m, "triu_indices", &triangle<false>);

        op(m, "copy_", &copy_);
        op(m, "_to_copy", &to_copy);
        op(m, "_copy_from", &copy_from);
        op(m, "_copy_from_and_resize", &copy_from_and_resize);
        op(m, "_local_scalar_dense", &item);

        op(m, "record_stream", &record_stream);
        op(m, "_has_compatible_shallow_copy_type", &may_become);

        m.impl("view", &at::native::view);
        m.impl("as_strided", &at::native::as_strided_tensorimpl);
        m.impl("_reshape_alias", &at::native::_reshape_alias);
        m.impl("unfold", &at::native::unfold);
        m.impl("view_as_real", &at::native::view_as_real);
        m.impl("view_as_complex", &at::native::view_as_complex);
        m.impl("is_set_to", &at::native::is_set_to);
        m.impl("set_.source_Tensor", &at::native::set_tensor_);
        m.impl("view.dtype", &view_dtype);
        m.impl("set_.source_Storage_storage_offset", &set_storage_);
        m.impl("set_.source_Storage", &set_whole_);
        m.impl("set_", &set_empty_);

        op(m, "unfold_backward", &unfold_backward);
        op(m, "flip", &flip);
        op(m, "repeat", &repeat);
        op(m, "constant_pad_nd", &constant_pad);
        op(m, "roll", &roll);
        op(m, "cat.out", &cat_out);
        op(m, "stack", &stack);
        op_out(m, "stack.out", &stack);
    }

}  // namespace knn::face
