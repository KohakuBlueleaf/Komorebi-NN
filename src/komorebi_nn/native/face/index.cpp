// Reading and writing at indices.
#include <ATen/ExpandUtils.h>
#include <ATen/native/IndexingUtils.h>

#include "bridge/recorder.hpp"
#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;

        int wrapped(const T& t, int64_t dim) {
            return static_cast<int>(at::maybe_wrap_dim(dim, t.dim()));
        }

        // `t` with one dim when it has none.
        T line(const T& t) {
            return t.dim() ? t : t.view({1});
        }

        // An index given in one dim, for a whole slice of `of` each.
        Input for_slices(const T& index, const T& of, int dim) {
            Input in(cast(line(index), DType::i32));
            const int64_t n = in.view.sizes[0], step = in.view.strides[0];
            in.view.sizes = Dims::filled(static_cast<int>(of.dim()), 1);
            in.view.strides = Dims::filled(static_cast<int>(of.dim()), 0);
            in.view.sizes[dim] = n;
            in.view.strides[dim] = step;
            return in;
        }

        // Complex tensors have their pairs as a last dim; an index gets one to fit.
        Input fitted(Input index, const T& of) {
            if (of.is_complex()) {
                index.view.sizes.push_back(1);
                index.view.strides.push_back(0);
            }
            return index;
        }

        Input taken(const T& self, int dim, const Input& index) {
            const auto type = self.scalar_type();
            const bool byte = type == at::kBool || type == at::kByte || type == at::kChar;
            if (byte && self.dim() > 1 && self.numel() > 65536) {
                // a byte is exact in bf16, whose tiles the look-up picks from
                const T wide = self.to(at::kBFloat16);
                const T got = make(
                    bridge().gather(elements(wide), dim, fitted(index, wide)),
                    at::kBFloat16
                );
                return input(got.to(type));
            }
            return bridge().gather(elements(self), dim, fitted(index, self));
        }

        // `t` over the index's sizes: gather and scatter use only that corner of it.
        T corner(const T& t, const T& index, int dim, bool all) {
            T part = t;
            for (int i = 0; i < t.dim(); ++i) {
                if (all || i != dim) {
                    TORCH_CHECK(
                        index.size(i) <= t.size(i),
                        "Expected index ",
                        index.sizes(),
                        " to be no larger than ",
                        t.sizes(),
                        " apart from dimension ",
                        dim
                    );
                    part = part.narrow(i, 0, index.size(i));
                }
            }
            return part;
        }

        // Runs `write` on a base of the sizes of `t`, and puts what it gives back into
        // t.
        template <class F>
        void onto(const T& t, F write) {
            const Input to = place_of(t);
            if (to.view == View::whole(to.base.shape)) {
                storage_of(t).base.base = write(to.base);  // its view stays
            } else {
                write_into(t, WriteOp::put, write(bridge().move(to)));
            }
        }

        // ---- reading ----

        T& gather_out(const T& self, int64_t dim, const T& index, bool, T& out) {
            const T from = line(self), at = line(index);
            const int d = wrapped(from, dim);
            fit(out, index.sizes());
            if (out.numel()) {
                settle(out, taken(corner(from, at, d, false), d, cast(at, DType::i32)));
            }
            return out;
        }

        T index_select(const T& self, int64_t dim, const T& index) {
            TORCH_CHECK_INDEX(
                index.dim() <= 1, "index_select(): Index is supposed to be a vector"
            );
            const T from = line(self);
            const int d = wrapped(from, dim);
            auto sizes = from.sizes().vec();
            sizes[d] = index.numel();
            const T out = (
                blank(
                    self.dim() ? at::IntArrayRef(sizes) : self.sizes(), self.scalar_type()
                )
            );
            if (out.numel()) {
                settle(out, taken(from, d, for_slices(index, from, d)));
            }
            return out;
        }

        // The position an index counts to, from the end where it is negative; one that
        // is outside the dim of size `n` stays as it is.
        Value from_end(const Value& i, int64_t n) {
            const auto size = static_cast<double>(n);
            return where((i < 0) & (i >= -size), i + size, i);
        }

        T take(const T& self, const T& index) {
            const T flat = self.reshape({-1});
            Map m(index.sizes());
            const Tensor at = (
                bridge().dense(m.held(DType::i32, from_end(m(index), flat.numel())))
            );
            Input in(at);
            in.view = View::whole({index.numel()});
            const T out = blank(index.sizes(), self.scalar_type());
            if (out.numel()) {
                settle(out, taken(flat, 0, in));
            }
            return out;
        }

        // Advanced indexing as one index into the indexed dims taken as one.
        struct Advanced {
            T self;                      // the indexed dims first
            Tensor index;                // flat positions, negative ones wrapped
            std::vector<int64_t> shape;  // of the indices together
            std::vector<int64_t> rest;   // of the dims not indexed
            int64_t span = 1;            // elements of the indexed dims
            int64_t before = 0;          // dims before the result's index dims

            // `indices` are expanded and long or int32; undefined ones are whole dims.
            Advanced(const T& t, const std::vector<T>& indices) {
                std::vector<int64_t> order, others;
                bool gap = false, adjacent = true;
                for (int64_t i = 0; i < t.dim(); ++i) {
                    const bool used = (
                        i < static_cast<int64_t>(indices.size()) && indices[i].defined()
                    );
                    (used ? order : others).push_back(i);
                    adjacent = adjacent && !(used && gap);
                    gap = gap || (!used && !order.empty());
                }
                before = adjacent ? order[0] : 0;
                shape = indices[order[0]].sizes().vec();
                Map m(shape);
                Value flat = m.i(0);
                for (size_t k = 0; k < order.size(); ++k) {
                    const int64_t n = t.size(order[k]);
                    Value at = from_end(m(indices[order[k]]), n);
                    if (order.size() > 1) {
                        // Out of range in one dim must not land inside the span.
                        at = (
                            where(
                                (at < 0) | (at >= static_cast<double>(n)),
                                static_cast<double>(kOutside - order[k]),
                                at
                            )
                        );
                    }
                    if (k) {  // the first that is outside stays
                        at = where(at < 0, at, flat * static_cast<double>(n) + at);
                        flat = where(flat < 0, flat, at);
                    } else {
                        flat = at;
                    }
                    span *= n;
                }
                index = bridge().dense(m.held(DType::i32, flat));
                for (int64_t i : others) {
                    rest.push_back(t.size(i));
                    order.push_back(i);
                }
                self = t.permute(order);
            }

            std::vector<int64_t> flat_sizes(int64_t first) const {
                std::vector<int64_t> s{first};
                s.insert(s.end(), rest.begin(), rest.end());
                return s;
            }

            Input slices() const {
                Input in(index);
                const auto n = static_cast<int>(rest.size()) + 1;
                in.view.sizes = Dims::filled(n, 1);
                in.view.strides = Dims::filled(n, 0);
                in.view.sizes[0] = index.count();
                in.view.strides[0] = 1;
                return in;
            }

            // The result's dims from [index dims, rest].
            T arranged(const T& t) const {
                std::vector<int64_t> order;
                const auto k = static_cast<int64_t>(shape.size());
                for (int64_t i = 0; i < before; ++i) {
                    order.push_back(k + i);
                }
                for (int64_t i = 0; i < k; ++i) {
                    order.push_back(i);
                }
                for (int64_t i = before; i < static_cast<int64_t>(rest.size()); ++i) {
                    order.push_back(k + i);
                }
                return t.permute(order);
            }

            std::vector<int64_t> stacked() const {
                std::vector<int64_t> s = shape;
                s.insert(s.end(), rest.begin(), rest.end());
                return s;
            }
        };

        // Bool masks as the positions they keep; indices expanded to one shape, on tt.
        std::vector<T> prepared(
            const T& self, const c10::List<std::optional<T>>& given_indices
        ) {
            std::vector<T> indices, used;
            for (const std::optional<T>& i : given_indices) {
                if (!given(i)) {
                    indices.emplace_back();
                    continue;
                }
                T t = i->device() == self.device() ? *i : i->to(self.device());
                if (t.scalar_type() == at::kBool || t.scalar_type() == at::kByte) {
                    for (int64_t d = 0; d < t.dim(); ++d) {
                        const auto at = static_cast<int64_t>(indices.size()) + d;
                        TORCH_CHECK_INDEX(
                            at < self.dim() && t.size(d) == self.size(at),
                            "The shape of the mask ",
                            t.sizes(),
                            " at index ",
                            d,
                            " does not match the shape of the indexed "
                            "tensor ",
                            self.sizes(),
                            " at index ",
                            at
                        );
                    }
                    const T places = at::nonzero(t);
                    for (int64_t d = 0; d < t.dim(); ++d) {
                        indices.push_back(places.select(1, d));
                    }
                } else {
                    TORCH_CHECK_INDEX(
                        c10::isIntegralType(t.scalar_type(), false),
                        "tensors used as indices must be long, int, byte or bool "
                        "tensors"
                    );
                    indices.push_back(t);
                }
            }
            TORCH_CHECK_INDEX(
                static_cast<int64_t>(indices.size()) <= self.dim(),
                "too many indices for tensor "
                "of dimension ",
                self.dim(),
                " (got ",
                indices.size(),
                ")"
            );
            std::vector<int64_t> shape;
            for (const T& t : indices) {
                if (t.defined()) {
                    shape = at::infer_size(shape, t.sizes());
                }
            }
            for (T& t : indices) {
                t = t.defined() ? t.expand(shape) : t;
            }
            return indices;
        }

        T index(const T& self, const c10::List<std::optional<T>>& given_indices) {
            const auto indices = prepared(self, given_indices);
            if (std::none_of(indices.begin(), indices.end(), [](const T& t) {
                return t.defined();
            })) {
                return self.clone();
            }
            const Advanced a(self, indices);
            const auto sizes = a.stacked();
            const T out = blank(sizes, self.scalar_type());
            if (out.numel()) {
                const T flat = a.self.reshape(a.flat_sizes(a.span));
                settle(out, taken(flat, 0, a.slices()));
            }
            const T turned = a.arranged(out);
            return turned.is_contiguous() ? turned : turned.contiguous();
        }

        // ---- writing ----

        void scatter_onto(
            const T& self, int dim, const Input& index, const T& source, ScatterOp op
        ) {
            const T from = (
                source.scalar_type() == self.scalar_type()
                    ? source
                    : source.to(self.dtype())
            );
            onto(self, [&](const Tensor& base) {
                return (
                    bridge().scatter(op, base, dim, fitted(index, self), elements(from))
                );
            });
        }

        T& index_put_(
            T& self,
            const c10::List<std::optional<T>>& given_indices,
            const T& values,
            bool add,
            bool
        ) {
            const auto indices = prepared(self, given_indices);
            TORCH_CHECK_INDEX(!indices.empty(), "at least one index must be provided");
            if (std::none_of(indices.begin(), indices.end(), [](const T& t) {
                return t.defined();
            })) {
                return add ? self.add_(values) : self.copy_(values);
            }
            const Advanced a(self, indices);
            // The values in the result's shape, turned to [index dims, rest].
            const auto stacked = a.stacked();
            const T shaped = (
                a.arranged(at::empty(stacked, at::TensorOptions().device(at::kMeta)))
            );
            T v = values.to(self.options()).expand(shaped.sizes());
            std::vector<int64_t> back;
            const auto k = static_cast<int64_t>(a.shape.size());
            for (int64_t i = 0; i < k; ++i) {
                back.push_back(a.before + i);
            }
            for (int64_t i = 0; i < static_cast<int64_t>(a.rest.size()); ++i) {
                back.push_back(i < a.before ? i : k + i);
            }
            v = v.permute(back).reshape(a.flat_sizes(a.index.count()));
            if (v.numel() == 0) {
                return self;
            }
            const auto op = add ? ScatterOp::add : ScatterOp::put;
            const auto wide = a.flat_sizes(a.span);
            const auto flat = (
                at::detail::computeStride(a.self.sizes(), a.self.strides(), wide)
            );
            if (flat) {
                scatter_onto(
                    a.self.as_strided(wide, *flat, self.storage_offset()),
                    0,
                    a.slices(),
                    v,
                    op
                );
            } else {
                const T copy = a.self.reshape(wide);
                scatter_onto(copy, 0, a.slices(), v, op);
                a.self.copy_(copy.view(a.self.sizes()));
            }
            return self;
        }

        // out = self, then written at `index` along `dim`.
        T& scattered(
            const T& self,
            int64_t dim,
            const T& index,
            const T& source,
            T& out,
            ScatterOp op
        ) {
            if (!out.is_same(self)) {
                fit(out, self.sizes());
                out.copy_(self);
            }
            if (index.numel() == 0) {
                return out;
            }
            const T to = line(out), at = line(index);
            const int d = wrapped(to, dim);
            const T part = corner(to, at, d, false);
            scatter_onto(
                part, d, cast(at, DType::i32), corner(line(source), at, d, true), op
            );
            return out;
        }

        T& scatter_src_out(
            const T& self, int64_t dim, const T& index, const T& src, T& out
        ) {
            return scattered(self, dim, index, src, out, ScatterOp::put);
        }

        T filled_like(const T& index, const T& self, const at::Scalar& value) {
            return at::full({}, value, self.options()).expand(index.sizes());
        }

        T& scatter_value_out(
            const T& self, int64_t dim, const T& index, const at::Scalar& value, T& out
        ) {
            return (
                scattered(
                    self, dim, index, filled_like(index, self, value), out, ScatterOp::put
                )
            );
        }

        ScatterOp named_op(std::string_view name) {
            if (name == "add" || name == "sum" || name == "mean") {
                return ScatterOp::add;
            }
            if (name == "multiply" || name == "prod") {
                return ScatterOp::mul;
            }
            TORCH_CHECK(
                name == "amax" || name == "amin",
                "reduce argument must be either sum, prod, mean, amax or amin, got ",
                name
            );
            return name == "amax" ? ScatterOp::max : ScatterOp::min;
        }

        T& scatter_reduce_name_out(
            const T& self,
            int64_t dim,
            const T& index,
            const T& src,
            std::string_view reduce,
            T& out
        ) {
            return scattered(self, dim, index, src, out, named_op(reduce));
        }

        T& scatter_value_reduce_out(
            const T& self,
            int64_t dim,
            const T& index,
            const at::Scalar& value,
            std::string_view reduce,
            T& out
        ) {
            return (
                scattered(
                    self, dim, index, filled_like(index, self, value), out, named_op(reduce)
                )
            );
        }

        T& scatter_add_out(
            const T& self, int64_t dim, const T& index, const T& src, T& out
        ) {
            return scattered(self, dim, index, src, out, ScatterOp::add);
        }

        // What an element starts from when it is not itself counted.
        at::Scalar neutral(std::string_view reduce, at::ScalarType dtype) {
            const bool whole = c10::isIntegralType(dtype, true);
            const double most = (
                dtype == at::kByte
                    ? 255
                    : dtype == at::kChar
                        ? 127
                        : dtype == at::kShort
                            ? 32767
                            : dtype == at::kBool
                                ? 1
                                : 2147483647
            );
            const double least = (
                dtype == at::kByte || dtype == at::kBool ? 0 : -most - 1
            );
            if (reduce == "prod") {
                return 1;
            }
            if (reduce == "amax") {
                return (
                    whole
                        ? at::Scalar(static_cast<int64_t>(least))
                        : at::Scalar(-INFINITY)
                );
            }
            if (reduce == "amin") {
                return (
                    whole
                        ? at::Scalar(static_cast<int64_t>(most))
                        : at::Scalar(INFINITY)
                );
            }
            return 0;
        }

        // The reduction of scatter_reduce and index_reduce, for an index of any form.
        void reduce_onto(
            const T& out,
            int dim,
            const Input& index,
            const T& source,
            std::string_view reduce,
            bool include_self
        ) {
            if (!include_self) {
                const T none = at::full(
                    {}, neutral(reduce, out.scalar_type()), out.options()
                );
                scatter_onto(
                    out, dim, index, none.expand(source.sizes()), ScatterOp::put
                );
            }
            scatter_onto(out, dim, index, source, named_op(reduce));
            if (reduce == "mean") {
                const T count = (
                    include_self
                        ? at::ones_like(out, at::kFloat)
                        : at::zeros_like(out, at::kFloat)
                );
                const T one = at::ones({}, count.options()).expand(source.sizes());
                scatter_onto(count, dim, index, one, ScatterOp::add);
                const T by = count.clamp_min(1);
                if (out.is_floating_point()) {
                    out.div_(by);
                } else {
                    out.div_(by.to(out.scalar_type()), "floor");
                }
            }
        }

        T& scatter_reduce_out(
            const T& self,
            int64_t dim,
            const T& index,
            const T& src,
            std::string_view reduce,
            bool include_self,
            T& out
        ) {
            if (!out.is_same(self)) {
                fit(out, self.sizes());
                out.copy_(self);
            }
            if (index.numel()) {
                const T to = line(out), at = line(index);
                const int d = wrapped(to, dim);
                reduce_onto(
                    corner(to, at, d, false),
                    d,
                    cast(at, DType::i32),
                    corner(line(src), at, d, true),
                    reduce,
                    include_self
                );
            }
            return out;
        }

        T& index_reduce_out(
            const T& self,
            int64_t dim,
            const T& index,
            const T& source,
            std::string_view reduce,
            bool include_self,
            T& out
        ) {
            if (!out.is_same(self)) {
                fit(out, self.sizes());
                out.copy_(self);
            }
            if (index.numel()) {
                const T to = line(out);
                const int d = wrapped(to, dim);
                reduce_onto(
                    to, d, for_slices(index, to, d), line(source), reduce, include_self
                );
            }
            return out;
        }

        T& index_write(
            const T& self,
            int64_t dim,
            const T& index,
            const T& source,
            T& out,
            ScatterOp op
        ) {
            if (!out.is_same(self)) {
                fit(out, self.sizes());
                out.copy_(self);
            }
            if (index.numel()) {
                const T to = line(out);
                const int d = wrapped(to, dim);
                auto sizes = to.sizes().vec();
                sizes[d] = index.numel();
                TORCH_CHECK_INDEX(
                    line(source).sizes() == at::IntArrayRef(sizes),
                    "the source ",
                    source.sizes(),
                    " does not fit ",
                    self.sizes(),
                    " at ",
                    index.numel(),
                    " indices along ",
                    d
                );
                scatter_onto(to, d, for_slices(index, to, d), line(source), op);
            }
            return out;
        }

        T& index_add_out(
            const T& self,
            int64_t dim,
            const T& index,
            const T& source,
            const at::Scalar& alpha,
            T& out
        ) {
            return (
                index_write(
                    self,
                    dim,
                    index,
                    alpha.equal(1) ? source : source.mul(alpha),
                    out,
                    ScatterOp::add
                )
            );
        }

        T& index_copy_out(
            const T& self, int64_t dim, const T& index, const T& source, T& out
        ) {
            return index_write(self, dim, index, source, out, ScatterOp::put);
        }

        T& index_fill_scalar_(
            T& self, int64_t dim, const T& index, const at::Scalar& value
        ) {
            if (index.numel()) {
                const T to = line(self);
                const int d = wrapped(to, dim);
                auto sizes = to.sizes().vec();
                sizes[d] = index.numel();
                const Input at = for_slices(index, to, d);
                Map m(sizes_of(at.shape()));
                const Value i = m(bridge().dense(at));
                const Input up = (
                    m.held(
                        DType::i32, where(i < 0, i + static_cast<double>(to.size(d)), i)
                    )
                );
                scatter_onto(
                    to,
                    d,
                    up,
                    at::full({}, value, self.options()).expand(sizes),
                    ScatterOp::put
                );
            }
            return self;
        }

        T& index_fill_tensor_(T& self, int64_t dim, const T& index, const T& value) {
            TORCH_CHECK(
                value.dim() == 0,
                "index_fill_ only supports a 0-dimensional value tensor"
            );
            return index_fill_scalar_(self, dim, index, value.item());
        }

        T& put_(T& self, const T& index, const T& source, bool accumulate) {
            c10::List<std::optional<T>> at;
            at.push_back(index.reshape({-1}));
            if (self.is_contiguous()) {
                T flat = self.view({-1});
                index_put_(flat, at, source.reshape({-1}), accumulate, false);
            } else {
                T flat = self.reshape({-1});
                index_put_(flat, at, source.reshape({-1}), accumulate, false);
                self.copy_(flat.view(self.sizes()));
            }
            return self;
        }

        // ---- by what is not zero ----

        T nonzero(const T& self) {
            if (self.dim() == 0) {
                const int64_t n = self.ne(0).item<bool>();
                return at::empty({n, 0}, self.options().dtype(at::kLong));
            }
            const T truth = self.is_complex() ? self.ne(0) : self;
            return make(bridge().nonzero(input(truth)), at::kLong);
        }

        T nonzero_static(const T& self, int64_t size, int64_t fill) {
            const T at = face::nonzero(self);
            const T out = at::full({size, self.dim()}, fill, at.options());
            const int64_t n = std::min(size, at.size(0));
            out.narrow(0, 0, n).copy_(at.narrow(0, 0, n));
            return out;
        }

        T masked_select(const T& self, const T& mask) {
            TORCH_CHECK(
                mask.scalar_type() == at::kBool,
                "masked_select: expected BoolTensor for mask"
            );
            const auto sizes = at::infer_size(self.sizes(), mask.sizes());
            const T at = face::nonzero(mask.expand(sizes).reshape({-1})).select(1, 0);
            return self.expand(sizes).reshape({-1}).index_select(0, at);
        }

        // The k-th kept element takes the k-th of the source.
        T& masked_scatter_(T& self, const T& mask, const T& source) {
            const T m = mask.expand(self.sizes());
            if (!source.numel() && !m.any().item<bool>()) {
                return self;  // what the gradient of a selection of nothing asks
            }
            const T at = at::cumsum(m.reshape({-1}), 0).view(self.sizes()) - 1;
            const T picked = (
                at::take(source, at.clamp(0, std::max<int64_t>(0, source.numel() - 1)))
            );
            TORCH_CHECK(
                at.numel() == 0 || at.max().item<int64_t>() < source.numel(),
                "masked_scatter_: expected self and source to have same dtypes and the "
                "source to "
                "have at least as many elements as the mask keeps"
            );
            return self.copy_(at::where(m, picked, self));
        }

        // ---- embeddings ----

        T embedding_dense_backward(
            const T& grad, const T& indices, int64_t rows, int64_t padding, bool by_freq
        ) {
            const int64_t wide = grad.size(-1);
            const T flat = indices.reshape({-1}).to(at::kInt);
            T g = grad.reshape({-1, wide});
            if (by_freq || padding >= 0) {
                T scale = at::ones(
                    {flat.numel()},
                    at::TensorOptions().dtype(at::kFloat).device(grad.device())
                );
                if (by_freq) {
                    const T count = at::zeros({rows}, scale.options())
                                        .index_add(0, flat, scale);
                    scale = count.index_select(0, flat).reciprocal();
                }
                if (padding >= 0) {
                    scale = scale.masked_fill(flat == padding, 0);
                }
                g = g * scale.unsqueeze(1).to(g.scalar_type());
            }
            const DType held = held_as(grad.scalar_type());
            return (
                make(
                    bridge().added_rows(
                        input(flat.unsqueeze(1)), input(g), rows, held, true
                    ),
                    grad.scalar_type()
                )
            );
        }

        T& embedding_renorm_(T& self, const T& indices, double most, double p) {
            const T at = std::get<0>(at::_unique(indices.reshape({-1})));
            const T rows = self.index_select(0, at);
            const T norm = rows.norm(p, {1}, true);
            const T scale = (
                at::where(norm > most, most / (norm + 1e-7), at::ones_like(norm))
            );
            return self.index_copy_(0, at, rows * scale);
        }

        struct Bags {
            T of;  // the bag of each index
            int64_t bags;
        };

        Bags bags_of(const T& indices, const T& offsets, bool include_last) {
            const int64_t n = offsets.numel() - (include_last ? 1 : 0);
            const auto whole = indices.options().dtype(at::kInt);
            T of = at::zeros({indices.numel() + 1}, whole);
            if (n > 1) {
                const T at = offsets.reshape({-1}).narrow(0, 1, n - 1).to(whole);
                of.index_add_(0, at, at::ones({n - 1}, whole));
            }
            of = of.cumsum(0).narrow(0, 0, indices.numel());
            return {of.to(at::kLong), n};
        }

        // How often each bag holds each row, or with what weight: [bags, rows]. Few
        // bags of many indices are then one product with the table, where a row an
        // index would be read and added. None: bags of few indices, or not bf16.
        T bag_counts(
            const T& table,
            const T& flat,
            const T& of,
            int64_t bags,
            int64_t rows,
            const OptTensor& per_sample,
            int64_t padding
        ) {
            if (
                table.scalar_type() != at::kBFloat16 || flat.numel() < 4096 ||
                bags * rows > 8 * flat.numel()
            ) {
                return {};
            }
            T one = (
                given(per_sample)
                    ? per_sample->reshape({-1}).to(at::kFloat)
                    : at::ones({flat.numel()}, table.options().dtype(at::kFloat))
            );
            if (padding >= 0) {
                one = one.masked_fill(flat == padding, 0);
            }
            // an index outside the table gets a place outside too, which is told
            const T row = flat.to(at::kInt);
            const T at = at::where(
                (row >= 0).logical_and(row < rows),
                of.to(at::kInt) * rows + row,
                bags * rows
            );
            return at::zeros({bags * rows}, one.options())
                .index_add(0, at, one)
                .view({bags, rows})
                .to(at::kBFloat16);
        }

        // counts x table, where what is not finite in a row of the table reaches the bags
        // that hold the row and no other: a product has 0 x inf in all of them.
        T bags_times(const T& counts, const T& table) {
            const T odd = table.isfinite().logical_not();
            const auto type = counts.scalar_type();
            const T sign = counts.sign(), held = sign.abs();
            // of each bag's: how many are not finite, and their signs' sum (NaN: 0)
            const T many = at::matmul(held, odd.to(type));
            const T signs = at::matmul(
                sign,
                ((table == INFINITY).to(type) - (table == -INFINITY).to(type))
            );
            const T sum = at::matmul(counts, table.masked_fill(odd, 0));
            const T some = many > 0;
            return sum.masked_fill(some, NAN)
                .masked_fill(some.logical_and(signs == many), INFINITY)
                .masked_fill(some.logical_and(signs == many.neg()), -INFINITY);
        }

        // sum, mean and max of the rows of each bag, by scatter.
        std::tuple<T, T, T, T> embedding_bag(
            const T& weight,
            const T& indices,
            const T& offsets,
            bool,
            int64_t mode,
            bool,
            const OptTensor& per_sample,
            bool include_last,
            int64_t padding
        ) {
            const Bags b = bags_of(indices, offsets, include_last);
            const T flat = indices.reshape({-1});
            const T counts = (
                mode == 2 ? T()
                          : bag_counts(
                                weight, flat, b.of, b.bags, weight.size(0), per_sample,
                                padding
                            )
            );
            // Summed in float32 and rounded once.
            T rows;
            if (!counts.defined()) {
                rows = weight.index_select(0, flat).to(at::kFloat);
            }
            T one = at::ones(
                {flat.numel()},
                at::TensorOptions().dtype(at::kLong).device(weight.device())
            );
            if (given(per_sample) && !counts.defined()) {
                rows = rows * per_sample->reshape({-1, 1});
            }
            if (padding >= 0) {
                const T pad = flat == padding;
                one = one.masked_fill(pad, 0);
                if (rows.defined()) {
                    rows = rows.masked_fill(pad.unsqueeze(1), mode == 2 ? -INFINITY : 0.0);
                }
            }
            const T size = at::zeros({b.bags}, one.options()).index_add(0, b.of, one);
            T out = (
                counts.defined()
                    ? bags_times(counts, weight)
                    : at::zeros({b.bags, weight.size(1)}, rows.options())
            );
            T places = at::empty({0}, one.options());
            if (mode == 2) {
                out = at::index_reduce(out, 0, b.of, rows, "amax", false);
                out = out.masked_fill((size == 0).unsqueeze(1), 0);
                // For the gradient: the index that gave each maximum, the first of
                // equals.
                const T hit = rows == out.index_select(0, b.of);
                const T at = (
                    at::where(hit, flat.unsqueeze(1).to(at::kLong), 2147483647)
                );
                places = at::full(out.sizes(), 2147483647, one.options());
                places = at::index_reduce(places, 0, b.of, at, "amin", true);
                places = places.masked_fill(places == 2147483647, 0);
            } else {
                if (!counts.defined()) {
                    out.index_add_(0, b.of, rows);
                }
                if (mode == 1) {
                    out = out / size.clamp_min(1).unsqueeze(1);
                }
            }
            return {out.to(weight.scalar_type()), b.of, size, places};
        }

        T embedding_bag_dense_backward(
            const T& grad,
            const T& indices,
            const T& of,
            const T& size,
            const T& places,
            int64_t rows,
            bool by_freq,
            int64_t mode,
            const OptTensor& per_sample,
            int64_t padding
        ) {
            if (mode == 2) {
                const T kept = grad.masked_fill((size == 0).unsqueeze(1), 0);
                return at::zeros({rows, grad.size(1)}, grad.options())
                    .scatter_add(0, places, kept);
            }
            T g = (
                mode == 1
                    ? grad / size.clamp_min(1).unsqueeze(1).to(grad.scalar_type())
                    : grad
            );
            if (!by_freq) {
                const T counts = bag_counts(
                    g, indices.reshape({-1}), of, g.size(0), rows, per_sample, padding
                );
                if (counts.defined()) {
                    return bags_times(counts.t(), g);
                }
            }
            g = g.index_select(0, of);
            if (given(per_sample)) {
                g = g * per_sample->reshape({-1, 1});
            }
            return face::embedding_dense_backward(g, indices, rows, padding, by_freq);
        }

        T embedding_bag_backward(
            const T& grad,
            const T& indices,
            const T&,
            const T& of,
            const T& size,
            const T& places,
            int64_t rows,
            bool by_freq,
            int64_t mode,
            bool sparse,
            const OptTensor& per_sample,
            int64_t padding
        ) {
            if (sparse) {
                unsupported("the sparse gradient of an embedding (sparse=True)");
            }
            return (
                embedding_bag_dense_backward(
                    grad,
                    indices,
                    of,
                    size,
                    places,
                    rows,
                    by_freq,
                    mode,
                    per_sample,
                    padding
                )
            );
        }

        T embedding_bag_per_sample_backward(
            const T& grad,
            const T& weight,
            const T& indices,
            const T&,
            const T& of,
            int64_t,
            int64_t padding
        ) {
            const T flat = indices.reshape({-1});
            const T g = (
                (grad.index_select(0, of) * weight.index_select(0, flat)).sum(1)
            );
            return padding >= 0 ? g.masked_fill(flat == padding, 0) : g;
        }

        // ---- searching ----

        // The same for many elements of one sorted line: sorted together, each
        // element's count is how many of the line's own go before it.
        T search_together(const T& sorted, const T& flat, bool right) {
            const int64_t n = sorted.numel(), m = flat.numel();
            const int64_t first = right ? 0 : m;  // where the line's begin
            const T all = right ? at::cat({sorted, flat}) : at::cat({flat, sorted});
            const T order = (
                std::get<1>(at::sort(all, std::optional<bool>(true), 0, false))
            );
            const T own = right ? order < n : order >= first;
            const T count = at::cumsum(own, 0);
            T found = at::empty_like(count);
            found.index_copy_(0, order, count);
            return found.narrow(0, right ? n : 0, m).to(at::kInt);
        }

        // How many of the sorted values are below (right: not above) each element, by
        // halving: one read a step.
        T search(const T& sorted, const T& self, bool out_int32, bool right) {
            const int64_t n = sorted.size(-1);
            const bool shared = sorted.dim() == 1;
            const auto type = out_int32 ? at::kInt : at::kLong;
            const T wide = shared ? self.reshape({-1}) : self;
            if (
                shared && n >= 64 && wide.numel() >= 65536 &&
                sorted.scalar_type() == self.scalar_type() && !self.is_complex()
            ) {
                return search_together(sorted, wide, right).reshape(self.sizes()).to(type);
            }
            T low = at::zeros(wide.sizes(), self.options().dtype(at::kInt));
            if (self.numel() && n) {
                int64_t step = 1;
                while (step < n) {
                    step *= 2;
                }
                for (; step; step /= 2) {
                    const T at = (low + (step - 1)).clamp_max(n - 1);
                    const T v = sorted.gather(-1, at);
                    const T pass = (
                        (right ? v <= wide : v < wide).logical_and(low + step <= n)
                    );
                    low = at::where(pass, low + step, low);
                }
            }
            return low.reshape(self.sizes()).to(type);
        }

        T searchsorted(
            const T& sorted,
            const T& self,
            bool out_int32,
            bool right,
            std::optional<std::string_view> side,
            const OptTensor& sorter
        ) {
            const T s = given(sorter) ? sorted.gather(-1, *sorter) : sorted;
            return search(s, self, out_int32, side ? *side == "right" : right);
        }

        // A number to search for: among integers a fraction is where the next one is.
        T sought(const at::Scalar& v, const T& sorted, bool right) {
            if (!v.isFloatingPoint() || sorted.is_floating_point()) {
                return at::full({}, v, sorted.options());
            }
            const double whole = (
                right ? std::floor(v.toDouble()) : std::ceil(v.toDouble())
            );
            const auto type = sorted.options().dtype(at::kInt);
            return at::full({}, std::clamp(whole, -2147483648.0, 2147483647.0), type);
        }

        T searchsorted_scalar(
            const T& sorted,
            const at::Scalar& self,
            bool out_int32,
            bool right,
            std::optional<std::string_view> side,
            const OptTensor& sorter
        ) {
            const bool above = side ? *side == "right" : right;
            return (
                face::searchsorted(
                    sorted, sought(self, sorted, above), out_int32, right, side, sorter
                )
            );
        }

        T bucketize(const T& self, const T& boundaries, bool out_int32, bool right) {
            return search(boundaries, self, out_int32, right);
        }

        T bucketize_scalar(
            const at::Scalar& self, const T& boundaries, bool out_int32, bool right
        ) {
            return (
                search(boundaries, sought(self, boundaries, right), out_int32, right)
            );
        }

        T bincount(const T& self, const OptTensor& weights, int64_t least) {
            TORCH_CHECK(
                self.dim() == 1,
                "bincount only supports 1-d non-negative integral inputs."
            );
            int64_t n = least;
            if (self.numel()) {
                TORCH_CHECK(
                    self.min().item<int64_t>() >= 0,
                    "bincount only supports 1-d non-negative integral inputs."
                );
                n = std::max(n, self.max().item<int64_t>() + 1);
            }
            const auto type = (
                !given(weights)
                    ? at::kLong
                    : weights->scalar_type() == at::kFloat
                        ? at::kFloat
                        : at::kDouble
            );
            const auto options = self.options().dtype(type);
            const T w = (
                given(weights) ? weights->to(type) : at::ones(self.sizes(), options)
            );
            return at::zeros({n}, options).index_add(0, self.to(at::kInt), w);
        }

        T histc(
            const T& self, int64_t bins, const at::Scalar& low, const at::Scalar& high
        ) {
            TORCH_CHECK(bins > 0, "bins must be > 0");
            double a = low.toDouble(), b = high.toDouble();
            if (a == b && self.numel()) {
                a = self.min().item<double>();
                b = self.max().item<double>();
            }
            if (a == b) {
                a -= 1;
                b += 1;
            }
            Map m(self.sizes());
            const Value x = m.f(self);
            const Value in = (x >= a) & (x <= b);
            const Value bin = (
                min(
                    to_i((x - a) * (static_cast<double>(bins) / (b - a))),
                    static_cast<double>(bins - 1)
                )
            );
            const T at = m.make(at::kInt, where(in, bin, 0));
            const T one = m.make(at::kFloat, to_f(in));
            m.run();
            return at::zeros({bins}, one.options())
                .index_add(0, at.reshape({-1}), one.reshape({-1}))
                .to(self.scalar_type());
        }

        // ---- distinct values ----

        std::tuple<T, T, T> consecutive(
            const T& self, bool inverse, bool counts, std::optional<int64_t> dim
        ) {
            const T t = dim ? self.transpose(0, *dim) : self.reshape({-1});
            const int64_t n = t.size(0);
            const auto options = self.options().dtype(at::kLong);
            if (n == 0) {
                return {self.clone(), at::empty({0}, options), at::empty({0}, options)};
            }
            T fresh = at::ones({n}, self.options().dtype(at::kBool));
            if (n > 1) {
                T differs = t.narrow(0, 1, n - 1) != t.narrow(0, 0, n - 1);
                differs = differs.dim() > 1 ? differs.reshape({n - 1, -1}).any(1)
                                            : differs;
                fresh = at::cat({fresh.narrow(0, 0, 1), differs});
            }
            const T starts = face::nonzero(fresh).select(1, 0);
            const T kept = t.index_select(0, starts);
            T back = at::empty({0}, options), count = at::empty({0}, options);
            if (inverse) {
                back = at::cumsum(fresh, 0) - 1;
                back = dim ? back : back.reshape(self.sizes());
            }
            if (counts) {
                const T ends = at::cat({
                    starts.narrow(0, 1, starts.numel() - 1),
                    at::full({1}, n, options)
                });
                count = ends - starts;
            }
            return {dim ? kept.transpose(0, *dim).contiguous() : kept, back, count};
        }

        std::tuple<T, T, T> unique_consecutive(
            const T& self, bool inverse, bool counts, std::optional<int64_t> dim
        ) {
            return consecutive(self, inverse, counts, dim);
        }

        std::tuple<T, T, T> unique2(const T& self, bool, bool inverse, bool counts) {
            const auto [sorted, order] = at::sort(self.reshape({-1}));
            auto [kept, back, count] = (
                consecutive(sorted, inverse, counts, std::nullopt)
            );
            if (inverse && back.numel()) {
                back = (
                    at::empty_like(back)
                        .index_copy_(0, order, back)
                        .reshape(self.sizes())
                );
            }
            return {kept, back, count};
        }

        std::tuple<T, T> unique(const T& self, bool sorted, bool inverse) {
            const auto [kept, back, count] = unique2(self, sorted, inverse, false);
            return {kept, back};
        }

        std::tuple<T, T, T> unique_dim_consecutive(
            const T& self, int64_t dim, bool inverse, bool counts
        ) {
            return (
                consecutive(self, inverse, counts, at::maybe_wrap_dim(dim, self.dim()))
            );
        }

        // Rows in lexical order by sorting on each column, the last first.
        std::tuple<T, T, T> unique_dim(
            const T& self, int64_t dim, bool, bool inverse, bool counts
        ) {
            dim = at::maybe_wrap_dim(dim, self.dim());
            const int64_t n = self.size(dim);
            const T rows = self.movedim(dim, 0).reshape({n, n ? self.numel() / n : 0});
            T order = at::arange(rows.size(0), self.options().dtype(at::kLong));
            for (int64_t c = rows.size(1) - 1; c >= 0; --c) {
                const T column = rows.select(1, c).index_select(0, order);
                order = (
                    order.index_select(
                        0,
                        std::get<1>(at::sort(column, std::optional<bool>(true), 0, false))
                    )
                );
            }
            auto [kept, back, count] = (
                consecutive(self.index_select(dim, order), inverse, counts, dim)
            );
            if (inverse && back.numel()) {
                back = at::empty_like(back).index_copy_(0, order, back);
            }
            return {kept, back, count};
        }

        // Each index as often as its count.
        T repeat_interleave(const T& repeats, std::optional<int64_t> size) {
            TORCH_CHECK(
                repeats.dim() == 1, "repeat_interleave only accept 1D vector as repeat"
            );
            const T ends = at::cumsum(repeats, 0);
            const int64_t n = (
                size ? *size : repeats.numel() ? ends[-1].item<int64_t>() : 0
            );
            const T at = at::arange(n, repeats.options().dtype(at::kInt));
            return (
                search(ends.to(at::kInt), at, repeats.scalar_type() == at::kInt, true)
            );
        }

        T& isin_out(const T& elements, const T& tests, bool, bool invert, T& out) {
            fit(out, elements.sizes());
            if (tests.numel() == 0) {
                return out.fill_(invert);
            }
            const auto common = at::result_type(elements, tests);
            constexpr int64_t kFew = 128;  // tests: each held against every element
            if (
                tests.numel() <= kFew &&
                elements.numel() <= (int64_t(1) << 28) / tests.numel()
            ) {
                const T one = tests.reshape({-1, 1}).to(common);
                const T hit = (one == elements.reshape({1, -1}).to(common)).any(0);
                const T found = hit.view(elements.sizes());
                return out.copy_(invert ? found.logical_not() : found);
            }
            const T sorted = std::get<0>(at::sort(tests.reshape({-1}).to(common)));
            const T e = elements.to(common);
            const T at = search(sorted, e, true, false).clamp_max(sorted.numel() - 1);
            const T hit = at::take(sorted, at) == e;
            return out.copy_(invert ? hit.logical_not() : hit);
        }

        T& isin_scalar_out(
            const T& elements, const at::Scalar& test, bool, bool invert, T& out
        ) {
            return (
                invert
                    ? at::ne_out(out, elements, test)
                    : at::eq_out(out, elements, test)
            );
        }

        T& isin_of_scalar_out(
            const at::Scalar& element, const T& tests, bool unique, bool invert, T& out
        ) {
            return isin_out(
                at::full({}, element, tests.options()), tests, unique, invert, out
            );
        }

        void assert_async(const T& right, std::string_view message) {
            asserted(right, message, at::kFloat);
        }

    }  // namespace

    at::Tensor asserted(
        const at::Tensor& right, std::string_view message, at::ScalarType type
    ) {
        const std::string text = "_assert_async(\"" + std::string(message) + "\")";
        const naming::Scope scope(lasting(text));
        const T zero = at::zeros({1}, right.options().dtype(type));
        Map m({1});
        const T wrong = m.result(at::kInt, m(right.reshape({1})) == 0);
        return make(bridge().gather(input(zero), 0, input(wrong)), type).reshape({});
    }

    KNN_OPS(m) {
        op(m, "gather.out", &gather_out);
        op(m, "_assert_async.msg", &assert_async);
        op(m, "index_select", &index_select);
        op_out(m, "index_select.out", &index_select);
        op(m, "take", &take);
        op_out(m, "take.out", &take);
        op(m, "index.Tensor", &index);
        op_out(m, "index.Tensor_out", &index);
        op(m, "_index_put_impl_", &index_put_);
        op(m, "scatter.src_out", &scatter_src_out);
        op(m, "scatter.value_out", &scatter_value_out);
        op(m, "scatter.reduce_out", &scatter_reduce_name_out);
        op(m, "scatter.value_reduce_out", &scatter_value_reduce_out);
        op(m, "scatter_add.out", &scatter_add_out);
        op(m, "scatter_reduce.two_out", &scatter_reduce_out);
        op(m, "index_reduce.out", &index_reduce_out);
        op(m, "index_add.out", &index_add_out);
        op(m, "index_copy.out", &index_copy_out);
        op(m, "index_fill_.int_Scalar", &index_fill_scalar_);
        op(m, "index_fill_.int_Tensor", &index_fill_tensor_);
        op(m, "put_", &put_);
        op(m, "nonzero", &nonzero);
        op_out(m, "nonzero.out", &nonzero);
        op(m, "nonzero_static", &nonzero_static);
        op_out(m, "nonzero_static.out", &nonzero_static);
        op(m, "masked_select", &masked_select);
        op_out(m, "masked_select.out", &masked_select);
        op(m, "masked_scatter_", &masked_scatter_);
        op(m, "embedding_dense_backward", &embedding_dense_backward);
        op(m, "embedding_renorm_", &embedding_renorm_);
        op(m, "_embedding_bag", &embedding_bag);
        op(m, "_embedding_bag_forward_only", &embedding_bag);
        op(m, "_embedding_bag_backward", &embedding_bag_backward);
        op(m, "_embedding_bag_dense_backward", &embedding_bag_dense_backward);
        op(
            m,
            "_embedding_bag_per_sample_weights_backward",
            &embedding_bag_per_sample_backward
        );
        op(m, "searchsorted.Tensor", &searchsorted);
        op(m, "searchsorted.Scalar", &searchsorted_scalar);
        op_out(m, "searchsorted.Tensor_out", &searchsorted);
        op_out(m, "searchsorted.Scalar_out", &searchsorted_scalar);
        op(m, "bucketize.Tensor", &bucketize);
        op_out(m, "bucketize.Tensor_out", &bucketize);
        op(m, "bucketize.Scalar", &bucketize_scalar);
        op(m, "bincount", &bincount);
        op(m, "histc", &histc);
        op_out(m, "histc.out", &histc);
        op(m, "unique_consecutive", &unique_consecutive);
        op(m, "_unique2", &unique2);
        op(m, "_unique", &unique);
        op(m, "unique_dim", &unique_dim);
        op(m, "unique_dim_consecutive", &unique_dim_consecutive);
        op(m, "repeat_interleave.Tensor", &repeat_interleave);
        op(m, "isin.Tensor_Tensor_out", &isin_out);
        op(m, "isin.Tensor_Scalar_out", &isin_scalar_out);
        op(m, "isin.Scalar_Tensor_out", &isin_of_scalar_out);
    }

}  // namespace knn::face
