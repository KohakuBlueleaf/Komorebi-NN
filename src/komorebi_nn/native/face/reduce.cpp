// Reductions, running reductions and order.
#include <ATen/ExpandUtils.h>
#include <ATen/WrapDimUtilsMulti.h>

#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;
        using Type = at::ScalarType;

        std::vector<int64_t> left(const T& self, uint32_t dims, bool keep) {
            std::vector<int64_t> sizes;
            for (int64_t i = 0; i < self.dim(); ++i) {
                if (!(dims >> i & 1)) {
                    sizes.push_back(self.size(i));
                } else if (keep) {
                    sizes.push_back(1);
                }
            }
            return sizes;
        }

        T& truth_out(const T& self, uint32_t dims, bool keep, T& out, bool any);

        // `self` reduced into `out`, computed in `as`.
        void into(
            ReduceOp op,
            const T& self,
            uint32_t dims,
            bool keep,
            const T& out,
            double correction = 1
        ) {
            const bool adds = op == ReduceOp::sum || op == ReduceOp::prod;
            if (adds && out.scalar_type() == at::kBool) {  // as torch: of truths
                T truth = out;
                truth_out(self, dims, keep, truth, op == ReduceOp::sum);
                return;
            }
            fit(out, left(self, dims, keep));
            const DType held = held_as(out.scalar_type());
            const bool float_in = is_float(held_as(self.scalar_type()));
            // as torch: whole numbers are made of the elements, not of their sum
            const bool cut = adds && float_in && !is_float(held);
            const T from = cut ? self.to(out.scalar_type()) : self;
            Input in = input(from);
            if (
                is_float(held) && !float_in && op != ReduceOp::argmax &&
                op != ReduceOp::argmin
            ) {
                in = Input(cast(self, DType::fp32));
            }
            settle(out, bridge().reduce(op, in, dims, keep, held, correction, true));
        }

        T reduced(
            ReduceOp op,
            const T& self,
            uint32_t dims,
            bool keep,
            Type dtype,
            double correction = 1
        ) {
            const T out = blank(left(self, dims, keep), dtype);
            into(op, self, dims, keep, out, correction);
            return out;
        }

        Type sum_type(const T& self, std::optional<Type> dtype) {
            return (
                dtype
                    ? *dtype
                    : c10::isIntegralType(self.scalar_type(), true)
                        ? at::kLong
                        : self.scalar_type()
            );
        }

        T& sum_out(const T& self, OptInts dim, bool keep, std::optional<Type>, T& out) {
            const uint32_t dims = dim_bits(dim, self.dim());
            if (self.is_complex()) {
                fit(out, left(self, dims, keep));
                const T pairs = at::view_as_real(self);
                settle(
                    out,
                    bridge().reduce(
                        ReduceOp::sum, input(pairs), dims, keep, DType::fp32
                    )
                );
                return out;
            }
            into(ReduceOp::sum, self, dims, keep, out);
            return out;
        }

        T& mean_out(
            const T& self, OptInts dim, bool keep, std::optional<Type> dtype, T& out
        ) {
            const uint32_t dims = dim_bits(dim, self.dim());
            fit(out, left(self, dims, keep), dtype.value_or(self.scalar_type()));
            into(ReduceOp::mean, self, dims, keep, out);
            return out;
        }

        T nansum(const T& self, OptInts dim, bool keep, std::optional<Type> dtype) {
            const auto type = sum_type(self, dtype);
            if (!self.is_floating_point()) {
                return at::sum(self, dim, keep, type);
            }
            Map m(self.sizes());
            const Value x = m(self);
            return (
                at::sum(
                    m.result(self.scalar_type(), where(x != x, 0, x)), dim, keep, type
                )
            );
        }

        T& nansum_out(
            const T& self, OptInts dim, bool keep, std::optional<Type> dtype, T& out
        ) {
            const T r = (
                face::nansum(self, dim, keep, dtype ? *dtype : out.scalar_type())
            );
            // of integers it is torch's sum, which takes any result, as of nothing
            const bool whole = (
                c10::isIntegralType(self.scalar_type(), true) || self.numel() == 0
            );
            fit(out, r.sizes(), whole ? out.scalar_type() : sum_type(self, dtype));
            return out.copy_(r);
        }

        T prod(const T& self, std::optional<Type> dtype) {
            return reduced(
                ReduceOp::prod,
                self,
                dim_bits({}, self.dim()),
                false,
                sum_type(self, dtype)
            );
        }

        T& prod_out(
            const T& self, int64_t dim, bool keep, std::optional<Type>, T& out
        ) {
            into(ReduceOp::prod, self, dim_bits({{dim}}, self.dim()), keep, out);
            return out;
        }

        // Of the truth of each element: any is their maximum, all their minimum.
        T& truth_out(const T& given, uint32_t dims, bool keep, T& out, bool any) {
            // torch asks for the truth of uint8 elements for a uint8 result
            const T self = out.scalar_type() == at::kByte ? given.to(at::kByte) : given;
            fit(out, left(self, dims, keep));
            if (out.numel() == 0) {
                return out;
            }
            if (self.numel() == 0) {
                return out.fill_(!any);
            }
            Input truth;
            if (self.scalar_type() == at::kBool) {
                truth = input(self);
            } else {
                Map m(self.sizes());
                truth = m.held(DType::u8, m(self) != 0);
            }
            const Input r = (
                bridge().reduce(
                    any ? ReduceOp::max : ReduceOp::min, truth, dims, keep, DType::u8
                )
            );
            settle(out, r);
            return out;
        }

        T& any_all_out(const T& self, T& out) {
            return truth_out(self, dim_bits({}, self.dim()), false, out, true);
        }

        T& all_all_out(const T& self, T& out) {
            return truth_out(self, dim_bits({}, self.dim()), false, out, false);
        }

        T& any_out(const T& self, int64_t dim, bool keep, T& out) {
            return truth_out(self, dim_bits({{dim}}, self.dim()), keep, out, true);
        }

        T& all_out(const T& self, int64_t dim, bool keep, T& out) {
            return truth_out(self, dim_bits({{dim}}, self.dim()), keep, out, false);
        }

        T& any_dims_out(const T& self, OptInts dim, bool keep, T& out) {
            return truth_out(self, dim_bits(dim, self.dim()), keep, out, true);
        }

        T& all_dims_out(const T& self, OptInts dim, bool keep, T& out) {
            return truth_out(self, dim_bits(dim, self.dim()), keep, out, false);
        }

        T count_nonzero(const T& self, Ints dim) {
            return at::sum(self.ne(0), dim);
        }

        // ---- extremes ----

        void not_empty(const T& self, uint32_t dims, const char* what) {
            for (int64_t i = 0; i < self.dim(); ++i) {
                TORCH_CHECK_INDEX(
                    !(dims >> i & 1) || self.size(i) != 0,
                    what,
                    ": Expected reduction dim ",
                    i,
                    " to have non-zero size."
                );
            }
        }

        T& amax_out(const T& self, Ints dim, bool keep, T& out) {
            const uint32_t dims = dim_bits(dim, self.dim());
            not_empty(self, dims, "amax()");
            into(ReduceOp::max, self, dims, keep, out);
            return out;
        }

        T& amin_out(const T& self, Ints dim, bool keep, T& out) {
            const uint32_t dims = dim_bits(dim, self.dim());
            not_empty(self, dims, "amin()");
            into(ReduceOp::min, self, dims, keep, out);
            return out;
        }

        T whole_extreme(const T& self, bool larger) {
            TORCH_CHECK(
                self.numel() > 0,
                larger ? "max" : "min",
                "(): Expected reduction dim to be specified for input.numel() == 0. "
                "Specify "
                "the reduction dim with the 'dim' argument."
            );
            return reduced(
                larger ? ReduceOp::max : ReduceOp::min,
                self,
                dim_bits({}, self.dim()),
                false,
                self.scalar_type()
            );
        }

        T max_whole(const T& self) {
            return whole_extreme(self, true);
        }

        T min_whole(const T& self) {
            return whole_extreme(self, false);
        }

        T& arg_out(
            const T& self, std::optional<int64_t> dim, bool keep, T& out, bool larger
        ) {
            const uint32_t dims = dim ? dim_bits({{*dim}}, self.dim())
                                      : dim_bits({}, self.dim());
            not_empty(self, dims, larger ? "argmax()" : "argmin()");
            into(larger ? ReduceOp::argmax : ReduceOp::argmin, self, dims, keep, out);
            return out;
        }

        T& argmax_out(const T& self, std::optional<int64_t> dim, bool keep, T& out) {
            return arg_out(self, dim, keep, out, true);
        }

        T& argmin_out(const T& self, std::optional<int64_t> dim, bool keep, T& out) {
            return arg_out(self, dim, keep, out, false);
        }

        std::tuple<T&, T&> extreme_out(
            const T& self, int64_t dim, bool keep, T& values, T& indices, bool larger
        ) {
            const uint32_t dims = dim_bits({{dim}}, self.dim());
            not_empty(self, dims, larger ? "max()" : "min()");
            into(
                larger ? ReduceOp::argmax : ReduceOp::argmin, self, dims, keep, indices
            );
            into(larger ? ReduceOp::max : ReduceOp::min, self, dims, keep, values);
            return {values, indices};
        }

        std::tuple<T&, T&> max_dim_out(
            const T& self, int64_t dim, bool keep, T& v, T& i
        ) {
            return extreme_out(self, dim, keep, v, i, true);
        }

        std::tuple<T&, T&> min_dim_out(
            const T& self, int64_t dim, bool keep, T& v, T& i
        ) {
            return extreme_out(self, dim, keep, v, i, false);
        }

        std::tuple<T&, T&> aminmax_out(
            const T& self, std::optional<int64_t> dim, bool keep, T& low, T& high
        ) {
            const uint32_t dims = dim ? dim_bits({{*dim}}, self.dim())
                                      : dim_bits({}, self.dim());
            not_empty(self, dims, "aminmax()");
            into(ReduceOp::min, self, dims, keep, low);
            into(ReduceOp::max, self, dims, keep, high);
            return {low, high};
        }

        std::tuple<T, T> aminmax_whole(const T& self) {
            return at::aminmax(self);
        }

        std::tuple<T, T> aminmax_dim(const T& self, int64_t dim, bool keep) {
            return at::aminmax(self, dim, keep);
        }

        void check_spread(const T& self) {
            if (self.is_complex()) {
                unsupported("std or var of complex64");
            }
            TORCH_CHECK(
                self.is_floating_point(),
                "std and var only support floating point and complex dtypes"
            );
        }

        // ---- spread ----

        T var(
            const T& self,
            OptInts dim,
            const std::optional<at::Scalar>& correction,
            bool keep
        ) {
            check_spread(self);
            return (
                reduced(
                    ReduceOp::var,
                    self,
                    dim_bits(dim, self.dim()),
                    keep,
                    self.scalar_type(),
                    correction.value_or(1).toDouble()
                )
            );
        }

        // Its root taken in fp32, before the one rounding.
        T std(
            const T& self, OptInts dim, const std::optional<at::Scalar>& c, bool keep
        ) {
            check_spread(self);
            const uint32_t dims = dim_bits(dim, self.dim());
            const Input v = (
                bridge().reduce(
                    ReduceOp::var,
                    input(self),
                    dims,
                    keep,
                    DType::fp32,
                    c.value_or(1).toDouble()
                )
            );
            Map m(left(self, dims, keep));
            return m.result(self.scalar_type(), sqrt(m(v)));
        }

        std::tuple<T, T> var_mean(
            const T& self, OptInts dim, const std::optional<at::Scalar>& c, bool keep
        ) {
            return {face::var(self, dim, c, keep), at::mean(self, dim, keep)};
        }

        std::tuple<T, T> std_mean(
            const T& self, OptInts dim, const std::optional<at::Scalar>& c, bool keep
        ) {
            return {face::std(self, dim, c, keep), at::mean(self, dim, keep)};
        }

        // An element, or its absolute value when it is complex.
        Value size_of(Map& m, const T& t) {
            if (!t.is_complex()) {
                return m.f(t);
            }
            const auto [re, im] = m.pair(t);
            return sqrt(re * re + im * im);
        }

        // The order-p norms of whole tensors of one dtype in one call, side by side; p
        // is 1, 2 or infinity.
        T norms_of(at::TensorList tensors, double p) {
            std::vector<Input> in;
            for (const T& t : tensors) {
                in.push_back(input(t));
            }
            const NormTerm term = (
                p == 2
                    ? NormTerm::square
                    : p == 1
                        ? NormTerm::size
                        : NormTerm::largest
            );
            const T sums = make(Input(bridge().norms(term, in)), at::kFloat);
            Map m(sums.sizes());
            const Value s = m.f(sums);
            const T out = m.make(tensors[0].scalar_type(), p == 2 ? sqrt(s) : s);
            m.run();
            return out;
        }

        bool norms_run(const T& t, double p) {
            return (
                (p == 1 || p == 2 || p == INFINITY) && t.numel() != 0 &&
                at::isFloatingType(t.scalar_type())
            );
        }

        // In one place: a kept call is known by its function's.
        constexpr auto kNormsOf = &norms_of;

        std::vector<T> foreach_norm(
            at::TensorList self, const at::Scalar& ord, std::optional<Type> dtype
        ) {
            const double p = ord.toDouble();
            std::vector<T> out(self.size());
            std::map<Type, std::vector<size_t>> alike;
            for (size_t k = 0; k < self.size(); ++k) {
                if (dtype || !norms_run(self[k], p)) {
                    out[k] = at::linalg_vector_norm(self[k], ord, {}, false, dtype);
                } else {
                    alike[self[k].scalar_type()].push_back(k);
                }
            }
            for (const auto& [_, places] : alike) {
                for (size_t k = 0; k < places.size(); k += Device::kMostNorms) {
                    const size_t n = std::min(Device::kMostNorms, places.size() - k);
                    std::vector<T> some;
                    for (size_t i = 0; i < n; ++i) {
                        some.push_back(self[places[k + i]]);
                    }
                    using List = const at::TensorList;
                    List list = some;
                    const T all = kept::called<T, kept::Drawn<>, List, const double>(
                        "_foreach_norm", kNormsOf, list, p
                    );
                    for (size_t i = 0; i < n; ++i) {
                        out[places[k + i]] = all.select(0, i);
                    }
                }
            }
            return out;
        }

        T& norm_to(const T& self, double p, uint32_t dims, bool keep, T& out) {
            fit(out, left(self, dims, keep), at::kFloat);
            if (out.numel() == 1 && norms_run(self, p) && self.is_privateuseone()) {
                const T one[] = {self};
                return out.copy_(norms_of(one, p).reshape(out.sizes()));
            }
            Input r;
            if (std::isinf(p)) {
                Map m(self.sizes());
                const Input a = m.held(DType::fp32, abs(size_of(m, self)));
                if (self.numel() == 0 && out.numel()) {
                    return out.fill_(p > 0 ? 0 : INFINITY);
                }
                r = (
                    bridge().reduce(
                        p > 0 ? ReduceOp::max : ReduceOp::min,
                        a,
                        dims,
                        keep,
                        DType::fp32
                    )
                );
                settle(out, r);
                return out;
            }
            Map m(self.sizes());
            const Value x = size_of(m, self);
            const Value term = (
                p == 2
                    ? x * x
                    : p == 1
                        ? abs(x)
                        : p == 0
                            ? to_f(x != 0)
                            : pow(abs(x), p)
            );
            r = (
                bridge().reduce(
                    ReduceOp::sum, m.held(DType::fp32, term), dims, keep, DType::fp32
                )
            );
            Map root(out);
            const Value s = root(r);
            root.to(out, p == 2 ? sqrt(s) : p == 1 || p == 0 ? s : pow(s, 1 / p));
            root.run();
            return out;
        }

        T& norm_out(
            const T& self,
            const std::optional<at::Scalar>& p,
            Ints dim,
            bool keep,
            T& out
        ) {
            return (
                norm_to(
                    self, p.value_or(2).toDouble(), dim_bits(dim, self.dim()), keep, out
                )
            );
        }

        T& norm_dtype_out(
            const T& self,
            const std::optional<at::Scalar>& p,
            Ints dim,
            bool keep,
            Type,
            T& out
        ) {
            return norm_out(self, p, dim, keep, out);
        }

        T& vector_norm_out(
            const T& self,
            const at::Scalar& p,
            OptInts dim,
            bool keep,
            std::optional<Type>,
            T& out
        ) {
            return norm_to(self, p.toDouble(), dim_bits(dim, self.dim()), keep, out);
        }

        // Each slice along `dim` brought down to a norm of `most`.
        T renorm(
            const T& self, const at::Scalar& p, int64_t dim, const at::Scalar& most
        ) {
            std::vector<int64_t> others;
            for (int64_t i = 0; i < self.dim(); ++i) {
                if (i != at::maybe_wrap_dim(dim, self.dim())) {
                    others.push_back(i);
                }
            }
            const T n = at::linalg_vector_norm(self, p, others, true);
            Map m(n.sizes());
            const Value norm = m.f(n), high = m.f(most.toDouble());
            return (
                self *
                m.result(n.scalar_type(), where(norm > high, high / (norm + 1e-7), 1))
            );
        }

        T trace(const T& self) {
            return at::sum(self.diagonal());
        }

        // ---- running ----

        void running(ScanOp op, const T& self, int64_t dim, const T& out) {
            fit(out, self.sizes());
            if (self.numel() == 0) {
                return;
            }
            if (self.dim() == 0) {
                out.copy_(self);
                return;
            }
            const DType held = held_as(out.scalar_type());
            Input in = input(self);
            if (is_float(held) != is_float(in.dtype())) {
                in = Input(cast(self, is_float(held) ? DType::fp32 : DType::i32));
            }
            const int d = static_cast<int>(at::maybe_wrap_dim(dim, self.dim()));
            settle(out, bridge().scan(op, in, d, held).first);
        }

        T& cumsum_out(const T& self, int64_t dim, std::optional<Type>, T& out) {
            running(ScanOp::sum, self, dim, out);
            return out;
        }

        T& cumprod_out(const T& self, int64_t dim, std::optional<Type>, T& out) {
            running(ScanOp::prod, self, dim, out);
            return out;
        }

        void running_extreme(
            const T& self, T& values, T& indices, int64_t dim, ScanOp op
        ) {
            if (self.numel() == 0) {
                return;
            }
            if (self.dim() == 0) {
                values.copy_(self);
                indices.fill_(0);
                return;
            }
            const int d = static_cast<int>(at::maybe_wrap_dim(dim, self.dim()));
            const auto [v, i] = (
                bridge().scan(op, input(self), d, held_as(values.scalar_type()))
            );
            settle(values, v);
            settle(indices, i);
        }

        void cummax_helper(const T& self, T& values, T& indices, int64_t dim) {
            running_extreme(self, values, indices, dim, ScanOp::max);
        }

        void cummin_helper(const T& self, T& values, T& indices, int64_t dim) {
            running_extreme(self, values, indices, dim, ScanOp::min);
        }

        // log of the running sum of exponentials, from the running maximum.
        T logcumsumexp(const T& self, int64_t dim) {
            dim = at::maybe_wrap_dim(dim, self.dim());
            if (self.dim() == 0 || self.numel() == 0) {
                return self.clone();
            }
            const T high = at::amax(self, {{dim}}, true);
            const T sums = at::cumsum((self - high).exp().to(at::kFloat), dim);
            return (sums.log() + high).to(self.scalar_type());
        }

        // ---- order ----

        std::tuple<T&, T&> sort_out(
            const T& self,
            std::optional<bool>,
            int64_t dim,
            bool descending,
            T& values,
            T& indices
        ) {
            fit(values, self.sizes());
            fit(indices, self.sizes());
            if (self.dim() == 0) {
                values.copy_(self);
                indices.fill_(0);
            } else if (self.numel()) {
                const int d = static_cast<int>(at::maybe_wrap_dim(dim, self.dim()));
                const auto [v, i] = (
                    bridge().sort(input(self), d, descending, self.size(d))
                );
                settle(values, v);
                settle(indices, i);
            }
            return {values, indices};
        }

        std::tuple<T&, T&> topk_out(
            const T& self,
            int64_t k,
            int64_t dim,
            bool largest,
            bool,
            T& values,
            T& indices
        ) {
            if (self.dim() == 0) {
                fit(values, {});
                fit(indices, {});
                values.copy_(self);
                indices.fill_(0);
                return {values, indices};
            }
            const int d = static_cast<int>(at::maybe_wrap_dim(dim, self.dim()));
            TORCH_CHECK(k >= 0 && k <= self.size(d), "selected index k out of range");
            std::vector<int64_t> sizes = self.sizes().vec();
            sizes[d] = k;
            fit(values, sizes);
            fit(indices, sizes);
            if (values.numel()) {
                const auto [v, i] = bridge().sort(input(self), d, largest, k);
                settle(values, v);
                settle(indices, i);
            }
            return {values, indices};
        }

        std::tuple<T, T> kth(const T& self, int64_t k, int64_t dim, bool keep) {
            if (self.dim() == 0) {
                return {self.clone(), at::zeros({}, self.options().dtype(at::kLong))};
            }
            dim = at::maybe_wrap_dim(dim, self.dim());
            const auto [v, i] = at::topk(self, k, dim, false, true);
            const T a = v.narrow(dim, k - 1, 1), b = i.narrow(dim, k - 1, 1);
            return {
                (keep ? a : a.squeeze(dim)).clone(), (keep ? b : b.squeeze(dim)).clone()
            };
        }

        std::tuple<T&, T&> kthvalue_out(
            const T& self, int64_t k, int64_t dim, bool keep, T& values, T& indices
        ) {
            TORCH_CHECK(
                k > 0 && k <= (self.dim() == 0 ? 1 : self.size(dim)),
                "kthvalue(): selected number k out of range for dimension ",
                dim
            );
            const auto [v, i] = kth(self, k, dim, keep);
            fit(values, v.sizes(), v.scalar_type());
            fit(indices, i.sizes(), i.scalar_type());
            values.copy_(v);
            indices.copy_(i);
            return {values, indices};
        }

        // The lower middle; a NaN, which sorts last, is taken when there is one.
        std::tuple<T, T> median_of(const T& self, int64_t dim, bool keep, bool ignore) {
            if (self.dim() == 0) {
                return {self.clone(), at::zeros({}, self.options().dtype(at::kLong))};
            }
            dim = at::maybe_wrap_dim(dim, self.dim());
            const int64_t n = self.size(dim);
            TORCH_CHECK_INDEX(n > 0, "median() of a dim of size 0");
            const auto [v, i] = at::sort(self, dim);
            T at = at::full({}, (n - 1) / 2, i.options());
            if (self.is_floating_point()) {
                const T nans = at::sum(self.isnan(), dim, true);
                at = (
                    ignore
                        ? at::clamp_min(at::div(n - 1 - nans, 2, "floor"), 0)
                        : at::where(nans > 0, n - nans, (n - 1) / 2)
                );
            }
            auto one = self.sizes().vec();
            one[dim] = 1;
            at = at.expand(one).contiguous();
            const T a = v.gather(dim, at), b = i.gather(dim, at);
            return {keep ? a : a.squeeze(dim), keep ? b : b.squeeze(dim)};
        }

        template <bool ignore>
        T median(const T& self) {
            TORCH_CHECK(self.numel(), "median() of no elements");
            return std::get<0>(median_of(self.flatten(), 0, false, ignore));
        }

        template <bool ignore>
        std::tuple<T&, T&> median_out(
            const T& self, int64_t dim, bool keep, T& values, T& indices
        ) {
            const auto [v, i] = median_of(self, dim, keep, ignore);
            fit(values, v.sizes(), v.scalar_type());
            fit(indices, i.sizes(), i.scalar_type());
            values.copy_(v);
            indices.copy_(i);
            return {values, indices};
        }

        // The most frequent value, the smallest of equals: the longest run once sorted.
        std::tuple<T, T> mode(const T& self, int64_t dim, bool keep) {
            if (self.dim() == 0) {
                return {self.clone(), at::zeros({}, self.options().dtype(at::kLong))};
            }
            dim = at::maybe_wrap_dim(dim, self.dim());
            const auto [v, i] = at::sort(self, std::optional<bool>(true), dim, false);
            const int64_t n = self.size(dim);
            Map m(v.sizes());
            const T place = m.result(at::kLong, m.index(dim));
            const T fresh = at::cat(
                {
                    at::ones_like(v.narrow(dim, 0, 1), at::kBool),
                    v.narrow(dim, 1, n - 1) != v.narrow(dim, 0, n - 1)
                },
                dim
            );
            const T start = std::get<0>(at::cummax(place * fresh, dim));
            const T best = at::argmax(place - start, dim, true);
            const T a = v.gather(dim, best), b = i.gather(dim, best);
            return {keep ? a : a.squeeze(dim), keep ? b : b.squeeze(dim)};
        }

    }  // namespace

    KNN_OPS(m) {
        op(m, "sum.IntList_out", &sum_out);
        op(m, "mean.out", &mean_out);
        op(m, "nansum", &nansum);
        op(m, "nansum.out", &nansum_out);
        op(m, "prod", &prod);
        op(m, "prod.int_out", &prod_out);
        op(m, "any.all_out", &any_all_out);
        op(m, "all.all_out", &all_all_out);
        op(m, "any.out", &any_out);
        op(m, "all.out", &all_out);
        op(m, "any.dims_out", &any_dims_out);
        op(m, "all.dims_out", &all_dims_out);
        op(m, "count_nonzero.dim_IntList", &count_nonzero);
        op(m, "amax.out", &amax_out);
        op(m, "amin.out", &amin_out);
        op(m, "max", &max_whole);
        op(m, "min", &min_whole);
        op_out(m, "max.unary_out", &max_whole);
        op_out(m, "min.unary_out", &min_whole);
        op(m, "argmax.out", &argmax_out);
        op(m, "argmin.out", &argmin_out);
        op(m, "max.dim_max", &max_dim_out);
        op(m, "min.dim_min", &min_dim_out);
        op(m, "aminmax.out", &aminmax_out);
        op(m, "_aminmax", &aminmax_whole);
        op(m, "_aminmax.dim", &aminmax_dim);
        op_out(m, "renorm.out", &renorm);
        op(m, "var.correction", &var);
        op(m, "std.correction", &std);
        op_out(m, "var.correction_out", &var);
        op_out(m, "std.correction_out", &std);
        op(m, "var_mean.correction", &var_mean);
        op(m, "std_mean.correction", &std_mean);
        op(m, "norm.out", &norm_out);
        op(m, "norm.dtype_out", &norm_dtype_out);
        op(m, "linalg_vector_norm.out", &vector_norm_out);
        op(m, "_foreach_norm.Scalar", &foreach_norm);
        op(m, "trace", &trace);
        op(m, "cumsum.out", &cumsum_out);
        op(m, "cumprod.out", &cumprod_out);
        op(m, "_cummax_helper", &cummax_helper);
        op(m, "_cummin_helper", &cummin_helper);
        op(m, "_logcumsumexp", &logcumsumexp);
        op_out(m, "_logcumsumexp.out", &logcumsumexp);
        op(m, "sort.values_stable", &sort_out);
        op(m, "topk.values", &topk_out);
        op(m, "kthvalue.values", &kthvalue_out);
        op(m, "median", &median<false>);
        op(m, "nanmedian", &median<true>);
        op(m, "median.dim_values", &median_out<false>);
        op(m, "nanmedian.dim_values", &median_out<true>);
        op(m, "mode", &mode);
    }

}  // namespace knn::face
