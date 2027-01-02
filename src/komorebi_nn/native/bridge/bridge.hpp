// The interface the torch side calls: tensors on one or several cards, and the families
// of calls on them. Written once over a Device (device.hpp): this layer checks the
// arguments, reads views, chooses where each result lives and makes it; the device runs
// the dense work. docs/internals/bridge.md maps torch's operators onto these calls.
//
// Where a call runs on several cards is chosen by an estimate of time (Rates): work
// worth sharing is split, and its result stays split. A tensor gathered for a call is
// kept beside the split one until that is written or a card has no room.
//
// Calls return at once; a result is ready when it is read. A wrong argument raises
// Error at the call. A call that fails later marks its results, and the next use of
// them raises; everything else goes on.
//
// A result keeps the memory order of its operands, as torch's strides do: map, cast,
// normalize and concat run in the order of their first operand that is not broadcast
// (concat: the largest) and return the result in it; images made by conv,
// conv_input_grad and max_pool are channels last; conv_weight_grad's lies [.., O, C];
// attention's output lies as q does.
// These return an Input: a new dense tensor and the view of it that has the asked
// shape. Everything else returns a Tensor, in row-major order.
//
// Results are new tensors, except where a call says it writes one in place: those
// return the tensor that now holds the values, which replaces the caller's.
//
// Precision, against float64, u = 2^-24 for fp32. Subnormals may be taken as 0; NaN and
// infinities follow IEEE 754. A bf16 result is the fp32 one below rounded once, to
// nearest even: at most 0.502 of a unit in its last place more than the fp32 bound.
//   upload, download, move, write, concat, gather, scatter put, sort, max, min, integer
//   arithmetic (modulo 2^32), casts to a wider dtype: exact. Casts to bf16: nearest
//   even. map, each step in fp32: add sub mul 2 u; div sqrt rsqrt recip 4 u; exp exp2
//   expm1 log log2 log10 log1p 16 u; pow, trigonometric, hyperbolic, erf, erfc, erfinv
//   32 u; silu_short gelu_short gelu_tanh_short silu_grad_short gelu_grad_short
//   gelu_tanh_grad_short 2^-11 (the first two and the gradients take a tie of their
//   bf16 away from zero); tanh_short sigmoid_short exp_short 2^-12, ties as those,
//   and below 2^-126 (1 + 2^-15) they may be 0;
//   lgamma digamma 64 u (near a zero: that times 1, absolute).
//   sum, mean, prod, scan, scatter add: accumulated in fp32, error of a sum at most
//   (log2(n) + 8) u times the sum of the magnitudes (scan: n u). softmax, normalize,
//   their gradients: statistics in fp32, 2^-18 relative. matmul, conv, attention and
//   their gradients: accumulated in fp32. fp32 operands: the error at most 2^-18 times
//   the sum of the products' magnitudes. bf16 operands: the matrix unit cuts factors,
//   2^-13.6 of the result's root mean square at 1024 terms at HiFi3 and HiFi4, 2^-12.2
//   at HiFi2, the default (numerics.hpp). block floats: the nearest value the shared
//   exponent allows.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <tuple>
#include <vector>

#include "bridge/device.hpp"
#include "bridge/expr.hpp"
#include "bridge/tensor.hpp"

namespace knn {

    struct Way;
    struct Lies;
    struct Seam;

    // The operator the calling thread is running, for messages (a name that outlives
    // the calls made under it; null: none). A device keeps it with a call it queues.
    const char*& current_op();

    using Inputs = std::span<const Input>;

    // How attention() is asked: Attention, its mask as an Input.
    struct AttentionCall {
        Input mask;
        bool causal = false;
        double scale = 1;
        std::vector<int64_t> offsets_q, offsets_k;
        double dropout = 0;
        Draw draw{};  // of numbers for [Sq, B, H, Sk]
    };

    class Bridge {
    public:
        // New tensors of at least `split_from` bytes are split over the cards.
        Bridge(std::unique_ptr<Device> device, int64_t split_from);

        Device& device() {
            return *device_;
        }

        // Drops the calls that are kept whole, which the bridge does not know of.
        bool (*forget_calls)() = nullptr;
        // `call`, which takes memory, again after each thing dropped to make room.
        void with_room_for(const std::function<void()>& call);

        int cards() const {
            return cards_;
        }

        // ---- tensors ----

        // The placement a new tensor gets: split on its first dim that has at least one
        // element a card when it is large, else the same on every card.
        Placement placement_for(DType dtype, const Dims& shape) const;
        // Whether `made` bytes made of `in`, which every card has whole, stay whole: a
        // split late in a step has the gradients of all weights summed for one call.
        bool stays_whole(const Input& in, double made) const;
        Tensor empty(DType dtype, const Dims& shape, Placement placement);
        Tensor upload(
            const void* data, DType dtype, const Dims& shape, Placement placement
        );
        // Row-major host elements of `in`; waits for the calls that write it.
        void download(const Input& in, void* data);
        // A tensor of its own with the same values, placed elsewhere.
        // `role`: what calls may do about where the copy lies.
        Tensor place(
            const Input& in,
            Placement placement,
            Storage::Role role = Storage::Role::data
        );
        // Where a new tensor of `shape` goes so that `value`, written through `view` of
        // it, crosses to no other card.
        Placement place_beside(
            const Dims& shape, DType dtype, const View& view, const Input& value
        ) const;
        // No card has all of `in`.
        bool parts(const Input& in) const;
        // `value` in every element.
        Tensor filled(
            DType dtype, const Dims& shape, double value, Placement placement
        );

        // ---- open terms ----

        // A result that is a sum over the cards may be asked for `open`: it is then
        // placed partial, each card holding its own term, until something reads it.
        // That sums the terms of all open results in one exchange. No other call here
        // takes an open tensor.
        static bool is_open(const Input& in) {
            return in.base.placement.kind == Placement::kPartial;
        }

        // Whether there is an open tensor at all: false on one card, always.
        static bool any_open() {
            return opens_.load(std::memory_order_acquire) != 0;
        }

        // Its terms are not summed yet.
        bool has_terms(const Input& in);
        // `in` with its terms summed, itself when it is not open.
        Input closed(const Input& in);
        // `expr`, linear in its inputs, on each card's terms of open tensors of one
        // shape and dtype: an open tensor. Null when the terms of one are summed.
        Tensor on_terms(const Expr& expr, Inputs inputs);
        // The sum of an open bf16 tensor's terms, which are fp32, as an open fp32 one
        // of the same terms: a cast that loses nothing. Null when they are summed.
        Tensor widened(const Input& in);

        // ---- map ----

        // One call of `expr` over inputs that broadcast to one shape (`shape`: it, when
        // the inputs do not give it). `dtypes`: one per output. An output's kind must
        // suit its dtype: f for floats, i for i32 and u8 (its low 8 bits). `into[k]`
        // (may be null): a view of the result's shape and dtype that output k is
        // written through, in place; the result is then the tensor that now holds the
        // view's base. An input may be, or overlap, one of them.
        std::vector<Input> map(
            const Expr& expr,
            Inputs inputs,
            std::span<const DType> dtypes,
            const Dims* shape = nullptr,
            Inputs into = {}
        );
        // A map that turns halves whose tiles do not go together: the halves of what it
        // turns are exchanged by copies first.
        std::vector<Input> map_halves_apart(
            const Program& program,
            Inputs inputs,
            std::span<const DType> dtypes,
            const Dims& shape,
            Inputs into
        );
        // Images [N, C, ..] as in_pixel_tiles(): `in` itself where it lies so, or where
        // the device would not have them in tiles (few channels); else a copy.
        Input pixels(const Input& in);
        // Rows [.., W] as one matrix [rows, W] in tiles, a copy; null where the device
        // would not have it in tiles.
        Input rows(const Input& in);
        // Whether normalize() over the last dim reads a view's rows where they lie as
        // heads side by side, a part of a longer line each; its result lies so too.
        bool takes_heads(const Input& in) const;
        // `in` in another dtype, itself when it has it: floats to integers drop the
        // fraction.
        Input cast(const Input& in, DType dtype);
        // `in`, a whole tensor, as a block float or out of one.
        Tensor recoded(const Tensor& in, DType dtype);

        // ---- reduce ----

        // `dims`: bit d set, dim d is reduced. keep: reduced dims stay with size 1.
        // argmax and argmin give i32, the others `dtype` (integers wrap).
        Input reduce(
            ReduceOp op,
            const Input& in,
            uint32_t dims,
            bool keep,
            DType dtype,
            double correction = 1,
            bool open = false
        );
        // Element k of the result, an fp32: the term of all elements of inputs[k], at
        // most Device::kMostNorms, none empty and all of one float dtype.
        Tensor norms(NormTerm term, std::span<const Input> inputs);
        // The results of a class of the user's own, of tensors whole on every card.
        std::vector<Tensor> own(
            std::span<const OwnCall> each,
            Inputs inputs,
            DType dtype,
            std::span<const Dims> shapes
        );
        Input softmax(const Input& in, int dim, bool log, DType dtype);
        Input softmax_backward(
            const Input& g, const Input& y, int dim, bool log, DType dtype
        );

        // x normalised over the dims in `dims`, then times weight plus bias (null:
        // none; x's rank, broadcast). center false: by the mean square alone. Layer,
        // group (on a view with the groups a dim of their own), batch and RMS
        // normalisation. mean (null without center) and rstd, 1 / sqrt(var + eps):
        // fp32, reduced dims of size 1. With a `tail` y is that function of it, made
        // before it is written; its type is x's, or `to`: bf16 of an fp32 x. With
        // `ones` the weight is 1 and what is given. Not `keep`: mean and rstd are not
        // wanted, and may be null.
        struct Normalized {
            Input y, mean, rstd;
        };

        Normalized normalize(
            const Input& x,
            uint32_t dims,
            const Input& weight,
            const Input& bias,
            double eps,
            bool center = true,
            nn::Tail tail = nn::Tail::None,
            std::optional<DType> to = {},
            bool ones = false,
            bool keep = true
        );

        // The mean and the variance (over the count) that normalize() has for x: fp32,
        // the dims of `dims` of size 1.
        std::pair<Input, Input> statistics(const Input& x, uint32_t dims);

        // `affine`: the shape weight and bias had. dweight and dbias in its shape and
        // of type `sums`, and both `open`.
        struct NormalizeGrads {
            Input x, weight, bias;
        };

        NormalizeGrads normalize_backward(
            const Input& grad,
            const Input& x,
            const Input& mean,
            const Input& rstd,
            uint32_t dims,
            const Input& weight,
            const Dims& affine,
            DType sums,
            std::array<bool, 3> wanted,
            bool open = false
        );

        // ---- contract ----

        // `in`, or where its rows lie apart a copy in order: kept beside its base where
        // it is all of that, so that several calls of it make one.
        Input ordered(const Input& in);
        // a [.., m, k] b [.., k, n] + bias, leading dims broadcast; ranks 2 and up. A
        // transposed operand is a view. bias (null: none): [n]. b may be a block float.
        // plus (null: none), bf16 or fp32 and of the result's shape, is added in fp32
        // before the result is rounded.
        // `scale`, a row [n] or one for each matrix, [.., 1, n]: (a b + bias) scale +
        // plus, plus given.
        // `totals`, of matrices and nothing else: set to the sums of a's rows [m] where
        // the product makes them on its way, else left as it is.
        Input matmul(
            const Input& a,
            const Input& b,
            const Input& bias,
            DType dtype,
            bool open = false,
            const Input& plus = {},
            Tensor* totals = nullptr,
            const Input& scale = {}
        );
        // The sum over t of a [t, m, k] b [t, k, n]: a weight's gradient, no batch
        // copied to lie dense after the one before it.
        Tensor summed_matmul(
            const Input& a,
            const Input& b,
            DType dtype,
            bool open = false,
            Tensor* totals = nullptr
        );
        // 1 to 3 spatial dims; shapes as in Device::conv(); plus as matmul's.
        // conv_input_grad is also the transposed convolution.
        Input conv(
            const Input& x,
            const Input& w,
            const Input& bias,
            const Window& window,
            int64_t groups,
            DType dtype,
            const Input& plus = {}
        );
        // The convolution that `by` makes of a transposed one's weight and bias.
        Input conv(
            const Input& x,
            const Input& w,
            const Input& bias,
            const Window& window,
            const Phases& by,
            DType dtype
        );
        // bf16 x with its channels in another order: of each 32 * planes of them, those
        // of a plane, that lie `planes` apart, side by side; or `back`.
        Input dealt(const Input& x, int64_t planes, bool back);
        Input conv_input_grad(
            const Input& grad,
            const Input& w,
            const Dims& x_shape,
            const Window& window,
            int64_t groups,
            DType dtype
        );
        Input conv_weight_grad(
            const Input& grad,
            const Input& x,
            const Dims& w_shape,
            const Window& window,
            int64_t groups,
            DType dtype,
            bool open = false
        );

        // Shapes as in Device::attention(). lse only when asked. out lies as q does.
        struct Attended {
            Input out;
            Tensor lse;
        };

        // Device::attends, Device::attends_backward.
        bool attends(DType dtype, const Dims& q, const Dims& v, bool plain) const {
            return device_->attends(dtype, q, v, plain);
        }

        bool attends_backward(
            DType dtype, const Dims& q, const Dims& v, bool plain
        ) const {
            return device_->attends_backward(dtype, q, v, plain);
        }

        Attended attention(
            const Input& q,
            const Input& k,
            const Input& v,
            const AttentionCall& how,
            bool with_lse
        );
        // The gradients of q, k and v, and with `learns` that of the scores over
        // `scale` (Device::attention_backward's dscores).
        std::array<Input, 4> attention_backward(
            const Input& grad,
            const Input& q,
            const Input& k,
            const Input& v,
            const Input& out,
            const Input& lse,
            const AttentionCall& how,
            bool learns = false
        );
        // (values, i32 positions in x's spatial dims) of x [N, C, ..]; `spatial`: the
        // output's spatial sizes. Null where the device does not.
        std::pair<Input, Input> max_pool(
            const Input& x,
            const Dims& kernel,
            const Window& window,
            const Dims& spatial
        );
        // The image that `how` makes of x [N, C, ..], and the places, i32, where it is
        // located; null where the device does not.
        Input weigh(const Input& x, const Weighing& how, Input* places = nullptr);

        // ---- move ----

        // The elements of `in` as a tensor of its own.
        Tensor move(const Input& in);
        // The same, but it may share in.base's storage: for reading before the base is
        // written again.
        Tensor dense(const Input& in);
        // Writes `value` (the view's sizes, target's dtype) through `view` of `target`,
        // in place; returns what now holds target's values. add: overlaps are summed.
        Tensor write(
            WriteOp op, const Tensor& target, const View& view, const Input& value
        );
        // Inputs that are together all of one tensor give that tensor itself.
        Input concat(Inputs inputs, int dim);
        // `in` at place `before` of a tensor of `shape`, `value` around it; null where
        // that is not made at once: other than whole tiles, or split along such a dim.
        Tensor pad(
            const Input& in, const Dims& before, const Dims& shape, double value
        );
        // As Device::gather(). An index out of range raises at the result's next use.
        Input gather(const Input& in, int dim, const Input& index);

        // ---- scatter, scan, order ----

        // Into `target`, in place; returns what now holds its values. source broadcasts
        // to the index's shape (its size-1 dims standing for target's).
        Tensor scatter(
            ScatterOp op,
            const Tensor& target,
            int dim,
            const Input& index,
            const Input& source
        );
        // [rows, w] of zeros, to whose row index[i] the row i of source [n, w] is
        // added: an embedding's gradient. index: i32 [n, 1].
        Tensor added_rows(
            const Input& index,
            const Input& source,
            int64_t rows,
            DType dtype,
            bool open = false
        );
        // (values, positions); positions only for max and min.
        std::pair<Tensor, Tensor> scan(
            ScanOp op, const Input& in, int dim, DType dtype
        );
        // (values, i32 positions) of the first `count` elements along `dim`, sorted;
        // stable, NaN the largest. All of them: count = in's size there.
        std::pair<Tensor, Tensor> sort(
            const Input& in, int dim, bool descending, int64_t count
        );
        // Positions of the elements that are not 0: [n, rank], i32. Waits.
        // Places of `in` in sorted lines, or whether it is there: Device::search().
        Tensor search(const Input& sorted, const Input& in, bool right, bool hits);
        Tensor nonzero(const Input& in);
        // Of `boxes` [4, n] fp32 in order, which stay (Device::nms): [n], i32.
        Tensor nms(const Input& boxes, double threshold);
        // X of a X = b, of b's shape, a triangular: Device::solve().
        Tensor solve(const Input& a, const Input& b, bool upper, bool unit);

        // ---- random ----

        // A draw (expr.hpp) of its own; a bf16 uniform is rounded down.
        Tensor random(
            RandomKind kind,
            DType dtype,
            const Dims& shape,
            uint64_t seed,
            uint64_t offset,
            Placement placement
        );
        // How far `offset` goes on past a draw of `shape`.
        static uint64_t random_count(const Dims& shape, bool shares = false);

        // ---- running ----

        void wait() {
            device_->wait();
        }

        void synchronize() {
            device_->synchronize();
        }

        void hold(bool on) {
            device_->hold(on);
        }

        // Counts since the bridge was made.
        struct Counters {
            std::atomic<int64_t> calls = 0, uploads = 0, downloads = 0;
            // Exchanges between cards and the bytes they moved; reads that a kept copy
            // served instead.
            std::atomic<int64_t> exchanges = 0, exchanged_bytes = 0, copies_used = 0;
        };

        const Counters& counters() const {
            return counters_;
        }

        // The copy of `base` at `at`, its dims in `order` (empty: as they are), its
        // numbers rounded to `bits` bits (0: not; laid()): kept beside it until it is
        // written, made now when there is none. `base` itself where that is one. `bits`
        // kInRows: its elements in rows, where it lies; or with groups joined, a
        // convolution's weight (Joined::with).
        static constexpr int kInRows = -1;
        // In rows for lookups: made only where there is room, else it raises
        // OutOfMemory; dropped before the others.
        static constexpr int kLookedUp = -2;
        // With `by` the copy is phased()'s, on every card.
        Tensor kept(
            const Tensor& base,
            Placement at,
            const Dims& order = {},
            int bits = 0,
            const Phases& by = {}
        );

        // `storage` was looked up. The next lookup reads a copy in rows: a weight's (so
        // many after a write), any other's once `share`s of a copy's cost add up to 1.
        static constexpr int kLookupsAfter = 32;
        void looked_up(const std::shared_ptr<Storage>& storage, float share);
        // Drops the copies of a storage that is about to be written.
        void written(const Tensor& t);

    private:
        const Input& usable(const Input& in) const;
        Placement normal(Placement p) const;
        // Seconds of a call on one card, by the bytes it moves and what it multiplies;
        // and of an exchange in which each card sends so many bytes.
        double seconds(double bytes, double multiplies = 0) const;
        double crossing(double bytes) const;
        // How a call runs; `seconds`: on one card; `made`: the bytes of its result.
        Way choose(
            const std::vector<Way>& ways, Inputs inputs, double seconds, double made
        );
        // Seconds to have `in`, which lies as `now`, at `at`.
        double moving(const Input& in, const Lies& now, Placement at);
        // The role of what is made of `inputs`.
        static Storage::Role made_of(Inputs inputs);
        // folded(), in memory of its own where it does not lie so.
        Input joined(const Input& in, Seam seam);
        // The factor `in` of a product whose inner dim is a fold: on each card what it
        // has of it, as one dim.
        Operand folded_inner(const Input& in, Seam seam, int position);

        // `in` at a placement, as argument `position` of `call`: a view as it lies
        // where the device takes it, else contiguous. apart: from a storage of its own.
        Operand operand(
            const Input& in, Placement at, Call call, int position, bool apart = false
        );
        Tensor contiguous(const Operand& in);
        // operand() before the device is asked whether it takes the view.
        Operand located(const Input& in, Placement at);
        Operand relabeled(const Operand& in);
        // operand(), its elements in a row where it lay in tiles.
        Operand in_line(const Input& in, Placement at, Call call, int position);
        // An image operand: as it lies where the device takes it, else channels last.
        Operand image(const Input& in, Placement at, Call call, int position);
        // A new image [N, .., C] and one [N, C, ..], both seen of the matrix [N,
        // pixels, C]: whole tiles whatever the width, and flattening it is a view.
        Input fresh_image(DType dtype, const Dims& shape, Placement at);
        Operand new_image(DType dtype, const Dims& shape, Placement at);

        // Groups of a convolution taken as one, `count` of them of `outputs` outputs
        // each, so that it has whole tiles of channels; 1: each by itself.
        struct Joined {
            int64_t count = 1, outputs = 0;

            // Of `groups` groups with `inputs` channels each. Their tiles that hold
            // zeros alone cost products: not where these are many.
            static Joined of(int64_t groups, int64_t inputs, int64_t outputs);

            // Both in one word with a weight's bits, and back.
            int with(int bits) const {
                return (
                    count == 1
                        ? bits
                        : bits | static_cast<int>(count << 8 | outputs << 14)
                );
            }

            static Joined in(int bits) {
                return {std::max(bits >> 8 & 63, 1), bits >> 14};
            }

            // The sizes [O, I, ..] of a weight, with its groups joined.
            Dims sizes(Dims weight) const;
        };

        // A convolution's weight [O, I, ..] from its kept copy [.., I, O]: tiles that a
        // product reads in place; or [.., O, I], rounded; `bits`: Joined::with(). The
        // weight may have its channels exchanged and its taps turned round.
        Operand weight(const Input& in, Placement at, int bits);
        // `in` contiguous; or, where `bits` is not 0, rounded to so many and its groups
        // joined (Joined::with()), in tiles whose lines may be wider than in's.
        Tensor laid(const Operand& in, int bits);
        // The same from the kept copy `across`, whose matrices are those turned: its
        // numbers are rounded already.
        Tensor turned(const Tensor& across, int64_t rows, int bits);
        // The weight that `by` tells of, or a bias once for each phase; its lines and
        // `bits` as laid()'s. `tiles`: of `given` with its taps first, laid already.
        Tensor phased(const Operand& in, const Phases& by, int bits);
        Tensor phased(
            const Tensor& tiles, const Dims& given, const Phases& by, int bits
        );
        // Its kept copy, as conv() takes a weight or a bias.
        Operand phases(const Input& in, const Phases& by, int bits);
        // Writes part `at` of `from`, rounded to `bits` bits (0: not), to part `to` of
        // `out`, which is then the tensor written: another where the write moves it.
        void put(
            Tensor& out, const View& to, const Tensor& from, const View& at, int bits
        );
        // A new tensor for output `position` of `call`, in memory as `like` lies where
        // the device writes that order.
        Operand new_like(
            const Input& like, const Dims& shape, Placement at, Call call, int position
        );
        // A new tensor [B, S, H D] seen as heads [B, H, S, D], where q's lie so or D
        // is of whole tiles: joining them is a view. Null else, or where `at` splits.
        Input joined_heads(const Input& q, const Dims& shape, Placement at);
        // conv(), of `w` as it is or by its phases.
        Input conv(
            const Input& x,
            const Input& w,
            const Input& bias,
            const Window& window,
            int64_t groups,
            DType dtype,
            const Input& plus,
            const Phases& by
        );
        // The copy kept beside `base` at a placement, its dims in `order` (empty: as
        // they are), rounded to `bits` (0: not); null when there is none.
        Tensor copy_of(
            const Tensor& base,
            Placement at,
            const Dims& order = {},
            int bits = 0,
            const Phases& by = {}
        );
        void keep(
            const Tensor& base,
            const Tensor& copy,
            const Dims& order,
            int bits = 0,
            const Phases& by = {}
        );
        Tensor exchanged(const Tensor& in, Placement at, DType dtype);
        // Several that cross together.
        std::vector<Tensor> exchanged(
            std::span<const Tensor> in, Placement at, DType dtype
        );
        // A copy of `base` in rows. OutOfMemory: other copies stay.
        Tensor rows_of(const Tensor& base);
        // `from`, the table of a lookup, or its copy in rows.
        Operand table(const Input& in, const Operand& from, int64_t rows_read);
        // Has lookups read `storage` itself again. Under copies_lock_.
        static void hold_back(Storage& storage);
        // Drops a lookups' copy, else the one used longest ago; false: there is none.
        bool drop_a_copy();
        // Drops what is kept of calls that holds a card's memory; false: nothing is.
        bool drop_plans();
        // `call`, again after each copy dropped for as long as a card has no room, and
        // after the plans'.
        template <class Fn>
        auto with_room(Fn&& call);
        // The view of a tensor that a call writes, and the tensor that holds it:
        // `into`'s base, or the whole of it on every card when the view needs that.
        Operand target(const Input& into);

        // Device::empty(), with copies dropped until there is room.
        Tensor fresh(
            DType dtype, const Dims& shape, Placement placement, bool rows = false
        );
        // For the sum of the cards' `terms`: Device::empty_sum(), as fresh().
        Tensor fresh_sum(const Tensor& terms, DType dtype);
        // A new tensor of `shape` that lies as `like` does: in rows or in tiles, and in
        // the shape that stored_as() says.
        Input fresh_as(const Input& like, DType dtype, const Dims& shape, Placement at);
        // Where a call that works along `dim` alone runs.
        Placement along(const Input& in, int dim, double passes);
        Tensor filled(DType dtype, const Dims& shape, double value);
        // normalize() and its backward on operands turned to x's order.
        Normalized normalize_in_order(
            const Input& x,
            uint32_t dims,
            const Input& weight,
            const Input& bias,
            double eps,
            bool center,
            nn::Tail tail,
            DType to,
            bool ones,
            bool keep
        );
        NormalizeGrads normalize_backward_in_order(
            const Input& grad,
            const Input& x,
            const Input& mean,
            const Input& rstd,
            uint32_t dims,
            const Input& weight,
            const Dims& affine,
            DType sums,
            std::array<bool, 3> wanted,
            bool open
        );
        // A map of a few values to fp32 ones that every card has, however large: what
        // the halves of a normalisation both read.
        std::vector<Input> whole(const Expr& expr, Inputs inputs);
        // mean and rstd over dims of which one is split over the cards, at `at`: each
        // card's own, combined.
        std::pair<Tensor, Tensor> pooled(
            const Input& x, Placement at, uint32_t dims, double eps, bool center
        );
        NormalizeGrads gradients_in_steps(
            const Input& grad,
            const Input& x,
            const Input& mean,
            const Input& rstd,
            uint32_t dims,
            const Input& weight,
            Placement at,
            std::array<bool, 3> wanted
        );
        // Whether a product of `a` by one matrix of n columns is made of all rows as one
        // matrix: its result, matrices of few rows, would lie dense.
        bool folds(const Input& a, int64_t n, DType dtype) const;
        // The rows [.., n] of `in` as one matrix, by a copy where they lie otherwise.
        Input rows_of(const Input& in);
        // The end of a product a b into `out`: with the sums of a's rows where they are
        // `asked` for and sooner made so.
        Ending summing(
            const Operand& a, const Operand& b, const Tensor& out, bool asked
        );
        // A partial result combined and rounded to `dtype`; or left open as such a one.
        Tensor combined(const Tensor& partial, DType dtype, bool open = false);
        // An open tensor of `dtype` whose terms are `partial`. Under terms_lock_.
        Tensor opened(const Tensor& partial, DType dtype);
        // Sums the terms of every open tensor there still is. Under terms_lock_.
        void close_terms();
        // One card's ceil(n / cards) of n, as a part of the work.
        double share(int64_t n) const;

        std::unique_ptr<Device> device_;
        const int cards_;
        const int64_t split_from_;
        const Rates rates_;
        Counters counters_;

        const bool looks_in_rows_;  // unless KOMOREBI_NN_LOOKUP_COPIES is 0
        std::mutex copies_lock_;
        std::vector<std::weak_ptr<Storage>> with_copies_;
        uint64_t clock_ = 0;

        // The weights of dealt().
        std::mutex dealing_lock_;
        std::map<std::tuple<int, int64_t, int64_t, bool>, Tensor> dealing_;

        // What an open tensor holds: its terms, then their sum.
        struct Terms;
        inline static std::atomic<int64_t> opens_{0};  // of them there are
        std::mutex terms_lock_;
        // Its lock. Who has it may wait for the cards.
        std::unique_lock<std::mutex> with_terms();
        std::vector<std::weak_ptr<Terms>> open_;  // in the order they were made
        int64_t open_bytes_ = 0;                  // of a card, since the last sum
    };

}  // namespace knn
