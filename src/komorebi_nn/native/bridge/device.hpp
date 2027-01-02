// What one implementation of the bridge provides: storage on its cards, and the calls.
// bridge/host is the reference; bridge/card is the Tenstorrent one.
//
// The Bridge (bridge.hpp) has checked every argument, chosen the placements and made
// the outputs before a call gets here, so:
// - An input is an Operand: a base tensor and one view of it a card. takes() says which
//   views a call can read (or map can write) as they lie; the Bridge makes every other
//   one contiguous first, with move(). An operand that is whole() is always taken.
// - An output is a tensor made by empty(), except where a call writes in place.
// - A call does the same work on every card, each on its own part. The parts fit one
//   another on each card, and no card needs what another holds: only exchange() and
//   download() take data from other cards. A part can be empty on a card; a whole
//   operand never is.
// - A call returns at once and runs in the order of the calls it shares tensors with. A
//   call that fails on a card calls fail() on its outputs' storages, and so on for the
//   calls that read them; or it throws Error at once. Other work goes on either way.
// - Calls come from more than one thread (torch runs a backward pass on its own).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "bridge/expr.hpp"
#include "bridge/tensor.hpp"
#include "kernels/common/tail.h"

namespace knn {

    using Operands = std::span<const Operand>;

    enum class ReduceOp : uint8_t { sum, mean, prod, max, min, argmax, argmin, var };
    // Of an element, for a norm: its square, its size; `largest`: the largest size.
    enum class NormTerm : uint8_t { square, size, largest };
    enum class ScanOp : uint8_t { sum, prod, max, min };
    enum class ScatterOp : uint8_t { put, add, mul, max, min };
    enum class WriteOp : uint8_t { put, add };

    // What a card ran for a call, in seconds of its own clock: when its queue had the
    // call, when it could start (what it waits for was done) and when it was done.
    struct Timed {
        const char* op;  // torch's operator; null: none (the device's own)
        const char* call;
        uint64_t number;  // of the call: the same on every card
        int card;
        uint32_t first, cores;  // the cores it ran on
        double came, started, ended;
        uint64_t exchange = 0;  // crossings::Exchange it belongs to; 0: to none
    };

    // An index into several dims as one is kOutside - d where it is outside dim d.
    constexpr int64_t kOutside = -(int64_t{1} << 30);

    // What a call says of an index outside a dim of size n.
    inline std::string outside(int64_t index, int64_t n) {
        if (index <= kOutside) {
            return "an index is outside dim " + std::to_string(kOutside - index);
        }
        return (
            "the index " + std::to_string(index) + " is outside a dim of size " +
            std::to_string(n)
        );
    }

    // The calls takes() is asked about. map_output: an output of map() written through
    // a view, in place.
    enum class Call : uint8_t {
        map,
        map_output,
        reduce,
        softmax,
        softmax_backward,
        normalize,
        normalize_backward,
        matmul,
        conv,
        conv_input_grad,
        conv_weight_grad,
        attention,
        attention_backward,
        max_pool,
        weigh,
        write,
        concat,
        gather,
        scatter,
        scan,
        sort,
        nonzero,
        search,
        nms,
        solve,
        count_
    };

    constexpr int64_t kSolveRows = 64;  // the most of a system that solve() takes

    // Whether the cards have a kernel for `call`: the one list, also for the host
    // device, which has them all and tells where a card would raise.
    constexpr bool on_cards(Call call) {
        switch (call) {
            case Call::conv_input_grad:
                return false;
            default:
                return true;
        }
    }

    // How fast one card works, for choosing where a call runs: a call takes as long as
    // the slower of the bytes it reads and writes and the numbers it multiplies; an
    // exchange `start` and the bytes that a card sends over `link`.
    struct Rates {
        double memory;      // bytes a second from and to a card's own memory
        double multiplies;  // of matmul, conv and attention, a second
        double link;        // bytes a second from one card to another, each way
        double start;       // seconds that an exchange costs whatever it carries
    };

    // A convolution's or a pooling's window, one value per spatial dim (1 to 3).
    // pad_low and pad_high are the elements added before and after the dim.
    struct Window {
        Dims stride, pad_low, pad_high, dilation;
        bool adjoint = false;  // of a gradient to x, or of a transposed convolution
    };

    // A transposed convolution's weight [I, O / groups, ..] as one at stride 1 to
    // `stride` images a dim: taps p, p + stride, .. make the pixels p, p + stride, ..
    struct Phases {
        int64_t groups = 0;  // of that convolution; 0: the weight is taken as it is
        int64_t joined = 1;  // of the weight's own in each, with zeros between them
        Dims stride, count;  // count: the phases made; those left out have no tap

        int64_t all() const {
            return count.count();
        }

        // The sizes [outputs, inputs, ..] of that convolution's weight.
        Dims sizes(const Dims& weight) const {
            Dims v{groups * all() * joined * weight[1], weight[0] / groups};
            for (int d = 2; d < weight.size(); ++d) {
                v.push_back((weight[d] + stride[d - 2] - 1) / stride[d - 2]);
            }
            return v;
        }

        bool operator==(const Phases&) const = default;
    };

    // What a resizing or an average takes of an image, one Axis a spatial dim, whose
    // weights are multiplied; without weights the largest of them, so with a tap each
    // the elements as they are. `id`: another for another.
    struct Weighing {
        struct Axis {
            int64_t in = 0, out = 0, taps = 0;
            std::vector<int32_t> from;  // [out, taps]: a place of in; -1: none
            std::vector<float> weight;
            // Of so many places side by side each lies in a plane of its own, `each`
            // channels in turn; the planes count with the last dim's the fastest.
            int64_t in_planes = 1, out_planes = 1;
        };

        int64_t id = 0;
        std::vector<Axis> axes;
        int64_t each = 0;  // 0: a plane's channels lie together
        // With places asked for, of one dim: where each window begins, outside too, and
        // how far its taps are apart.
        std::vector<int64_t> first{};
        int64_t step = 1;

        bool located() const {
            return !first.empty();
        }

        int64_t planes(bool out) const {
            int64_t all = 1;
            for (const Axis& axis : axes) {
                all *= out ? axis.out_planes : axis.in_planes;
            }
            return all;
        }
    };

    // What a product makes beside its result, or of it. `totals`: a new tensor [m], of
    // a product alone: the sums of a's rows, those of bf16 within 2^-10 of the sum of
    // their sizes. `scale` [.., 1, n], bf16, a row for each matrix of the result or for
    // all: its columns are taken times that before `plus` is added.
    struct Ending {
        Tensor totals{};
        Operand scale{};
    };

    // Which keys a query sees, and the scores' factor. `mask` (null: none) is broadcast
    // to [B, H, Sq, Sk]: a u8 mask keeps the keys that are not 0, a float mask is added
    // to the scores. causal: query r sees keys 0 .. r. offsets_q / offsets_k (empty:
    // none): B is 1 and the sequence dim holds sequences back to back, the k-th from
    // offsets[k] to offsets[k + 1]; a query sees the keys of its own sequence, with
    // causal the first min(Lk, r + 1 + Lk - Lq) of them. dropout: a weight is 0 where
    // its uniform number of `draw` is not below 1 - dropout, else over that; the
    // numbers count keys, heads, the batch, then queries.
    // One command of a program that joined the run after its load, and what puts the
    // device's own program back on the cores.
    struct OwnCall {
        struct Loaded {
            uint32_t field = 0, record = 0;  // what a load of it names
        };

        Loaded own, device;
        uint32_t handler = 0, cores = 0;  // its command
        // the device's handlers after its load (0: the class left its words alone) and
        // before that of another
        uint32_t clear = 0, settle = 0;
        // -1 - k: the address of tensor k on the card, the result behind the inputs
        std::vector<int64_t> arguments;
    };

    struct Attention {
        Operand mask;
        bool causal = false;
        double scale = 1;
        std::vector<int64_t> offsets_q, offsets_k;
        double dropout = 0;
        Draw draw{};
    };

    // The least scale the cards' attention takes.
    constexpr double kLeastScale = 0.01;

    // Bytes on the fullest card.
    struct Memory {
        int64_t allocated = 0, peak = 0, total = 0;
    };

    class Device {
    public:
        virtual ~Device() = default;

        virtual int cards() const = 0;
        // A short name of what runs the calls, e.g. "host" or "blackhole".
        virtual const char* kind() const = 0;

        // Whether a call's commands may be given again later, on other storages.
        // make(): a new tensor made of `from` alone, by calls that are the same for
        // every tensor that lies as it does. key: all else that they depend on.
        virtual Tensor made_of(
            [[maybe_unused]] const Tensor& from,
            [[maybe_unused]] std::span<const uint64_t> key,
            const std::function<Tensor()>& make
        ) {
            return make();
        }

        virtual bool keeps_calls() const {
            return false;
        }

        virtual Rates rates() const = 0;

        // Whether `call` can read `operand`, a view that is not whole(), as it lies.
        // The images of conv, its gradients and max_pool (x, grad) are always taken
        // channels last, a dense [N, H, W, C] seen as [N, C, H, W]; any other is asked
        // about, a whole() one too. What is not taken is moved: images to channels
        // last. `position`: which argument it is, counted from 0 in the call's order
        // below (attention's mask: after v; its backward's: after lse; map_output: 0
        // for the first output).
        virtual bool takes(Call call, int position, const Operand& operand) const = 0;

        // Whether gather() is faster out of a copy of `in`'s base in rows.
        virtual bool gains_in_rows(const Operand&, const Operand&, int) const {
            return false;
        }

        // The bits of a number of a convolution's weight that its products multiply,
        // under the calling thread's numerics, where all its operands are bf16; 0: all.
        // The Bridge rounds its copy of the weight to them.
        virtual int weight_bits() const {
            return 0;
        }

        // Whether the Bridge gives several groups of a bf16 convolution as one, zeros
        // in the weight between them; the last may be of more channels than x has.
        virtual bool joins_groups() const {
            return false;
        }

        // Whether there is a kernel for `call`; asked of the convolutions' gradients,
        // which the face else makes of conv and matmul.
        virtual bool runs(Call) const {
            return true;
        }

        // Whether attention() runs for one head's q [Sq, D] and v [Sk, Dv]; `plain`:
        // not both a mask and causal, a scale of 0.01 or more. Else the face composes
        // it of matmul and softmax.
        virtual bool attends(DType, const Dims&, const Dims&, bool) const {
            return true;
        }

        // The same of attention_backward(). Where it is false, no lse is asked for.
        virtual bool attends_backward(DType, const Dims&, const Dims&, bool) const {
            return true;
        }

        // Named counts since the start, for looking at what ran: calls by name ("move",
        // "map", ..), and what the implementation wants to show.
        virtual std::vector<std::pair<std::string, int64_t>> counts() const = 0;

        // Drops the plans that hold tables in a card's memory; false: there are none.
        virtual bool forget_plans() {
            return false;
        }

        // ---- storage ----

        // A tensor with undefined contents, in a layout of the device's choice; `rows`:
        // it is made of operands in rows, and calls keep that. It, and exchange, move,
        // write, concat and gather, raise OutOfMemory naming the bytes asked and free
        // when a card has no room; the same call may then be made again.
        virtual Tensor empty(
            DType dtype, const Dims& shape, Placement placement, bool rows = false
        ) = 0;
        // For the sum of `terms`, placed same: it lies in the same pages as they do,
        // whatever the layout a new tensor of its shape would get. combine() needs it.
        virtual Tensor empty_sum(const Tensor& terms, DType dtype) = 0;
        // Row-major host elements into every part of `out` (bfp8 / bfp4: from fp32).
        // `data` has been read when it returns.
        virtual void upload(const void* data, const Tensor& out) = 0;
        // The whole of `in` as row-major host elements (bfp8 / bfp4: as fp32), after
        // the calls that write it. From one card where every card holds it.
        virtual void download(const Tensor& in, void* data) = 0;
        // The values of `in` at the placement (and dtype) of `out`, between cards where
        // a part is elsewhere. From partial: the terms combined, rounded once to out's
        // dtype. Never to partial.
        // Several at once cross together, at the price of one start.
        virtual void exchange(
            std::span<const Tensor> in, std::span<const Tensor> out
        ) = 0;

        // The same for many at once: the terms of terms[k], placed partial, into
        // sums[k], placed same, from empty_sum(): one that does not lie as its terms
        // raises. All terms are of one dtype and one Combine, all sums of one dtype.
        virtual void combine(
            std::span<const Tensor> terms, std::span<const Tensor> sums
        ) = 0;

        // Waits for every call given so far. Raises nothing: failures stay on storages.
        virtual void wait() = 0;

        // wait(), raising the first call that did not end, as soon as it is given up.
        virtual void synchronize() {
            wait();
        }

        // on: waits for every call, then other threads' calls wait until hold(false):
        // the session gives the cards commands of its own meanwhile.
        virtual void hold(bool) {
        }

        // A mark in the order of the calls; whether every call before it is done; wait.
        virtual uint64_t event() = 0;
        virtual bool done(uint64_t event) = 0;
        virtual void wait(uint64_t event) = 0;

        // Runs `wait`, which waits for another thread, without what that one may need:
        // Python's lock.
        virtual void aside(const std::function<void()>& wait) const {
            wait();
        }

        // Ends the device once every call is done: it takes no more. Tensors may still
        // be freed after it.
        virtual void close() {
        }

        virtual Memory memory() = 0;
        virtual void reset_peak() = 0;
        // From now on the calls are timed, or no longer; the times since the last.
        virtual std::vector<Timed> time(bool on) = 0;
        // From now on every word of the cores' working memory is `word` before each
        // command, and of the storages between a call's commands when they are made; or
        // the former alone, before number `only` of the commands, from 0. Each then
        // runs by itself. Null: no longer.
        virtual void poison(
            std::optional<uint32_t> word, std::optional<int64_t> only
        ) = 0;

        // ---- map ----

        // outputs[k] = program(inputs), elementwise. An input's dim of size 1 is
        // broadcast (the ranks are equal). An output is a whole new tensor or a view
        // written in place, whose other elements keep their values. An input may be the
        // same view as an output; it never overlaps one otherwise.
        virtual void map(const Program& program, Operands inputs, Operands outputs) = 0;

        // ---- reduce ----

        // Over the dims in `dims` (bit d: dim d). `out` holds the kept dims' elements
        // in order; the reduced dims are there with size 1 or not at all. argmax and
        // argmin: the first position, row-major over the reduced dims. var: divided by
        // the count less `correction`. An `out` placed partial gets this card's term
        // (of a mean: its sum over the whole count).
        virtual void reduce(
            ReduceOp op,
            const Operand& in,
            uint32_t dims,
            double correction,
            const Tensor& out
        ) = 0;
        // Element k of `out`, an fp32: the term of all elements of inputs[k], at most
        // kMostNorms of them, none empty and all of one float dtype. An `out` placed
        // partial gets this card's term.
        static constexpr size_t kMostNorms = 72;
        virtual void norms(NormTerm term, Operands inputs, const Tensor& out) = 0;
        // A class of the user's own in Komorebi, its tensors whole and in tiles; its
        // arguments number the inputs, then the results.
        virtual void own(
            std::span<const OwnCall> each,
            std::span<const Tensor> inputs,
            std::span<const Tensor> outs
        ) = 0;
        virtual void softmax(
            const Operand& in, int dim, bool log, const Tensor& out
        ) = 0;
        // dx from the gradient g of softmax's result y: y (g - sum(g y)), of a
        // logarithm g - exp(y) sum(g).
        virtual void softmax_backward(
            const Operand& g, const Operand& y, int dim, bool log, const Tensor& dx
        ) = 0;
        // y = (x - mean) rstd weight + bias over the dims in `dims`, rstd being 1 /
        // sqrt(var + eps) and var the mean squared difference. `mean` null: mean is
        // taken as 0. weight and bias (null: none) have x's rank and broadcast. mean,
        // rstd: fp32, the dims of `dims` of size 1. y and dx are new tensors, seen as
        // x; y may be bf16 of an fp32 x. With a tail y is that function of it, and
        // nobody has what it was. With `ones` the weight is 1 and what is given.
        virtual void normalize(
            const Operand& x,
            const Operand& weight,
            const Operand& bias,
            uint32_t dims,
            bool centred,
            double eps,
            const Operand& y,
            const Operand& mean,
            const Operand& rstd,
            nn::Tail tail,
            bool ones
        ) = 0;
        // The mean and the variance, the mean squared difference, of x over `dims`:
        // fp32, those of size 1. What a normalisation split over cards combines.
        virtual void statistics(
            const Operand& x, uint32_t dims, const Operand& mean, const Operand& var
        ) = 0;
        // Its gradients from the gradient of y (dx, dweight, dbias: null where not
        // asked). dweight and dbias are summed over the dims where they have size 1,
        // and are this card's term when placed partial.
        virtual void normalize_backward(
            const Operand& grad,
            const Operand& x,
            const Operand& mean,
            const Operand& rstd,
            const Operand& weight,
            uint32_t dims,
            const Operand& dx,
            const Tensor& dweight,
            const Tensor& dbias
        ) = 0;

        // ---- contract ----

        // out [.., m, n] = a [.., m, k] b [.., k, n] + bias. A transposed operand is a
        // view with its last two strides swapped. a and out have one rank; b has it, or
        // is [k, n] for every matrix of a. Leading dims broadcast. bias (null: none):
        // [n]; plus (null: none), added too: as out, bf16 or fp32. b may be a block
        // float. Or a [t, m, k] and b [t, k, n], out [m, n]: the sum of the t products.
        // Ended as `end` says, where it says anything.
        virtual void matmul(
            const Operand& a,
            const Operand& b,
            const Operand& bias,
            const Operand& plus,
            const Ending& end,
            const Tensor& out
        ) = 0;

        // Whether matmul() of a [.., m, k], as each card has it, and a matrix [k, n] of
        // type `b` takes a row of factors before a sum sooner than a product and a map
        // would. `copied`: the row has to be laid out first.
        virtual bool scales_sooner(
            const Operand& a, DType b, int64_t n, DType out, bool biased, bool copied
        ) {
            return true;
        }

        // Whether matmul() makes the sums of a's rows sooner than reduce() would beside
        // it: a and b as each card has them.
        virtual bool totals_sooner(const Operand& a, const Operand& b, DType out) {
            return true;
        }

        // out [N, O, ..] of x [N, C, ..] and w [O, C / groups, ..]; bias (null): [O];
        // plus (null) as out. On each card the groups are x's channels there over w's
        // second size. out, like dx and max_pool's results, is a new tensor made
        // channels last.
        virtual void conv(
            const Operand& x,
            const Operand& w,
            const Operand& bias,
            const Operand& plus,
            const Window& window,
            const Operand& out
        ) = 0;
        // The gradients of conv() to x and to w, from the gradient of its output. An
        // output placed partial gets this card's term.
        virtual void conv_input_grad(
            const Operand& grad,
            const Operand& w,
            const Window& window,
            const Operand& dx
        ) = 0;
        virtual void conv_weight_grad(
            const Operand& grad,
            const Operand& x,
            const Window& window,
            const Operand& dw
        ) = 0;
        // out [B, H, Sq, Dv] = softmax(q k^T scale + mask) v of q [B, H, Sq, D], k [B,
        // Hk, Sk, D], v [B, Hk, Sk, Dv]; Hk divides H, each k head serving H / Hk query
        // heads in turn. lse (null: not asked): fp32 [B, H, Sq, 1], the log of the sum
        // of the exponentials of each query's scores. A query that sees no key gives 0.
        // Heads split from a projection [B, S, H D] are views of it; out, a new tensor,
        // lies in memory as q does where takes(attention, 4, out) allows it, so that
        // joining the heads again is a view too, else row-major. In the backward dq, dk
        // and dv lie as q, k and v do (positions 7, 8 and 9); dscores (null: not
        // asked), tiles [B, H, Sq, Sk] of q's dtype, is the gradient of the scores over
        // `scale`: times 1 / scale that of a mask, broadcast.
        virtual void attention(
            const Operand& q,
            const Operand& k,
            const Operand& v,
            const Attention& how,
            const Operand& out,
            const Tensor& lse
        ) = 0;
        virtual void attention_backward(
            const Operand& grad,
            const Operand& q,
            const Operand& k,
            const Operand& v,
            const Operand& out,
            const Operand& lse,
            const Attention& how,
            const Operand& dq,
            const Operand& dk,
            const Operand& dv,
            const Operand& dscores
        ) = 0;

        // Whether max_pool() takes images of `dtype` of these sizes, all of the spatial
        // dims; else the face composes it.
        virtual bool pools(
            DType,
            const Dims& /*in*/,
            const Dims& /*kernel*/,
            const Window&,
            const Dims& /*out*/
        ) {
            return true;
        }

        // The largest element under each window of x [N, C, ..]; padding never wins.
        // indices: i32, its row-major position in x's spatial dims (the first of
        // equals, the last NaN).
        virtual void max_pool(
            const Operand& x,
            const Dims& kernel,
            const Window& window,
            const Operand& out,
            const Operand& indices
        ) = 0;

        // Whether weigh() makes an image of `dtype` so; else the face composes it.
        virtual bool weighs(DType, const Weighing&) {
            return false;
        }

        // out [N, C, ..] of x, of one dtype: each pixel the sum of those that `how`
        // takes, times their weights, or without weights the largest of them. Images as
        // max_pool's; places, i32, where `how` is located.
        virtual void weigh(
            const Operand&, const Weighing&, const Operand&, const Operand& /*places*/
        ) {
            throw Error("this device weighs no images");
        }

        // ---- move ----

        // out = the elements of `in`, any view.
        virtual void move(const Operand& in, const Tensor& out) = 0;
        // Writes `value` through `target`, any view, in place; what the view leaves out
        // keeps its value, inside a page too. The view does not overlap itself.
        virtual void write(WriteOp op, const Operand& target, const Operand& value) = 0;
        // `in` itself in another shape of the same count, sharing its storage, when
        // each card's part holds its elements in the same places so (row: always); else
        // null.
        virtual Tensor relabel(
            const Tensor& in, const Dims& shape, Placement placement
        ) = 0;
        virtual void concat(Operands inputs, int dim, const Operand& out) = 0;
        // out = in at place `before`, `value` in the elements around it. Along a dim
        // where it is longer than in, out is on every card whole.
        virtual void pad(
            const Operand& in, const Dims& before, double value, const Tensor& out
        ) = 0;
        // out[.., i, ..] = in[.., index[.., i, ..], ..] along `dim`. index: i32, in's
        // rank; its other dims are in's, or 1 (one index for a whole row, plane, ..).
        // An index outside 0 .. n - 1 fails the call, naming the index and n.
        virtual void gather(
            const Operand& in, const Operand& index, int dim, const Tensor& out
        ) = 0;

        // ---- scatter, scan, order ----

        // target[.., index[.., i, ..], ..] op= source[.., i, ..] in place; index as in
        // gather(). put: of several sources for one place, the last in row-major order.
        virtual void scatter(
            ScatterOp op,
            const Tensor& target,
            const Operand& index,
            const Operand& source,
            int dim
        ) = 0;
        // Running sum, product, max or min along `dim`. indices (null: not asked; max
        // and min): the position of the running extreme, the last of equals.
        virtual void scan(
            ScanOp op,
            const Operand& in,
            int dim,
            const Tensor& out,
            const Tensor& indices
        ) = 0;
        // The first out.shape[dim] elements along `dim` in sorted order, and their
        // positions. Equal elements stay in order; NaN is larger than every number.
        virtual void sort(
            const Operand& in,
            int dim,
            bool descending,
            const Tensor& out,
            const Tensor& indices
        ) = 0;
        // The positions of the elements that are not 0, [n, rank] i32 in row-major
        // order. Waits, since n is a value. `in` is on every card.
        // For each element how many of its sorted line are less (right: nor equal), i32;
        // or whether one equals it, u8. `sorted`: one line for all, or a line for each of
        // the elements'.
        virtual void search(
            const Operand& sorted,
            const Operand& in,
            bool right,
            bool hits,
            const Tensor& out
        ) = 0;
        virtual Tensor nonzero(const Operand& in) = 0;
        // `boxes` [4, n] fp32, on every card: all x1, all y1, x2, y2, in order. `flags`
        // [n] i32: 1 where no earlier box that stays overlaps it more than `threshold`.
        virtual void nms(
            const Operand& boxes, double threshold, const Tensor& flags
        ) = 0;
        // out = X of a X = b, a [.., n, n] triangular, n at most kSolveRows, all fp32.
        // a's batch is b's, or 1 in some dims; its other triangle, and with `unit` its
        // diagonal, hold anything.
        virtual void solve(
            const Operand& a, const Operand& b, bool upper, bool unit, const Tensor& out
        ) = 0;
        // `in` written to `out`, of its shape and placement: one is a block float, the
        // other a bf16 or fp32. A block float rounds to nearest, ties to even; back it
        // is exact.
        virtual void recode(const Tensor& in, const Tensor& out) = 0;
    };

    // The reference: host memory, `cards` pretended cards of `bytes` each.
    // `card_raises` is called before a call that raises on a card.
    std::unique_ptr<Device> host_device(
        int cards, int64_t bytes, std::function<void()> card_raises = {}
    );

}  // namespace knn
