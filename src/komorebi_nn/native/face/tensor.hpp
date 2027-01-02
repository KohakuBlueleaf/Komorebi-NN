// tt tensors on the torch side: ordinary PyTorch tensors whose storage holds one tensor
// of the bridge. Views are PyTorch's own, sizes and strides over that storage.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ATen/ATen.h>

#include "bridge/bridge.hpp"

namespace knn::face {

    class Changing;  // face/random.hpp

    // For a few words of one storage, never longer: who has it asks for no other lock,
    // no card and no Python. Who waits for it lets go of Python's.
    class Latch {
    public:
        Latch() = default;
        // Of each storage its own.
        Latch(const Latch&) {
        }

        Latch& operator=(const Latch&) {
            return *this;
        }

        void lock() {
            if (taken_.exchange(true, std::memory_order_acquire)) {
                wait();
            }
        }

        void unlock() {
            taken_.store(false, std::memory_order_release);
        }

    private:
        void wait();

        std::atomic<bool> taken_{false};
    };

    // What the elements of a storage lie in, at one moment.
    struct Lies {
        Input base;
        at::ScalarType dtype = at::kByte;
        bool plain = false, shared = false;
    };

    // What a storage on tt holds. torch's strides count its elements in one order, that
    // of a CPU tensor; `base` says where they lie: read in row-major order, its view
    // gives them in that order. A convolution's result, channels last on the cards, is
    // so an ordinary contiguous [N, C, H, W] in torch. Null until the first write: a
    // new tensor costs nothing and gets its place from its first value.
    //
    // A read may lay the elements anew, and two threads may read one tensor: so whoever
    // reads takes lies(), once, and whoever lays anew what it has read calls relay().
    struct TtStorage {
        // First, so the device outlives base: a tensor may be freed after close().
        std::shared_ptr<Bridge> owner;
        // It may be open (Bridge::closed()): a gradient summed over the cards when it
        // is first read.
        Input base;
        // Held together with the storages that share base's memory, each a copy of the
        // others with nothing written since; the first write gives a base of its own.
        std::shared_ptr<bool> shared;
        // The dtype of its elements; complex64 is held, and named here, as float32
        // pairs. kByte with no base: made by size alone, never typed.
        at::ScalarType dtype = at::kByte;
        // Raw bytes written into the storage (torch.load), until its first typed use.
        at::Tensor pending;
        // Every element is this number and none is stored yet: on several cards a new
        // constant has no place until something is written into it or reads it.
        std::optional<double> constant;
        // A view could not be taken of what its elements lay in, so they were laid in
        // their own order; nothing lays them by taps or patches again (Map::whole()).
        bool plain = false;
        // The dim of its tensor that its values are split on over the cards, whatever
        // the calls that write them prefer; -1: none. placed: the user's choice, else the
        // library's, for want of room (Storage::Role).
        struct Along {
            int dim = -1;
            bool placed = false;
        };

        Along along = along_scope();
        // Its values are kept whole on every card (parameters).
        bool everywhere = everywhere_scope() && along.dim < 0;

        // Guards what is above it.
        mutable Latch latch;

        Lies lies() const;
        // Lays in `next` what lay in `was`; false, with nothing done: it lies in
        // something else by now. alone: nobody else has the memory of `next`.
        bool relay(
            const Input& was, Input next, bool plain = false, bool alone = false
        );

        // How often other threads than this one have laid a storage anew for a read.
        static uint64_t laid_by_others();

        // While true on this thread, new storages are `everywhere`.
        static bool& everywhere_scope();
        // While its dim is not -1 on this thread, new storages are split so.
        static Along& along_scope();
    };

    // The open device; opened on first use by komorebi_nn.device.
    Bridge& bridge();
    std::shared_ptr<Bridge> bridge_if_open();
    // Which one that is, without holding it: to be compared, for every call asks. What
    // is told by it holds its device, so no other comes to lie there.
    const Bridge* which_is_open();
    // Makes `device` the open one; raises when one is open already.
    void open_bridge(std::unique_ptr<Device> device, int64_t split_from);
    // Waits for every call, then closes the device.
    void close_bridge();
    // In a forked child: the open device stays its parent's, whose threads and card it
    // has not. It is no longer open here and nothing of it is freed. Whether one was.
    bool leave_bridge();

    // Raises, naming it, for an integer that 32 bits do not hold.
    void check_fits(int64_t v);
    // Raises, as torch does, for a number to be written that `type`, a small integer
    // type, does not hold.
    void check_holds(at::ScalarType type, const at::Scalar& v);
    // Raises NotImplementedError for `what`.
    [[noreturn]] void unsupported(const std::string& what);
    // Raises for a device other than tt:0.
    void only_device(c10::DeviceIndex index);

    // How a torch dtype is held on the cards; raises for one that is not.
    DType held_as(at::ScalarType dtype);
    // The torch dtype with the same bits as a held one, for host data.
    at::ScalarType host_type(DType dtype);

    Dims dims(at::IntArrayRef sizes);
    std::vector<int64_t> sizes_of(const Dims& d);

    c10::Allocator* allocator();
    TtStorage& storage_of(const at::Tensor& t);
    // Where a new value for `t` goes.
    Placement place_for(const at::Tensor& t, DType dtype, const Dims& shape);
    // `t` is kept whole on every card from now on, or need not be.
    void keep_everywhere(const at::Tensor& t, bool on);
    // `t` is split as `along` says from now on, and what it holds is moved there.
    void keep_split(const at::Tensor& t, TtStorage::Along along);
    // The storage holds `bytes`; what it held stays, 0 frees it.
    void resize_storage(c10::StorageImpl* storage, size_t bytes);

    // OutOfMemory where the cards together have not the memory for `count` elements: a
    // result is asked for before its values are planned, or computed on the host.
    void check_room(int64_t count, at::ScalarType dtype);
    // A new tt tensor: with nothing written, or holding `t`, whose base is a tensor of
    // its own. blank() checks its room, unchecked() not.
    at::Tensor blank(at::IntArrayRef sizes, at::ScalarType dtype);
    at::Tensor unchecked(at::IntArrayRef sizes, at::ScalarType dtype);
    at::Tensor make(const Input& t, at::ScalarType dtype);
    // The same in another shape of t's count.
    at::Tensor make(const Input& t, at::IntArrayRef sizes, at::ScalarType dtype);

    // `t` as a call reads it; raises for complex64. elements(): of a complex64 tensor
    // its pairs, with a last dim of 2.
    Input input(const at::Tensor& t);
    Input elements(const at::Tensor& t);
    // input(), but a block float as it is: for a product's matrix.
    Input factor(const at::Tensor& t);
    // The elements of `in` in row-major order, in a storage that lies in `shape`.
    Tensor laid_as(const Dims& shape, const Input& in);
    // input() of an image: one kept as a view of another tensor, as channels_last makes
    // them, is laid out once, not by every convolution that reads it.
    Input image(const at::Tensor& t);
    // The weight [O, C, ..] of a convolution over patches as the matrix [O, .. C]: it
    // lies so from then on. None: a view of it was taken that needs its rows.
    std::optional<Tensor> patches(const at::Tensor& w);
    // `t` as something to write through; its storage gets a base when it has none.
    Input place_of(const at::Tensor& t);
    // Writes `value`, of t's sizes and dtype, through `t`; add: sums where t overlaps.
    void write_into(const at::Tensor& t, WriteOp op, const Input& value);
    // Where the elements of `t` are in its storage; a complex one is two, its last dim.
    View view_of(const at::Tensor& t);
    // `t` is its whole storage in row-major order; or in any order of its dims.
    bool covers(const at::Tensor& t);
    bool fills(const at::Tensor& t);
    // Makes `t` this number everywhere without storing it, where that is allowed.
    bool hold_constant(const at::Tensor& t, double value);
    // The number that every element of `t` is, when none is stored.
    std::optional<double> constant_of(const at::Tensor& t);
    // Each is all of its storage, and these hold the same elements at the same places
    // of memory alike: one can take the other's.
    bool lies_as(const at::Tensor& a, const at::Tensor& b);
    // Nothing has been written to the storage of `t`.
    bool is_blank(const at::Tensor& t);

    // `value`, over a base of its own, written into `dst`; cast when it is held in
    // another dtype. A dst with nothing written yet takes the value as it lies.
    void settle(const at::Tensor& dst, const Input& value);
    // Marks that `to` holds the memory of `from`: the first write gives it its own.
    void share(TtStorage& from, TtStorage& to);
    // Makes `dst`, with nothing written yet, a copy of `src`, of its sizes and dtype.
    void copy_whole(const at::Tensor& dst, const at::Tensor& src);
    // Makes the storage of `dst` a copy of that of `src`, of as many bytes.
    void copy_storage(const at::Tensor& dst, const at::Tensor& src);

    // The storage of `t` with its terms summed, when it is open: before any read.
    TtStorage& closed(const at::Tensor& t);
    // All that the storage of `t` holds is about to be overwritten: open terms, never
    // read, are dropped.
    void overwritten(const at::Tensor& t);
    // out = `in`, an open bf16 tensor, cast to fp32: open too. False, with nothing
    // done, where that cannot be.
    bool widened(const at::Tensor& out, const at::Tensor& in);
    // out = f(a, b), linear in both (b: null for none), on the terms of open tensors:
    // the result is open too. False, with nothing done, where that cannot be.
    bool on_terms(
        const at::Tensor& out,
        const at::Tensor& a,
        const at::Tensor* b,
        const std::function<Value(Value, Value)>& f
    );

    // Resizes an out= argument as torch does: throws InputResized where it is an input
    // as well, and raises where a result of `type` is not cast to its dtype.
    void fit(
        const at::Tensor& out,
        at::IntArrayRef sizes,
        std::optional<at::ScalarType> type = {}
    );

    struct InputResized {};

    // Whether a tensor is an input of the call under way on this thread.
    struct Reads {
        bool (*among)(const void* args, const at::Tensor& t) = nullptr;
        const void* args = nullptr;
    };

    Reads& current_reads();

    // Reduced dims as the bridge's bits; no dims: all.
    uint32_t dim_bits(at::OptionalIntArrayRef dim, int64_t rank);

    // The value of a wrapped number or any 0-dim CPU tensor; null for others.
    std::optional<at::Scalar> number(const at::Tensor& t);

    // One map over torch tensors. Values are f for floating and i for integer dtypes;
    // what is written is converted as torch converts.
    class Map {
    public:
        // For results of `out`'s sizes.
        explicit Map(const at::Tensor& out);
        // `complex`: the results are complex64, written as pairs.
        explicit Map(at::IntArrayRef sizes, bool complex = false);
        Map(const Map&) = delete;
        Map& operator=(const Map&) = delete;

        // The elements of `t`, broadcast; of a 0-dim CPU tensor, its number.
        Value operator()(const at::Tensor& t);
        Value operator()(const Input& t);
        // The same as an f; and as what `common` is computed in.
        Value f(const at::Tensor& t);
        Value as(const at::Tensor& t, at::ScalarType common);
        // The real and the imaginary part of `t` (0 for a real tensor).
        std::pair<Value, Value> pair(const at::Tensor& t);

        Value number(const at::Scalar& s, at::ScalarType common);
        Value f(double v);
        Value i(double v);
        // Number `k` of `some`: another at the next call, which the plan is kept for.
        Value f(const Changing& some, size_t k);
        // The coordinate along `dim` (torch's numbering), an i.
        Value index(int64_t dim);
        // A random number for each element.
        Value draw(RandomKind kind, const Draw& how);

        // The sizes drawn for, a complex result's pairs with them.
        const Dims& shape() const {
            return shape_;
        }

        // Writes `v` into `dst`, of the map's sizes.
        void to(const at::Tensor& dst, Value v);
        void to(const at::Tensor& dst, Value re, Value im);
        // A new tensor for `v`, written when the map runs.
        at::Tensor make(at::ScalarType dtype, Value v);
        void run();

        // Runs the map for one value: into a new torch tensor, or one of the bridge.
        at::Tensor result(at::ScalarType dtype, Value v);
        Input held(DType dtype, Value v);

    private:
        Value read(const Input& in);
        void whole(const at::Tensor& dst, Value v);

        std::vector<int64_t> sizes_;
        bool complex_;
        Dims shape_;  // the sizes, and the pairs' 2
        Expr expr_;
        std::vector<Input> inputs_;
        std::vector<std::pair<at::Tensor, Value>> seen_;

        struct Target {
            at::Tensor dst;
            Input into;  // null: dst's storage takes the result
            DType dtype;
            bool anew = false;  // `into` is to be the storage's base, by taps or patches
        };

        // What a result written over all of `dst` goes into, where the storage is to
        // lie by taps or by patches; else null.
        Input laid_for(const at::Tensor& dst) const;

        std::vector<Target> targets_;
        // The first tensor written is a weight: how all that are written whole will
        // lie.
        enum class Form { any, taps, patches, plain } form_ = Form::any;
    };

    // A value as `dtype` stores it: an f, or an i wrapped to the dtype's width.
    Value stored(Value v, at::ScalarType dtype);

    // `t` in the bridge's dtype, readable until `t` is next written.
    Input cast(const at::Tensor& t, DType dtype);

    // a b + bias + plus by one call of the device, and the same of a convolution;
    // plus is of the result's shape. `type`: the result's, else a's or x's.
    at::Tensor matmul_plus(
        const at::Tensor& a,
        const at::Tensor& b,
        const std::optional<at::Tensor>& bias,
        const at::Tensor& plus,
        std::optional<at::ScalarType> type = {}
    );
    // a b + bias + plus, by one call: for a graph that sees that nobody else reads the
    // product. `type`: the result's, else a's. With a `scale`, a row for all matrices
    // or for each: (a b + bias) scale + plus.
    at::Tensor product(
        const at::Tensor& a,
        const at::Tensor& b,
        const std::optional<at::Tensor>& bias,
        const std::optional<at::Tensor>& plus,
        std::optional<at::ScalarType> type = {},
        const std::optional<at::Tensor>& scale = {}
    );
    at::Tensor conv_plus(
        const at::Tensor& x,
        const at::Tensor& w,
        const std::optional<at::Tensor>& bias,
        const at::Tensor& plus,
        at::IntArrayRef stride,
        at::IntArrayRef padding,
        at::IntArrayRef dilation,
        int64_t groups,
        std::optional<at::ScalarType> type = {}
    );

    // torch's gradients of a linear and of a convolution, the weight's and the bias'
    // made in `type`: the sums are kept in fp32, so a cast behind would round twice.
    std::tuple<at::Tensor, at::Tensor, at::Tensor> linear_gradients(
        const at::Tensor& x,
        const at::Tensor& grad,
        const at::Tensor& w,
        std::array<bool, 3> wanted,
        at::ScalarType type
    );
    std::tuple<at::Tensor, at::Tensor, at::Tensor> convolution_gradients(
        const at::Tensor& grad,
        const at::Tensor& x,
        const at::Tensor& w,
        at::IntArrayRef stride,
        at::IntArrayRef padding,
        at::IntArrayRef dilation,
        bool transposed,
        int64_t groups,
        std::array<bool, 3> wanted,
        at::ScalarType type
    );

    // A check of values in a trace, which cannot read them (one_hot's classes): 0, of
    // `type`. Where `right` is false the card says so, and what reads the 0 fails.
    at::Tensor asserted(
        const at::Tensor& right, std::string_view message, at::ScalarType type
    );

    // torch's group_norm and, with a `tail`, that function of it in the same call: for
    // a graph that sees that nobody else reads the norm's own result.
    at::Tensor group_norm(
        const at::Tensor& x,
        int64_t groups,
        const std::optional<at::Tensor>& weight,
        const std::optional<at::Tensor>& bias,
        double eps,
        nn::Tail tail
    );

    // A layer norm over the last dim, or without `center` an RMS norm, and its mean and
    // 1 / std; y is of `type`. The weight and the bias broadcast with x: a row for each
    // matrix too. With `ones` the weight is 1 and what is given; without `keep` y is
    // all that is made.
    std::tuple<at::Tensor, at::Tensor, at::Tensor> norm_of_rows(
        const at::Tensor& x,
        const std::optional<at::Tensor>& weight,
        const std::optional<at::Tensor>& bias,
        double eps,
        at::ScalarType type,
        bool ones,
        bool center,
        bool keep
    );

}  // namespace knn::face
