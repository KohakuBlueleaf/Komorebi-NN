// tt tensors on the torch side: ordinary PyTorch tensors whose storage holds one tensor
// of the bridge. Views are PyTorch's own, sizes and strides over that storage.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ATen/ATen.h>

#include "bridge/bridge.hpp"

namespace knn::face {

    // What a storage on tt holds. `base` is null until the first write, so that a new
    // tensor costs nothing and gets its place from its first value.
    struct TtStorage {
        Tensor base;
        // The dtype of its elements; complex64 is held, and named here, as float32
        // pairs. kByte with no base: made by size alone, never typed.
        at::ScalarType dtype = at::kByte;
        // Raw bytes written into the storage (torch.load), until its first typed use.
        at::Tensor pending;
        std::shared_ptr<Bridge> owner;
        // Its values are kept whole on every card (parameters).
        bool everywhere = everywhere_scope();

        // While true on this thread, new storages are `everywhere`.
        static bool& everywhere_scope();
    };

    // The open device, opened with the defaults on first use.
    Bridge& bridge();
    std::shared_ptr<Bridge> bridge_if_open();
    // Opens `kind` ("host") with `cards` cards; raises when one is open already.
    void open_bridge(
        const std::string& kind, int cards, int64_t split_from, int64_t memory
    );
    void close_bridge();

    // Raises NotImplementedError for `what`.
    [[noreturn]] void unsupported(const std::string& what);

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
    // The storage holds `bytes`; what it held stays, 0 frees it.
    void resize_storage(c10::StorageImpl* storage, size_t bytes);

    // A new tt tensor: with nothing written, or holding `t`, a tensor of its own.
    at::Tensor blank(at::IntArrayRef sizes, at::ScalarType dtype);
    at::Tensor make(Tensor t, at::ScalarType dtype);
    at::Tensor make(Tensor t, at::IntArrayRef sizes, at::ScalarType dtype);

    // `t` as a call reads it. Complex64: with a last dim of 2, the pairs.
    Input input(const at::Tensor& t);
    // `t` as something to write through; its storage gets a base when it has none.
    Input place_of(const at::Tensor& t);
    // `t` covers its whole storage in order, so that a tensor can become its base.
    bool covers(const at::Tensor& t);
    // Nothing has been written to the storage of `t`.
    bool is_blank(const at::Tensor& t);

    // `value`, a tensor of its own with `dst`'s element count, written into `dst`; cast
    // when it is held in another dtype.
    void settle(const at::Tensor& dst, const Tensor& value);

    // Resizes an out= argument as torch does.
    void fit(const at::Tensor& out, at::IntArrayRef sizes);

    // Reduced dims as the bridge's bits; no dims: all.
    uint32_t dim_bits(at::OptionalIntArrayRef dim, int64_t rank);

    // The value of a wrapped number or any 0-dim CPU tensor; null for others.
    std::optional<at::Scalar> number(const at::Tensor& t);

    // One map over torch tensors. Values are f for floating and i for integer dtypes;
    // what is written is converted as torch converts.
    class Map {
    public:
        // For results of `out`'s sizes, computed in the order its elements lie.
        explicit Map(const at::Tensor& out);
        // `complex`: the results are complex64, written as pairs.
        explicit Map(at::IntArrayRef sizes, bool complex = false);
        Map(const Map&) = delete;
        Map& operator=(const Map&) = delete;

        // The elements of `t`, broadcast; of a 0-dim CPU tensor, its number.
        Value operator()(const at::Tensor& t);
        Value operator()(const Tensor& t);
        // The same as an f; and as what `common` is computed in.
        Value f(const at::Tensor& t);
        Value as(const at::Tensor& t, at::ScalarType common);
        // The real and the imaginary part of `t` (0 for a real tensor).
        std::pair<Value, Value> pair(const at::Tensor& t);

        Value number(const at::Scalar& s, at::ScalarType common);
        Value f(double v);
        Value i(double v);
        // The coordinate along `dim` (torch's numbering), an i.
        Value index(int64_t dim);

        // Writes `v` into `dst`, of the map's sizes.
        void to(const at::Tensor& dst, Value v);
        void to(const at::Tensor& dst, Value re, Value im);
        // A new tensor for `v`, written when the map runs.
        at::Tensor make(at::ScalarType dtype, Value v);
        void run();

        // Runs the map for one value: into a new torch tensor, or a bridge tensor.
        at::Tensor result(at::ScalarType dtype, Value v);
        Tensor held(DType dtype, Value v);

    private:
        Value read(const Input& in);
        void write(const Input& to, Value v, at::ScalarType dtype);

        std::vector<int64_t> sizes_;
        std::vector<int> order_;  // torch's dims in the order the map runs them
        bool complex_;
        Dims shape_;  // in that order, and the pairs' 2
        Expr expr_;
        std::vector<Input> inputs_;
        std::vector<std::pair<at::Tensor, Value>> seen_;
        struct Target {
            at::Tensor whole;  // set: its storage takes the result
            Input into;
            DType dtype;
        };
        std::vector<Target> targets_;
    };

    // A value as `dtype` stores it: an f, or an i wrapped to the dtype's width.
    Value stored(Value v, at::ScalarType dtype);

    // `t` in the bridge's dtype, readable until `t` is next written.
    Tensor cast(const at::Tensor& t, DType dtype);

}  // namespace knn::face
