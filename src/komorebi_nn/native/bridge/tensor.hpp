// What a tensor is below the face: dtype, shape, layout, placement over the cards and
// storage. Plain C++: no torch and no Komorebi types.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace knn {

    // What a call raises: a refused argument at the call, or the failure of an earlier
    // call at the first use of its result. The device goes on after either.
    struct Error : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    // The device has no kernel for a call.
    struct Unsupported : Error {
        using Error::Error;
    };

    // A card has no room for a tensor.
    struct OutOfMemory : Error {
        using Error::Error;
    };

    constexpr int kMaxRank = 8;

    // A shape, a stride list or a list of dims: at most kMaxRank values, no allocation.
    class Dims {
    public:
        Dims() = default;

        Dims(std::initializer_list<int64_t> v) : Dims(v.begin(), v.end()) {
        }

        template <class It>
        Dims(It first, It last) {
            for (; first != last; ++first) {
                push_back(*first);
            }
        }

        static Dims filled(int n, int64_t value) {
            Dims d;
            for (int i = 0; i < n; ++i) {
                d.push_back(value);
            }
            return d;
        }

        void push_back(int64_t v) {
            if (n_ == kMaxRank) {
                throw Error("tensors have at most 8 dimensions on tt");
            }
            v_[n_++] = v;
        }

        void insert(int at, int64_t v) {
            push_back(0);
            for (int i = n_ - 1; i > at; --i) {
                v_[i] = v_[i - 1];
            }
            v_[at] = v;
        }

        void erase(int at) {
            for (int i = at; i + 1 < n_; ++i) {
                v_[i] = v_[i + 1];
            }
            --n_;
        }

        int size() const {
            return n_;
        }

        bool empty() const {
            return n_ == 0;
        }

        int64_t& operator[](int i) {
            return v_[i];
        }

        int64_t operator[](int i) const {
            return v_[i];
        }

        int64_t back() const {
            return v_[n_ - 1];
        }

        const int64_t* begin() const {
            return v_.data();
        }

        const int64_t* end() const {
            return v_.data() + n_;
        }

        bool operator==(const Dims& o) const {
            return n_ == o.n_ && std::equal(begin(), end(), o.begin());
        }

        // The number of elements of this shape.
        int64_t count() const {
            int64_t n = 1;
            for (int64_t v : *this) {
                n *= v;
            }
            return n;
        }

        // The strides, in elements, of this shape stored in row-major order.
        Dims strides() const {
            Dims s = *this;
            int64_t step = 1;
            for (int i = n_ - 1; i >= 0; --i) {
                s[i] = step;
                step *= v_[i];
            }
            return s;
        }

        std::string str() const {
            std::string s = "[";
            for (int i = 0; i < n_; ++i) {
                s += (i ? ", " : "") + std::to_string(v_[i]);
            }
            return s + "]";
        }

    private:
        std::array<int64_t, kMaxRank> v_{};
        int n_ = 0;
    };

    // How an element is stored. bf16 and fp32 are floats, i32 and u8 integers. bfp8 and
    // bfp4 are weights only: 16 elements in a row share an exponent and keep 7 or 3
    // bits and a sign each. The torch side holds int64, int16 and int8 as i32, bool as
    // u8 (0 or 1), float16 as bf16 and float64 as fp32. An integer from the host
    // outside i32, scalar or upload, is an error naming it; arithmetic wraps at 32
    // bits.
    enum class DType : uint8_t { bf16, fp32, i32, u8, bfp8, bfp4 };

    inline bool is_float(DType t) {
        return t != DType::i32 && t != DType::u8;
    }

    inline bool is_block_float(DType t) {
        return t == DType::bfp8 || t == DType::bfp4;
    }

    const char* name(DType t);

    // Bytes `count` elements take side by side (a block float: with exponents).
    int64_t bytes_of(DType t, int64_t count);

    // Both hold 1024 elements a page. tile: the last two dims in 32 x 32 tiles, padded,
    // a page a tile. row: dense, element l of the row-major order being element l %
    // 1024 of page l / 1024. A device picks the layout of every tensor it makes.
    enum class Layout : uint8_t { tile, row };

    constexpr int64_t kPageElements = 1024;

    // Which part of a tensor each card holds. same: all of it, on every card. one: all
    // of it, on card `at`. split: a range of dim `at` (extent()). partial: a term of
    // every element, the value being the terms' sum, max or min: inside a call, and in
    // a result that is still open (Bridge::closed()).
    struct Placement {
        enum Kind : uint8_t { kSame, kOne, kSplit, kPartial };

        enum Combine : uint8_t { kSum, kMax, kMin };

        Kind kind = kSame;
        int at = 0;
        Combine combine = kSum;

        static Placement same() {
            return {};
        }

        static Placement one(int card) {
            return {kOne, card};
        }

        static Placement split(int dim) {
            return {kSplit, dim};
        }

        static Placement partial(Combine c = kSum) {
            return {kPartial, 0, c};
        }

        bool operator==(const Placement&) const = default;

        std::string str() const;
    };

    // The range of a split dim of size n that card c of `cards` holds: ceil(n / cards)
    // elements each, the last cards fewer or none.
    struct Range {
        int64_t begin = 0, size = 0;
    };

    inline Range extent(int64_t n, int cards, int c) {
        const int64_t k = (n + cards - 1) / cards;
        const int64_t begin = std::min(n, c * k);
        return {begin, std::min(n, begin + k) - begin};
    }

    // An allocation on every card it is on; a device derives its own. The memory goes
    // back when the last Tensor of it is gone, for calls queued after its last use.
    class Storage {
    public:
        virtual ~Storage() {
            delete failure_.load();
        }

        // The message of the call that failed to write this storage; null when none
        // did.
        const std::string* failure() const {
            return failure_.load(std::memory_order_acquire);
        }

        // Marks the storage failed; the first message stays.
        void fail(std::string message) {
            auto* fresh = new std::string(std::move(message));
            const std::string* none = nullptr;
            if (!failure_.compare_exchange_strong(none, fresh)) {
                delete fresh;
            }
        }

        Storage() = default;
        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;

        // What a call may do about where it lies. data: it follows the calls. weight:
        // it stays whole on every card. placed: it stays where the user put it, and
        // other operands go to it. spread: a weight that the library split because no
        // card has room for all; a call takes it where it is or gathers it, whichever
        // is sooner.
        enum class Role : uint8_t { data, weight, placed, spread };
        std::atomic<Role> role{Role::data};

        // The Bridge's: copies of this storage's tensors at other placements, kept
        // until it is written or a card has no room. A device does not look at them.
        struct Copies;
        std::shared_ptr<Copies> copies;
        // The next lookup by an index reads a copy in rows (Bridge::looked_up).
        std::atomic<bool> by_rows{false};

    private:
        std::atomic<const std::string*> failure_{nullptr};
    };

    struct Tensor {
        DType dtype = DType::fp32;
        Layout layout = Layout::row;
        Placement placement;
        Dims shape;
        std::shared_ptr<Storage> storage;
        int64_t offset = 0;  // bytes into each card's allocation, whole pages

        explicit operator bool() const {
            return storage != nullptr;
        }

        int64_t count() const {
            return shape.count();
        }

        // The part card `card` of `cards` holds: its shape, and its first element's
        // position in the whole tensor.
        Dims local(int cards, int card) const {
            Dims s = shape;
            if (placement.kind == Placement::kSplit) {
                s[placement.at] = extent(shape[placement.at], cards, card).size;
            } else if (placement.kind == Placement::kOne && placement.at != card) {
                s = s.empty() ? Dims{0} : Dims::filled(s.size(), 0);
            }
            return s;
        }

        Dims start(int cards, int card) const {
            Dims s = Dims::filled(shape.size(), 0);
            if (placement.kind == Placement::kSplit) {
                s[placement.at] = extent(shape[placement.at], cards, card).begin;
            }
            return s;
        }
    };

    // A strided view of a tensor, torch's: element (i, j, ..) is element offset + i
    // strides[0] + j strides[1] + .. of the tensor's row-major order. A stride may be 0
    // (an expanded dim), negative (a flip) or make elements overlap (windows).
    struct View {
        Dims sizes, strides;
        int64_t offset = 0;

        // The same elements in the same order. The stride of a dim of one element is
        // not asked: no element is a step away, and torch has it as it came about.
        bool operator==(const View& o) const {
            bool same = sizes == o.sizes && offset == o.offset;
            for (int i = 0; same && i < sizes.size(); ++i) {
                same = sizes[i] == 1 || strides[i] == o.strides[i];
            }
            return same;
        }

        static View whole(const Dims& shape) {
            return {shape, shape.strides(), 0};
        }
    };

    // What a call reads: a tensor, or a view of one. How a view is read (in place, or
    // made contiguous first) is the bridge's business.
    struct Input {
        Tensor base;
        View view;

        Input() = default;

        Input(const Tensor& t) : base(t), view(View::whole(t.shape)) {
        }

        Input(const Tensor& t, View v) : base(t), view(std::move(v)) {
        }

        explicit operator bool() const {
            return static_cast<bool>(base);
        }

        const Dims& shape() const {
            return view.sizes;
        }

        DType dtype() const {
            return base.dtype;
        }
    };

    // What a device reads or writes: a view of `base` as a tensor of `shape` placed at
    // `placement`. views[c] is card c's, over the part of `base` that card holds, of
    // the sizes of the operand's part there (one of them 0 where it has none).
    struct Operand {
        Tensor base;
        Dims shape;
        Placement placement;
        std::vector<View> views;

        Operand() = default;

        // All of `t`, on `cards` cards.
        Operand(const Tensor& t, int cards) :
            base(t), shape(t.shape), placement(t.placement) {
            for (int c = 0; t && c < cards; ++c) {
                views.push_back(View::whole(t.local(cards, c)));
            }
        }

        explicit operator bool() const {
            return static_cast<bool>(base);
        }

        DType dtype() const {
            return base.dtype;
        }

        // Card `card`'s part, and its first element's position in the whole operand.
        const Dims& local(int card) const {
            return views[card].sizes;
        }

        Dims start(int card) const {
            Dims s = Dims::filled(shape.size(), 0);
            if (placement.kind == Placement::kSplit) {
                const int cards = static_cast<int>(views.size());
                s[placement.at] = extent(shape[placement.at], cards, card).begin;
            }
            return s;
        }

        // It is `base` itself on every card, not a view of it.
        bool whole() const {
            const int cards = static_cast<int>(views.size());
            for (int c = 0; c < cards; ++c) {
                if (!(views[c] == View::whole(base.local(cards, c)))) {
                    return false;
                }
            }
            return shape == base.shape;
        }
    };

}  // namespace knn
