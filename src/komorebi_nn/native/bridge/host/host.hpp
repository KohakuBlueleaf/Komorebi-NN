// The reference implementation of a Device: every pretended card's part in host memory,
// each call done when it returns. Plain loops: sums in float64, a map's steps in fp32.
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <vector>

#include "bridge/device.hpp"

namespace knn::host {

    // What a tail makes of a number.
    inline double ended(nn::Tail tail, double x) {
        switch (tail) {
            case nn::Tail::Silu:
                return x / (1 + std::exp(-x));
            case nn::Tail::Gelu:
                return x * std::erfc(x * -std::sqrt(0.5)) / 2;
            case nn::Tail::Relu:
                return x < 0 ? 0 : x;
            default:
                return x;
        }
    }

    struct HostStorage;

    class HostDevice final : public Device {
    public:
        HostDevice(int cards, int64_t bytes, std::function<void()> card_raises) :
            cards_(cards), memory_{0, 0, bytes}, card_raises_(std::move(card_raises)) {
        }

        int cards() const override {
            return cards_;
        }

        const char* kind() const override {
            return "host";
        }

        Tensor empty(DType, const Dims&, Placement, bool = false) override;
        Tensor empty_sum(const Tensor& terms, DType dtype) override;
        void upload(const void*, const Tensor&) override;
        void download(const Tensor&, void*) override;
        void exchange(std::span<const Tensor>, std::span<const Tensor>) override;
        void combine(std::span<const Tensor>, std::span<const Tensor>) override;

        void wait() override {
        }

        uint64_t event() override {
            return 0;
        }

        bool done(uint64_t) override {
            return true;
        }

        void wait(uint64_t) override {
        }

        Memory memory() override;
        void reset_peak() override;
        std::vector<Timed> time(bool on) override;
        void poison(std::optional<uint32_t> word, std::optional<int64_t> only) override;

        Rates rates() const override;

        bool takes(Call, int, const Operand&) const override {
            return true;
        }

        bool runs(Call call) const override {
            asked() = call;
            return true;
        }

        std::vector<std::pair<std::string, int64_t>> counts() const override;

        void map(const Program&, Operands, Operands) override;
        void reduce(ReduceOp, const Operand&, uint32_t, double, const Tensor&) override;
        void norms(NormTerm, Operands, const Tensor&) override;
        void own(
            std::span<const OwnCall>, std::span<const Tensor>, std::span<const Tensor>
        ) override;
        void softmax(const Operand&, int, bool, const Tensor&) override;
        void softmax_backward(
            const Operand&, const Operand&, int, bool, const Tensor&
        ) override;
        void normalize(
            const Operand&,
            const Operand&,
            const Operand&,
            uint32_t,
            bool,
            double,
            const Operand&,
            const Operand&,
            const Operand&,
            nn::Tail tail,
            bool ones
        ) override;
        void statistics(
            const Operand& x, uint32_t dims, const Operand& mean, const Operand& var
        ) override;
        void normalize_backward(
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            uint32_t,
            const Operand&,
            const Tensor&,
            const Tensor&
        ) override;
        void matmul(
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Ending&,
            const Tensor&
        ) override;
        void conv(
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Window&,
            const Operand&
        ) override;
        void conv_input_grad(
            const Operand&, const Operand&, const Window&, const Operand&
        ) override;
        void conv_weight_grad(
            const Operand&, const Operand&, const Window&, const Operand&
        ) override;
        void attention(
            const Operand&,
            const Operand&,
            const Operand&,
            const Attention&,
            const Operand&,
            const Tensor&
        ) override;
        void attention_backward(
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Attention&,
            const Operand&,
            const Operand&,
            const Operand&,
            const Operand&
        ) override;
        void max_pool(
            const Operand&, const Dims&, const Window&, const Operand&, const Operand&
        ) override;
        bool weighs(DType dtype, const Weighing& how) override;
        void weigh(
            const Operand& x,
            const Weighing& how,
            const Operand& out,
            const Operand& places
        ) override;
        void move(const Operand&, const Tensor&) override;
        void write(WriteOp, const Operand&, const Operand&) override;
        Tensor relabel(const Tensor&, const Dims&, Placement) override;
        void concat(Operands, int, const Operand&) override;
        void pad(const Operand&, const Dims&, double, const Tensor&) override;
        void gather(const Operand&, const Operand&, int, const Tensor&) override;
        void scatter(
            ScatterOp, const Tensor&, const Operand&, const Operand&, int
        ) override;
        void scan(ScanOp, const Operand&, int, const Tensor&, const Tensor&) override;
        void sort(const Operand&, int, bool, const Tensor&, const Tensor&) override;
        void search(
            const Operand&, const Operand&, bool, bool, const Tensor&
        ) override;
        Tensor nonzero(const Operand&) override;
        void nms(const Operand&, double, const Tensor&) override;
        void solve(const Operand&, const Operand&, bool, bool, const Tensor&) override;
        void recode(const Tensor&, const Tensor&) override;

    private:
        friend struct HostStorage;

        void exchange_one(const Tensor& in, const Tensor& out);
        void count(const char* what, int64_t n = 1);

        // Tells of `call` where no card has its kernel and nobody asked runs() just
        // before: who asks has another way.
        void tell(Call call) const {
            const bool known = std::exchange(asked(), Call::count_) == call;
            if (!on_cards(call) && !known && card_raises_) {
                card_raises_();
            }
        }

        static Call& asked() {
            thread_local Call last = Call::count_;
            return last;
        }

        void multiplied(int card, int64_t n);

        const int cards_;
        mutable std::mutex lock_;
        std::map<std::string, int64_t> counts_;
        Memory memory_;  // of the fullest card
        std::vector<int64_t> used_ = std::vector<int64_t>(cards_, 0);
        const std::function<void()> card_raises_;
    };

    // Block floats are held as fp32 values their format can represent.
    inline int64_t width(DType t) {
        return t == DType::bf16 ? 2 : t == DType::u8 ? 1 : 4;
    }

    struct HostStorage final : Storage {
        HostDevice* device;
        std::vector<std::vector<char>> parts;  // one a card
        std::vector<int64_t> counted;          // the bytes a card would use

        ~HostStorage() override;
    };

    inline float widen(uint16_t bits) {
        return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
    }

    // fp32 to bf16, to nearest even.
    inline uint16_t narrow(float v) {
        if (std::isnan(v)) {
            return 0x7fc0;
        }
        const auto bits = std::bit_cast<uint32_t>(v);
        return static_cast<uint16_t>((bits + 0x7fff + (bits >> 16 & 1)) >> 16);
    }

    // One card's part of a tensor, read and written element by element.
    struct Part {
        char* data = nullptr;
        DType dtype = DType::fp32;
        Dims shape;
        Dims strides;
        int64_t first = 0;

        Part() = default;

        Part(const Tensor& t, int cards, int card) {
            if (t) {
                data = (
                    static_cast<HostStorage&>(*t.storage).parts[card].data() + t.offset
                );
                dtype = t.dtype;
                shape = t.local(cards, card);
                strides = shape.strides();
            }
        }

        // An operand's part: its base's elements, at the places its view gives.
        Part(const Operand& o, int card) :
            Part(o.base, static_cast<int>(o.views.size()), card) {
            if (o) {
                shape = o.views[card].sizes;
                strides = o.views[card].strides;
                first = o.views[card].offset;
            }
        }

        explicit operator bool() const {
            return data != nullptr;
        }

        float f(int64_t e) const {
            if (dtype == DType::bf16) {
                uint16_t bits;
                std::memcpy(&bits, data + 2 * e, 2);
                return widen(bits);
            }
            float v;
            std::memcpy(&v, data + 4 * e, 4);
            return v;
        }

        int32_t i(int64_t e) const {
            if (dtype == DType::u8) {
                return static_cast<uint8_t>(data[e]);
            }
            int32_t v;
            std::memcpy(&v, data + 4 * e, 4);
            return v;
        }

        // The element of either kind as a number.
        double get(int64_t e) const {
            return is_float(dtype) ? double(f(e)) : double(i(e));
        }

        void put_f(int64_t e, float v) const {
            if (dtype == DType::bf16) {
                const uint16_t bits = narrow(v);
                std::memcpy(data + 2 * e, &bits, 2);
            } else {
                std::memcpy(data + 4 * e, &v, 4);
            }
        }

        void put_i(int64_t e, int32_t v) const {
            if (dtype == DType::u8) {
                data[e] = static_cast<char>(v);
            } else {
                std::memcpy(data + 4 * e, &v, 4);
            }
        }

        // A float64 (or an exact integer, taken modulo 2^32) rounded to the dtype.
        void put(int64_t e, double v) const {
            if (is_float(dtype)) {
                put_f(e, static_cast<float>(v));
            } else {
                put_i(e, static_cast<int32_t>(static_cast<int64_t>(v)));
            }
        }
    };

    // Calls body(e, at) for every element of `shape` in row-major order: its number
    // and, for each stride list, the sum of coordinate times stride.
    template <size_t N, class Body>
    void each(const Dims& shape, const std::array<Dims, N>& strides, Body body) {
        const int64_t count = shape.count();
        std::array<int64_t, kMaxRank> x{};
        std::array<int64_t, N> at{};
        for (int64_t e = 0; e < count; ++e) {
            body(e, at);
            for (int i = shape.size() - 1; i >= 0; --i) {
                const bool more = ++x[i] < shape[i];
                for (size_t k = 0; k < N; ++k) {
                    at[k] += more ? strides[k][i] : -(shape[i] - 1) * strides[k][i];
                }
                if (more) {
                    break;
                }
                x[i] = 0;
            }
        }
    }

    // The elements of an operand's part, in order; and a part filled from them.
    std::vector<double> read(const Operand& o, int card);
    void store(const Tensor& t, int cards, int card, const std::vector<double>& v);
    void store(const Operand& o, int card, const std::vector<double>& v);

    // Strides `s` of a tensor of `shape` read as `to`: 0 where it is broadcast.
    inline Dims spread(const Dims& shape, const Dims& to, Dims s) {
        for (int i = 0; i < shape.size(); ++i) {
            s[i] = shape[i] == to[i] ? s[i] : 0;
        }
        return s;
    }

    inline Dims spread(const Dims& shape, const Dims& to) {
        return spread(shape, to, shape.strides());
    }

    // a + b and a b; of integers modulo 2^32.
    inline double plus(double a, double b, bool integer) {
        return integer ? static_cast<int32_t>(static_cast<int64_t>(a + b)) : a + b;
    }

    inline double times(double a, double b, bool integer) {
        return (
            integer
                ? static_cast<int32_t>(
                    static_cast<int64_t>(a) * static_cast<int64_t>(b)
                )
                : a * b
        );
    }

    // Threefry-2x32 of 13 rounds: the two words of a counter's pair of numbers.
    std::array<uint32_t, 2> threefry(uint64_t counter, uint64_t seed);

}  // namespace knn::host
