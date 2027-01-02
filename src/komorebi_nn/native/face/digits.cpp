// Products of integer matrices by the matrix unit: of digits that it sums exactly.
//
// The unit keeps some ten bits below the largest of the 16 products it adds at a time,
// so products of digits of 6 bits with a sign, -32 to 31, are summed without an error,
// by one phase too, as long as the sum stays below 2^24
// (tests/face/integers_on_cards.py). A matrix of 32 bits has six such digits, one of 16
// three, one of 8 two.
//
// Place p of the result, 2^(6 p), is the sum over t <= p of a's digit p - t times b's
// digit t: one product more of the same rows, whose channels are those of all t. b's
// digits lie one below the other, b_0, b_1, ..; a's, turned, the last one first and
// zeros behind it, so that the channels of each place are a run of that storage,
//
//     a_2 a_1 a_0  0   0        place 2: a_2 a_1 a_0, place 1: a_1 a_0 0, ..
//
// and all places are one product whose a is an overlapping view. What the map behind it
// adds up is as many matrices as there are digits.
#include "face/digits.hpp"

#include <algorithm>
#include <vector>

#include "bridge/numerics.hpp"
#include "face/tensor.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;

        constexpr int64_t kBits = 6, kHalf = 1 << (kBits - 1);
        // The channels whose products' sum an fp32 holds: 2^24 / 32^2.
        constexpr int64_t kChannels = 1 << 14;

        int64_t digits_of(at::ScalarType type) {
            switch (type) {
                case at::kBool:
                    return 1;
                case at::kByte:
                case at::kChar:
                    return 2;
                case at::kShort:
                    return 3;
                default:
                    return 6;  // int64 has 32 bits on the card
            }
        }

        struct LoFi {
            LoFi() {
                Numerics now = numerics::current();
                now.fidelity = Fidelity::lofi;
                numerics::push(now);
            }

            ~LoFi() {
                numerics::pop();
            }
        };

        // `in` with its 32 bits taken for an fp32's.
        Input as_bits(const Input& in) {
            Tensor base = in.base;
            base.dtype = DType::fp32;
            return {base, in.view};
        }

        int64_t up(int64_t n) {
            return (n + 31) / 32 * 32;
        }

        // x with its matrices in tiles, where whole numbers lie in rows: a map then
        // reads each tile as it lies. Integers of 32 bits are fp32 by their bits. Zeros
        // make its last dims `lines` and `columns`.
        T in_tiles(const T& x, int64_t lines, int64_t columns) {
            const Input in = input(x);
            const bool bits = in.dtype() == DType::i32;
            const Input from = bits ? as_bits(in) : in;
            const auto type = bits ? at::kFloat : x.scalar_type();
            if (lines == x.size(-2) && columns == x.size(-1)) {
                return make(bridge().move(from), type);
            }
            Dims sizes = in.shape();
            sizes[sizes.size() - 2] = lines;
            sizes[sizes.size() - 1] = columns;
            View part = View::whole(sizes);
            part.sizes = in.shape();
            return (
                make(
                    bridge().write(
                        WriteOp::put,
                        bridge().filled(from.dtype(), sizes, 0, Placement::same()),
                        part,
                        from
                    ),
                    type
                )
            );
        }

        // A result of collect() in `type`, from tiles to rows.
        T in_rows(const T& bits, at::ScalarType type) {
            const Input in = input(bits);
            const Tensor to = bridge().empty(DType::i32, in.shape(), in.base.placement);
            Tensor made = (
                bridge().write(
                    WriteOp::put, as_bits(to).base, View::whole(in.shape()), in
                )
            );
            made.dtype = DType::i32;
            return make(made, type);
        }

        // The digits in bf16 of x [.., k, n], made `lines` x `columns` by zeros: as one
        // matrix of its own [.., (count + behind) lines, columns], the first digit
        // first, or `turned` the last, and `behind` times zeros after them.
        T split(
            const T& x,
            int64_t lines,
            int64_t columns,
            int64_t count,
            bool turned,
            int64_t behind
        ) {
            const T tiles = in_tiles(x, lines, columns);
            const auto from = tiles.sizes();
            const bool many = x.dim() > 2;
            const int64_t all = count + behind;
            std::vector<int64_t> sizes = from.vec();
            if (many) {
                sizes.insert(sizes.begin(), all);
            } else {
                sizes = {all * lines, columns};
            }
            // its parts are written one by one, so how all of it lies is said before
            const T out = (
                make(
                    bridge().empty(DType::bf16, dims(sizes), Placement::same()),
                    at::kBFloat16
                )
            );
            const auto some = [&](int64_t at, int64_t count) {
                return (
                    many
                        ? out.narrow(0, at, count)
                        : out.narrow(0, at * lines, count * lines)
                );
            };
            const auto digit = [&](int64_t i) {
                const int64_t at = turned ? count - 1 - i : i;
                return many ? out.select(0, at) : some(at, 1);
            };
            if (behind) {
                some(count, behind).zero_();
            }
            for (int64_t i = 0; i < count;) {
                Map m(from);
                const Value read = m(tiles);
                const Value v = read.kind == Kind::f ? bits_i(read) : read;
                if (x.scalar_type() == at::kBool) {
                    m.to(digit(i++), to_f(v));
                } else {
                    // With a half added at every place a digit is a field of the bits,
                    // less a half. Under the exponent of 2^23 a field of the lower 18
                    // bits is a number as it stands: no shift and no cast for each.
                    const int64_t first = i, end = std::min(i + 3, count);
                    uint32_t halves = 0;
                    for (int64_t j = 0; j < count; ++j) {
                        halves += uint32_t(kHalf) << (kBits * j);
                    }
                    Value fields = v + double(int32_t(halves));
                    fields = first ? fields >> double(kBits * first) : fields;
                    for (; i < end; ++i) {
                        const int64_t at = kBits * (i - first);
                        const Value field = fields & double((2 * kHalf - 1) << at);
                        const double scale = 1.0 / double(int64_t(1) << at);
                        m.to(
                            digit(i),
                            bits_f(field | double(0x4B000000)) * scale +
                                -(0x1p23 * scale + double(kHalf))
                        );
                    }
                }
                m.run();
            }
            return many ? out.transpose(0, 1).reshape({x.size(0), all * lines, columns})
                        : out;
        }

        struct Term {
            T sums;
            int64_t place;
        };

        // alpha times the terms, each 2^(6 place), + beta more.
        T collect(
            const std::vector<Term>& terms,
            at::IntArrayRef sizes,
            const T& more,
            int64_t alpha,
            int64_t beta,
            at::ScalarType type
        ) {
            T made = more;
            for (size_t k = 0; k < terms.size();) {
                Map m(sizes);
                Value v;
                const size_t end = (
                    std::min(terms.size(), k + kMapInputs - made.defined())
                );
                const bool last = end == terms.size();
                for (size_t from = k; k < end; ++k) {
                    Value next = to_i(m(terms[k].sums));
                    if (type == at::kBool) {
                        next = next != 0;
                    } else if (terms[k].place > 0) {
                        next = next << double(kBits * terms[k].place);
                    }
                    v = k == from ? next : v + next;
                }
                v = alpha == 1 ? v : v * double(alpha);
                if (made.defined()) {
                    const Value x = to_i(m(made));
                    v = v + (beta == 1 ? x : x * double(beta));
                }
                const auto to = last ? type : at::kInt;
                made = (
                    held_as(to) == DType::i32
                        ? in_rows(m.result(at::kFloat, bits_f(stored(v, to))), to)
                        : m.result(to, v)
                );
                beta = 1;
            }
            return made;
        }

        // The places of a [m, k] b [k, n], or of as many matrices of each, in `parts`
        // products: one for all places takes zeros where a place has fewer digits.
        std::vector<Term> products(
            const T& a, const T& b, int64_t count, int64_t parts
        ) {
            const bool many = a.dim() > 2;
            // whole tiles of channels and of rows: each digit's lie apart from the
            // next's
            const int64_t k = up(a.size(-1)), m = up(a.size(-2)), each = count / parts;
            const T x = split(a.mT(), k, m, count, true, each - 1);
            const T y = split(b, k, b.size(-1), count, false, 0);
            const LoFi scope;
            std::vector<Term> terms;
            for (int64_t end = each; end <= count; end += each) {
                // places end - 1 down to end - each, by b's first `end` digits
                const int64_t from = x.storage_offset() + (count - end) * k * m;
                std::vector<int64_t> sizes{each, end * k, m}, strides{k * m, m, 1};
                if (many) {
                    sizes.insert(sizes.begin(), x.size(0));
                    strides.insert(strides.begin(), x.stride(0));
                }
                const T rows = x.as_strided(sizes, strides, from).mT();
                T columns = y.narrow(-2, 0, end * k);
                columns = many ? columns.unsqueeze(1) : columns;
                const T sums = make(
                    bridge().matmul(input(rows), input(columns), {}, DType::fp32),
                    at::kFloat
                );
                for (int64_t i = 0; i < each; ++i) {
                    const T one = sums.select(-3, i).narrow(-2, 0, a.size(-2));
                    terms.push_back({one, end - 1 - i});
                }
            }
            return terms;
        }

        // In how many products; 0: every product of two elements apart and then their
        // sum, which is sooner where there are few. Fitted to one card's times of 60
        // shapes from 8 x 8 by 8 to 2,048 x 2,048 by 2,048.
        int64_t parts_of(
            int64_t batch, int64_t m, int64_t k, int64_t n, int64_t count
        ) {
            const double pairs = double(batch) * m * k * n, digits = count;
            const double elements = (
                double(batch) * (up(m) * up(k) + up(k) * up(n) + up(m) * up(n))
            );
            const bool bytes = count < 3, line = m == 1 || n == 1;
            const double a_us = (line ? 20e3 : 4e3) * (bytes ? line ? 2 : 4 : 1);
            const double apart = 25 + pairs / a_us;
            if (apart < 30 + 11 * digits + 50e-6 * digits * elements) {
                return 0;
            }
            return count == 6 && pairs > 5e7 ? 2 : 1;
        }

    }  // namespace

    T integer_product(
        const T& a,
        const T& b,
        const T& more,
        int64_t alpha,
        int64_t beta,
        at::ScalarType type
    ) {
        std::vector<int64_t> sizes = a.sizes().vec();
        sizes.back() = b.size(-1);
        const T plus = beta ? more : T();
        if (b.dim() == 2 && a.dim() != 2 && (!plus.defined() || plus.dim() < 2)) {
            return integer_product(
                a.reshape({-1, a.size(-1)}), b, plus, alpha, beta, type
            ).reshape(sizes);
        }
        const int64_t m = a.size(-2), k = a.size(-1), n = b.size(-1);
        int64_t batch = 1;
        for (int64_t i = 0; i < a.dim() - 2; ++i) {
            batch *= a.size(i);
        }
        const int64_t count = digits_of(a.scalar_type());
        const int64_t parts = parts_of(batch, m, k, n, count);
        if (parts == 0) {
            const T sum = (
                at::sum(a.unsqueeze(-2) * b.mT().unsqueeze(-3), -1, false, type)
            );
            const T one = alpha == 1 ? sum : sum.mul(alpha);
            return plus.defined() ? one.add(plus, beta) : one;
        }
        const T lines = a.dim() == 2 ? a : a.reshape({batch, m, k});
        T other = b;
        if (a.dim() != 2) {
            other = b.dim() == 2 ? b.expand({batch, k, n}) : b.reshape({batch, k, n});
        }
        std::vector<int64_t> folded = lines.sizes().vec();
        folded.back() = n;
        T made = plus;
        if (made.defined() && a.dim() > 3) {
            made = made.expand(sizes).reshape(folded);
        }
        // whole tiles of channels, where there are more
        const int64_t most = kChannels / count / 32 * 32;
        for (int64_t from = 0; from < k; from += most) {
            const int64_t some = std::min(most, k - from);
            const auto terms = (
                products(
                    lines.narrow(-1, from, some), other.narrow(-2, from, some), count, parts
                )
            );
            const bool last = from + some == k;
            made = collect(terms, folded, made, alpha, beta, last ? type : at::kInt);
            beta = 1;
        }
        return a.dim() > 3 ? made.reshape(sizes) : made;
    }

}  // namespace knn::face
