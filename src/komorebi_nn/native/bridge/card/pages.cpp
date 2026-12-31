#include "bridge/card/pages.hpp"

#include <array>
#include <bit>
#include <cstring>

#include "kernels/recode/block_float.h"

namespace knn {

    namespace {

        constexpr int64_t kSide = 32, kFace = 16;

        // Bytes of an element on the host.
        int64_t host_width(DType t) {
            return is_block_float(t) ? 4 : bytes_of(t, 1);
        }

        // A face's row of 1, 2 or 4 bytes an element is one or a few vectors, no call.
        inline void copy_run(uint8_t* to, const uint8_t* from, int64_t bytes) {
            switch (bytes) {
                case 16:
                    std::memcpy(to, from, 16);
                    return;
                case 32:
                    std::memcpy(to, from, 32);
                    return;
                case 64:
                    std::memcpy(to, from, 64);
                    return;
                default:
                    std::memcpy(to, from, bytes);
            }
        }

    }  // namespace

    Layout layout_on_cards(DType dtype, const Dims& shape) {
        const int rank = shape.size();
        // one row too: products and attention read tiles, and a decode is such calls
        const bool matrix = rank > 1 && shape[rank - 1] > 1 && shape[rank - 2] > 0;
        const bool block = is_block_float(dtype);
        if (block || !matrix || dtype == DType::i32) {  // an index is read by row
            return block ? Layout::tile : Layout::row;
        }
        // many small matrices that would leave most of their tiles empty lie in rows
        const auto pages = [&](Layout layout) {
            const Tensor made{dtype, layout, Placement::same(), shape, nullptr};
            return Pages(made, 1, 0).count();
        };
        const bool sparse = pages(Layout::tile) > 2 * pages(Layout::row) + 64;
        return sparse ? Layout::row : Layout::tile;
    }

    Tensor relabeled_on_cards(
        const Tensor& in, const Dims& shape, Placement placement, int cards
    ) {
        Tensor out = in;
        out.shape = shape;
        out.placement = placement;
        for (int c = 0; c < cards; ++c) {
            const Dims was = in.local(cards, c), is = out.local(cards, c);
            const int a = was.size(), b = is.size();
            const bool same = (
                was.count() == is.count() &&
                (
                    in.layout == Layout::row || was.count() == 0 ||
                    (
                        a > 1 && b > 1 && was[a - 1] == is[b - 1] &&
                        was[a - 2] == is[b - 2]
                    )
                )
            );
            if (!same) {
                return {};
            }
        }
        return out;
    }

    namespace {

        std::string lies(const Tensor& t, int64_t pages) {
            const char* const layout = t.layout == Layout::tile ? "tiles" : "rows";
            return (
                t.shape.str() + " in " + layout + ", " + std::to_string(pages) +
                " pages a card"
            );
        }

    }  // namespace

    void require_same_pages(
        std::span<const Tensor> terms, std::span<const Tensor> sums, int cards
    ) {
        for (size_t k = 0; k < terms.size(); ++k) {
            const Tensor &term = terms[k], &sum = sums[k];
            const int64_t from = Pages(term, cards, 0).count();
            const int64_t to = Pages(sum, cards, 0).count();
            if (term.layout != sum.layout || from != to) {
                throw Error(
                    "the cards' terms and their sum lie in different pages: " +
                    lies(term, from) + ", and " + lies(sum, to)
                );
            }
        }
    }

    void require_same_shape(std::span<const Tensor> in, std::span<const Tensor> out) {
        for (size_t k = 0; k < in.size(); ++k) {
            if (!(in[k].shape == out[k].shape)) {
                throw Error(
                    "an exchange keeps the shape: " + in[k].shape.str() + " to " +
                    out[k].shape.str()
                );
            }
        }
    }

    Pages::Pages(const Tensor& tensor, int cards, int card) :
        dtype_(tensor.dtype), layout_(tensor.layout) {
        const Dims part = tensor.local(cards, card);
        count_ = part.count();
        const int rank = part.size();
        width_ = rank > 0 ? part[rank - 1] : 1;
        height_ = rank > 1 ? part[rank - 2] : 1;
        tall_ = (height_ + kSide - 1) / kSide;
        wide_ = (width_ + kSide - 1) / kSide;
        if (count_ != 0) {
            pages_ = (
                layout_ == Layout::tile
                    ? count_ / (height_ * width_) * tall_ * wide_
                    : (count_ + kPageElements - 1) / kPageElements
            );
        }
        inner_ = std::max<int64_t>(count_, 1);
        step_ = inner_;
        if (tensor.placement.kind == Placement::kSplit) {
            const int at = tensor.placement.at;
            inner_ = step_ = 1;
            for (int d = at; d < rank; ++d) {
                inner_ *= part[d];
                step_ *= tensor.shape[d];
            }
            first_ = tensor.start(cards, card)[at] * tensor.shape.strides()[at];
        }
    }

    int64_t Pages::elements(int64_t page) const {
        if (layout_ == Layout::row) {
            return std::min(count_ - page * kPageElements, kPageElements);
        }
        const int64_t top = page / wide_ % tall_ * kSide, left = page % wide_ * kSide;
        return std::min(kSide, height_ - top) * std::min(kSide, width_ - left);
    }

    template <class Run>
    void Pages::each_run(int64_t page, Run run) const {
        const bool split = step_ != inner_;
        const auto from = [&](int64_t e) {
            return split ? first_ + e / inner_ * step_ + e % inner_ : first_ + e;
        };
        if (layout_ == Layout::row) {
            const int64_t begin = page * kPageElements;
            const int64_t end = begin + elements(page);
            for (int64_t e = begin; e < end;) {
                const int64_t n = std::min(inner_ - e % inner_, end - e);
                run(e - begin, from(e), n);
                e += n;
            }
            return;
        }
        const int64_t matrix = page / (tall_ * wide_);
        const int64_t top = page / wide_ % tall_ * kSide, left = page % wide_ * kSide;
        const int64_t rows = std::min(kSide, height_ - top);
        const int64_t columns = std::min(kSide, width_ - left);
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t row = (matrix * height_ + top + r) * width_ + left;
            for (int64_t c = 0; c < columns; c += kFace) {
                const int64_t face = r / kFace * 2 + c / kFace;
                run(
                    face * kFace * kFace + r % kFace * kFace,
                    from(row) + c,
                    std::min(kFace, columns - c)
                );
            }
        }
    }

    void Pages::fill(
        uint8_t* to, int64_t first, int64_t pages, const uint8_t* whole
    ) const {
        const int64_t bytes = bytes_of(dtype_, kPageElements);
        const int64_t width = host_width(dtype_);
        std::array<float, kPageElements> values;
        for (int64_t p = 0; p < pages; ++p, to += bytes) {
            uint8_t* page = to;
            if (is_block_float(dtype_)) {
                page = reinterpret_cast<uint8_t*>(values.data());
            }
            if (elements(first + p) != kPageElements) {
                std::memset(page, 0, kPageElements * width);
            }
            each_run(first + p, [&](int64_t at, int64_t element, int64_t n) {
                copy_run(page + at * width, whole + element * width, n * width);
            });
            if (page != to) {
                nn::to_block_float(
                    [&](uint32_t k) {
                        return std::bit_cast<uint32_t>(values[k]);
                    },
                    reinterpret_cast<uint32_t*>(to),
                    dtype_ == DType::bfp8 ? 7 : 3,
                    kSide,
                    kSide
                );
            }
        }
    }

    void Pages::read(
        const uint8_t* from, int64_t first, int64_t pages, uint8_t* whole
    ) const {
        const int64_t bytes = bytes_of(dtype_, kPageElements);
        const int64_t width = host_width(dtype_);
        std::array<float, kPageElements> values;
        for (int64_t p = 0; p < pages; ++p, from += bytes) {
            const uint8_t* page = from;
            if (is_block_float(dtype_)) {
                nn::from_block_float(
                    reinterpret_cast<const uint32_t*>(from),
                    dtype_ == DType::bfp8 ? 7 : 3,
                    [&](uint32_t k, uint32_t word) {
                        values[k] = std::bit_cast<float>(word);
                    }
                );
                page = reinterpret_cast<const uint8_t*>(values.data());
            }
            each_run(first + p, [&](int64_t at, int64_t element, int64_t n) {
                copy_run(whole + element * width, page + at * width, n * width);
            });
        }
    }

}  // namespace knn
