// A tensor's elements between the host's row-major order and a card's pages.
#pragma once

#include <cstdint>
#include <span>

#include "bridge/tensor.hpp"

namespace knn {

    // The layout the cards give a new tensor, by its dtype and shape alone.
    Layout layout_on_cards(DType dtype, const Dims& shape);

    // Device::relabel() of the cards: `in` as a tensor of another shape and placement;
    // none where a card's pages would hold other elements.
    Tensor relabeled_on_cards(
        const Tensor& in, const Dims& shape, Placement placement, int cards
    );

    // Raises where a term and its sum do not lie in the same pages: combine() adds page
    // by page, and would add other elements.
    void require_same_pages(
        std::span<const Tensor> terms, std::span<const Tensor> sums, int cards
    );
    // Raises where the shapes differ. An exchange goes by elements: layouts may differ.
    void require_same_shape(std::span<const Tensor> in, std::span<const Tensor> out);

    // The part of a tensor on one card, as the pages it is stored in.
    class Pages {
    public:
        Pages(const Tensor& tensor, int cards, int card);

        // How many the part takes; 0 when the card holds nothing.
        int64_t count() const {
            return pages_;
        }

        // Writes pages [first, first + pages) at `to` from `whole`, all of the tensor's
        // elements in row-major order (bfp8, bfp4: fp32); 0 where a page holds none.
        void fill(
            uint8_t* to, int64_t first, int64_t pages, const uint8_t* whole
        ) const;
        // The other way: the elements of those pages into their places in `whole`.
        void read(
            const uint8_t* from, int64_t first, int64_t pages, uint8_t* whole
        ) const;

    private:
        // How many of a page's 1024 places hold an element.
        int64_t elements(int64_t page) const;
        // run(at, element, n): elements at .. of the page are elements `element` .. of
        // the whole tensor.
        template <class Run>
        void each_run(int64_t page, Run run) const;

        DType dtype_;
        Layout layout_;
        int64_t pages_ = 0;
        int64_t count_ = 0;               // elements here
        int64_t height_ = 1, width_ = 1;  // of a matrix here (tile)
        int64_t tall_ = 1, wide_ = 1;     // its tiles
        // element e here is element first_ + e / inner_ * step_ + e % inner_
        int64_t first_ = 0, inner_ = 1, step_ = 1;
    };

}  // namespace knn
