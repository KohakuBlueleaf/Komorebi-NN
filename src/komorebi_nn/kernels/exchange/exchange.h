// The words of a `send`: a0 the bank address here, a1 the pages, a2 the bank address on
// card a3 they go to, a4 the bytes of a page, a5 and a6 the first page here and there.
#pragma once

#include <stdint.h>

namespace nn {

    // The pages are runs of a7, a run here a8 pages after the one before, there a9. On
    // one card a9 may name a side that is several tensors, listed in the block.
    constexpr uint32_t kListedHere = 0xFFFFFFFE, kListedThere = 0xFFFFFFFF;

    // The `pages` pages of the tensor at a bank address.
    struct Stretch {
        uint32_t address, pages;
    };

    // Where page `at` of a command is on one side, and how many of the `most` from it
    // on lie side by side.
    struct PageAt {
        uint32_t address, page, count;
    };

    template <typename Command>
    inline PageAt place_of(
        const Command& c, const Stretch* listed, bool there, uint32_t at, uint32_t most
    ) {
        const uint32_t address = there ? c.a2 : c.a0, first = there ? c.a6 : c.a5;
        if (c.a9 < kListedHere) {
            const uint32_t before = at / c.a7, inside = at - before * c.a7;
            const uint32_t left = c.a7 - inside;
            return {
                address,
                first + before * (there ? c.a9 : c.a8) + inside,
                left < most ? left : most
            };
        }
        if (c.a9 != (there ? kListedThere : kListedHere)) {
            return {address, first + at, most};
        }
        for (; at >= listed->pages; ++listed) {
            at -= listed->pages;
        }
        const uint32_t left = listed->pages - at;
        return {listed->address, at, left < most ? left : most};
    }

}  // namespace nn
