// Which cores of a command do more where a share is not even: those that DRAM serves
// first. The plan and the kernels both ask here, so the plan knows who makes what.
#pragma once

#include <stdint.h>

#include "../contract/product.h"

namespace nn {

    // The place of core `rank` of `size` in the order in which DRAM serves cores that
    // all read at once: the grid's last line first, its first line last. Measured on
    // Blackhole, mover A on NoC 0: lines 9 to 0 have their tiles after 8 to 44 us.
    constexpr uint32_t served(uint32_t rank, uint32_t size) {
        return size - 1 - rank;
    }

    // Of `count` pieces side by side those of a core: as many as every other's, or one
    // more on the cores served first. Fewer pieces than cores go to the first cores: 64
    // tile rows took 35 us there and 37 on the lines served first.
    inline Band dealt(uint32_t count, uint32_t rank, uint32_t size) {
        const uint32_t place = count < size ? rank : served(rank, size);
        const uint32_t each = count / size, more = count - each * size;
        const uint32_t before = place < more ? place : more;
        return {place * each + before, each + (place < more)};
    }

}  // namespace nn
