// A sum into a target that is small against its updates: every core adds its share of
// them into an image of the whole target in its L1, and the images are summed across
// the cores (norm/sums.h). No update leaves the core that read it.
#pragma once

#include <stdint.h>

#include "../norm/sums.h"
#include "scatter.h"

namespace nn {

    constexpr uint32_t kImagePages = 48;     // the most a target may have
    constexpr uint32_t kImageItems = 2048;   // updates of one list
    constexpr uint32_t kImageStage = 32768;  // bytes of source rows of one list
    constexpr uint32_t kImageJobs = 512;     // the arena: the two jobs
    constexpr uint32_t kImageLists = 1024;   // their lists, then their stages

    // The block, as Scatter's names say; `updates` = lines per. The image is
    // sums' `at_own`: page p of the target at 4096 p, fp32 where the target keeps it.
    struct ScatterImage {
        uint32_t target, index, source;
        uint32_t index_first, source_first;
        uint32_t lines, per, size, run;
        uint32_t wide, height;  // tiles of a tile row, rows of a matrix (tiles)
        uint32_t updates, pages;
        uint32_t window;  // pages of the index, and of a source of single elements
        uint32_t at_window;
        uint8_t type, place, shared, constant;
        PlaceSteps steps;
        Sums sums;
    };

    // An update: where it begins in the image (in elements; of a row of tiles: the
    // first page's << 10 | the row) and its source in L1, or its value in 32 bits.
    struct ImageItem {
        uint32_t place, word;
    };

    enum ImageKind : uint32_t {
        kImageFill,  // every element the sum's neutral one
        kImageLoad,  // the target's pages, read at each page's end, widened in place
        kImageAdd    // `count` items at `list`
    };

    struct ImageJob {
        uint32_t kind, count, list, pad;
    };

    static_assert(sizeof(ScatterImage) <= kImageJobs);
    static_assert(kImageJobs + 2 * sizeof(ImageJob) <= kImageLists);

}  // namespace nn
