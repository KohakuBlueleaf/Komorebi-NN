// The words of a `fetch`: a0 the bank address here, a1 the pages, a2 the bank address
// on card a3, a4 the bytes of a page, a5 and a6 the first page here and there.
#pragma once

#include <stdint.h>

namespace nn {

    // The pages are runs of a7, a run here a8 pages after the one before, there a9 (one
    // run: a7 is a1). Page `at` of the command, and how many of the `most` from it on
    // lie side by side.
    struct PageRun {
        uint32_t page, count;

        PageRun(
            uint32_t at, uint32_t most, uint32_t first, uint32_t run, uint32_t step
        ) {
            const uint32_t before = at / run, inside = at - before * run;
            page = first + before * step + inside;
            count = run - inside < most ? run - inside : most;
        }
    };

}  // namespace nn
