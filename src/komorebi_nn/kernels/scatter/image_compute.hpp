// Pack's part of a scatter into images: adds each list into the image, then its side of
// the sum of the images.
#pragma once

#include <stdint.h>

#include "../norm/sums.hpp"
#include "compute.hpp"
#include "image.h"

#if (defined(COMPILE_FOR_TRISC) && defined(TRISC_PACK)) || defined(NN_HOST_CARD)

namespace nn {

    __attribute__((noinline)) void image_job(
        const ImageJob& job, const ScatterImage& call, uint32_t arena
    ) {
        const uint32_t image = arena + call.sums.at_own;
        if (job.kind == kImageFill) {
            uint32_t* out = words(image);
            for (uint32_t i = 0; i < call.pages * kPageItems; ++i) {
                out[i] = 0x80000000u;  // -0.0
            }
            return;
        }
        if (job.kind == kImageLoad) {
            const uint32_t bytes = kPageItems << item_shift(call.type);
            for (uint32_t p = 0; p < call.pages && bytes != 4096; ++p) {
                const uint32_t page = image + p * 4096;
                join(page + 4096 - bytes, page, kPageItems, call.type, kPut);
            }
            return;
        }
        const ImageItem* items = (
            reinterpret_cast<const ImageItem*>(uintptr_t(job.list))
        );
        for (uint32_t i = 0; i < job.count; ++i) {
            const uint32_t place = items[i].place, word = items[i].word;
            if (call.place == kAtRow) {
                add_tile_row(
                    word,
                    image + (place >> kPageShift) * 4096,
                    place & 31,
                    call.run,
                    call.type
                );
            } else if (call.place == kAtRun) {
                join(word, image + place * 4, call.run, call.type, kSum);
            } else {
                join_one<kSum, true>(image + place * 4, word);
            }
        }
    }

}  // namespace nn

#endif

#if defined(COMPILE_FOR_TRISC) || defined(NN_HOST_CARD)

namespace nn {

    // Mover A's jobs until kEnd, each answered on `drained`; then pack's side of the
    // sum of the cores' images.
    inline void apply_images(
        km::Compute& compute,
        uint32_t core,
        uint32_t work,
        uint32_t done,
        uint32_t drained,
        uint32_t came
    ) {
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        while (take(compute, work, word) && word != kEnd) {
#if defined(TRISC_PACK) || defined(NN_HOST_CARD)
            invalidate_l1_cache();
            image_job(
                *reinterpret_cast<const ImageJob*>(uintptr_t(word)),
                *reinterpret_cast<const ScatterImage*>(uintptr_t(arena)),
                arena
            );
            invalidate_l1_cache();
            if (!give(compute, drained, 1)) {
                return;
            }
#endif
        }
#if !defined(NN_HOST_CARD)
        const ScatterImage& call = *reinterpret_cast<const ScatterImage*>(arena);
        const Sums sums = call.sums;
        PACK((give(compute, done, 1)));  // the image is whole
        add_sums(compute, sums, core, arena, done, came);
#endif
    }

}  // namespace nn

#endif
