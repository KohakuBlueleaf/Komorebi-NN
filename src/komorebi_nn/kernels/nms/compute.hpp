// Pack's part of an nms: the overlaps of a box with the earlier ones in vectors, and
// the walk over them in order.
#pragma once

#include <stdint.h>

#include "../common/lists.hpp"
#include "../common/tokens.hpp"
#include "nms.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    struct Boxes {
        const float *x1, *y1, *x2, *y2;
        float* area;
    };

    inline Boxes boxes_of(const Nms& call, uint32_t arena) {
        const float* at = reinterpret_cast<const float*>(arena + kNmsBoxesAt);
        const uint32_t n = call.count;
        return {
            at,
            at + n,
            at + 2 * n,
            at + 3 * n,
            reinterpret_cast<float*>(arena + kNmsAreasAt)
        };
    }

    inline void make_areas(const Boxes& box, uint32_t n) {
        for (uint32_t i = 0; i < n;) {
            const size_t vl = __riscv_vsetvl_e32m4(n - i);
            const auto wide = (
                __riscv_vfsub_vv_f32m4(
                    __riscv_vle32_v_f32m4(box.x2 + i, vl),
                    __riscv_vle32_v_f32m4(box.x1 + i, vl),
                    vl
                )
            );
            const auto high = (
                __riscv_vfsub_vv_f32m4(
                    __riscv_vle32_v_f32m4(box.y2 + i, vl),
                    __riscv_vle32_v_f32m4(box.y1 + i, vl),
                    vl
                )
            );
            __riscv_vse32_v_f32m4(
                box.area + i, __riscv_vfmul_vv_f32m4(wide, high, vl), vl
            );
            i += vl;
        }
        settle_stores(reinterpret_cast<uint32_t>(box.area + n - 1));
    }

    // How far boxes i.. and one from `low` to `high` lie over each other along an axis.
    inline vfloat32m4_t shared_of(
        const float* lows, const float* highs, float low, float high, size_t vl
    ) {
        const auto from = (
            __riscv_vfmax_vf_f32m4(__riscv_vle32_v_f32m4(lows, vl), low, vl)
        );
        const auto to = (
            __riscv_vfmin_vf_f32m4(__riscv_vle32_v_f32m4(highs, vl), high, vl)
        );
        return __riscv_vfmax_vf_f32m4(__riscv_vfsub_vv_f32m4(to, from, vl), 0.0f, vl);
    }

    // The bits of box j: is inter / all, rounded, over the threshold? It is where over
    // the middle below `above`; inter - above all is exact that near (kernels.md).
    inline uint32_t put_row(
        const Nms& call, const Boxes& box, uint32_t j, uint32_t to
    ) {
        const float x1 = box.x1[j], y1 = box.y1[j], x2 = box.x2[j], y2 = box.y2[j];
        const float area = box.area[j];
        for (uint32_t i = 0; i < j;) {
            const size_t vl = __riscv_vsetvl_e32m4(j - i);
            const auto wide = shared_of(box.x1 + i, box.x2 + i, x1, x2, vl);
            const auto high = shared_of(box.y1 + i, box.y2 + i, y1, y2, vl);
            const auto inter = __riscv_vfmul_vv_f32m4(wide, high, vl);
            const auto both = (
                __riscv_vfadd_vf_f32m4(
                    __riscv_vle32_v_f32m4(box.area + i, vl), area, vl
                )
            );
            const auto all = __riscv_vfsub_vv_f32m4(both, inter, vl);
            const auto over = __riscv_vfnmsac_vf_f32m4(inter, call.above, all, vl);
            const auto least = __riscv_vfmul_vf_f32m4(all, -call.half, vl);
            // of an area under 0 the other side
            const vbool8_t found = (
                __riscv_vmxor_mm_b8(
                    __riscv_vmfgt_vv_f32m4_b8(over, least, vl),
                    __riscv_vmflt_vf_f32m4_b8(all, 0.0f, vl),
                    vl
                )
            );
            __riscv_vsm_v_b8(reinterpret_cast<uint8_t*>(to + i / 8), found, vl);
            i += vl;
        }
        return j == 0 ? to : to + (j - 1) / 8;  // the last byte made
    }

    // Whether a row of bits and those that stay have one in common, of `words` words.
    inline bool meets(const uint32_t* row, const uint32_t* kept, uint32_t words) {
        Lanes any = __riscv_vmv_v_x_u32m4(0, __riscv_vsetvlmax_e32m4());
        for (uint32_t i = 0; i < words;) {
            const size_t vl = __riscv_vsetvl_e32m4(words - i);
            const Lanes both = (
                __riscv_vand_vv_u32m4(
                    __riscv_vle32_v_u32m4(row + i, vl),
                    __riscv_vle32_v_u32m4(kept + i, vl),
                    vl
                )
            );
            any = __riscv_vor_vv_u32m4_tu(any, any, both, vl);
            i += vl;
        }
        const size_t vl = __riscv_vsetvlmax_e32m4();
        return __riscv_vcpop_m_b8(__riscv_vmsne_vx_u32m4_b8(any, 0, vl), vl) != 0;
    }

    // The flags of the boxes whose rows lie in `pages` pages from `page` on.
    inline void decide(
        const Nms& call, uint32_t arena, uint32_t page, uint32_t from, uint32_t& word
    ) {
        uint32_t* const kept = reinterpret_cast<uint32_t*>(arena + kNmsKeptAt);
        uint32_t* const flags = reinterpret_cast<uint32_t*>(arena + kNmsFlagsAt);
        const uint32_t rows = kPageItems / call.words, first = page * rows;
        const uint32_t end = least(call.count, first + kNmsReadPages * rows);
        for (uint32_t j = first; j < end; ++j) {
            const uint32_t* const row = (
                reinterpret_cast<const uint32_t*>(from) + (j - first) * call.words
            );
            const auto keep =
                [&](uint32_t bits) {  // the later ones of a word have none
                    kept[j / 32] = word = bits;
                    settle_stores(reinterpret_cast<uint32_t>(kept + j / 32));
                };
            if (j % 32 == 0) {
                keep(0);
            }
            flags[j] = !meets(row, kept, j / 32 + 1);
            if (flags[j]) {
                keep(word | 1u << (j % 32));
            }
        }
        settle_stores(reinterpret_cast<uint32_t>(flags + end - 1));
    }
#endif

    inline void suppress(
        km::Compute& compute,
        uint32_t arena,
        uint32_t work,
        uint32_t done,
        uint32_t drained
    ) {
        uint32_t at = 0;
        invalidate_l1_cache();
#if defined(TRISC_PACK)
        const Nms call = *reinterpret_cast<const Nms*>(arena);
        const Boxes box = boxes_of(call, arena);
        Slot* const slots = reinterpret_cast<Slot*>(arena + kNmsSlotsAt);
        uint32_t word = 0;
        if (!call.decides) {
            make_areas(box, call.count);
        }
#endif
        while (take(compute, work, at) && at != kEnd) {
#if defined(TRISC_PACK)
            invalidate_l1_cache();
            const uint32_t half = at & 1, page = (at >> 1) - 1;
            if (call.decides) {
                const uint32_t from = arena + kNmsReadAt + half * kNmsReadPages * 4096;
                decide(call, arena, page, from, word);
                if (!give(compute, drained, 1)) {
                    return;
                }
                continue;
            }
            const uint32_t made = arena + kNmsMadeAt + half * 4096;
            const uint32_t rows = kPageItems / call.words, first = page * rows;
            uint32_t last = made;
            for (uint32_t r = 0; r < rows && first + r < call.count; ++r) {
                last = put_row(call, box, first + r, made + r * call.words * 4);
            }
            slots[half] = {made, page, 1, call.bits, 4096, 0, 0, {}};
            settle_stores(last);
            if (!give(compute, done, reinterpret_cast<uint32_t>(slots + half))) {
                return;
            }
#endif
        }
#if defined(TRISC_PACK)
        if (call.decides) {
            const uint32_t pages = (call.count + kPageItems - 1) >> kPageShift;
            slots[0] = {arena + kNmsFlagsAt, 0, pages, call.flags, 4096, 0, 0, {}};
            settle_stores(reinterpret_cast<uint32_t>(slots));
            if (!give(compute, done, reinterpret_cast<uint32_t>(slots))) {
                return;
            }
        }
#endif
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
