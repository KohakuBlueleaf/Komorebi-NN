// Pack's part of a lookup: rows copied out of the tiles that pass, or elements picked
// by indexed vector loads out of the source's part in L1.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "lookup.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    // The rows asked of a batch's tiles, each two runs of 16 elements, two rows under
    // way together: a load takes 8 cycles. Where the last one was stored.
    __attribute__((noinline)) uint32_t copy_asked(
        const Lookup& p, const LookupUnit& unit, const LookupBatch& batch, uint32_t tile
    ) {
        const uint32_t item = p.item, face = 256u << item, bytes = 16u << item;
        const uint32_t type = 0xC0 | (item == 2 ? 2 : 1);  // e8, m4 or m2
        const uint32_t data = unit.data, count = batch.count, page = 10 + item;
        const auto* const
            entries = (reinterpret_cast<const uint32_t*>(unit.index) + unit.start);
        uint16_t places[32];  // of a row in its tile
        for (uint32_t row = 0; row < 32; ++row) {
            places[row] = ((row & 16) << 5 | (row & 15) << 4) << item;
        }
        const auto place = [&](uint32_t row) __attribute__((always_inline)) {
            return data + (row >> 5 << page) + places[row & 31];
        };
        uint32_t to = data;
        asm volatile("vsetvl zero, %0, %1" : : "r"(bytes), "r"(type) : "vl", "vtype");
        for (uint32_t i = 0; i < count; ++i, tile += 1u << page) {
            uint32_t row = batch.first[i];
            do {
                const uint32_t one = entries[row], two = one & 0xFFFF;
                to = place(row);
                const uint32_t from = tile + places[one >> 16];
                if (two == kNoRow) {
                    asm volatile(
                        "vle8.v v8, (%0)\n vle8.v v12, (%1)\n"
                        "vse8.v v8, (%2)\n vse8.v v12, (%3)\n"
                        :
                        : "r"(from), "r"(from + face), "r"(to), "r"(to + face)
                        : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15"
                    );
                    break;
                }
                const uint32_t next = entries[two], other = place(two);
                row = next & 0xFFFF;
                const uint32_t source = tile + places[next >> 16];
                asm volatile(
                    "vle8.v v8, (%0)\n vle8.v v12, (%1)\n"
                    "vle8.v v16, (%4)\n vle8.v v20, (%5)\n"
                    "vse8.v v8, (%2)\n vse8.v v12, (%3)\n"
                    "vse8.v v16, (%6)\n vse8.v v20, (%7)\n"
                    :
                    : "r"(from),
                    "r"(from + face),
                    "r"(to),
                    "r"(to + face),
                    "r"(source),
                    "r"(source + face),
                    "r"(other),
                    "r"(other + face)
                  : "memory",
                    "v8",
                    "v9",
                    "v10",
                    "v11",
                    "v12",
                    "v13",
                    "v14",
                    "v15",
                    "v16",
                    "v17",
                    "v18",
                    "v19",
                    "v20",
                    "v21",
                    "v22",
                    "v23"
                );
                to = other;
            } while (row != kNoRow);
        }
        return to + face + bytes - 4;
    }

    // The unit's rows into its tiles, 128 bytes a load: two pages' row of bf16, one's
    // of fp32. Where the last one was stored.
    __attribute__((noinline)) uint32_t
    tile_rows(const Lookup& p, const LookupUnit& unit) {
        const uint32_t item = p.item, line = 16u << item, face = 16 * line;
        const uint32_t page = 4 * face, pages = unit.pages, rows = unit.rows;
        const uint32_t pairs = item == 2 ? 0 : pages / 2, data = unit.data;
        const auto* const index = reinterpret_cast<const uint32_t*>(unit.index);
        uint32_t places[32];  // rows past the last one lie where it does
        for (uint32_t r = 0; r < 32; r += 4) {
            const uint32_t a = index[r], b = index[r + 1];
            const uint32_t c = index[r + 2], d = index[r + 3];
            places[r] = a;
            places[r + 1] = b;
            places[r + 2] = c;
            places[r + 3] = d;
        }
        for (uint32_t r = rows; r < 32; ++r) {
            places[r] = places[rows - 1];
        }
        const auto line_of = [&](uint32_t r) __attribute__((always_inline)) {
            return data + ((r & 16) * 2 + (r & 15)) * line;
        };
        uint32_t to = 0;
        for (uint32_t r = 0; r < rows && (item == 2 || pairs != 0); ++r) {
            uint32_t from = places[r];
            to = line_of(r);
            for (uint32_t i = 0; item == 2 && i < pages; ++i, from += 128, to += page) {
                asm volatile(
                    "vl8re8.v v8, (%0)\n vs4r.v v8, (%1)\n vs4r.v v12, (%2)\n"
                    :
                    : "r"(from), "r"(to), "r"(to + face)
                    : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15"
                );
            }
            for (uint32_t i = 0; i < pairs; ++i, from += 128, to += 2 * page) {
                asm volatile(
                    "vl8re8.v v8, (%0)\n vs2r.v v8, (%1)\n vs2r.v v10, (%2)\n"
                    "vs2r.v v12, (%3)\n vs2r.v v14, (%4)\n"
                    :
                    : "r"(from),
                    "r"(to),
                    "r"(to + face),
                    "r"(to + page),
                    "r"(to + page + face)
                  : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15"
                );
            }
        }
        if (item == 2 || pages % 2 == 0) {
            return to - page + face + line - 4;
        }
        const uint32_t in = pairs * 128;  // the last page, four rows together
        for (uint32_t r = 0; r < rows; r += 4) {
            to = line_of(r) + 2 * pairs * page;
            asm volatile(
                "vl4re8.v v8, (%0)\n vl4re8.v v12, (%1)\n"
                "vl4re8.v v16, (%2)\n vl4re8.v v20, (%3)\n"
                :
                : "r"(places[r] + in),
                "r"(places[r + 1] + in),
                "r"(places[r + 2] + in),
                "r"(places[r + 3] + in)
              : "memory",
                "v8",
                "v9",
                "v10",
                "v11",
                "v12",
                "v13",
                "v14",
                "v15",
                "v16",
                "v17",
                "v18",
                "v19",
                "v20",
                "v21",
                "v22",
                "v23"
            );
            asm volatile(
                "vs2r.v v8, (%0)\n vs2r.v v10, (%1)\n vs2r.v v12, (%2)\n"
                "vs2r.v v14, (%3)\n vs2r.v v16, (%4)\n vs2r.v v18, (%5)\n"
                "vs2r.v v20, (%6)\n vs2r.v v22, (%7)\n"
                :
                : "r"(to),
                "r"(to + face),
                "r"(to + line),
                "r"(to + line + face),
                "r"(to + 2 * line),
                "r"(to + 2 * line + face),
                "r"(to + 3 * line),
                "r"(to + 3 * line + face)
              : "memory"
            );
        }
        return to + 3 * line + face + line - 4;
    }

    // The elements of a unit that lie in `part`, 16 at a time; where the last ones were
    // stored. windowed: the source comes in parts.
    template <typename Item, LookupWay way, bool shared, bool windowed>
    __attribute__((noinline)) uint32_t
    pick_unit(const Lookup& p, LookupUnit& unit, uint32_t strip, uint32_t part) {
        constexpr uint32_t shift = sizeof(Item) == 2 ? 1 : 2;
        constexpr bool deep = way == kPickDeep, down = way == kPickDown || deep;
        constexpr uint32_t each = deep ? 1 : 32;  // of the dim, in a tile
        const uint32_t low = windowed ? part * p.part_tiles * each : 0;
        const uint32_t size = windowed ? p.part_tiles * each : p.length;
        // the step past what 16 elements, and 32, of the dim take side by side
        const uint32_t by16 = (
            down
                ? (p.halves == 2 ? 0 : 256)
                : p.band == 32
                    ? 240
                    : 16 * p.band - 16
        );
        const uint32_t by32 = down || p.band != 32 ? 0 : 512;
        const auto lanes = __riscv_vid_v_u32m4(16);
        auto most = __riscv_vmv_v_x_u32m4(0, 16);
        vbool8_t here = __riscv_vmset_m_b8(16);
        size_t vl = 16;
        const auto places = [&](uint32_t at) __attribute__((always_inline)) {
            auto c = __riscv_vle32_v_u32m4(reinterpret_cast<const uint32_t*>(at), vl);
            most = __riscv_vmaxu_vv_u32m4_tu(most, most, c, vl);
            if constexpr (windowed) {
                c = __riscv_vsub_vx_u32m4(c, low, vl);
                here = __riscv_vmsltu_vx_u32m4_b8(c, size, vl);
            } else {  // one outside is told: a load goes nowhere else meanwhile
                c = __riscv_vminu_vx_u32m4(c, size - 1, vl);
            }
            if constexpr (deep) {
                const auto o = __riscv_vsll_vx_u32m4(c, kPageShift, vl);
                return (
                    __riscv_vsll_vx_u32m4(
                        __riscv_vadd_vv_u32m4(o, lanes, vl), shift, vl
                    )
                );
            }
            const auto half = __riscv_vsrl_vx_u32m4(c, 4, vl);
            if constexpr (down) {
                auto o = __riscv_vsll_vx_u32m4(c, 4, vl);
                o = __riscv_vmacc_vx_u32m4(o, by16, half, vl);
                o = __riscv_vadd_vv_u32m4(o, lanes, vl);
                return __riscv_vsll_vx_u32m4(o, shift, vl);
            } else {
                auto o = __riscv_vmacc_vx_u32m4(c, by16, half, vl);
                o = (
                    __riscv_vmacc_vx_u32m4(o, by32, __riscv_vsrl_vx_u32m4(c, 5, vl), vl)
                );
                return __riscv_vsll_vx_u32m4(o, shift, vl);
            }
        };
        const auto move = [&](
            uint32_t from, uint32_t to, vuint32m4_t o
        ) __attribute__((always_inline)) {
            const auto* const x = reinterpret_cast<const Item*>(from);
            auto* const y = reinterpret_cast<Item*>(to);
            if constexpr (sizeof(Item) == 2) {
                if constexpr (windowed) {
                    __riscv_vse16_v_u16m2_m(
                        here, y, __riscv_vluxei32_v_u16m2_m(here, x, o, vl), vl
                    );
                } else {
                    __riscv_vse16_v_u16m2(y, __riscv_vluxei32_v_u16m2(x, o, vl), vl);
                }
            } else {
                if constexpr (windowed) {
                    __riscv_vse32_v_u32m4_m(
                        here, y, __riscv_vluxei32_v_u32m4_m(here, x, o, vl), vl
                    );
                } else {
                    __riscv_vse32_v_u32m4(y, __riscv_vluxei32_v_u32m4(x, o, vl), vl);
                }
            }
        };
        const uint32_t halves = 2 / p.halves;  // of a page, that this unit makes
        const uint32_t band = p.band, line = 16 << shift;  // bytes of a face's row
        const uint32_t across = down && !deep ? 0 : line;  // to the source's next row
        const uint32_t stride = shared ? 0 : unit.stride, more = shared ? 0 : unit.more;
        const uint32_t rows = unit.rows, columns = unit.columns, pages = unit.pages;
        uint32_t to = unit.data;
        for (uint32_t page = 0; page < pages; ++page) {
            const uint32_t begin = down ? 32 * page : part * band;
            const uint32_t last = begin + (down ? 32 : band);
            const uint32_t end = deep ? begin + rows : least(last, rows);
            const uint32_t data = unit.data + (page * kPageItems << shift);
            for (uint32_t h = 0; h < halves; ++h) {
                const uint32_t column = (down ? 0 : 32 * page) + 16 * h;
                if (column >= columns) {
                    break;
                }
                vl = least(columns - column, 16);
                uint32_t at = unit.index + 4 * column + begin * stride;
                uint32_t start = (
                    unit.start + (deep ? page * unit.more_page : begin * more)
                );
                auto o = places(at + 4 * (start % 16));
                for (uint32_t r = begin; r < end;) {  // the rows that lie in one face
                    const uint32_t face = r / 16 % 2 * 512, row = r % 16;
                    const uint32_t stop = least(end, r - row + 16);
                    uint32_t from = strip + (h * 256 << shift);
                    if constexpr (deep) {
                        from += (face + 16 * row) << shift;
                    } else if constexpr (!down) {
                        from = (
                            strip +
                            (band == 32 ? (face + 16 * row) << shift : r % band * line)
                        );
                    }
                    to = data + ((face + (h + unit.half) * 256) << shift) + row * line;
                    for (;;) {
                        move(from, to, o);
                        ++r;
                        if constexpr (!shared) {
                            if (r != end) {
                                at += stride;
                                start += more;
                                o = places(at + 4 * (start % 16));
                            }
                        }
                        if (r == stop) {
                            break;
                        }
                        from += across;
                        to += line;
                    }
                }
            }
        }
        const uint32_t top = (
            __riscv_vmv_x_s_u32m1_u32(
                __riscv_vredmaxu_vs_u32m4_u32m1(most, __riscv_vmv_v_x_u32m1(0, 1), 16)
            )
        );
        if (top >= p.length) {
            unit.outside = top;
            unit.is_outside = 1;
        }
        return (to + ((vl - 1) << shift)) & ~3u;
    }

    template <typename Item>
    uint32_t pick(const Lookup& p, LookupUnit& unit, uint32_t strip, uint32_t part) {
        if (p.way == kPickAcross) {
            return (
                p.shared
                    ? pick_unit<Item, kPickAcross, true, false>(p, unit, strip, part)
                    : pick_unit<Item, kPickAcross, false, false>(p, unit, strip, part)
            );
        }
        if (p.way == kPickDeep) {
            return pick_unit<Item, kPickDeep, false, true>(p, unit, strip, part);
        }
        return (
            p.parts == 1
                ? pick_unit<Item, kPickDown, false, false>(p, unit, strip, part)
                : pick_unit<Item, kPickDown, false, true>(p, unit, strip, part)
        );
    }
#endif

    inline void look_up(
        km::Compute& compute, uint32_t work, uint32_t done, uint32_t drained
    ) {
        NN_PART();
        uint32_t arena = 0;
        if (!take(compute, work, arena)) {
            return;
        }
#if defined(TRISC_PACK)
        invalidate_l1_cache();
        const Lookup& p = *reinterpret_cast<const Lookup*>(arena);
#endif
        for (uint32_t word = 0; take(compute, work, word) && word != kEnd;) {
#if defined(TRISC_PACK)
            invalidate_l1_cache();
            const LookupWork now = LookupWork::of(word);
            LookupUnit& unit = unit_at(arena, now.slot);
            const uint32_t strip = arena + p.at_strips + now.strip * p.strip_bytes;
            settle_stores(
                p.way == kRowsOfRows
                    ? tile_rows(p, unit)
                    : p.way == kRowsByTile
                        ? copy_asked(p, unit, batch_of(arena, now.strip), strip)
                        : p.item == 1
                            ? pick<uint16_t>(p, unit, strip, now.part)
                            : pick<uint32_t>(p, unit, strip, now.part)
            );
            if (
                !give(compute, drained, 1) ||
                (now.last && !give(compute, done, now.slot + 1))
            ) {
                return;
            }
#endif
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
