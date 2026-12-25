// The two sides of sums.h: mover B sends and tells of what has come, pack adds it.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../contract/cells.hpp"
#include "sums.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // `count` units at `from` to the place of `sender` in core `to`, then its bit.
    template <typename Core>
    inline void send_units(
        Core& core,
        uint32_t to,
        uint32_t from,
        uint32_t place,
        uint32_t count,
        uint32_t cell,
        uint32_t sender
    ) {
        noc_async_write(from, core.core_noc(to, place), count * kUnitBytes);
        noc_semaphore_inc(core.core_noc(to, cell), 1u << sender);
    }

    // Tells compute of the units of each of `senders` but `self`, in the order of their
    // numbers, whenever they come: a sum is the same bits every time.
    template <typename Core>
    inline bool hear_units(
        Core& core,
        uint32_t cell,
        uint32_t senders,
        uint32_t self,
        uint32_t at,
        uint32_t room,
        uint32_t came
    ) {
        for (uint32_t s = 0; s < senders; ++s) {
            if (s == self) {
                continue;
            }
            if (!core.wait([&] {
                invalidate_l1_cache();
                return (*l1_words(cell) >> s & 1) != 0;
            }) ||
                !give(core, came, at + s * room * kUnitBytes)) {
                return false;
            }
        }
        *l1_words(cell) = 0;
        return true;
    }

    // Mover B's side. `done`: pack's word that this core's values, its part, its piece
    // are whole; `came`: places of what other cores sent.
    template <typename Core>
    __attribute__((noinline)) bool share_sums(
        Core& core,
        const Sums& s,
        uint32_t arena,
        uint32_t cells,
        uint32_t done,
        uint32_t came
    ) {
        const SumsSeat here(s, core.args().me);
        const uint32_t own = arena + s.at_own;
        const uint32_t across = cell_at(cells, kSumsAcross);
        const uint32_t down = cell_at(cells, kSumsDown);
        uint32_t word = 0;
        if (!take(core, done, word)) {
            return false;
        }
        for (uint32_t i = 1; i <= s.across; ++i) {  // not all to the same core first
            const uint32_t j = (here.member + i) % s.across;
            const Band part = band(s.units(), s.across, j);
            if (j != here.member && part.count != 0) {
                send_units(
                    core,
                    here.group * s.across + j,
                    own + part.first * kUnitBytes,
                    arena + s.at_came + here.member * s.part_room() * kUnitBytes,
                    part.count,
                    across,
                    here.member
                );
            }
        }
        if (here.part.count != 0) {
            if (!hear_units(
                core,
                across,
                here.members,
                here.member,
                arena + s.at_came,
                s.part_room(),
                came
            ) ||
                !take(core, done, word)) {
                return false;
            }
            for (uint32_t i = 1; i < here.groups; ++i) {
                const uint32_t j = (here.group + i) % here.groups;
                const Band piece = band(here.part.count, here.groups, j);
                if (piece.count != 0) {
                    send_units(
                        core,
                        j * s.across + here.member,
                        own + (here.part.first + piece.first) * kUnitBytes,
                        arena + s.at_piece + here.group * s.piece_room() * kUnitBytes,
                        piece.count,
                        down,
                        here.group
                    );
                }
            }
        }
        if (here.piece.count != 0) {
            if (!hear_units(
                core,
                down,
                here.groups,
                here.group,
                arena + s.at_piece,
                s.piece_room(),
                came
            ) ||
                !take(core, done, word)) {
                return false;
            }
            const uint32_t first = here.part.first + here.piece.first;
            for (uint32_t unit = first; unit < first + here.piece.count; ++unit) {
                const uint32_t which = unit / s.each, at = unit - which * s.each;
                const SumsResult& to = s.result[which];
                const uint32_t bytes = 32u << item_shift(to.type);
                noc_async_write(
                    own + unit * kUnitBytes,
                    page_noc(
                        to.address, to.page + at / 32, 32 * bytes, at % 32 * bytes
                    ),
                    bytes
                );
            }
        }
        return (
            core.flushed(km::kFlushSent, km::kStWriter) &&
            core.flushed(km::kFlushAtomics, km::kStWriter)
        );
    }

}  // namespace nn

#endif

#if defined(COMPILE_FOR_TRISC)

#include "../common/copy.hpp"

namespace nn {

#if defined(TRISC_PACK)
    // The `count` units at `from` added to those at `to`.
    __attribute__((noinline)) void add_units(
        uint32_t from, uint32_t to, uint32_t count
    ) {
        invalidate_l1_cache();
        const float* a = reinterpret_cast<const float*>(from);
        float* b = reinterpret_cast<float*>(to);
        for (uint32_t i = 0; i < count; ++i, a += 32, b += 32) {
            const auto sum = (
                __riscv_vfadd_vv_f32m8(
                    __riscv_vle32_v_f32m8(a, 32), __riscv_vle32_v_f32m8(b, 32), 32
                )
            );
            __riscv_vse32_v_f32m8(b, sum, 32);
        }
    }

    // The unit at `at` as bf16, to nearest even, in its place.
    inline void halve_unit(uint32_t at) {
        const auto x = __riscv_vle32_v_u32m8(reinterpret_cast<const uint32_t*>(at), 32);
        const auto last = (
            __riscv_vand_vx_u32m8(__riscv_vsrl_vx_u32m8(x, 16, 32), 1, 32)
        );
        const auto near = (
            __riscv_vadd_vx_u32m8(__riscv_vadd_vv_u32m8(x, last, 32), 0x7FFF, 32)
        );
        __riscv_vse16_v_u16m4(
            reinterpret_cast<uint16_t*>(at), __riscv_vnsrl_wx_u16m4(near, 16, 32), 32
        );
    }
#endif

    // Compute's side: the values at at_own are whole, and nothing else is under way.
    __attribute__((noinline)) bool add_sums(
        km::Compute& compute,
        const Sums& s,
        uint32_t core,
        uint32_t arena,
        uint32_t done,
        uint32_t came
    ) {
        const SumsSeat here(s, core);
        const uint32_t part = arena + s.at_own + here.part.first * kUnitBytes;
        const uint32_t piece = part + here.piece.first * kUnitBytes;
        uint32_t from = 0;
        PACK((give(compute, done, 1)));
        if (here.part.count == 0) {
            return true;
        }
        for (uint32_t i = 1; i < here.members; ++i) {
            if (!take(compute, came, from)) {
                return false;
            }
            PACK((add_units(from, part, here.part.count)));
        }
        PACK((settle_stores(part + here.part.count * kUnitBytes - 4)));
        PACK((give(compute, done, 1)));
        if (here.piece.count == 0) {
            return true;
        }
        for (uint32_t i = 1; i < here.groups; ++i) {
            if (!take(compute, came, from)) {
                return false;
            }
            PACK((add_units(from, piece, here.piece.count)));
        }
#if defined(TRISC_PACK)
        for (uint32_t i = 0; i < here.piece.count; ++i) {
            const uint32_t unit = here.part.first + here.piece.first + i;
            if (s.result[unit / s.each].type == kBf16) {
                halve_unit(piece + i * kUnitBytes);
            }
        }
        settle_stores(piece + here.piece.count * kUnitBytes - 4);
        give(compute, done, 1);
#endif
        return true;
    }

}  // namespace nn

#endif
