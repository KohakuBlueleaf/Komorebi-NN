// The two sides of sums.h: mover B sends and tells of what has come, pack adds it.
#pragma once

#include <stdint.h>

#include "../common/team.hpp"
#include "../common/tokens.hpp"
#include "../contract/cells.hpp"
#include "sums.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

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
            if (
                !hear_part(core, cell, s) ||
                !give(core, came, at + s * room * kUnitBytes)
            ) {
                return false;
            }
        }
        *l1_words(cell) = 0;
        return true;
    }

    // Sends units of this core's values to core `to`, side by side from `place` on.
    template <typename Core>
    inline void send_units(
        Core& core,
        const Sums& s,
        uint32_t arena,
        const Band& units,
        uint32_t to,
        uint32_t place
    ) {
        each_run(s, units, [&](uint32_t at, uint32_t from, uint32_t count) {
            const uint32_t source = arena + s.at_own + from * kUnitBytes;
            const uint32_t target = place + at * kUnitBytes, bytes = count * kUnitBytes;
            noc_async_write(source, core.core_noc(to, target), bytes);
        });
    }

    // Mover B's side, once pack has said that this core's values are whole: each core
    // of the line gets its part of them. False: gave up.
    template <typename Core>
    __attribute__((noinline)) bool send_line(
        Core& core, const Sums& s, uint32_t arena, uint32_t cells
    ) {
        const SumsSeat here(s, core.args().me);
        NN_EVENT(kCast, 0);
        const auto each = [&](auto one) {
            for (uint32_t i = 1; i <= s.across; ++i) {  // not all to the same first
                const uint32_t j = (here.member + i) % s.across;
                const Band part = band(s.units(), s.across, j);
                if (j != here.member && part.count != 0) {
                    one(s.core_of(here.group, j), part);
                }
            }
        };
        const uint32_t place = (
            arena + s.at_came + here.member * s.part_room() * kUnitBytes
        );
        each([&](uint32_t to, const Band& part) {
            send_units(core, s, arena, part, to, place);
        });
        return wake_when_sent(core, km::kStWriter, [&] {
            each([&](uint32_t to, const Band&) {
                tell_part(core, to, cell_at(cells, kSumsAcross), here.member);
            });
        });
    }

    // Then what the line has added up goes to the other lines, and the pieces to DRAM.
    // `done`: pack's word that this core's part, its piece are whole; `came`: places of
    // what other cores sent.
    template <typename Core>
    __attribute__((noinline)) bool join_sums(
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
            NN_EVENT(kCast, 1);
            const auto each = [&](auto one) {
                for (uint32_t i = 1; i < here.groups; ++i) {
                    const uint32_t j = (here.group + i) % here.groups;
                    const Band piece = band(here.part.count, here.groups, j);
                    if (piece.count != 0) {
                        one(s.core_of(j, here.member), piece);
                    }
                }
            };
            const uint32_t place = (
                arena + s.at_piece + here.group * s.piece_room() * kUnitBytes
            );
            each([&](uint32_t to, const Band& piece) {
                const Band units{here.part.first + piece.first, piece.count};
                send_units(core, s, arena, units, to, place);
            });
            if (!wake_when_sent(core, km::kStWriter, [&] {
                each([&](uint32_t to, const Band&) {
                    tell_part(core, to, down, here.group);
                });
            })) {
                return false;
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
            NN_EVENT(kCast, 2);
            const uint32_t first = here.part.first + here.piece.first;
            for (uint32_t unit = first; unit < first + here.piece.count; ++unit) {
                const uint32_t which = unit / s.each, at = unit - which * s.each;
                const SumsResult& to = s.result[which];
                const uint32_t bytes = 32u << item_shift(to.type);
                noc_async_write(
                    own + s.place(unit) * kUnitBytes,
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

    // Both, for a kernel that has nothing else to do once its values are whole.
    template <typename Core>
    inline bool share_sums(
        Core& core,
        const Sums& s,
        uint32_t arena,
        uint32_t cells,
        uint32_t done,
        uint32_t came
    ) {
        uint32_t whole = 0;
        if (!take(core, done, whole)) {
            return false;
        }
        return (
            send_line(core, s, arena, cells) &&
            join_sums(core, s, arena, cells, done, came)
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

    // Compute's side, after the word that the values at at_own are whole; nothing else
    // is under way.
    __attribute__((noinline)) bool add_sums(
        km::Compute& compute,
        const Sums& s,
        uint32_t core,
        uint32_t arena,
        uint32_t done,
        uint32_t came
    ) {
        const SumsSeat here(s, core);
        uint32_t from = 0;
        // what `senders` cores sent, onto these units
        const auto add = [&](uint32_t senders, const Band& units) {
            for (uint32_t i = 1; i < senders; ++i) {
                if (!take(compute, came, from)) {
                    return false;
                }
#if defined(TRISC_PACK)
                each_run(s, units, [&](uint32_t at, uint32_t place, uint32_t count) {
                    add_units(
                        from + at * kUnitBytes,
                        arena + s.at_own + place * kUnitBytes,
                        count
                    );
                });
#endif
            }
            return true;
        };
#if defined(TRISC_PACK)
        const auto whole = [&](const Band& units) {
            const uint32_t last = s.place(units.first + units.count - 1) + 1;
            settle_stores(arena + s.at_own + last * kUnitBytes - 4);
            return give(compute, done, 1);
        };
#endif
        if (here.part.count == 0) {
            return true;
        }
        if (!add(here.members, here.part)) {
            return false;
        }
        PACK((whole(here.part)));
        PACK(NN_EVENT(kCast, 4));
        const Band piece = {here.part.first + here.piece.first, here.piece.count};
        if (piece.count == 0) {
            return true;
        }
        if (!add(here.groups, piece)) {
            return false;
        }
#if defined(TRISC_PACK)
        for (uint32_t unit = piece.first; unit < piece.first + piece.count; ++unit) {
            if (s.result[unit / s.each].type == kBf16) {
                halve_unit(arena + s.at_own + s.place(unit) * kUnitBytes);
            }
        }
        NN_EVENT(kCast, 5);
        whole(piece);
#endif
        return true;
    }

}  // namespace nn

#endif
