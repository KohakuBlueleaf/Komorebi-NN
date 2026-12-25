// Compute's part of a normalisation of rows: x's tiles added up, then brought again by
// four and made y with the statistics that stay in a register. y replaces x in L1.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/lists.hpp"
#include "../common/registers.hpp"
#include "../common/tokens.hpp"
#include "row_norm.h"
#include "vector.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    // 16 values from element `first` on, as fp32; `fill` where there are none.
    inline vuint32m4_t affine(uint32_t from, uint8_t type, uint32_t first, float fill) {
        if (from == 0) {
            return __riscv_vmv_v_x_u32m4(__builtin_bit_cast(uint32_t, fill), 16);
        }
        if (type == kFp32) {
            return (
                __riscv_vle32_v_u32m4(
                    reinterpret_cast<const uint32_t*>(from) + first, 16
                )
            );
        }
        const auto halves = (
            __riscv_vle16_v_u16m2(reinterpret_cast<const uint16_t*>(from) + first, 16)
        );
        return __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(halves, 16), 16, 16);
    }

    // For each four tiles of a row a page: 4 equal rows of the weight's 16 values, then
    // 4 of the bias', for each half of a tile.
    __attribute__((noinline)) void make_factors(const RowNorm& p, uint32_t arena) {
        const uint32_t from = arena + p.at_affine;
        const uint32_t weight = p.flags & kWeighted ? from : 0;
        const uint32_t bias = (p.flags & kBiased ? from + p.affine_pages() * 4096 : 0);
        uint32_t* to = reinterpret_cast<uint32_t*>(arena + p.at_factors);
        for (uint32_t half = 0; half < 2 * p.wide; ++half) {
            for (uint32_t which = 0; which < 2; ++which) {
                const auto values = (
                    which == 0
                        ? affine(weight, p.weight_type, half * 16, 1.0f)
                        : affine(bias, p.bias_type, half * 16, 0.0f)
                );
                for (uint32_t row = 0; row < 4; ++row, to += 16) {
                    __riscv_vse32_v_u32m4(to, values, 16);
                }
            }
        }
        settle_stores(reinterpret_cast<uint32_t>(to) - 4);
    }
#endif

    class RowCompute : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;

    public:
        RowCompute(const RowNorm& p, uint32_t arena) :
            p_(p),
            arena_(arena),
            bytes_(p.page_bytes()),
            ragged_(p.width % 32),
            whole_(p.wide - (ragged_ != 0)),
            wide_(p.type != kBf16) {
#if defined(TRISC_MATH)
            rows::set_steps();
#endif
        }

        bool run(km::Compute& compute, const NormRow& row, uint32_t done) {
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            for (uint32_t first = 0; first < whole_; first += 4) {
                add(row, first, least(whole_ - first, 4), false);
            }
            if (ragged_ != 0) {
                add(row, whole_, 1, true);
            }
            MATH((rows::end(
                p_.flags & kCentred,
                __builtin_bit_cast(float, p_.over),
                __builtin_bit_cast(float, p_.eps)
            )));
            for (uint32_t first = 0; first < p_.wide; first += 4) {
                const uint32_t tiles = least(p_.wide - first, 4);
                make(row, first, tiles);
#if defined(TRISC_PACK)
                if (!pack(compute, row, first, tiles, done)) {
                    return false;
                }
#endif
            }
            return true;
        }

    private:
        // Tiles from `first` on into the row's sums; the last one ends early.
        void add(const NormRow& row, uint32_t first, uint32_t tiles, bool ragged) {
            tiles_in(row, first, tiles);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            if (first == 0) {
                wide_ ? rows::begin<false>(p_.flags & kCentred)
                      : rows::begin<true>(p_.flags & kCentred);
            }
            if (ragged) {
                if (!wide_) {
                    raise_half(0);
                }
                rows::pad(ragged_);
            }
            wide_ || ragged ? rows::add<false>(tiles) : rows::add<true>(tiles);
#endif
        }

        void make(const NormRow& row, uint32_t first, uint32_t tiles) {
            MATH((first != 0 ? _llk_math_wait_for_dest_available_<kSync>() : (void)0));
            tiles_in(row, first, tiles);
            if (p_.scaled()) {
                UNPACK((bring(arena_ + p_.at_factors + first * 1024, true)));
                MATH((brought(rows::kFactors, true)));
            }
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            if (p_.scaled()) {
                wide_ ? rows::apply<false, true>(tiles)
                      : rows::apply<true, true>(tiles);
            } else {
                wide_ ? rows::apply<false, false>(tiles)
                      : rows::apply<true, false>(tiles);
            }
            _llk_math_dest_section_done_<kSync, true>();
#endif
        }

        // Tiles from `first` on into registers 0 and on.
        void tiles_in(const NormRow& row, uint32_t first, uint32_t tiles) {
            MATH((TTI_STALLWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU
            )));
            for (uint32_t i = 0; i < tiles; ++i) {
                UNPACK((bring(row.data + (first + i) * bytes_, wide_)));
                MATH((brought(i, wide_)));
            }
        }

#if defined(TRISC_PACK)
        bool pack(
            km::Compute& compute,
            const NormRow& row,
            uint32_t first,
            uint32_t tiles,
            uint32_t done
        ) {
            const bool keeps = first == 0 && p_.flags & (kKeepMean | kKeepRstd);
            _llk_packer_wait_for_math_done_();
            if (keeps) {
                pack_page(rows_state, arena_ + p_.at_page, true);
            }
            const uint32_t data = row.data + first * bytes_;
            for (uint32_t i = 0; i < tiles; ++i) {
                pack_page(i, data + i * bytes_, wide_);
            }
            // the statistics stay for the row's other tiles
            if (first + tiles == p_.wide) {
                _llk_pack_dest_section_done_<kSync, true>();
            } else {
                _llk_pack_dest_section_done_<kSync, true, false>();
            }
            Slot* slot = reinterpret_cast<Slot*>(arena_ + p_.at_slots);
            slot += row.seat * p_.writes() + first / 4;
            *slot = {
                data,
                p_.y_page + row.row * p_.wide + first,
                tiles,
                p_.y,
                bytes_,
                0,
                0,
                {}
            };
            if (!give(compute, done, reinterpret_cast<uint32_t>(slot))) {
                return false;
            }
            return !keeps || keep(compute, row, done);
        }

        // The row's mean and rstd from the register's page, 32 values each.
        bool keep(km::Compute& compute, const NormRow& row, uint32_t done) {
            ckernel::tensix_sync();
            invalidate_l1_cache();
            const uint32_t* page = (
                reinterpret_cast<const uint32_t*>(arena_ + p_.at_page)
            );
            uint32_t to = arena_ + p_.at_lines + row.seat * 256;
            Slot* slot = reinterpret_cast<Slot*>(arena_ + p_.at_slots);
            slot += row.seat * p_.writes() + p_.groups();
            for (uint32_t which = 0; which < 2; ++which) {
                if (!(p_.flags & (which == 0 ? kKeepMean : kKeepRstd))) {
                    continue;
                }
                uint32_t* line = reinterpret_cast<uint32_t*>(to);
                for (uint32_t i = 0; i < 32; ++i) {  // the second or the fourth face
                    line[i] = page[256 + (i >> 4) * 512 + (i & 15) * 16 + which];
                }
                settle_stores(to + 124);
                *slot = {
                    to,
                    row.row / 32,
                    1,
                    which == 0 ? p_.mean : p_.rstd,
                    4096,
                    row.row % 32 * 128,
                    128,
                    {}
                };
                if (!give(compute, done, reinterpret_cast<uint32_t>(slot))) {
                    return false;
                }
                to += 128;
                ++slot;
            }
            return true;
        }

        static constexpr uint32_t rows_state = 7;  // rows::kState
#endif

        const RowNorm& p_;
        const uint32_t arena_, bytes_, ragged_, whole_;
        const bool wide_;  // 32 bits an element
    };

    __attribute__((noinline)) void make_rows(
        km::Compute& compute, uint32_t work, uint32_t done
    ) {
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        const RowNorm& p = *reinterpret_cast<const RowNorm*>(arena);
        PACK((p.scaled() ? make_factors(p, arena) : (void)0));
        PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, 1)));
        UNPACK(((void)compute.handed(ckernel::ThreadId::PackThreadId)));
        RowCompute rows(p, arena);
        while (take(compute, work, word) && word != kEnd) {
            invalidate_l1_cache();
            if (!rows.run(compute, *reinterpret_cast<const NormRow*>(word), done)) {
                break;
            }
        }
        rows.leave();
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
