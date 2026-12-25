// Compute's part of a normalisation of rows: x's tiles added up by four as they land,
// then brought again from L1 and made y with the statistics that stay in a register,
// and with the weight and the bias, whose pages do too. y replaces x in L1.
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

    class RowCompute : public Registers<DstSync::SyncFull> {
        static constexpr DstSync kSync = DstSync::SyncFull;

    public:
        RowCompute(const RowNorm& p, uint32_t arena) :
            p_(p),
            arena_(arena),
            bytes_(p.page_bytes()),
            ragged_(p.width % 32),
            wide_(p.type != kBf16) {
#if defined(TRISC_MATH)
            rows::set_steps();
            ckernel::tensix_sync();
            TTI_SEMINIT(2, 0, p_stall::SEMAPHORE_1);  // registers 0, 1 and 2, 3
#endif
        }

        // After the last row: the registers are 0, as the next handler takes them.
        void finish() {
            wait_registers();
            MATH((_llk_math_dest_section_done_<kSync, true>()));
            PACK((_llk_packer_wait_for_math_done_()));
            PACK((_llk_pack_dest_section_done_<kSync, true>()));
            leave();
        }

        // `row`: its first batch is here; `next()` waits for another one. `done`,
        // `drained`: where mover B, and A, are told of y.
        template <typename Next>
        bool run(
            km::Compute& compute,
            const NormRow& row,
            Next next,
            uint32_t done,
            uint32_t drained
        ) {
            NN_EVENT(kStarts, row.row);
            wait_registers();
            const uint32_t batches = p_.batches();
            for (uint32_t i = 0; i < batches; ++i) {
                if (i != 0 && !next()) {
                    return false;
                }
                const Band tiles = p_.batch(row.row, i);
                add(row, tiles, i == 0, i == p_.whole_batches());
            }
            MATH((rows::end(
                p_.flags & kCentred,
                __builtin_bit_cast(float, p_.over),
                __builtin_bit_cast(float, p_.eps)
            )));
            for (uint32_t first = 0; first < p_.wide; first += 2) {
                make(row, first, least(p_.wide - first, 2), first == 0);
#if defined(TRISC_PACK)
                if (!pack(
                    compute, row, first, least(p_.wide - first, 2), done, drained
                )) {
                    return false;
                }
#endif
            }
            NN_EVENT(kEnds, row.row);
            return true;
        }

    private:
        // Math has all registers: pack is done with those that hold y.
        void wait_registers() {
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            MATH((_llk_math_dest_section_done_<kSync, true>()));
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            PACK((_llk_packer_wait_for_math_done_()));
            PACK((_llk_pack_dest_section_done_<kSync, true, false>()));
        }

        // A batch into the row's sums; the last tile of a row may end early.
        void add(const NormRow& row, const Band& batch, bool begins, bool ragged) {
            wait_vectors();
            tiles_in(row, batch.first, batch.count, 0);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            if (begins) {
                wide_ ? rows::begin<false>(p_.flags & kCentred)
                      : rows::begin<true>(p_.flags & kCentred);
            }
            if (ragged) {
                if (!wide_) {
                    raise_half(0);
                }
                rows::pad(ragged_);
            }
            wide_ || ragged ? rows::add<false>(batch.count)
                            : rows::add<true>(batch.count);
#endif
        }

        // y of a pair of tiles, in registers 0 and 1 or 2 and 3: pack empties the ones
        // while the others are filled.
        void make(const NormRow& row, uint32_t first, uint32_t tiles, bool begins) {
            if (!begins) {
                MATH((_llk_math_wait_for_dest_available_<kSync>()));
            }
            const uint32_t at = first & 2;
            wait_vectors();
            if (first % 32 == 0) {  // a page of values has those of 32 tiles
                values_in(first / 32, kWeighted, p_.weight_type, kWeightAt);
                values_in(
                    p_.affine_pages() + first / 32, kBiased, p_.bias_type, kBiasAt
                );
            }
            tiles_in(row, first, tiles, at);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            if (p_.scaled() && at == 0) {
                rows::spread_factors(
                    first % 32,
                    least(p_.wide - first, 4),
                    (p_.flags & kWeighted ? 1 : 0) | (p_.flags & kBiased ? 2 : 0),
                    (p_.weight_type == kBf16 ? 1 : 0) | (p_.bias_type == kBf16 ? 2 : 0)
                );
            }
            if (p_.scaled()) {
                wide_ ? rows::apply<false, true>(at, tiles)
                      : rows::apply<true, true>(at, tiles);
            } else {
                wide_ ? rows::apply<false, false>(at, tiles)
                      : rows::apply<true, false>(at, tiles);
            }
            _llk_math_dest_section_done_<kSync, true>();
#endif
        }

        // Page `page` at at_affine into register `to`, if the norm has such values.
        void values_in(uint32_t page, uint8_t flag, uint8_t type, uint32_t to) {
            if (p_.flags & flag) {
                UNPACK((bring(arena_ + p_.at_affine + page * 4096, type != kBf16)));
                MATH((brought(to, type != kBf16)));
            }
        }

        void wait_vectors() {
            MATH((TTI_STALLWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU
            )));
        }

        // Tiles from `first` on into registers `to` and on.
        void tiles_in(const NormRow& row, uint32_t first, uint32_t tiles, uint32_t to) {
            for (uint32_t i = 0; i < tiles; ++i) {
                UNPACK((bring(row.data + (first + i) * bytes_, wide_)));
                MATH((brought(to + i, wide_)));
            }
        }

#if defined(TRISC_PACK)
        bool pack(
            km::Compute& compute,
            const NormRow& row,
            uint32_t first,
            uint32_t tiles,
            uint32_t done,
            uint32_t drained
        ) {
            const bool keeps = first == 0 && p_.flags & (kKeepMean | kKeepRstd);
            _llk_packer_wait_for_math_done_();
            if (keeps) {
                pack_page(rows_state, arena_ + p_.at_page, true);
            }
            for (uint32_t i = 0; i < tiles; ++i) {
                pack_page((first & 2) + i, row.data + (first + i) * bytes_, wide_);
            }
            // the statistics stay for the row's other tiles
            _llk_pack_dest_section_done_<kSync, true, false>();
            const uint32_t begin = first & ~3u, end = first + tiles;
            if (end % 4 != 0 && end != p_.wide) {
                return true;  // a slot has four
            }
            Slot* slot = reinterpret_cast<Slot*>(arena_ + p_.at_slots);
            slot += row.seat * p_.writes() + begin / 4;
            *slot = {
                row.data + begin * bytes_,
                p_.y_page + row.row * p_.wide + begin,
                end - begin,
                p_.y,
                bytes_,
                0,
                0,
                {}
            };
            const uint32_t to = row.helped && helps(first / 4) ? drained : done;
            if (!give(compute, to, reinterpret_cast<uint32_t>(slot))) {
                return false;
            }
            return begin != 0 || keep(compute, row, done);
        }

        // The row's mean and rstd from the register's page, 32 values each.
        bool keep(km::Compute& compute, const NormRow& row, uint32_t done) {
            if (!(p_.flags & (kKeepMean | kKeepRstd))) {
                return true;
            }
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
                for (uint32_t half = 0; half < 2; ++half) {  // the second, fourth face
                    const auto values = (
                        __riscv_vlse32_v_u32m4(page + 256 + half * 512 + which, 64, 16)
                    );
                    __riscv_vse32_v_u32m4(line + half * 16, values, 16);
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

        static constexpr uint32_t kWeightAt = 5, kBiasAt = 6;  // rows::kWeight, kBias

        const RowNorm& p_;
        const uint32_t arena_, bytes_, ragged_;
        const bool wide_;  // 32 bits an element
    };

    inline void make_rows(
        km::Compute& compute, uint32_t work, uint32_t done, uint32_t drained
    ) {
        NN_PART();
        uint32_t arena = 0, word = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        invalidate_l1_cache();
        const RowNorm& p = *reinterpret_cast<const RowNorm*>(arena);
        RowCompute rows(p, arena);
        const auto next = [&] {  // a batch of tiles has landed: its row
            const bool here = take(compute, work, word) && word != kEnd;
            invalidate_l1_cache();
            return here;
        };
        while (next()) {
            const NormRow& row = *reinterpret_cast<const NormRow*>(word);
            if (!rows.run(compute, row, next, done, drained)) {
                break;
            }
        }
        rows.finish();
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
