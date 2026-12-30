// Compute's part of what is made of the rows of tiles, whatever it is: a core holds a
// tile row in L1, brings its tiles into the registers as often as it needs them, and
// y replaces x: of half its size it stays behind the tiles that are read again.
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

    class RowTiles : public Registers<DstSync::SyncFull> {
    public:
        RowTiles(const RowNorm& p, uint32_t arena) :
            p_(p),
            arena_(arena),
            bytes_(p.page_bytes()),
            y_bytes_(p.y_bytes()),
            ragged_(p.width % 32),
            wide_(p.type != kBf16),
            y_wide_(p.y_type != kBf16),
            stays_(p.stays()) {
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

    protected:
        static constexpr DstSync kSync = DstSync::SyncFull;
        static constexpr uint32_t kStateAt = 7, kPartsAt = 4;  // rows::kState, kParts

        // Math has all registers: pack is done with those that hold y.
        void wait_registers() {
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            MATH((_llk_math_dest_section_done_<kSync, true>()));
            MATH((_llk_math_wait_for_dest_available_<kSync>()));
            PACK((_llk_packer_wait_for_math_done_()));
            PACK((_llk_pack_dest_section_done_<kSync, true, false>()));
        }

        void wait_vectors() {
            MATH((TTI_STALLWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU
            )));
        }

        // Tiles from `first` on into registers `to` and on.
        void tiles_in(const NormRow& row, uint32_t first, uint32_t tiles, uint32_t to) {
            for (uint32_t i = 0; i < tiles; ++i) {
                UNPACK((bring(row.data + (first - p_.begin + i) * bytes_, wide_)));
                MATH((brought(to + i, wide_)));
            }
        }

        // A pair of the row's tiles at a time, in registers 0 and 1 or 2 and 3: pack
        // empties the ones while the others are filled.
        template <typename Body>
        void each_pair(Body body) {
            for (uint32_t first = p_.begin; first < p_.end; first += 2) {
                if (first != p_.begin) {
                    MATH((_llk_math_wait_for_dest_available_<kSync>()));
                }
                wait_vectors();
                body(first, least(p_.end - first, 2));
            }
        }

        // Where tile `tile` of y is made: over x's.
        uint32_t y_at(const NormRow& row, uint32_t tile) const {
            return row.data + (tile - p_.begin) * y_bytes_;
        }

        // Register kPartsAt, whose head is this core's part of the row, told to the
        // row's cores; then theirs are in it.
        template <typename Next>
        bool tell(km::Compute& compute, Next next, uint32_t drained) {
            MATH((_llk_math_dest_section_done_<kSync, true>()));
#if defined(TRISC_PACK)
            pack_register(kPartsAt, arena_ + p_.at_sums);
            if (!give(compute, drained, kShare)) {
                return false;
            }
#endif
            if (!next()) {
                return false;
            }
            wait_vectors();
            UNPACK((bring(arena_ + p_.at_sums + 4096, true)));
            MATH((brought(kPartsAt, true)));
            MATH((_llk_math_eltwise_sfpu_start_(0)));
            return true;
        }

#if defined(TRISC_PACK)
        // Register `from`, made, to `at` as fp32.
        void pack_register(uint32_t from, uint32_t at) {
            _llk_packer_wait_for_math_done_();
            pack_page(from, at, true);
            _llk_pack_dest_section_done_<kSync, true, false>();
        }

        // Such a pair of y, made, into x's place.
        bool put(
            km::Compute& compute,
            const NormRow& row,
            uint32_t first,
            uint32_t tiles,
            uint32_t done,
            uint32_t drained
        ) {
            _llk_packer_wait_for_math_done_();
            for (uint32_t i = 0; i < tiles; ++i) {
                pack_page((first & 2) + i, y_at(row, first + i), y_wide_);
            }
            _llk_pack_dest_section_done_<kSync, true, false>();
            return written(compute, row, first, tiles, done, drained);
        }

        // Tiles `first` .. `first + tiles - 1` of y are in L1: mover B, or A, is told
        // where a slot's four are, or the row's last.
        bool written(
            km::Compute& compute,
            const NormRow& row,
            uint32_t first,
            uint32_t tiles,
            uint32_t done,
            uint32_t drained
        ) {
            const uint32_t begin = first & ~3u, end = first + tiles;
            if (end % 4 != 0 && end != p_.end) {
                return true;  // a slot has four
            }
            Slot* slot = reinterpret_cast<Slot*>(arena_ + p_.at_slots);
            slot += row.seat * p_.writes() + (begin - p_.begin) / 4;
            *slot = {
                y_at(row, begin),
                p_.dense ? p_.y_page + begin * 32
                         : p_.y_page + row.row * p_.wide + begin,
                end - begin,
                p_.y,
                y_bytes_,
                0,
                0,
                p_.dense ? y_bytes_ / 64 : 0,
                {}
            };
            const uint32_t to = row.helped && helps(first / 4) ? drained : done;
            return give(compute, to, reinterpret_cast<uint32_t>(slot));
        }
#endif

        const RowNorm& p_;
        const uint32_t arena_, bytes_, y_bytes_, ragged_;
        const bool wide_, y_wide_;  // 32 bits an element
        const bool stays_;          // x's tiles are still in registers 0 .. 3
    };

    // `Rows`: what is done with each row.
    template <typename Rows>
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
        Rows rows(p, arena);
        // a batch of tiles has landed: its row
        const auto next = [&]() __attribute__((noinline)) {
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
