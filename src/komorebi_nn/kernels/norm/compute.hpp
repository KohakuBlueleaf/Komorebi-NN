// Compute's part of a normalisation of rows: x's tiles added up by four as they land,
// then brought again from L1 and made y with the statistics that stay in a register,
// and with the weight and the bias, whose pages do too. y replaces x in L1.
#pragma once

#include <stdint.h>

#include "row_tiles.hpp"
#include "vector.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    class RowCompute : public RowTiles {
    public:
        using RowTiles::RowTiles;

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
            if (p_.parts > 1 && !share(compute, next, drained)) {
                return false;
            }
            MATH((rows::end(
                p_.flags & kCentred,
                __builtin_bit_cast(float, p_.over),
                __builtin_bit_cast(float, p_.eps),
                p_.bands
            )));
            // the statistics stay in their register for y, which math makes meanwhile
            if (p_.flags & (kKeepMean | kKeepRstd)) {
                MATH((_llk_math_dest_section_done_<kSync, true>()));
#if defined(TRISC_PACK)
                if (!keep(compute, row, done)) {
                    return false;
                }
#endif
            }
            if (p_.tells_values() && !next()) {
                return false;
            }
            for (uint32_t first = p_.begin; first < p_.end; first += 2) {
                make(row, first, least(p_.end - first, 2), first == p_.begin);
#if defined(TRISC_PACK)
                if (!pack(
                    compute, row, first, least(p_.end - first, 2), done, drained
                )) {
                    return false;
                }
#endif
            }
            NN_EVENT(kEnds, row.row);
            return true;
        }

    private:
#if defined(TRISC_MATH)
        void begin() {
            wide_ ? rows::begin<false>(p_.flags & kCentred, p_.bands)
                  : rows::begin<true>(p_.flags & kCentred, p_.bands);
        }
#endif

        // A batch into the row's sums; the last tile of a row may end early.
        void add(const NormRow& row, const Band& batch, bool begins, bool ragged) {
            wait_vectors();
            if (begins && p_.shares_pivot()) {
                UNPACK((bring(arena_ + p_.at_pivot, wide_)));
                MATH((brought(0, wide_)));
                MATH((_llk_math_eltwise_sfpu_start_(0)));
                MATH((begin()));
                wait_vectors();
                begins = false;
            }
            tiles_in(row, batch.first, batch.count, 0);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            if (begins) {
                begin();
            }
            if (ragged) {
                if (!wide_) {
                    raise_half(0);
                }
                rows::pad(ragged_);
            }
            wide_ || ragged ? rows::add<false>(batch.count, p_.bands)
                            : rows::add<true>(batch.count, p_.bands);
#endif
        }

        // The core's sums joined with those of the row's other cores.
        template <typename Next>
        __attribute__((noinline)) bool share(
            km::Compute& compute, Next next, uint32_t drained
        ) {
#if defined(TRISC_MATH)
            using namespace rows;
            gather(state(kSum), vector_of(kParts, 0), true, p_.bands);
            gather(state(kSquares), vector_of(kParts, 1), true, p_.bands);
#endif
            if (!tell(compute, next, drained)) {
                return false;
            }
#if defined(TRISC_MATH)
            join(p_.parts);
            spread(vector_of(kJoined, 0), state(kSum), false, p_.bands);
            spread(vector_of(kJoined, 1), state(kSquares), false, p_.bands);
#endif
            return true;
        }

        // y of a pair of tiles, in registers 0 and 1 or 2 and 3: pack empties the ones
        // while the others are filled.
        void make(const NormRow& row, uint32_t first, uint32_t tiles, bool begins) {
            if (!begins) {
                MATH((_llk_math_wait_for_dest_available_<kSync>()));
            }
            const uint32_t at = first & 2;
            wait_vectors();
            if (begins || first % 32 == 0) {  // a page of values has those of 32 tiles
                const uint32_t values = (
                    arena_ + p_.affine_at(row.seat) + first / 32 * 4096
                );
                values_in(values, kWeighted, p_.weight_type, kWeightAt);
                values_in(
                    values + p_.affine_pages() * 4096, kBiased, p_.bias_type, kBiasAt
                );
            }
            if (!stays_) {
                tiles_in(row, first, tiles, at);
            }
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            if (at == 0) {
                rows::spread_factors(
                    first % 32,
                    least(p_.end - first, 4),
                    (p_.flags & kWeighted ? 1 : 0) | (p_.flags & kBiased ? 2 : 0) |
                        (p_.flags & kOnes ? 4 : 0),
                    (p_.weight_type == kBf16 ? 1 : 0) | (p_.bias_type == kBf16 ? 2 : 0)
                );
            }
            !wide_        ? rows::apply<true, true>(at, tiles, p_.bands)
                : y_wide_ ? rows::apply<false, false>(at, tiles, p_.bands)
                          : rows::apply<false, true>(at, tiles, p_.bands);
            _llk_math_dest_section_done_<kSync, true>();
#endif
        }

        // The page of values at `at` into register `to`, if the norm has such ones.
        void values_in(uint32_t at, uint8_t flag, uint8_t type, uint32_t to) {
            if (p_.flags & flag) {
                UNPACK((bring(at, type != kBf16)));
                MATH((brought(to, type != kBf16)));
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
            _llk_packer_wait_for_math_done_();
            for (uint32_t i = 0; i < tiles; ++i) {
                pack_page((first & 2) + i, y_at(row, first + i), y_wide_);
            }
            _llk_pack_dest_section_done_<kSync, true, false>();
            return written(compute, row, first, tiles, done, drained);
        }

        // The row's mean and rstd from the register's page, 32 values each.
        bool keep(km::Compute& compute, const NormRow& row, uint32_t done) {
            pack_register(kStateAt, arena_ + p_.at_page);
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

#endif

        static constexpr uint32_t kWeightAt = 5, kBiasAt = 6;  // rows::kWeight, kBias
    };

}  // namespace nn

#endif
