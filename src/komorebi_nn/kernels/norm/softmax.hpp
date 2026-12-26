// Compute's part of a softmax over the last dimension of tiles. A tile row passes three
// times: its rows' greatest as its tiles land; the exponentials of x less that, which
// wait in L1 as fp32, and their sum; then each of them over the sum. A logarithm needs
// no exponentials again: x less the greatest less the sum's logarithm.
#pragma once

#include <stdint.h>

#include "row_tiles.hpp"
#include "softmax_vector.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    class SoftmaxRows : public RowTiles {
    public:
        using RowTiles::RowTiles;

        // As RowCompute's.
        template <typename Next>
        bool run(
            km::Compute& compute,
            const NormRow& row,
            Next next,
            uint32_t done,
            uint32_t drained
        ) {
            const bool log = p_.flags & kLogarithm;
            NN_EVENT(kStarts, row.row);
            wait_registers();
            for (uint32_t i = 0; i < p_.batches(); ++i) {
                if (i != 0 && !next()) {
                    return false;
                }
                add(row, p_.batch(row.row, i), i == 0, i == p_.whole_batches());
            }
            MATH((rows::end_greatest()));
            MATH((log || wide_ ? rows::exact_constants() : rows::short_constants()));
            each_pair([&](uint32_t first, uint32_t tiles) {
                raise(row, first, tiles, log);
            });
            wait_registers();  // the exponentials are in L1
            MATH((rows::end_powers(log)));
            bool going = true;
            each_pair([&](uint32_t first, uint32_t tiles) {
                divide(row, first, tiles, log);
#if defined(TRISC_PACK)
                _llk_packer_wait_for_math_done_();
                for (uint32_t i = 0; i < tiles; ++i) {
                    pack_page((first & 2) + i, row.data + (first + i) * bytes_, wide_);
                }
                _llk_pack_dest_section_done_<kSync, true, false>();
                going = going && written(compute, row, first, tiles, done, drained);
#endif
            });
            NN_EVENT(kEnds, row.row);
            return going;
        }

    private:
        // A pair of the row's tiles at a time, in registers 0 and 1 or 2 and 3: pack
        // empties the ones while the others are filled.
        template <typename Body>
        void each_pair(Body body) {
            for (uint32_t first = 0; first < p_.wide; first += 2) {
                if (first != 0) {
                    MATH((_llk_math_wait_for_dest_available_<kSync>()));
                }
                wait_vectors();
                body(first, least(p_.wide - first, 2));
            }
        }

        // The tile that ends early, if it is one of `tiles` from `first` on, without
        // what is behind its columns.
        void shut(uint32_t first, uint32_t tiles, uint32_t to) {
            if (ragged_ != 0 && first + tiles == p_.wide) {
                MATH((rows::shut(to + tiles - 1, ragged_, !wide_)));
            }
        }

        // A batch into the rows' greatest.
        void add(const NormRow& row, const Band& batch, bool begins, bool ragged) {
            wait_vectors();
            tiles_in(row, batch.first, batch.count, 0);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            if (begins) {
                rows::begin_greatest();
            }
            if (ragged) {
                rows::shut(0, ragged_, !wide_);
            }
            wide_ ? rows::greatest<false>(batch.count)
                  : rows::greatest<true>(batch.count);
#endif
        }

        // The exponentials of a pair of tiles: into the sums, and to L1.
        void raise(const NormRow& row, uint32_t first, uint32_t tiles, bool log) {
            const uint32_t at = first & 2;
            tiles_in(row, first, tiles, at);
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            shut(first, tiles, at);
            if (log) {
                wide_ ? rows::powers<false, false>(at, tiles)
                      : rows::powers<true, false>(at, tiles);
            } else if (wide_) {
                rows::powers<false, true>(at, tiles);
            } else {
                rows::short_powers(at, tiles);
            }
            _llk_math_dest_section_done_<kSync, true>();
#elif defined(TRISC_PACK)
            _llk_packer_wait_for_math_done_();
            for (uint32_t i = 0; i < tiles && !log; ++i) {
                pack_page(at + i, power_at(first + i), true);
            }
            _llk_pack_dest_section_done_<kSync, true, false>();
#endif
        }

        void divide(const NormRow& row, uint32_t first, uint32_t tiles, bool log) {
            const uint32_t at = first & 2;
            if (log) {
                tiles_in(row, first, tiles, at);
            } else {
                for (uint32_t i = 0; i < tiles; ++i) {
                    UNPACK((bring(power_at(first + i), true)));
                    MATH((brought(at + i, true)));
                }
            }
#if defined(TRISC_MATH)
            _llk_math_eltwise_sfpu_start_(0);
            if (log) {
                wide_ ? rows::finish<false, true>(at, tiles)
                      : rows::finish<true, true>(at, tiles);
            } else {
                wide_ ? rows::finish<false, false>(at, tiles)
                      : rows::finish<true, false>(at, tiles);
            }
            _llk_math_dest_section_done_<kSync, true>();
#endif
        }

        uint32_t power_at(uint32_t tile) const {
            return arena_ + p_.at_page + tile * 4096;
        }
    };

}  // namespace nn

#endif
