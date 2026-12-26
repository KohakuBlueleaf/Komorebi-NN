// Compute's part of a softmax's gradient over the last dimension of tiles, from the
// result y: of y itself dx = y (g - sum(g y)), of a logarithm dx = g - exp(y) sum(g).
// A core holds a tile row of g and behind it one of y. The sum is added up as the tiles
// land; dx replaces g.
#pragma once

#include <stdint.h>

#include "row_tiles.hpp"
#include "softmax_vector.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    class SoftmaxGrad : public RowTiles {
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
            MATH((rows::end_total(log, wide_)));
            bool going = true;
            each_pair([&](uint32_t first, uint32_t tiles) {
                const uint32_t at = first & 2;
                tiles_in(row, first, tiles, at);
                tiles_in(row, p_.wide + first, tiles, kWith);
#if defined(TRISC_MATH)
                _llk_math_eltwise_sfpu_start_(0);
                if (!log) {
                    wide_ ? rows::slope<false>(at, tiles)
                          : rows::slope<true>(at, tiles);
                } else {
                    wide_ ? rows::log_slope(at, tiles)
                          : rows::short_log_slope(at, tiles);
                }
                _llk_math_dest_section_done_<kSync, true>();
#elif defined(TRISC_PACK)
                going = going && put(compute, row, first, tiles, done, drained);
#endif
            });
            NN_EVENT(kEnds, row.row);
            return going;
        }

    private:
        static constexpr uint32_t kWith = 4;  // rows::kWith

        // A batch into the rows' sums, of g or of g y; two tiles of both at a time.
        void add(const NormRow& row, const Band& batch, bool begins, bool ragged) {
            const bool log = p_.flags & kLogarithm;
            const uint32_t most = log ? 4 : 2;
            for (uint32_t i = 0; i < batch.count; i += most) {
                const uint32_t first = batch.first + i;
                const uint32_t tiles = least(batch.count - i, most);
                wait_vectors();
                tiles_in(row, first, tiles, 0);
                if (!log) {
                    tiles_in(row, p_.wide + first, tiles, 2);
                }
#if defined(TRISC_MATH)
                _llk_math_eltwise_sfpu_start_(0);
                if (begins && i == 0) {
                    rows::begin_greatest();  // the sums are 0
                }
                if (ragged) {
                    rows::shut(0, ragged_, 0);
                    if (!log) {
                        rows::shut(2, ragged_, 0);
                    }
                }
                if (log) {
                    wide_ ? rows::total<false, false>(tiles)
                          : rows::total<true, false>(tiles);
                } else {
                    wide_ ? rows::total<false, true>(tiles)
                          : rows::total<true, true>(tiles);
                }
#endif
            }
        }
    };

}  // namespace nn

#endif
