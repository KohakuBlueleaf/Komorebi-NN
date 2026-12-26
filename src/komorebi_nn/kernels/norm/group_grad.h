// The gradients of a normalisation of groups. The tiles are shared out as those of the
// normalisation, a core holds its own of x and of g, y's gradient. With d = x - mean
// and r = rstd it adds up g and g d by column. Of a group's columns, times their
// weights w, come a = mean(g w) and b = mean(g w d r), and dx = g (r w) - d (r r b) - r
// a. Of all images' columns come dbias = sum(g) and dweight = sum(g d) r; where no dx
// is asked for these alone.
#pragma once

#include <stdint.h>

#include "group_norm.h"
#include "sums.h"

namespace nn {

    struct GroupGrad : GroupWork {
        uint32_t mean, mean_first, mean_step;  // dense fp32, a value a group; the step
        uint32_t rstd, rstd_first,
            rstd_step;                  // from an image's first to the next one's
        uint32_t at_stats, stat_bytes;  // room for a cell's means, or its rstds
        Sums sums;                      // dweight's and dbias'
        uint8_t weight_sum, bias_sum;   // 1 + which of the sums' results; 0: not asked
        uint8_t pad[2];

        // Where a cell's means (`which` 0) or rstds begin in their storage, and where
        // they come to: at the same place within 64 bytes.
        uint32_t stat_first(uint32_t cell, uint32_t which) const {
            const uint32_t image = cell / grid.cells();
            const uint32_t group = groups_of(cell - image * grid.cells()).first;
            return (
                which == 0
                    ? mean_first + image * mean_step + group
                    : rstd_first + image * rstd_step + group
            );
        }

        uint32_t stat_place(uint32_t held, uint32_t which) const {  // held: seat's
            return at_stats + (2 * held + which) * stat_bytes;
        }
    };

    // A core's sums over a group's columns, and once all cores' are joined the group's:
    // of g w and of g w d r.
    struct GroupLevel {
        float level, along;
    };

    constexpr uint32_t kGradBatch = 3;  // GroupGrad's `batch`

    // A tile column's page in L1: bands of 4 equal rows for the registers, and what
    // pack alone reads: element kColumnRstd, and kColumnWeight, of each half's.
    constexpr uint32_t kColumnRstd = 512, kColumnWeight = 528;

    constexpr uint32_t kGroupGradHeadBytes = 384;
    static_assert(sizeof(GroupGrad) <= kGroupGradHeadBytes);
    static_assert(sizeof(GroupGrad) <= kBlockBytes && sizeof(GroupLevel) == 8);

}  // namespace nn
