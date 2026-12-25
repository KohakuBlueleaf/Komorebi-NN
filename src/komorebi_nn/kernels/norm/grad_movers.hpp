// Mover A's part of a normalisation's gradients: the weight once, then each tile row of
// x and g with its statistics.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "read.hpp"
#include "row_grad.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Starts to read `count` fp32 of a dense storage from element `first` on; returns
    // where the first one will be: DRAM is read by 64 bytes from a multiple of 64.
    inline uint32_t read_values(
        uint32_t address, uint32_t first, uint32_t count, uint32_t to
    ) {
        uint32_t at = first * 4 & ~63u;
        const uint32_t found = to + (first * 4 - at), end = (first + count) * 4;
        while (at < end) {
            const uint32_t page = at / 4096, in = at % 4096;
            uint32_t bytes = (end - at + 63) & ~63u;
            bytes = bytes < 4096 - in ? bytes : 4096 - in;
            noc_async_read(page_noc(address, page, 4096, in), to, bytes);
            at += bytes;
            to += bytes;
        }
        return found;
    }

    // The tile rows of core `rank` of `size`.
    template <typename Core>
    __attribute__((noinline)) bool read_gradients(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        if (block.bytes != sizeof(RowGrad)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(RowGrad) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        const RowGrad& p = *reinterpret_cast<const RowGrad*>(arena);
        if (p.flags & kGradWeighted) {
            read_dense(
                p.weight,
                p.weight_page,
                p.weight_pages(),
                p.weight_type,
                arena + p.at_weight
            );
        }
        if (!core.flushed(km::kFlushReads, km::kStReader) || !give(core, work, arena)) {
            return false;
        }
        const uint32_t bytes = p.page_bytes(), writes = p.writes();
        const uint32_t start = rank % p.wide;  // cores begin at different banks
        uint32_t word = 0, out = 0, seat = 0;
        const uint32_t end = p.rows * (rank + 1) / size;
        for (uint32_t row = p.rows * rank / size; row < end; ++row) {
            if (out == p.held) {
                for (uint32_t i = 0; i < writes; ++i) {
                    if (!take(core, freed, word)) {
                        return false;
                    }
                }
                --out;
            }
            const uint32_t lines = p.lines_of(row), used = p.used_bytes(lines);
            const uint32_t x = arena + p.at_rows + seat * 2 * p.wide * bytes;
            const uint32_t g = x + p.wide * bytes, first = row * p.wide;
            uint32_t tile = start;
            for (uint32_t i = 0; i < p.wide; ++i) {
                const uint32_t at = tile * bytes;
                noc_async_read(
                    page_noc(p.x, p.x_page + first + tile, bytes, 0), x + at, used
                );
                noc_async_read(
                    page_noc(p.g, p.g_page + first + tile, bytes, 0), g + at, used
                );
                tile = tile + 1 == p.wide ? 0 : tile + 1;
            }
            const uint32_t matrix = row / p.high, tr = row - matrix * p.high;
            const uint32_t space = arena + p.at_lines + seat * 2 * kGradLineBytes;
            const uint32_t rstd = (
                read_values(
                    p.rstd, p.rstd_first + matrix * p.rstd_step + tr * 32, lines, space
                )
            );
            uint32_t mean = 0;
            if (p.flags & kGradCentred) {
                mean = (
                    read_values(
                        p.mean,
                        p.mean_first + matrix * p.mean_step + tr * 32,
                        lines,
                        space + kGradLineBytes
                    )
                );
            }
            if (!core.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            invalidate_l1_cache();
            const uint32_t state = arena + p.at_state + seat * kStateBytes;
            // a band's rows past the last are 0: math adds up whole bands
            for (uint32_t i = 0; i < ((lines + 3) & ~3u); ++i) {
                volatile tt_l1_ptr uint32_t*
                    to = (l1_words(state) + (i >> 4) * 512 + (i & 15) * 16);
                to[0] = mean == 0 || i >= lines ? 0 : l1_words(mean)[i];
                to[1] = i >= lines ? 0 : l1_words(rstd)[i];
            }
            const uint32_t at = arena + kGradPiecesAt + seat * sizeof(GradPiece);
            *reinterpret_cast<GradPiece*>(at) = {g, x, x, state, row, seat, lines, 0};
            if (!give(core, work, at)) {
                return false;
            }
            ++out;
            seat = seat + 1 == p.held ? 0 : seat + 1;
        }
        if (!give(core, work, kEnd)) {
            return false;
        }
        for (uint32_t i = 0; i < out * writes; ++i) {
            if (!take(core, freed, word)) {
                return false;
            }
        }
        return true;
    }

}  // namespace nn

#endif
