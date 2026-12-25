// Mover A's part of a normalisation of rows: the weight and the bias once, then each
// tile row whole.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "row_norm.h"

namespace nn {

    // `count` pages of a dense storage from page `first` on.
    inline void read_dense(
        uint32_t address, uint32_t first, uint32_t count, uint8_t type, uint32_t to
    ) {
        const uint32_t bytes = kPageItems << item_shift(type);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read(
                page_noc(address, first + i, bytes, 0), to + i * bytes, bytes
            );
        }
    }

    // The tile rows of core `rank` of `size`.
    template <typename Core>
    __attribute__((noinline)) bool read_rows(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t freed,
        uint32_t rank,
        uint32_t size
    ) {
        NN_PART();
        if (block.bytes != sizeof(RowNorm)) {
            return false;
        }
        for (uint32_t i = 0; i < sizeof(RowNorm) / 4; ++i) {
            l1_words(arena)[i] = block.words[i];
        }
        const RowNorm& p = *reinterpret_cast<const RowNorm*>(arena);
        const uint32_t affine = arena + p.at_affine;
        if (p.flags & kWeighted) {
            read_dense(
                p.weight, p.weight_page, p.affine_pages(), p.weight_type, affine
            );
        }
        if (p.flags & kBiased) {
            const uint32_t to = affine + p.affine_pages() * 4096;
            read_dense(p.bias, p.bias_page, p.affine_pages(), p.bias_type, to);
        }
        if (
            !NN_TIMED(kReads, core.flushed(km::kFlushReads, km::kStReader)) ||
            !give(core, work, arena)
        ) {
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
            const uint32_t data = arena + p.at_rows + seat * p.wide * bytes;
            const uint32_t first = p.x_page + row * p.wide;
            uint32_t tile = start;
            for (uint32_t i = 0; i < p.wide; ++i) {
                noc_async_read(
                    page_noc(p.x, first + tile, bytes, 0), data + tile * bytes, bytes
                );
                tile = tile + 1 == p.wide ? 0 : tile + 1;
            }
            const uint32_t at = arena + kNormRowsAt + seat * sizeof(NormRow);
            *reinterpret_cast<NormRow*>(at) = {data, row, seat, 0};
            if (
                !NN_TIMED(kReads, core.flushed(km::kFlushReads, km::kStReader)) ||
                !give(core, work, at)
            ) {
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

}  // namespace nn
