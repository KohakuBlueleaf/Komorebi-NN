// Pack's part of a recode: pages to block floats or back, an element at a time.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/lists.hpp"
#include "../common/tokens.hpp"
#include "block_float.h"
#include "recode.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_PACK)
    __attribute__((noinline)) inline void recode_page(
        const Recode& call, uint32_t page, uint32_t from, uint32_t to
    ) {
        const auto* const words = reinterpret_cast<const uint32_t*>(from);
        const auto* const halves = reinterpret_cast<const uint16_t*>(from);
        auto* const out = reinterpret_cast<uint32_t*>(to);
        if (is_block_float(call.from)) {
            const uint32_t bits = call.from == kBfp8 ? 7 : 3;
            if (call.to == kBf16) {
                auto* const made = reinterpret_cast<uint16_t*>(to);
                from_block_float(words, bits, [&](uint32_t k, uint32_t word) {
                    made[k] = word >> 16;
                });
            } else {
                from_block_float(words, bits, [&](uint32_t k, uint32_t word) {
                    out[k] = word;
                });
            }
            return;
        }
        const uint32_t bits = call.to == kBfp8 ? 7 : 3;
        const uint32_t wide = (call.width + 31) / 32, high = (call.height + 31) / 32;
        const uint32_t row = page / wide % high, column = page % wide;
        const uint32_t rows = least(call.height - row * 32, 32);
        const uint32_t columns = least(call.width - column * 32, 32);
        if (call.from == kBf16) {
            const auto at = [&](uint32_t k) {
                return uint32_t{halves[k]} << 16;
            };
            to_block_float(at, out, bits, rows, columns);
        } else {
            const auto at = [&](uint32_t k) {
                return words[k];
            };
            to_block_float(at, out, bits, rows, columns);
        }
    }
#endif

    inline void recode(km::Compute& compute, uint32_t work, uint32_t done) {
        uint32_t arena = 0, at = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        while (take(compute, work, at) && at != kEnd) {
#if defined(TRISC_PACK)
            invalidate_l1_cache();
            const Recode& call = *reinterpret_cast<const Recode*>(arena);
            const RecodeTask& task = *reinterpret_cast<const RecodeTask*>(at);
            Slot* const
                slot = (reinterpret_cast<Slot*>(arena + kRecodeSlotsAt) + task.half);
            const uint32_t read = arena + kRecodeReadAt + task.half * kRecodeHalf;
            const uint32_t made = arena + kRecodeMadeAt + task.half * kRecodeHalf;
            const uint32_t from = tile_bytes(call.from), to = tile_bytes(call.to);
            const uint32_t page = task.page, count = task.count;
            for (uint32_t i = 0; i < count; ++i) {
                recode_page(call, page + i, read + i * from, made + i * to);
            }
            *slot = {made, page, count, call.result, to, 0, 0, {}};
            settle_stores(made + count * to - 4);
            settle_stores(reinterpret_cast<uint32_t>(slot + 1) - 4);
            if (!give(compute, done, reinterpret_cast<uint32_t>(slot))) {
                return;
            }
#endif
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
