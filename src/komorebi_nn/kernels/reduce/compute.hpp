// Compute's part of a reduction: a map's steps on each page, their value gathered in
// the registers over a chunk of pages, the chunk's page folded and joined by pack.
#pragma once

#include <stdint.h>

#include "../map/compute.hpp"
#include "gather.hpp"
#include "period.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

    constexpr uint8_t kGathered = 7, kGatheredSecond = 6;  // registers

#if defined(TRISC_MATH)
    // 1 / k and (k - 1) / k.
    struct Shares {
        float one[kChunk + 1] = {}, rest[kChunk + 1] = {};

        constexpr Shares() {
            for (uint32_t k = 1; k <= kChunk; ++k) {
                one[k] = 1.0f / k;
                rest[k] = (k - 1.0f) / k;
            }
        }
    };

    constexpr Shares kShares;

    // The k-th value x: m += (x - m) / k, s += (x - m before)^2 (k - 1) / k.
    __attribute__((noinline)) void gather_spread(uint32_t from, uint32_t k) {
        const uint32_t x = from * kVectors * kRows;
        const uint32_t m = kGathered * kVectors * kRows;
        const uint32_t s = kGatheredSecond * kVectors * kRows;
        load_value(4, __builtin_bit_cast(uint32_t, kShares.one[k]));
        load_value(5, __builtin_bit_cast(uint32_t, kShares.rest[k]));
        recorded(9, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x);
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, m);
            TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, s);
            TTI_SFPMAD(0, p_sfpu::LCONST_1, 1, 0, 2);  // 0 = x - m
            TTI_SFPMAD(0, 4, 1, 1, 0);
            TTI_SFPMAD(0, 0, p_sfpu::LCONST_0, 3, 0);
            TTI_SFPMAD(3, 5, 2, 2, 0);
            TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, m);
            TT_SFPSTORE(2, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, s);
        });
    }

    // Both the largest so far, `sign` 1 or -1; a chunk's pages come in the order of
    // their places, so the first of equal ones stays. A NaN times 1 has its one form.
    __attribute__((noinline)) void gather_most(uint32_t from, uint32_t sign) {
        const uint32_t x = from * kVectors * kRows;
        const uint32_t best = kGathered * kVectors * kRows;
        load_value(4, sign);
        recorded(5, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x);
            TTI_SFPMAD(0, 4, p_sfpu::LCONST_0, 0, 0);
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, best);
            TTI_SFPSWAP(0, 1, 0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, best);
        });
    }

    __attribute__((noinline)) void gather_most_place(
        uint32_t from, uint32_t sign, uint32_t place
    ) {
        const uint32_t x = from * kVectors * kRows;
        const uint32_t best = kGathered * kVectors * kRows;
        const uint32_t at = kGatheredSecond * kVectors * kRows;
        load_value(4, sign);
        load_value(3, place);
        TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
        recorded(10, [&]() __attribute__((always_inline)) {
            TT_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, x);
            TTI_SFPMAD(0, 4, p_sfpu::LCONST_0, 0, 0);
            TT_SFPLOAD(1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, best);
            TT_SFPLOAD(2, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, at);
            TTI_SFPGT(0, 1, 0, 1);  // the lanes where 0 is larger than 1
            TTI_SFPMOV(0, 0, 1, 0);
            TTI_SFPMOV(0, 3, 2, 0);
            TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
            TT_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, best);
            TT_SFPSTORE(2, sfpi::SFPSTORE_MOD0_FMT_INT32, ADDR_MOD_7, at);
        });
    }

    // The same for integers.
    __attribute__((noinline)) void gather_place(uint32_t from, uint32_t place) {
        const uint32_t best = kGathered * kVectors, at = kGatheredSecond * kVectors;
        const uint32_t x = from * kVectors;
        each([&]() __attribute__((always_inline)) {
            const vInt key = load_i(x), now = load_i(best);
            const vInt more = less(now, key);
            v_if(more != 0) {
                store(best, key);
                store(at, vInt(static_cast<int32_t>(place)));
            }
            v_endif;
        });
    }

    // Page number `k` of a chunk, from 1, gathered from the program's register.
    inline void gather_page(const FoldHead& fold, const FoldPage& page, uint32_t k) {
        const uint8_t from = fold.value;
        const uint32_t gathered = kGathered * kVectors;
        const uint32_t sign = fold.key == kFloatLeast ? 0xBF800000 : 0x3F800000;
        const bool floats = fold.key >= kFloatMost;
        if (k == 1) {
            const uint32_t none = fold.op == kFoldPlace ? page.place : 0;
            const Operand x(from, nullptr);
            if (floats) {
                arithmetic(kMulF, gathered, x, Operand(kScalarBit, &sign));
            } else {
                copied(gathered, x, sfpi::SFPSTORE_MOD0_FMT_INT32);
            }
            if (fold.op == kFoldPlace || fold.op == kFoldSpread) {
                copied(
                    kGatheredSecond * kVectors,
                    Operand(kScalarBit, &none),
                    sfpi::SFPSTORE_MOD0_FMT_INT32
                );
            }
            return;
        }
        if (floats && fold.op == kFoldPlace) {
            gather_most_place(from, sign, page.place);
        } else if (floats) {
            gather_most(from, sign);
        } else if (fold.op == kFoldPlace) {
            gather_place(from, page.place);
        } else if (fold.op == kFoldSpread) {
            gather_spread(from, k);
        } else {
            constexpr uint8_t kCodes[] = {kAddF, kMulF, kAddI, kMulI, kMaxI};
            run_step({kCodes[fold.op], kGathered, kGathered, from, 0}, nullptr, {});
        }
    }
#endif

#if defined(TRISC_PACK)
    static_assert(kFoldAt + kFoldPages * 4096 + Periods::kRoom <= kMapRunsAt);
#endif

    class FoldCompute : public MapCompute<DstSync::SyncFull> {
        using Base = MapCompute<DstSync::SyncFull>;

    public:
        FoldCompute(const Block& block, uint32_t held) :
            Base(block, held),
            fold_(block.fold())
#if defined(TRISC_PACK)
            ,
            chunk_(held - kHeldAt + kFoldAt),
            totals_(fold_, chunk_ + 2 * 4096),
            period_(fold_.period()),
            periods_(period_, totals_, chunk_ + kFoldPages * 4096)
#endif
        {
#if defined(TRISC_PACK)
            begin();
#endif
        }

        void run(Batch& batch) {
#if defined(TRISC_PACK)
            groups_ = 0;
#endif
            if (fold_.mode == kFoldMerge) {
#if defined(TRISC_PACK)
                for (uint32_t i = 0; i < batch.count; ++i) {
                    merge(batch, i);
                }
#endif
                return;
            }
            for (uint32_t i = 0; i < batch.count; ++i) {
                const FoldPage& page = batch.pages[i];
#if defined(TRISC_UNPACK)
                this->unpack(batch, i);
#elif defined(TRISC_MATH)
                if (page.flags & kChunkBegins) {
                    _llk_math_wait_for_dest_available_<DstSync::SyncFull>();
                    in_chunk_ = 0;
                }
                this->steps(page.page);
                gather_page(fold_, page, ++in_chunk_);
                if (page.flags & kChunkEnds) {
                    _llk_math_dest_section_done_<DstSync::SyncFull, true>();
                }
#elif defined(TRISC_PACK)
                if (page.flags & kChunkBegins) {
                    in_chunk_ = 0;
                }
                ++in_chunk_;
                if (page.flags & kChunkEnds) {
                    end_chunk(batch, page);
                }
#endif
            }
        }

#if defined(TRISC_PACK)
        // The results of the groups that ended in the batch, told to mover B.
        bool finish(km::Compute& compute, Batch& batch, uint32_t done) {
            invalidate_l1_cache();
            for (uint32_t i = 0; i < this->block_.head->outputs; ++i) {
                const MapOutput& output = this->block_.outputs[i];
                Slot& slot = batch.slots[i];
                slot = {
                    batch.data + this->areas_.outputs[i],
                    batch.first + output.first,
                    groups_,
                    output.address,
                    kPageItems << item_shift(output.type),
                    0,
                    0,
                    {}
                };
                const uint32_t values = result_values();
                if (fold_.mode == kFoldPart && groups_ != 0) {
                    const uint32_t share = batch.share;
                    if (values > kPartBytes / 4) {
                        slot.count = (values + kPageItems - 1) / kPageItems;
                        slot.page = ((batch.first * fold_.shares + share) * slot.count);
                    } else {
                        slot.page = (
                            batch.first * ((fold_.shares + 31) / 32) + share / 32
                        );
                        slot.offset = share % 32 * kPartBytes;
                        slot.part = kPartBytes;
                    }
                }
                if (fold_.mode != kFoldPart && values >= kPageItems) {
                    slot.count *= (values + kPageItems - 1) / kPageItems;
                }
                uint32_t last = slot.data + slot.count * slot.bytes;
                if (fold_.mode != kFoldPart && values != 0 && values < kPageItems) {
                    const uint32_t shift = item_shift(output.type);
                    const uint32_t first = batch.first * values;
                    slot.page = output.first + (first >> kPageShift);
                    slot.offset = (first & (kPageItems - 1)) << shift;
                    slot.data += slot.offset;
                    slot.part = groups_ * values << shift;
                    slot.count = groups_ != 0;
                    last = slot.data + slot.part;
                }
                if (groups_ != 0) {
                    settle_stores(last - 1);
                }
                if (!give(compute, done, reinterpret_cast<uint32_t>(&slot))) {
                    return false;
                }
            }
            return true;
        }

    private:
        void end_chunk(const Batch& batch, const FoldPage& page) {
            _llk_packer_wait_for_math_done_();
            if (this->changes(true)) {
                const uint32_t format = format_of(true);
                _llk_pack_reconfig_data_format_<true>(format, format, page_words(true));
            }
            _llk_pack_<DstSync::SyncFull, true>(kGathered, (chunk_ >> 4) - 1);
            if (fold_.op == kFoldPlace || fold_.op == kFoldSpread) {
                _llk_pack_<DstSync::SyncFull, true>(
                    kGatheredSecond, ((chunk_ + 4096) >> 4) - 1
                );
            }
            _llk_pack_dest_section_done_<DstSync::SyncFull, true>();
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            ckernel::tensix_sync();
            invalidate_l1_cache();
            int32_t* const words = reinterpret_cast<int32_t*>(chunk_);
            totals_.chunk(page, in_chunk_, words, words + 1024);
            if (page.flags & kPhaseEnds) {
                periods_.phase(page.place, page.from, page.to);
            }
            if (page.flags & kGroupEnds) {
                end_group(batch);
            }
        }

        // The parts in page i of a batch.
        void merge(const Batch& batch, uint32_t i) {
            const FoldPage& page = batch.pages[i];
            const int32_t* fields[kFoldFields] = {};
            for (uint32_t field = 0; field < this->block_.head->inputs; ++field) {
                fields[field] = (
                    reinterpret_cast<const int32_t*>(
                        batch.data + this->areas_.inputs[field] + i * 4096
                    )
                );
            }
            const bool wide = result_values() > kPartBytes / 4;
            const uint32_t values = wide ? 1024 : kPartBytes / 4;
            const uint32_t parts = wide ? 1 : least(fold_.shares - page.place, 32);
            for (uint32_t part = 0; part < parts; ++part) {
                const uint32_t at = part * values;
                if (fold_.shape == kPeriod) {
                    const int32_t* some[kFoldFields];
                    for (uint32_t i = 0; i < kFoldFields; ++i) {
                        some[i] = fields[i] == nullptr ? nullptr : fields[i] + at;
                    }
                    periods_.merge(some, period_.values);
                    continue;
                }
                uint32_t count = 1;
                if (fields[2] != nullptr) {
                    float number;
                    __builtin_memcpy(&number, fields[2] + at, 4);
                    count = static_cast<uint32_t>(number);
                }
                totals_.join(fields[0] + at, fields[1] + at, count);
            }
            if (page.flags & kGroupEnds) {
                end_group(batch);
            }
        }

        // The values a group's result has; 0 where they lie in a tile.
        uint32_t result_values() const {
            return (
                fold_.shape == kPeriod
                    ? period_.values
                    : single(fold_.shape)
                        ? 1
                        : fold_.shape == kEach
                            ? kPageItems
                            : 0
            );
        }

        void begin() {
            totals_.begin();
            if (fold_.shape == kPeriod) {
                periods_.begin();
            }
        }

        void end_group(const Batch& batch) {
            const uint32_t values = result_values();
            const bool side_by_side = (
                fold_.mode != kFoldPart && values != 0 && values < kPageItems
            );
            const uint32_t pages = (
                values == 0 ? 1 : (values + kPageItems - 1) / kPageItems
            );
            for (uint32_t at = 0; at == 0 || at < values; at += kPageItems) {
                const uint32_t some = fold_.shape == kPeriod ? periods_.load(at) : 0;
                for (uint32_t i = 0; i < this->block_.head->outputs; ++i) {
                    const MapOutput& output = this->block_.outputs[i];
                    const uint32_t shift = item_shift(output.type);
                    uint32_t to = batch.data + this->areas_.outputs[i];
                    if (side_by_side) {
                        const uint32_t first = batch.first * values;
                        to += (first % kPageItems + groups_ * values) << shift;
                    } else {
                        to += (groups_ * pages * kPageItems + at) << shift;
                    }
                    if (fold_.mode != kFoldPart) {
                        totals_.result(output.from, output.type, to);
                    } else if (fold_.shape == kPeriod && i == 2) {
                        periods_.counts(at, some, to);
                    } else {
                        totals_.part(i, to);
                    }
                }
            }
            begin();
            ++groups_;
        }
#else
    private:
#endif

        const FoldHead& fold_;
        uint32_t in_chunk_ = 0;  // pages of the chunk so far
#if defined(TRISC_PACK)
        const uint32_t chunk_;  // the chunk's page, one a field
        Totals totals_;
        const FoldPeriod& period_;
        Periods periods_;
        uint32_t groups_ = 0;  // ended in the batch
#endif
    };

}  // namespace nn

#endif
