// Compute's part of a reduction: a map's steps on each page, their value gathered in
// the registers over a chunk of pages, the chunk's page folded and joined by pack.
#pragma once

#include <stdint.h>

#include "../common/lanes.hpp"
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
            run_basic({kCodes[fold.op], kGathered, kGathered, from, 0}, nullptr);
        }
    }
#endif

#if defined(TRISC_PACK)
    static_assert(kFoldAt + kFoldPages * 4096 + Periods::kRoom <= kPartsAt);
#endif

    class FoldCompute : public MapCompute<DstSync::SyncFull, true> {
        using Base = MapCompute<DstSync::SyncFull, true>;

    public:
        static constexpr bool kJoins = true;

        FoldCompute(const Block& block, uint32_t held) :
            Base(block, held),
            fold_(block.fold())
#if defined(TRISC_PACK)
            ,
            arena_(held - kHeldAt),
            chunk_(held - kHeldAt + kFoldAt),
            totals_(fold_, chunk_ + 2 * 4096),
            period_(fold_.period()),
            periods_(period_, totals_, chunk_ + kFoldPages * 4096)
#endif
        {
#if defined(TRISC_PACK)
            begin();
            fresh_line();
#endif
        }

        void run(Batch& batch) {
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
        // The lines that ended in the batch told to mover B, and the batch given back.
        bool finish(km::Compute& compute, Batch& batch, uint32_t done) {
            for (uint32_t side = 0; side < 2; ++side) {
                if (parted_ & 1 << side) {
                    if (!give(compute, done, note_at(side))) {
                        return false;
                    }
                }
            }
            parted_ = 0;
            const uint32_t number = (
                (reinterpret_cast<uint32_t>(&batch) - arena_ - kBatchesAt) /
                sizeof(Batch)
            );
            FoldNote note = {first_ * lines(), ended_ * lines(), {}, 0, 0, {}};
            note.frees = this->block_.head->outputs;
            for (uint32_t i = 0; i < note.frees; ++i) {
                note.data[i] = made_at(batch, i);
            }
            ended_ = 0;
            write_note(4 + number, note);
            return give(compute, done, note_at(4 + number));
        }

        // The lines this core joins of the bundles it shares, every core's part of them
        // added in the order of the cores.
        __attribute__((noinline)) bool join(
            km::Compute& compute, uint32_t rank, uint32_t size, uint32_t done
        ) {
            invalidate_l1_cache();
            const FoldShares shares(fold_, size);
            const uint32_t first = shares.bundle_of(shares.first(rank));
            const uint32_t last = shares.bundle_of(shares.first(rank + 1) - 1);
            for (uint32_t side = 0; side < (first == last ? 1u : 2u); ++side) {
                const uint32_t bundle = side == 0 ? first : last;
                uint32_t from = 0, count = 0;
                shares.holders(bundle, from, count);
                const uint32_t line = shares.line(rank - from, count);
                const uint32_t n = shares.line(rank - from + 1, count) - line;
                if (count == 1 || n == 0) {
                    continue;
                }
                FoldNote note = {bundle * lines() + line, n, {}, 0, 0, {}};
                for (uint32_t i = 0; i < this->block_.head->outputs; ++i) {
                    note.data[i] = arena_ + kDataAt + (2 * side + i) * 8192;
                }
                join_parts(arena_ + kCameAt + side * kCameBytes, count, n, note);
                write_note(2 + side, note);
                if (!give(compute, done, note_at(2 + side))) {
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
                end_group(batch, page);
            }
        }

        // Parts of n lines side by side, one from each of `count` cores.
        void join_parts(uint32_t at, uint32_t count, uint32_t n, const FoldNote& note) {
            const uint32_t values = least(n * 32, fold_.values), field = n * kFoldLine;
            const uint32_t part = field * fields_of(fold_.op);
            if (totals_.spread()) {
                Joined& all = periods_.spare();
                all.begin(values);
                for (uint32_t i = 0; i < count; ++i) {
                    all.join_part(words(at + i * part), field / 4, values);
                }
                all.settle(values);
                for (uint32_t first = 0; first < values; first += kPageItems) {
                    const uint32_t some = least(values - first, kPageItems);
                    totals_.set(all.value() + first, all.second() + first, some);
                    results(note.data, first);
                }
                return;
            }
            for (uint32_t first = 0; first < values; first += kPageItems) {
                totals_.begin(least(values - first, kPageItems));
                for (uint32_t i = 0; i < count; ++i) {
                    const int32_t* const from = words(at + i * part) + first;
                    totals_.join(from, from + field / 4, 1);
                }
                results(note.data, first);
            }
        }

        static const int32_t* words(uint32_t at) {
            return reinterpret_cast<const int32_t*>(at);
        }

        uint32_t lines() const {  // of a bundle
            return (fold_.values + 31) / 32;
        }

        uint32_t note_at(uint32_t i) const {
            return arena_ + kNotesAt + i * 64;
        }

        // Where the batch's lines of output i are made: those of a bundle of more than
        // a page, the only one there is, in the place of its part.
        uint32_t made_at(const Batch& batch, uint32_t i) const {
            return (
                fold_.values > kPageItems
                    ? arena_ + kPartsAt + i * 4 * 4096
                    : batch.data + this->areas_.outputs[i]
            );
        }

        // Output i's bytes from one value to the next, times 32.
        uint32_t line_bytes(uint32_t i) const {
            const bool page = fold_.homes[i].to == kTileColumns;
            const uint32_t shift = item_shift(this->block_.outputs[i].type);
            return (page ? kPageItems : 32) << shift;
        }

        // The totals as every output has them, from value `first` of those at `to` on.
        __attribute__((noinline)) void results(
            const uint32_t* to, uint32_t first
        ) const {
            for (uint32_t i = 0; i < this->block_.head->outputs; ++i) {
                const MapOutput& output = this->block_.outputs[i];
                totals_.result(
                    output.from,
                    output.type,
                    to[i] + first / 32 * line_bytes(i),
                    fold_.homes[i].to == kTileColumns
                );
            }
        }

        // What mover B is told by its address: in L1 before the token.
        void write_note(uint32_t i, const FoldNote& note) const {
            const uint32_t* const words = reinterpret_cast<const uint32_t*>(&note);
            constexpr uint32_t kWords = sizeof(FoldNote) / 4;
            for (uint32_t word = 0; word < kWords; ++word) {
                l1_words(note_at(i))[word] = words[word];
            }
            settle_stores(note_at(i) + 4 * kWords - 4);
        }

        void begin() {
            totals_.begin();
            if (periodic(fold_.shape)) {
                periods_.begin();
            }
        }

        // The line that neighbouring groups of few values fill together.
        void fresh_line() {
            for (uint32_t i = 0; fold_.bundle > 1 && i < fields_of(fold_.op); ++i) {
                totals_.nothing(i, arena_ + kLineAt + i * kFoldLine, 32);
            }
        }

        // The totals' values as fields of a part, `field` bytes from one to the next.
        void keep(uint32_t to, uint32_t field, uint32_t first, uint32_t values) const {
            for (uint32_t i = 0; i < fields_of(fold_.op); ++i, to += field) {
                if (i == 2 && periodic(fold_.shape)) {
                    periods_.counts(first, values, to);
                } else {
                    totals_.part(i, to);
                }
            }
        }

        // A group ends, here at least: its values go to the results, to the part other
        // cores join, or into the line it shares with its neighbours.
        __attribute__((noinline)) void end_group(
            const Batch& batch, const FoldPage& page
        ) {
            const bool ends = page.flags & kBundleEnds;
            const bool parted = page.flags & kBundleParted;
            const uint32_t bundle = page.group / fold_.bundle;
            const uint32_t side = sent_;
            const uint32_t values = fold_.values;
            const uint32_t field = (values + 31) / 32 * kFoldLine;
            const uint32_t part = arena_ + kPartsAt + side * kPartBytes;
            const uint32_t line = arena_ + kLineAt;
            uint32_t made[2] = {};
            for (uint32_t i = 0; i < this->block_.head->outputs; ++i) {
                made[i] = made_at(batch, i) + ended_ * lines() * line_bytes(i);
            }
            if (fold_.bundle > 1) {
                const uint32_t mine = values / fold_.bundle;
                const uint32_t lane = (page.group - bundle * fold_.bundle) * mine;
                if (periodic(fold_.shape)) {
                    periods_.load(0);
                }
                keep(line + lane * 4, kFoldLine, 0, mine);
                if (ends && parted) {
                    copy_words(
                        reinterpret_cast<const uint32_t*>(line),
                        reinterpret_cast<uint32_t*>(part),
                        fields_of(fold_.op) * kFoldLine / 4
                    );
                } else if (ends) {
                    totals_.begin(32);
                    totals_.join(words(line), words(line + kFoldLine), 1);
                    results(made, 0);
                }
                if (ends) {
                    fresh_line();
                }
            } else {
                for (uint32_t at = 0; at < values; at += kPageItems) {
                    const uint32_t some = periodic(fold_.shape) ? periods_.load(at) : 0;
                    if (parted) {
                        keep(part + at * 4, field, at, some);
                    } else {
                        results(made, at);
                    }
                }
            }
            begin();
            if (ends && parted) {
                settle_stores(
                    part + (fields_of(fold_.op) - 1) * field + values * 4 - 4
                );
                write_note(side, {bundle, 0, {part, 0}, 1, 0, {}});
                parted_ |= 1 << side;
                ++sent_;
            } else if (ends) {
                first_ = ended_ == 0 ? bundle : first_;
                ++ended_;
            }
        }

#else
    private:
#endif

        const FoldHead& fold_;
        uint32_t in_chunk_ = 0;  // pages of the chunk so far
#if defined(TRISC_PACK)
        const uint32_t arena_;
        const uint32_t chunk_;  // the chunk's page, one a field
        Totals totals_;
        const FoldPeriod& period_;
        Periods periods_;
        uint32_t first_ = 0, ended_ = 0;  // bundles whole here that ended in the batch
        uint32_t parted_ = 0, sent_ = 0;  // parts: of the batch, by bit; all so far
#endif
    };

}  // namespace nn

#endif
