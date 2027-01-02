// The movers' parts of a sort by exchange: mover A brings the values, leads the phases
// and takes this core's ranges from the others; mover B writes them.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "exchange.h"

namespace nn {

    template <typename Core>
    class ExchangeSorter {
    public:
        ExchangeSorter(
            Core& core,
            const SortExchange& call,
            uint32_t sequence,
            uint32_t rank,
            uint32_t arena,
            uint32_t mail,
            uint32_t work,
            uint32_t drained,
            uint32_t freed
        ) :
            core_(core),
            call_(call),
            sequence_(sequence),
            team_(call.team),
            me_(rank % call.team),
            group_(rank / call.team),
            first_core_(core.args().me - me_),
            arena_(arena),
            mail_(mail),
            work_(work),
            drained_(drained),
            freed_(freed) {
        }

        bool run() {
            const uint32_t each = (call_.n + call_.span - 1) / call_.span;
            const uint32_t units = call_.lines * each;
            uint32_t word = 0;
            for (uint32_t u = group_; u < units; u += call_.teams, ++turn_) {
                const uint32_t line = u / each, at = (u - line * each) * call_.span;
                job_ = {};
                job_.rank = me_;
                job_.n = least(call_.n - at, call_.span);
                job_.place = at;
                job_.page = u * call_.to_pages;
                if (
                    !bring(call_.first + line * call_.n + at) || !compute(kSortRuns) ||
                    !tell(kRunsSorted) || !hear(kRunsSorted) || !gather_samples() ||
                    !compute(kPickSplitters) || !send_splitters() ||
                    !hear(kSplittersCame) || !compute(kCutRuns) || !tell(kRunsCut) ||
                    !hear(kRunsCut) || !take_ranges() || !tell(kRangesTaken) ||
                    !hear(kRangesTaken) || !compute(kEndRanges) ||
                    !nn::take(core_, freed_, word)
                ) {
                    return false;
                }
            }
            return give(core_, work_, kEnd);
        }

    private:
        // One step of all three CPUs of compute, to its end.
        bool compute(uint32_t step) {
            job_.step = step;
            auto* const to = reinterpret_cast<volatile uint32_t*>(
                uintptr_t(arena_ + kExJobAt)
            );
            const uint32_t* const from = reinterpret_cast<const uint32_t*>(&job_);
            for (uint32_t i = 0; i < sizeof(ExchangeJob) / 4; ++i) {
                to[i] = from[i];
            }
            invalidate_l1_cache();
            uint32_t word = 0;
            const bool fine = (
                give(core_, work_, arena_ + kExJobAt) && nn::take(core_, drained_, word)
            );
            invalidate_l1_cache();
            return fine;
        }

        // ---- phases ----

        uint32_t word_of(uint32_t phase, uint32_t core) const {
            return mail_ + (phase * kMostTeam + core) * 4;
        }

        bool tell(uint32_t phase) {
            const uint32_t at = word_of(phase, me_);
            *l1_words(at) = phase_mark(sequence_, turn_);
            invalidate_l1_cache();
            for (uint32_t i = 1; i < team_; ++i) {
                noc_async_write(at, core_.core_noc(first_core_ + other(i), at), 4);
            }
            return core_.flushed(km::kFlushSent, km::kStReader);
        }

        bool hear(uint32_t phase) {
            const uint32_t mark = phase_mark(sequence_, turn_);
            uint32_t core = 0;
            const auto all = [&] {
                invalidate_l1_cache();
                for (; core < team_; ++core) {
                    if (*l1_words(word_of(phase, core)) != mark) {
                        return false;
                    }
                }
                return true;
            };
            return all() || core_.wait(all);
        }

        // The i-th core after this one: no two ask one core at once.
        uint32_t other(uint32_t i) const {
            const uint32_t core = me_ + i;
            return core >= team_ ? core - team_ : core;
        }

        bool landed() {
            asked_ = 0;
            const bool fine = core_.flushed(km::kFlushReads, km::kStReader);
            invalidate_l1_cache();
            return fine;
        }

        bool ask(uint32_t core, uint32_t from, uint32_t to, uint32_t bytes) {
            noc_async_read(core_.core_noc(first_core_ + core, from), to, bytes);
            return ++asked_ < kMostAsked || landed();
        }

        // ---- steps ----

        // This core's values, by lines of 64 elements, into the second area.
        bool bring(uint32_t line) {
            const uint32_t shift = item_shift(call_.type), bytes = kPageItems << shift;
            const uint32_t from = line + run_start(job_.n, team_, me_ * kSplitWays);
            const uint32_t to = line + run_start(job_.n, team_, (me_ + 1) * kSplitWays);
            const uint32_t begin = from & ~63u, end = (to + 63) & ~63u;
            const uint32_t area = ex_area(arena_, 1);
            job_.from = area + ((from - begin) << shift);
            for (uint32_t at = begin; from != to && at < end;) {
                const uint32_t in = at & (kPageItems - 1);
                const uint32_t n = least(end - at, kPageItems - in);
                noc_async_read(
                    page_noc(call_.source, at >> kPageShift, bytes, in << shift),
                    area + ((at - begin) << shift),
                    n << shift
                );
                at += n;
            }
            return landed();
        }

        bool gather_samples() {
            const uint32_t bytes = kSplitWays * sizeof(Splitter) * call_.samples;
            for (uint32_t i = 0; i < team_; ++i) {
                const uint32_t core = other(i);
                if (!ask(
                    core,
                    arena_ + kExSamplesAt,
                    ex_area(arena_, 1) + core * bytes,
                    bytes
                )) {
                    return false;
                }
            }
            return landed();
        }

        // This core's, which lie at their ranges' place, to the same place everywhere.
        bool send_splitters() {
            constexpr uint32_t kBytes = kSplitWays * sizeof(Splitter);
            const uint32_t at = arena_ + kExSplittersAt + me_ * kBytes;
            for (uint32_t i = 1; i < team_; ++i) {
                noc_async_write(at, core_.core_noc(first_core_ + other(i), at), kBytes);
            }
            return tell(kSplittersCame);  // behind them on the same way
        }

        // This core's ranges of every run, in the runs' order, into the second area.
        __attribute__((noinline)) bool take_ranges() {
            const uint32_t row = kExCutsAt + me_ * kSplitWays * 8, skew = row & 15;
            for (uint32_t i = 0; i < team_; ++i) {
                const uint32_t core = other(i);
                if (!ask(
                    core,
                    arena_ + row - skew,
                    arena_ + kExTakenAt + core * kExTakenBytes,
                    kExTakenBytes
                )) {
                    return false;
                }
            }
            if (!landed()) {
                return false;
            }
            // a part lies anywhere, at its source's place modulo 16
            const uint32_t runs = ex_area(arena_, 0), area = ex_area(arena_, 1);
            const uint32_t end = area + 4 * kExRoom;
            auto* const segments = reinterpret_cast<uint32_t*>(
                uintptr_t(arena_ + kExSegmentsAt)
            );
            uint32_t to = area, start = 0;
            for (uint32_t i = 0; i < team_; ++i) {
                const uint32_t core = other(i);
                const uint32_t* const rows = (
                    reinterpret_cast<const uint32_t*>(
                        uintptr_t(arena_ + kExTakenAt + core * kExTakenBytes + skew)
                    )
                );
                // the first row and the last, two words each
                const uint32_t a = rows[0], b = rows[1];
                const uint32_t c = rows[2 * kSplitWays], d = rows[2 * kSplitWays + 1];
                const uint32_t cut[kSplitWays] = {a & 0xFFFF, a >> 16, b & 0xFFFF};
                const uint32_t stop[kSplitWays] = {c & 0xFFFF, c >> 16, d & 0xFFFF};
                const uint32_t first = job_.n * core / team_;
                const uint32_t size = job_.n * (core + 1) / team_ - first;
                for (uint32_t t = 0; t < kSplitWays; ++t) {
                    const uint32_t from = (
                        runs + (size * t / kSplitWays + cut[t]) * 4
                    );
                    const uint32_t bytes = (stop[t] - cut[t]) * 4;
                    to += (from - to) & 15;
                    segments[core * kSplitWays + t] = to;
                    start += cut[t];
                    if (bytes == 0) {
                        continue;
                    }
                    if (
                        to + bytes > end ||  // most_taken() rules it out
                        !ask(core, from, to, bytes) ||
                        !ask(core, from + 4 * kExRoom, to + 4 * kExRoom, bytes)
                    ) {
                        return false;
                    }
                    to += bytes;
                }
            }
            job_.start = start;
            return landed();
        }

        static constexpr uint32_t kMostAsked = 192;  // an id's count ends at 255

        Core& core_;
        const SortExchange& call_;
        const uint32_t sequence_, team_, me_, group_, first_core_;
        const uint32_t arena_, mail_, work_, drained_, freed_;
        uint32_t turn_ = 0, asked_ = 0;
        ExchangeJob job_{};
    };

    template <typename Core>
    __attribute__((noinline)) bool read_sort_exchange(
        Core& core,
        const km::Block& block,
        uint32_t sequence,
        uint32_t rank,
        uint32_t arena,
        uint32_t mail,
        uint32_t work,
        uint32_t drained,
        uint32_t freed
    ) {
        if (block.bytes != sizeof(SortExchange)) {
            return false;
        }
        copy_block(block.words, sizeof(SortExchange), arena);
        if (!give(core, work, arena)) {
            return false;
        }
        const SortExchange& call = *reinterpret_cast<const SortExchange*>(arena);
        return (
            ExchangeSorter<Core>(
                core, call, sequence, rank, arena, mail, work, drained, freed
            )
                .run()
        );
    }

    // `count` elements from L1 to where they belong, which may begin and end anywhere.
    inline void write_items(
        uint32_t from,
        uint32_t address,
        uint32_t page,
        uint32_t start,
        uint32_t count,
        uint32_t shift
    ) {
        while (count != 0) {
            const uint32_t in = start & (kPageItems - 1);
            const uint32_t n = least(count, kPageItems - in);
            noc_async_write(
                from,
                page_noc(
                    address,
                    page + (start >> kPageShift),
                    kPageItems << shift,
                    in << shift
                ),
                n << shift
            );
            from += n << shift;
            start += n;
            count -= n;
        }
    }

    template <typename Core>
    __attribute__((noinline)) bool write_sort_exchange(
        Core& core, uint32_t arena, uint32_t done, uint32_t freed
    ) {
        for (;;) {
            uint32_t page = 0;  // + 1
            if (!take(core, done, page)) {
                return false;
            }
            if (page == kEnd) {
                return true;
            }
            const SortExchange& call = *reinterpret_cast<const SortExchange*>(arena);
            const auto* piece = (
                reinterpret_cast<const ExchangePiece*>(arena + kExPiecesAt)
            );
            const uint32_t shift = call.last ? item_shift(call.type) : 2;
            for (uint32_t t = 0; t < kSplitWays; ++t, ++piece) {
                const uint32_t start = piece->start;
                const uint32_t left = start < call.keep ? call.keep - start : 0;
                const uint32_t n = least(piece->count, left);
                write_items(piece->data, call.values, page - 1, start, n, shift);
                write_items(piece->places, call.places, page - 1, start, n, 2);
            }
            if (
                !core.flushed(km::kFlushSent, km::kStWriter) || !give(core, freed, 1)
            ) {
                return false;
            }
        }
    }

}  // namespace nn
