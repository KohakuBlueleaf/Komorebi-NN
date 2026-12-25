// Compute's part of the gradients of a normalisation of groups: each batch of x and g
// added up by column as it lands, the groups' sums joined over the cores that share a
// cell, then dx in x's place, and last the sums by column of all cores.
#pragma once

#include <stdint.h>

#include "affine.hpp"
#include "group_grad.h"
#include "group_step.hpp"
#include "sums.hpp"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_MATH)
    inline void gather_batch(const GroupGrad& p, const GroupBatch& batch) {
        if (batch.flags & kRaggedRows) {
            groups::clear_below(p.lines);
        }
        p.type == kBf16 ? groups::gather<true>(batch.count)
                        : groups::gather<false>(batch.count);
    }

    inline void apply_batch(const GroupGrad& p, const GroupBatch& batch) {
        p.type == kBf16 ? groups::apply<true>(batch.count)
                        : groups::apply<false>(batch.count);
    }
#endif

#if defined(TRISC_PACK)
    // Pack's: what the vector unit takes of a tile column, and what it gives.
    class GroupLevels {
        using Values = vfloat32m4_t;  // of 16 columns

    public:
        GroupLevels(const GroupGrad& p, uint32_t arena, const GroupSeat& here) :
            p_(p),
            arena_(arena),
            here_(here),
            begin_(p.grid.column_of(here.first)),
            past_(p.grid.column_of(here.end - 1) + 1) {
        }

        // The tile columns' pages, with sums of 0, and no sums yet of anything.
        __attribute__((noinline)) void begin() const {
            const uint32_t cells = here_.last_cell - here_.first_cell + 1;
            clear(arena_ + p_.at_parts, cells * p_.share);
            if (p_.sums.cores != 0) {
                clear(arena_ + p_.sums.at_own, p_.sums.units() * kUnitBytes);
            }
            const uint32_t weight = p_.weighted ? arena_ + p_.at_affine : 0;
            for (uint32_t column = begin_; column < past_; ++column) {
                float* const page = page_of(column);
                const uint32_t held = (
                    p_.grid.cell_of(column * p_.grid.rows) - here_.first_cell
                );
                const float* const means = stats(held, 0);
                const float* const rstds = stats(held, 1);
                each_column(column, [&](uint32_t i, uint32_t group) {
                    const uint32_t at = (i >> 4) * 256 + (i & 15);
                    page[at] = means[group];
                    page[at + kColumnRstd] = rstds[group];
                });
                settle_stores(reinterpret_cast<uint32_t>(page + 800));
                const uint32_t line = (
                    weight == 0 ? 0 : weight + (column - begin_) * kAffineBytes
                );
                for (uint32_t half = 0; half < 2; ++half) {
                    float* const to = page + half * 256;
                    spread(to, __riscv_vle32_v_f32m4(to, 16));
                    spread(to + 64, __riscv_vfmv_v_f_f32m4(0.0f, 16));
                    spread(to + 128, __riscv_vfmv_v_f_f32m4(0.0f, 16));
                    __riscv_vse32_v_u32m4(
                        reinterpret_cast<uint32_t*>(to + kColumnWeight),
                        affine(line, p_.weight_type, half * 16, 1.0f),
                        16
                    );
                }
            }
            settle_stores(reinterpret_cast<uint32_t>(page_of(past_ - 1) + 799));
        }

        // The sums of tile column `column`, in the page at at_page, join its groups'
        // and the columns'.
        __attribute__((noinline)) void fold(uint32_t column) const {
            const float* const page = page_of(column);
            const uint32_t base = column % p_.grid.wide * 32;
            for (uint32_t half = 0; half < 2; ++half) {
                const float* const from = scratch() + half * 256;
                Values sum = __riscv_vle32_v_f32m4(from + 64, 16);
                Values with = __riscv_vle32_v_f32m4(from + 128, 16);
                for (uint32_t row = 16; row < 64; row += 16) {
                    sum = (
                        __riscv_vfadd_vv_f32m4(
                            sum, __riscv_vle32_v_f32m4(from + 64 + row, 16), 16
                        )
                    );
                    with = (
                        __riscv_vfadd_vv_f32m4(
                            with, __riscv_vle32_v_f32m4(from + 128 + row, 16), 16
                        )
                    );
                }
                with = __riscv_vfmul_vv_f32m4(with, rstd(page, half), 16);
                add_to(p_.weight_sum, base + half * 16, with);
                add_to(p_.bias_sum, base + half * 16, sum);
                const Values weight = weights(page, half);
                __riscv_vse32_v_f32m4(
                    levels() + half * 16, __riscv_vfmul_vv_f32m4(sum, weight, 16), 16
                );
                __riscv_vse32_v_f32m4(
                    alongs() + half * 16, __riscv_vfmul_vv_f32m4(with, weight, 16), 16
                );
            }
            settle_stores(reinterpret_cast<uint32_t>(alongs() + 31));
            const uint32_t cell = p_.grid.cell_of(column * p_.grid.rows);
            GroupLevel* const to = parts(cell - here_.first_cell);
            const uint32_t first = first_group(cell);
            const uint32_t columns = least_of(32, p_.channels - base);
            for (uint32_t at = 0; at < columns;) {
                const uint32_t group = (base + at) / p_.group;
                const uint32_t stop = least_of(columns, (group + 1) * p_.group - base);
                GroupLevel& part = to[group - first];
                part.level += total(levels() + at, stop - at);
                part.along += total(alongs() + at, stop - at);
                at = stop;
            }
            settle_stores(reinterpret_cast<uint32_t>(to) + p_.share - 4);
        }

        // The parts of a shared cell from `count` senders, this core's own as number
        // `self`, added in their order: every core gets the same bits.
        __attribute__((noinline)) void join(
            uint32_t side, uint32_t from, uint32_t count, uint32_t self
        ) const {
            invalidate_l1_cache();
            const uint32_t held = here_.cell(side) - here_.first_cell;
            const uint32_t own = arena_ + p_.at_parts + held * p_.share;
            const uint32_t came = (
                arena_ + p_.at_came + (side * p_.senders + from) * p_.share
            );
            for (uint32_t at = 0; at < p_.share; at += 64) {
                const uint32_t n = least_of((p_.share - at) / 4, 16);
                Values sum = __riscv_vfmv_v_f_f32m4(0.0f, n);
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t part = i == self ? own : came + i * p_.share;
                    const float* const values = (
                        reinterpret_cast<const float*>(part + at)
                    );
                    sum = (
                        __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(values, n), n)
                    );
                }
                __riscv_vse32_v_f32m4(reinterpret_cast<float*>(own + at), sum, n);
            }
            settle_stores(own + p_.share - 4);
        }

        // In each tile column's page, after the means, what makes dx: r w for g,
        // -r r b for x - mean, and -r a.
        __attribute__((noinline)) void make_factors() const {
            const float over = __builtin_bit_cast(float, p_.over);
            for (uint32_t column = begin_; column < past_; ++column) {
                const uint32_t cell = p_.grid.cell_of(column * p_.grid.rows);
                const GroupLevel* const from = parts(cell - here_.first_cell);
                each_column(column, [&](uint32_t i, uint32_t group) {
                    levels()[i] = from[group].level;
                    alongs()[i] = from[group].along;
                });
                settle_stores(reinterpret_cast<uint32_t>(alongs() + 31));
                float* const page = page_of(column);
                for (uint32_t half = 0; half < 2; ++half) {
                    const Values r = rstd(page, half);
                    const Values less = __riscv_vfmul_vf_f32m4(r, -over, 16);
                    const Values level = (
                        __riscv_vle32_v_f32m4(levels() + half * 16, 16)
                    );
                    const Values along = (
                        __riscv_vle32_v_f32m4(alongs() + half * 16, 16)
                    );
                    float* const to = page + half * 256;
                    spread(to + 64, __riscv_vfmul_vv_f32m4(r, weights(page, half), 16));
                    spread(
                        to + 128,
                        __riscv_vfmul_vv_f32m4(
                            __riscv_vfmul_vv_f32m4(less, r, 16), along, 16
                        )
                    );
                    spread(to + 192, __riscv_vfmul_vv_f32m4(less, level, 16));
                }
            }
            settle_stores(reinterpret_cast<uint32_t>(page_of(past_ - 1) + 256 + 255));
        }

    private:
        // `one(i, group)` for each column that exists of a tile column: its group's
        // number in the cell.
        template <typename One>
        void each_column(uint32_t column, One one) const {
            const uint32_t base = column % p_.grid.wide * 32;
            const uint32_t columns = least_of(32, p_.channels - base);
            const uint32_t first = first_group(p_.grid.cell_of(column * p_.grid.rows));
            uint32_t group = base / p_.group, next = (group + 1) * p_.group;
            for (uint32_t i = 0; i < columns; ++i) {
                if (base + i == next) {
                    ++group;
                    next += p_.group;
                }
                one(i, group - first);
            }
        }

        uint32_t first_group(uint32_t cell) const {
            const uint32_t cells = p_.grid.cells();
            return p_.groups_of(cell - cell / cells * cells).first;
        }

        static void clear(uint32_t from, uint32_t bytes) {
            const auto none = __riscv_vmv_v_x_u32m4(0, 16);
            for (uint32_t at = 0; at < bytes; at += 64) {
                const uint32_t n = least_of((bytes - at) / 4, 16);
                __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t*>(from + at), none, n);
            }
            settle_stores(from + bytes - 4);
        }

        // Four equal rows of a band.
        static void spread(float* to, Values values) {
            for (uint32_t row = 0; row < 64; row += 16) {
                __riscv_vse32_v_f32m4(to + row, values, 16);
            }
        }

        static float total(const float* from, uint32_t count) {
            vfloat32m1_t sum = __riscv_vfmv_s_f_f32m1(0.0f, 1);
            for (uint32_t at = 0, some; at < count; at += some) {
                some = __riscv_vsetvl_e32m4(count - at);
                sum = (
                    __riscv_vfredusum_vs_f32m4_f32m1(
                        __riscv_vle32_v_f32m4(from + at, some), sum, some
                    )
                );
            }
            return __riscv_vfmv_f_s_f32m1_f32(sum);
        }

        // `more` to 16 of the core's sums by column; `which` as weight_sum.
        void add_to(uint32_t which, uint32_t first, Values more) const {
            if (which == 0) {
                return;
            }
            float* const to = (
                reinterpret_cast<float*>(arena_ + p_.sums.at_own) +
                (which - 1) * p_.sums.each * 32 + first
            );
            __riscv_vse32_v_f32m4(
                to, __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(to, 16), more, 16), 16
            );
            settle_stores(reinterpret_cast<uint32_t>(to + 15));
        }

        static Values rstd(const float* page, uint32_t half) {
            return __riscv_vle32_v_f32m4(page + half * 256 + kColumnRstd, 16);
        }

        static Values weights(const float* page, uint32_t half) {
            return __riscv_vle32_v_f32m4(page + half * 256 + kColumnWeight, 16);
        }

        // The values of a cell's groups as DRAM gave them.
        const float* stats(uint32_t held, uint32_t which) const {
            const uint32_t in = p_.stat_first(here_.first_cell + held, which) % 16;
            const uint32_t at = arena_ + p_.stat_place(held, which);
            return reinterpret_cast<const float*>(at) + in;
        }

        GroupLevel* parts(uint32_t held) const {
            return (
                reinterpret_cast<GroupLevel*>(arena_ + p_.at_parts + held * p_.share)
            );
        }

        float* page_of(uint32_t column) const {
            return (
                reinterpret_cast<float*>(
                    arena_ + p_.at_factors + (column - begin_) * 4096
                )
            );
        }

        // The page of the last tile column's sums; its lower half is pack's own.
        float* scratch() const {
            return reinterpret_cast<float*>(arena_ + p_.at_page);
        }

        float* levels() const {
            return scratch() + 512;
        }

        float* alongs() const {
            return scratch() + 544;
        }

        static uint32_t least_of(uint32_t a, uint32_t b) {
            return a < b ? a : b;
        }

        const GroupGrad& p_;
        const uint32_t arena_;
        const GroupSeat& here_;
        const uint32_t begin_, past_;  // tile columns
    };
#endif

    // Pack's pages in L1 are whole before unpack reads them.
    inline void pages_made(km::Compute& compute) {
        PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, 1)));
        UNPACK(((void)compute.handed(ckernel::ThreadId::PackThreadId)));
    }

    __attribute__((noinline)) void make_group_gradients(
        km::Compute& compute, uint32_t core, const GroupTokens& tokens
    ) {
        uint32_t arena = 0, word = 0;
        if (!take(compute, tokens.work, arena)) {
            return;
        }
        invalidate_l1_cache();
        const GroupGrad& p = *reinterpret_cast<const GroupGrad*>(arena);
        const GroupTeams teams(p, p.grid.run_of(core));
        const uint32_t column = p.grid.column_of(teams.here.first);
#if defined(TRISC_PACK)
        const GroupLevels levels(p, arena, teams.here);
#endif
        GroupStep step(p, arena);
        bool begun = false, joined = false, whole = false;
        for (;;) {
            if (!take(compute, tokens.work, word)) {
                break;
            }
            if (word == kEnd) {
                whole = true;
                break;
            }
            invalidate_l1_cache();
            const GroupBatch batch = (
                *reinterpret_cast<const GroupBatch*>(word & ~kMakes)
            );
            if (!begun) {  // the statistics and the weight came before the first batch
                PACK((levels.begin()));
                pages_made(compute);
                begun = true;
            }
            const uint32_t which = p.grid.column_of(batch.tile) - column;
            const uint32_t page = arena + p.at_factors + which * 4096;
            if ((word & kMakes) == 0) {
                step.add(
                    batch,
                    page,
                    [&] {
                        MATH((gather_batch(p, batch)));
                    },
                    [&] {
                        PACK((levels.fold(p.grid.column_of(batch.tile))));
                    },
                    [&] {
                        PACK((give(compute, tokens.drained, 1)));
                    }
                );
                continue;
            }
            if (!joined) {
                const auto join = [&](
                    uint32_t side, uint32_t from, uint32_t count, uint32_t self
                ) {
                    PACK((levels.join(side, from, count, self)));
                };
                if (!join_groups(compute, p, teams, tokens, join)) {
                    break;
                }
                PACK((levels.make_factors()));
                pages_made(compute);
                joined = true;
            }
            step.make(batch, page, [&] {
                MATH((apply_batch(p, batch)));
            });
#if defined(TRISC_PACK)
            const uint32_t at = (word & ~kMakes) - (arena + p.at_batches);
            GroupNote* const note = (
                reinterpret_cast<GroupNote*>(arena + p.at_notes) +
                at / sizeof(GroupBatch)
            );
            *note = note_of(p, batch);
            if (!give(compute, tokens.done, reinterpret_cast<uint32_t>(note))) {
                break;
            }
#endif
        }
        step.leave();
        PACK((give(compute, tokens.done, kEnd)));
        if (whole && p.sums.cores != 0) {
            add_sums(compute, p.sums, core, arena, tokens.done, tokens.came);
        }
    }

}  // namespace nn

#endif
