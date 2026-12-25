// Pack's part of a normalisation of groups: the lanes' sums of a tile column made its
// groups' parts, the cores' parts joined, the statistics and what makes y of them.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "affine.hpp"
#include "group_norm.h"
#include "row_grad.h"

#if defined(TRISC_PACK)

#include <riscv_vector.h>

namespace nn {

    using PerColumn = vfloat32m4_t;  // 16 columns

    // `bytes` of zeros, a multiple of 4.
    inline void clear_words(uint32_t from, uint32_t bytes) {
        const auto none = __riscv_vmv_v_x_u32m4(0, 16);
        for (uint32_t at = 0; at < bytes; at += 64) {
            const uint32_t n = bytes - at < 64 ? (bytes - at) / 4 : 16;
            __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t*>(from + at), none, n);
        }
        settle_stores(from + bytes - 4);
    }

    // 1 / x to the last bit or the one before; x > 0.
    inline float inverse_of(float x) {
        float y = (
            __builtin_bit_cast(float, 0x7EF311C7u - __builtin_bit_cast(uint32_t, x))
        );
        for (uint32_t i = 0; i < 4; ++i) {
            y = y * (2.0f - x * y);
        }
        return y;
    }

    // 1 / sqrt(x) for each of n; of 0 it is infinite.
    inline PerColumn roots_of(PerColumn x, uint32_t n) {
        const vuint32m4_t bits = __riscv_vreinterpret_v_f32m4_u32m4(x);
        PerColumn y = (
            __riscv_vreinterpret_v_u32m4_f32m4(
                __riscv_vrsub_vx_u32m4(__riscv_vsrl_vx_u32m4(bits, 1, n), 0x5F3759DFu, n)
            )
        );
        const PerColumn half = __riscv_vfmul_vf_f32m4(x, 0.5f, n);
        for (uint32_t i = 0; i < 5; ++i) {  // the last for the last bit
            const float whole = i == 4 ? 0.5f : 1.5f;
            const PerColumn part = __riscv_vfmul_vv_f32m4(half, y, n);
            const PerColumn by = (
                __riscv_vfnmsac_vv_f32m4(__riscv_vfmv_v_f_f32m4(whole, n), part, y, n)
            );
            y = (
                i == 4
                    ? __riscv_vfmacc_vv_f32m4(y, y, by, n)
                    : __riscv_vfmul_vv_f32m4(y, by, n)
            );
        }
        const vbool8_t none = __riscv_vmseq_vx_u32m4_b8(bits, 0, n);
        return (
            __riscv_vfmerge_vfm_f32m4(
                y, __builtin_bit_cast(float, 0x7F800000u), none, n
            )
        );
    }

    // Parts of one group from several places, by the distances of their means from the
    // first one's: a mean far from 0 costs no digits.
    class Joining {
    public:
        void add(float count, float mean, float squares) {
            if (count == 0.0f) {
                return;
            }
            about_ = count_ == 0.0f ? mean : about_;
            const float apart = mean - about_, part = count * apart;
            count_ += count;
            sum_ += part;
            squares_ += squares + part * apart;
        }

        void add(const GroupPart& part) {
            add(part.count, part.mean, part.squares);
        }

        GroupPart part() const {
            if (count_ == 0.0f) {
                return {0.0f, 0.0f, 0.0f, 0.0f};
            }
            const float away = sum_ * inverse_of(count_);
            const float squares = squares_ - sum_ * away;
            return {count_, about_ + away, squares < 0.0f ? 0.0f : squares, 0.0f};
        }

    private:
        float count_ = 0.0f, about_ = 0.0f, sum_ = 0.0f, squares_ = 0.0f;
    };

    // No parts yet, of the cells of any turn.
    inline void clear_parts(const GroupWork& p, uint32_t arena) {
        clear_words(arena + p.at_parts, p.cells * p.share);
    }

    class GroupParts {
    public:
        GroupParts(const GroupNorm& p, uint32_t arena, const GroupSeat& here) :
            p_(p), arena_(arena), here_(here), all_(p.cell_groups()) {
        }

        GroupPart* parts(uint32_t cell) const {
            return held(here_.held(cell));
        }

        // The run's tiles up to `end`, the last ones of tile column `column`: their
        // lanes' sums, in the page at at_page, join the parts of the column's groups.
        __attribute__((noinline)) void fold(uint32_t column, uint32_t end) const {
            const uint32_t top = column * p_.grid.rows;
            const uint32_t begin = here_.first > top ? here_.first - top : 0;
            const uint32_t past = end - top;
            const uint32_t ragged = (
                p_.lines == 32 ? 0 : past / p_.high - begin / p_.high
            );
            float counts[4], over[4], all = 0.0f;
            for (uint32_t lane = 0; lane < 4; ++lane) {
                const uint32_t rows = (
                    (past - begin - ragged) * 8 + ragged * ((p_.lines + 3 - lane) / 4)
                );
                counts[lane] = rows;
                over[lane] = rows == 0 ? 0.0f : inverse_of(counts[lane]);
                all += counts[lane];
            }
            float* const means = columns_of(0);
            float* const squares = columns_of(1);
            const float over_all = inverse_of(all);
            const float* const page = (
                reinterpret_cast<const float*>(arena_ + p_.at_page)
            );
            for (uint32_t half = 0; half < 2; ++half) {
                const float* const from = page + half * 256;
                PerColumn about = __riscv_vfmv_v_f_f32m4(0.0f, 16);
                PerColumn sum = about, spread = about;
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    if (counts[lane] == 0.0f) {
                        continue;
                    }
                    const float* const row = from + lane * 16;
                    const PerColumn pivot = __riscv_vle32_v_f32m4(row, 16);
                    const PerColumn d = __riscv_vle32_v_f32m4(row + 64, 16);
                    const PerColumn dd = __riscv_vle32_v_f32m4(row + 128, 16);
                    const PerColumn away = __riscv_vfmul_vf_f32m4(d, over[lane], 16);
                    const PerColumn mean = __riscv_vfadd_vv_f32m4(pivot, away, 16);
                    about = lane == 0 ? mean : about;
                    const PerColumn apart = __riscv_vfsub_vv_f32m4(mean, about, 16);
                    const PerColumn part = (
                        __riscv_vfmul_vf_f32m4(apart, counts[lane], 16)
                    );
                    sum = __riscv_vfadd_vv_f32m4(sum, part, 16);
                    spread = (
                        __riscv_vfadd_vv_f32m4(
                            spread, __riscv_vfnmsac_vv_f32m4(dd, d, away, 16), 16
                        )
                    );
                    spread = __riscv_vfmacc_vv_f32m4(spread, part, apart, 16);
                }
                const PerColumn away = __riscv_vfmul_vf_f32m4(sum, over_all, 16);
                __riscv_vse32_v_f32m4(
                    means + half * 16, __riscv_vfadd_vv_f32m4(about, away, 16), 16
                );
                __riscv_vse32_v_f32m4(
                    squares + half * 16,
                    __riscv_vfnmsac_vv_f32m4(spread, sum, away, 16),
                    16
                );
            }
            settle_stores(reinterpret_cast<uint32_t>(squares + 31));
            const uint32_t cell = p_.grid.cell_of(top);
            const uint32_t k = cell - cell / p_.grid.cells() * p_.grid.cells();
            const uint32_t base = column % p_.grid.wide * 32;
            const uint32_t first = p_.groups_of(k).first;
            const uint32_t columns = least_of(32, p_.channels - base);
            GroupPart* const to = parts(cell);
            for (uint32_t at = 0; at < columns;) {
                const uint32_t group = (base + at) / p_.group;
                const uint32_t stop = least_of(columns, (group + 1) * p_.group - base);
                GroupPart& part = to[group - first];
                const GroupPart more = beside(means + at, squares + at, stop - at, all);
                at = stop;
                if (part.count == 0.0f) {
                    part = more;
                    continue;
                }
                Joining joined;
                joined.add(part);
                joined.add(more);
                part = joined.part();
            }
            settle_stores(reinterpret_cast<uint32_t>(to + all_) - 4);
        }

        // The parts at `from` of a shared cell from `count` senders, this core's own as
        // number `self`, joined in their order: every core that does so gets the same
        // bits.
        __attribute__((noinline)) void join(
            uint32_t place, uint32_t from, uint32_t count, uint32_t self
        ) const {
            GroupPart* const own = held(place);
            const GroupPart* const came = reinterpret_cast<const GroupPart*>(from);
            // as Joining does, for many groups together
            for (uint32_t first = 0, n; first < all_; first += n) {
                n = __riscv_vsetvl_e32m4(all_ - first);
                const PerColumn none = __riscv_vfmv_v_f_f32m4(0.0f, n);
                PerColumn counts = none, about = none, sum = none, spread = none;
                for (uint32_t i = 0; i < count; ++i) {
                    const GroupPart* const
                        part = ((i == self ? own : came + i * all_) + first);
                    const PerColumn c = __riscv_vlse32_v_f32m4(&part->count, 16, n);
                    const PerColumn mean = __riscv_vlse32_v_f32m4(&part->mean, 16, n);
                    const PerColumn squares = (
                        __riscv_vlse32_v_f32m4(&part->squares, 16, n)
                    );
                    const vbool8_t fresh = __riscv_vmfeq_vf_f32m4_b8(counts, 0.0f, n);
                    about = __riscv_vmerge_vvm_f32m4(about, mean, fresh, n);
                    const PerColumn apart = __riscv_vfsub_vv_f32m4(mean, about, n);
                    const PerColumn more = __riscv_vfmul_vv_f32m4(c, apart, n);
                    counts = __riscv_vfadd_vv_f32m4(counts, c, n);
                    sum = __riscv_vfadd_vv_f32m4(sum, more, n);
                    spread = __riscv_vfadd_vv_f32m4(spread, squares, n);
                    spread = __riscv_vfmacc_vv_f32m4(spread, more, apart, n);
                }
                const PerColumn away = (
                    __riscv_vfmul_vv_f32m4(sum, inverses_of(counts, n), n)
                );
                spread = __riscv_vfnmsac_vv_f32m4(spread, sum, away, n);
                GroupPart* const to = own + first;
                __riscv_vsse32_v_f32m4(&to->count, 16, counts, n);
                __riscv_vsse32_v_f32m4(
                    &to->mean, 16, __riscv_vfadd_vv_f32m4(about, away, n), n
                );
                __riscv_vsse32_v_f32m4(
                    &to->squares, 16, __riscv_vfmax_vf_f32m4(spread, 0.0f, n), n
                );
            }
            settle_stores(reinterpret_cast<uint32_t>(own + all_) - 8);
        }

        // The statistics of the core's cells in their parts' places.
        void end() const {
            const float over = __builtin_bit_cast(float, p_.over);
            const float eps = __builtin_bit_cast(float, p_.eps);
            GroupPart* const from = parts(here_.first_cell);
            const uint32_t all = (here_.last_cell - here_.first_cell + 1) * all_;
            for (uint32_t first = 0, n; first < all; first += n) {
                n = __riscv_vsetvl_e32m4(all - first);
                const PerColumn var = (
                    __riscv_vfadd_vf_f32m4(
                        __riscv_vfmul_vf_f32m4(
                            __riscv_vlse32_v_f32m4(&from[first].squares, 16, n), over, n
                        ),
                        eps,
                        n
                    )
                );
                __riscv_vsse32_v_f32m4(&from[first].rstd, 16, roots_of(var, n), n);
            }
            settle_stores(reinterpret_cast<uint32_t>(&from[all - 1].rstd));
        }

        // For each tile column of the run a page: 4 equal rows of what x is multiplied
        // by, then 4 of what is added.
        __attribute__((noinline)) void make_factors() const {
            const uint32_t from = arena_ + p_.at_affine;
            const uint32_t weight = p_.weighted & 1 ? from : 0;
            const uint32_t begin = here_.begins, past = here_.ends + 1;
            const uint32_t bias = (
                p_.weighted & 2 ? from + p_.columns * kAffineBytes : 0
            );
            const auto values = [&](uint32_t at, uint8_t type, uint32_t i, float none) {
                return (
                    affine(at == 0 ? 0 : at + i / 32 * kAffineBytes, type, i % 32, none)
                );
            };
            uint32_t last = 0;
            for (uint32_t column = begin; column < past; ++column) {
                const uint32_t cell = p_.grid.cell_of(column * p_.grid.rows);
                const uint32_t k = cell - cell / p_.grid.cells() * p_.grid.cells();
                const uint32_t place = here_.place(column);
                const GroupPart* const stats = parts(cell) - p_.groups_of(k).first;
                const uint32_t base = column % p_.grid.wide * 32;
                float* const means = columns_of(0);
                float* const rstds = columns_of(1);
                const uint32_t columns = least_of(32, p_.channels - base);
                uint32_t group = base / p_.group, next = (group + 1) * p_.group - base;
                for (uint32_t i = 0; i < columns; ++group, next += p_.group) {
                    const uint32_t stop = least_of(next, columns);
                    fill(means + i, stop - i, stats[group].mean);
                    fill(rstds + i, stop - i, stats[group].rstd);
                    i = stop;
                }
                settle_stores(reinterpret_cast<uint32_t>(rstds + 31));
                float* const page = (
                    reinterpret_cast<float*>(arena_ + p_.at_factors + place * 4096)
                );
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t at = half * 16;
                    const PerColumn times = (
                        __riscv_vfmul_vv_f32m4(
                            __riscv_vle32_v_f32m4(rstds + at, 16),
                            __riscv_vreinterpret_v_u32m4_f32m4(
                                values(weight, p_.weight_type, place * 32 + at, 1.0f)
                            ),
                            16
                        )
                    );
                    const PerColumn plus = (
                        __riscv_vfnmsac_vv_f32m4(
                            __riscv_vreinterpret_v_u32m4_f32m4(
                                values(bias, p_.bias_type, place * 32 + at, 0.0f)
                            ),
                            __riscv_vle32_v_f32m4(means + at, 16),
                            times,
                            16
                        )
                    );
                    for (uint32_t row = 0; row < 4; ++row) {
                        float* const to = page + half * 256 + row * 16;
                        __riscv_vse32_v_f32m4(to, times, 16);
                        __riscv_vse32_v_f32m4(to + 64, plus, 16);
                        last = reinterpret_cast<uint32_t>(to + 79);
                    }
                }
            }
            settle_stores(last);
        }

        // The statistics this core writes, 16 bytes at least together, laid out from
        // `at` on, which moves on: `tell(note)`.
        template <typename Tell>
        bool tell(uint32_t& at, Tell tell) const {
            float* line = reinterpret_cast<float*>(at);
            for (uint32_t cell = here_.first_cell; cell <= here_.last_cell; ++cell) {
                if (!here_.tells(cell)) {
                    continue;
                }
                const Band to = here_.stats(p_, cell);
                const GroupPart* const from = parts(cell);
                for (uint32_t which = 0; which < 2; ++which) {
                    for (uint32_t i = 0; i < to.count; ++i) {
                        line[i] = (
                            i >= all_
                                ? 0.0f
                                : which == 0
                                    ? from[i].mean
                                    : from[i].rstd
                        );
                    }
                    settle_stores(reinterpret_cast<uint32_t>(line + to.count - 1));
                    const uint32_t in = to.first % kPageItems;
                    const uint32_t here = least_of(to.count, kPageItems - in);
                    const uint32_t page = to.first / kPageItems;
                    const uint32_t address = which == 0 ? p_.mean : p_.rstd;
                    const uint32_t data = reinterpret_cast<uint32_t>(line);
                    if (!tell(
                        GroupNote{data, address, page, 1, 0, 4096, in * 4, here * 4}
                    )) {
                        return false;
                    }
                    if (here < to.count &&
                        !tell(
                            GroupNote{
                                data + here * 4,
                                address,
                                page + 1,
                                1,
                                0,
                                4096,
                                0,
                                (to.count - here) * 4
                            }
                        )) {
                        return false;
                    }
                    line += to.count;
                }
            }
            at = reinterpret_cast<uint32_t>(line);
            return true;
        }

    private:
        // `count` columns side by side, 32 at most.
        static void fill(float* to, uint32_t count, float value) {
            for (uint32_t at = 0, n; at < count; at += n) {
                n = __riscv_vsetvl_e32m4(count - at);
                __riscv_vse32_v_f32m4(to + at, __riscv_vfmv_v_f_f32m4(value, n), n);
            }
        }

        // The part of `n` columns side by side, `count` elements each.
        static GroupPart beside(
            const float* means, const float* squares, uint32_t n, float count
        ) {
            if (n == 1) {
                return {count, *means, *squares < 0.0f ? 0.0f : *squares, 0.0f};
            }
            const float about = *means;
            vfloat32m1_t sum = __riscv_vfmv_s_f_f32m1(0.0f, 1), spread = sum;
            for (uint32_t at = 0, some; at < n; at += some) {
                some = __riscv_vsetvl_e32m4(n - at);
                const PerColumn apart = (
                    __riscv_vfsub_vf_f32m4(
                        __riscv_vle32_v_f32m4(means + at, some), about, some
                    )
                );
                sum = __riscv_vfredosum_vs_f32m4_f32m1(apart, sum, some);
                const PerColumn part = __riscv_vfmul_vf_f32m4(apart, count, some);
                spread = (
                    __riscv_vfredosum_vs_f32m4_f32m1(
                        __riscv_vfmacc_vv_f32m4(
                            __riscv_vle32_v_f32m4(squares + at, some), part, apart, some
                        ),
                        spread,
                        some
                    )
                );
            }
            const float all = __riscv_vfmv_f_s_f32m1_f32(sum);
            const float away = all * inverse_of(n);
            const float rest = __riscv_vfmv_f_s_f32m1_f32(spread) - count * all * away;
            return {count * n, about + away, rest < 0.0f ? 0.0f : rest, 0.0f};
        }

        // 1 / x for each; of 0 it is 0.
        static PerColumn inverses_of(PerColumn x, uint32_t n) {
            const vint32m4_t bits = __riscv_vreinterpret_v_f32m4_i32m4(x);
            PerColumn y = (
                __riscv_vreinterpret_v_i32m4_f32m4(
                    __riscv_vrsub_vx_i32m4(bits, 0x7EF311C7, n)
                )
            );
            for (uint32_t i = 0; i < 4; ++i) {
                y = (
                    __riscv_vfmul_vv_f32m4(
                        y,
                        __riscv_vfnmsac_vv_f32m4(__riscv_vfmv_v_f_f32m4(2.0f, n), x, y, n),
                        n
                    )
                );
            }
            const vbool8_t none = __riscv_vmseq_vx_i32m4_b8(bits, 0, n);
            return __riscv_vfmerge_vfm_f32m4(y, 0.0f, none, n);
        }

        // The parts of the core's cell in place `place`.
        GroupPart* held(uint32_t place) const {
            return reinterpret_cast<GroupPart*>(arena_ + p_.at_parts) + place * all_;
        }

        // 32 values in L1, where the vector unit reaches them.
        float* columns_of(uint32_t which) const {
            return reinterpret_cast<float*>(arena_ + kColumnsAt + which * 128);
        }

        static uint32_t least_of(uint32_t a, uint32_t b) {
            return a < b ? a : b;
        }

        const GroupNorm& p_;
        const uint32_t arena_;
        const GroupSeat& here_;
        const uint32_t all_;  // groups of a cell
    };

}  // namespace nn

#endif
