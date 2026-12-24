// Pack's part of a reduction of dense pages whose kept elements lie inside them: the
// pages' elements are joined by their place in a step, then those of one value.
#pragma once

#include "gather.hpp"

#if defined(TRISC_PACK)

namespace nn {

    // Values with what was joined to each: of a spread the mean, the squares' sum and
    // the count; of the other operations the value alone.
    class Joined {
    public:
        // `room`: 16 bytes for each of `most` values.
        Joined(const Totals& totals, uint32_t room, uint32_t most) :
            totals_(totals),
            value_(reinterpret_cast<int32_t*>(room)),
            second_(value_ + most),
            count_(second_ + most),
            about_(count_ + most) {
        }

        void begin(uint32_t values) {
            for (uint32_t at = 0, n; at < values; at += n) {
                n = __riscv_vsetvl_e32m4(values - at);
                const Ints none = __riscv_vmv_v_x_i32m4(0, n);
                put(second_ + at, none, n);
                put(count_ + at, none, n);
                put(about_ + at, none, n);
                put(value_ + at, __riscv_vmv_v_x_i32m4(totals_.neutral(), n), n);
            }
        }

        // Values `at` and on joined by n others, of `counts` elements each. Their sums
        // are of the distances from the first value joined, so a mean far from 0 costs
        // no digits; settle() makes the mean and its squares of them.
        void join(uint32_t at, Ints value, Ints second, Floats counts, uint32_t n) {
            const Floats before = floats(get(count_ + at, n));
            const vbool8_t fresh = __riscv_vmfeq_vf_f32m4_b8(before, 0.0f, n);
            const Ints now = get(value_ + at, n);
            put(count_ + at, ints(__riscv_vfadd_vv_f32m4(before, counts, n)), n);
            if (!totals_.spread()) {
                const Ints both = totals_.two(now, value, n);
                put(value_ + at, __riscv_vmerge_vvm_i32m4(both, value, fresh, n), n);
                return;
            }
            const Ints about = (
                __riscv_vmerge_vvm_i32m4(get(about_ + at, n), value, fresh, n)
            );
            put(about_ + at, about, n);
            const Floats apart = (
                __riscv_vfsub_vv_f32m4(floats(value), floats(about), n)
            );
            const Floats part = __riscv_vfmul_vv_f32m4(apart, counts, n);
            put(value_ + at, ints(__riscv_vfadd_vv_f32m4(floats(now), part, n)), n);
            Floats squares = (
                __riscv_vfadd_vv_f32m4(floats(get(second_ + at, n)), floats(second), n)
            );
            squares = __riscv_vfmacc_vv_f32m4(squares, part, apart, n);
            put(second_ + at, ints(squares), n);
        }

        void settle(uint32_t values) {
            if (!totals_.spread()) {
                return;
            }
            for (uint32_t at = 0, n; at < values; at += n) {
                n = __riscv_vsetvl_e32m4(values - at);
                const Floats sum = floats(get(value_ + at, n));
                const Floats away = (
                    __riscv_vfmul_vv_f32m4(sum, inverse(get(count_ + at, n), n), n)
                );
                put(
                    value_ + at,
                    ints(__riscv_vfadd_vv_f32m4(floats(get(about_ + at, n)), away, n)),
                    n
                );
                put(
                    second_ + at,
                    ints(__riscv_vfnmsac_vv_f32m4(
                        floats(get(second_ + at, n)), sum, away, n
                    )),
                    n
                );
            }
        }

        const int32_t* value() const {
            return value_;
        }

        const int32_t* second() const {
            return second_;
        }

        const int32_t* count() const {
            return count_;
        }

    private:
        static Ints get(const int32_t* from, uint32_t n) {
            return __riscv_vle32_v_i32m4(from, n);
        }

        static void put(int32_t* to, Ints x, uint32_t n) {
            __riscv_vse32_v_i32m4(to, x, n);
        }

        // 1 / x, of 0 it is 0.
        static Floats inverse(Ints x, uint32_t n) {
            Floats y = floats(__riscv_vrsub_vx_i32m4(x, 0x7EF311C7, n));
            for (uint32_t i = 0; i < 4; ++i) {
                const Floats rest = (
                    __riscv_vfnmsac_vv_f32m4(
                        __riscv_vfmv_v_f_f32m4(2.0f, n), floats(x), y, n
                    )
                );
                y = __riscv_vfmul_vv_f32m4(y, rest, n);
            }
            const vbool8_t none = __riscv_vmseq_vx_i32m4_b8(x, 0, n);
            return floats(__riscv_vmerge_vxm_i32m4(ints(y), 0, none, n));
        }

        const Totals& totals_;
        int32_t* const value_;
        int32_t* const second_;
        int32_t* const count_;
        int32_t* const about_;
    };

    class Periods {
    public:
        static constexpr uint32_t kRoom = 16 * (kMostStep + kMostFolded);

        Periods(const FoldPeriod& period, Totals& totals, uint32_t room) :
            period_(period),
            totals_(totals),
            places_(totals, room, kMostStep),
            values_(totals, room + 16 * kMostStep, kMostFolded) {
        }

        void begin() {
            places_.begin(period_.step);
            ended_ = nullptr;
        }

        // The totals of a page's elements, from those at `place` of the step on.
        void phase(uint32_t place, uint32_t from, uint32_t to) {
            const uint32_t step = period_.step;
            place = (place + from) % step;
            const float count = totals_.count();
            while (from < to) {
                const uint32_t n = __riscv_vsetvl_e32m4(least(to - from, step - place));
                places_.join(
                    place,
                    totals_.value(from, n),
                    totals_.second(from, n),
                    __riscv_vfmv_v_f_f32m4(count, n),
                    n
                );
                from += n;
                place += n;
                place = place == step ? 0 : place;
            }
            totals_.begin();
        }

        // Another core's values, from number `at` of the group's on.
        void merge(const int32_t* const* fields, uint32_t values) {
            for (uint32_t at = 0, n; at < values; at += n) {
                n = __riscv_vsetvl_e32m4(values - at);
                const auto field = [&](uint32_t i) {
                    return __riscv_vle32_v_i32m4(fields[fields[i] ? i : 0] + at, n);
                };
                places_.join(at, field(0), field(1), counts(fields, at, n), n);
            }
        }

        // Values [first, first + 1024) of the group into the totals, whose results and
        // parts they are; the number of them.
        uint32_t load(uint32_t first) {
            if (ended_ == nullptr) {
                end();
            }
            const uint32_t n = least(period_.values - first, kPageItems);
            totals_.set(ended_->value() + first, ended_->second() + first, n);
            return n;
        }

        // The counts of `values` elements, a part's third field.
        void counts(uint32_t first, uint32_t values, uint32_t to) const {
            for (uint32_t at = 0, n; at < values; at += n) {
                n = __riscv_vsetvl_e32m4(values - at);
                __riscv_vse32_v_i32m4(
                    reinterpret_cast<int32_t*>(to) + at,
                    __riscv_vle32_v_i32m4(ended_->count() + first + at, n),
                    n
                );
            }
        }

    private:
        static Floats counts(const int32_t* const* fields, uint32_t at, uint32_t n) {
            return (
                fields[2] == nullptr
                    ? __riscv_vfmv_v_f_f32m4(1.0f, n)
                    : floats(__riscv_vle32_v_i32m4(fields[2] + at, n))
            );
        }

        void end() {
            const uint32_t inner = period_.inner, values = period_.values;
            places_.settle(period_.step);
            ended_ = &places_;
            if (inner * period_.rounds == 1) {
                return;
            }
            values_.begin(values);
            uint32_t first = 0;
            for (uint32_t i = 0; i < inner * period_.rounds; ++i, ++first) {
                if (first % inner == 0 && first != 0) {  // the next round
                    first += (values - 1) * inner;
                }
                for (uint32_t at = 0, n; at < values; at += n) {
                    n = __riscv_vsetvl_e32m4(values - at);
                    const auto each = [&](const int32_t* from) {
                        return (
                            __riscv_vlse32_v_i32m4(
                                from + first + at * inner, inner * 4, n
                            )
                        );
                    };
                    values_.join(
                        at,
                        each(places_.value()),
                        each(places_.second()),
                        floats(each(places_.count())),
                        n
                    );
                }
            }
            values_.settle(values);
            ended_ = &values_;
        }

        const FoldPeriod& period_;
        Totals& totals_;
        Joined places_, values_;
        const Joined* ended_ = nullptr;
    };

}  // namespace nn

#endif
