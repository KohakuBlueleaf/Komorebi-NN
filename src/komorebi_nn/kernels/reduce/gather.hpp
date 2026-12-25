// Pack's part of a reduction, in vector instructions: folds what math gathered of a
// chunk of pages along the page, joins it to the group's totals, makes the result.
#pragma once

#include <stdint.h>

#include "../common/copy.hpp"
#include "../common/walk.hpp"
#include "fold_abi.h"

#if defined(TRISC_PACK)

#include <riscv_vector.h>

namespace nn {

    // 1 / x for x > 0: this CPU has no division.
    inline float inverse(float x) {
        uint32_t bits;
        __builtin_memcpy(&bits, &x, 4);
        bits = 0x7EF311C7u - bits;
        float y;
        __builtin_memcpy(&y, &bits, 4);
        for (uint32_t i = 0; i < 4; ++i) {
            y = y * (2.0f - x * y);
        }
        return y;
    }

    using Ints = vint32m4_t;  // 16 values
    using Floats = vfloat32m4_t;

    inline Floats floats(Ints x) {
        return __riscv_vreinterpret_v_i32m4_f32m4(x);
    }

    inline Ints ints(Floats x) {
        return __riscv_vreinterpret_v_f32m4_i32m4(x);
    }

    // The totals of one group: `lanes` values of up to three fields, 4096 bytes each.
    class Totals {
    public:
        // `room`: six pages of L1.
        Totals(const FoldHead& fold, uint32_t room) :
            fold_(fold),
            value_(reinterpret_cast<int32_t*>(room)),
            second_(value_ + 1024),
            left_(second_ + 1024),
            line_(left_ + 1024),
            line_second_(line_ + 32) {
        }

        // Values each field of the group has.
        uint32_t lanes() const {
            return lanes_;
        }

        void begin() {
            count_ = 0;
            lanes_ = (
                single(fold_.shape)
                    ? 1
                    : fold_.shape == kEach || fold_.shape == kPeriod
                        ? kPageItems
                        : 32
            );
        }

        // Totals of `lanes` values, nothing in them.
        void begin(uint32_t lanes) {
            count_ = 0;
            lanes_ = lanes;
        }

        // `pages` pages gathered into `a` and, for two fields, `b`.
        __attribute__((noinline)) void chunk(
            const FoldPage& page, uint32_t pages, int32_t* a, const int32_t* b
        ) {
            if (fold_.key >= kFloatMost) {  // as integers that order as the floats
                for (uint32_t at = 0; at < 1024; at += 16) {
                    put(a + at, ordered(get(a + at, 16), 16), 16);
                }
            }
            if (fold_.shape == kEach || fold_.shape == kPeriod) {
                join(a, b, pages);
                return;
            }
            const float each = pages;
            fold_lines(page, 0, each, a, b);
            if (!runs(page)) {
                fold_lines(page, 1, each, a, b);
            }
            uint32_t count = pages * page.lines;
            if (single(fold_.shape)) {
                fold_across(page.lanes, count);
                count *= page.lanes;
            }
            join(line_, line_second_, count);
        }

        // Values with a field each, of `count` elements.
        __attribute__((noinline)) void join(
            const int32_t* a, const int32_t* b, uint32_t count
        ) {
            const uint32_t end = lanes();
            if (count_ == 0) {
                for (uint32_t at = 0, n; at < end; at += n) {
                    n = __riscv_vsetvl_e32m4(end - at);
                    put(value_ + at, get(a + at, n), n);
                    put(
                        second_ + at,
                        two_fields() ? get(b + at, n) : __riscv_vmv_v_x_i32m4(0, n),
                        n
                    );
                    put(left_ + at, __riscv_vmv_v_x_i32m4(0, n), n);
                }
                count_ = count;
                return;
            }
            const float before = count_, now = count;
            const float part = (
                fold_.op == kFoldSpread ? now * inverse(before + now) : 0.0f
            );
            for (uint32_t at = 0, n; at < end; at += n) {
                n = __riscv_vsetvl_e32m4(end - at);
                const Ints x = get(value_ + at, n), y = get(a + at, n);
                if (fold_.op == kFoldAdd) {  // what the sum loses goes to `left_`
                    const Floats sum = __riscv_vfadd_vv_f32m4(floats(x), floats(y), n);
                    const Floats added = __riscv_vfsub_vv_f32m4(sum, floats(x), n);
                    const Floats kept = __riscv_vfsub_vv_f32m4(sum, added, n);
                    const Floats lost = (
                        __riscv_vfadd_vv_f32m4(
                            __riscv_vfsub_vv_f32m4(floats(x), kept, n),
                            __riscv_vfsub_vv_f32m4(floats(y), added, n),
                            n
                        )
                    );
                    put(value_ + at, ints(sum), n);
                    put(
                        left_ + at,
                        ints(
                            __riscv_vfadd_vv_f32m4(floats(get(left_ + at, n)), lost, n)
                        ),
                        n
                    );
                } else if (fold_.op == kFoldSpread) {
                    const Floats apart = (
                        __riscv_vfsub_vv_f32m4(floats(y), floats(x), n)
                    );
                    const Floats square = __riscv_vfmul_vv_f32m4(apart, apart, n);
                    Floats sum = (
                        __riscv_vfadd_vv_f32m4(
                            floats(get(second_ + at, n)), floats(get(b + at, n)), n
                        )
                    );
                    sum = __riscv_vfmacc_vf_f32m4(sum, before * part, square, n);
                    put(
                        value_ + at,
                        ints(__riscv_vfmacc_vf_f32m4(floats(x), part, apart, n)),
                        n
                    );
                    put(second_ + at, ints(sum), n);
                } else if (fold_.op == kFoldPlace) {
                    Ints key = x, place = get(second_ + at, n);
                    earlier(key, place, y, get(b + at, n), n);
                    put(value_ + at, key, n);
                    put(second_ + at, place, n);
                } else {
                    put(value_ + at, two(x, y, n), n);
                }
            }
            count_ += count;
        }

        // The values as elements of `type`: side by side at `to`, or, for
        // kTileColumns, down the first column of a tile.
        __attribute__((noinline)) void result(
            uint8_t kind, uint8_t type, uint32_t to, bool down
        ) const {
            const uint32_t end = lanes();
            for (uint32_t at = 0, n; at < end; at += n) {
                n = __riscv_vsetvl_e32m4(least(end - at, 16));
                Ints x = get((kind == kValue ? value_ : mean_or_place()) + at, n);
                if (kind == kValue) {
                    x = finished(x, at, n);
                }
                store(type, to, down ? at * 32 : at, down ? 16 : 1, x, n);
            }
            const uint32_t last = end - 1;
            settle_stores(
                to + ((down ? last * 16 + (last & 16) * 16 : last) << item_shift(type))
            );
        }

        uint32_t count() const {
            return count_;
        }

        // The value that changes no other.
        int32_t neutral() const {
            switch (fold_.op) {
                case kFoldAdd:
                    return INT32_MIN;  // -0
                case kFoldMul:
                    return 0x3F800000;
                case kFoldMulI:
                    return 1;
                case kFoldMost:
                case kFoldPlace:
                    return INT32_MIN;
                default:
                    return 0;
            }
        }

        bool spread() const {
            return fold_.op == kFoldSpread;
        }

        // n values from number `at` on, whole sums.
        Ints value(uint32_t at, uint32_t n) const {
            const Ints x = get(value_ + at, n);
            return fold_.op == kFoldAdd ? whole_sum(x, at, n) : x;
        }

        Ints second(uint32_t at, uint32_t n) const {
            return get(second_ + at, n);
        }

        // The group's values given.
        void set(const int32_t* value, const int32_t* second, uint32_t values) {
            lanes_ = values;
            count_ = 0;
            join(value, second, 1);
        }

        // Two values gathered, for the operations of one field.
        Ints two(Ints x, Ints y, uint32_t n) const {
            switch (fold_.op) {
                case kFoldMul:
                    return ints(__riscv_vfmul_vv_f32m4(floats(x), floats(y), n));
                case kFoldAddI:
                    return __riscv_vadd_vv_i32m4(x, y, n);
                case kFoldMulI:
                    return __riscv_vmul_vv_i32m4(x, y, n);
                case kFoldMost:
                    return __riscv_vmax_vv_i32m4(x, y, n);
                default:
                    return ints(__riscv_vfadd_vv_f32m4(floats(x), floats(y), n));
            }
        }

        // Field `field` of a part, at `to`.
        void part(uint32_t field, uint32_t to) const {
            int32_t* const words = reinterpret_cast<int32_t*>(to);
            const float count = count_;
            const uint32_t end = lanes();
            for (uint32_t at = 0, n; at < end; at += n) {
                n = __riscv_vsetvl_e32m4(end - at);
                const Ints x = (
                    field == 0
                        ? value(at, n)
                        : field == 1
                            ? second(at, n)
                            : ints(__riscv_vfmv_v_f_f32m4(count, n))
                );
                put(words + at, x, n);
            }
        }

        // `values` values of a part's field that change no other.
        void nothing(uint32_t field, uint32_t to, uint32_t values) const {
            const int32_t none = (
                field == 0 ? neutral() : fold_.op == kFoldPlace ? INT32_MAX : 0
            );
            int32_t* const words = reinterpret_cast<int32_t*>(to);
            for (uint32_t at = 0, n; at < values; at += n) {
                n = __riscv_vsetvl_e32m4(values - at);
                put(words + at, __riscv_vmv_v_x_i32m4(none, n), n);
            }
        }

    private:
        // Whether the page is dense: lines of 16 elements one after the other.
        bool runs(const FoldPage& page) const {
            return fold_.shape == kRuns || page.flags & kPageRuns;
        }

        bool two_fields() const {
            return fold_.op == kFoldPlace || fold_.op == kFoldSpread;
        }

        static Ints get(const int32_t* from, uint32_t n) {
            return __riscv_vle32_v_i32m4(from, n);
        }

        static void put(int32_t* to, Ints x, uint32_t n) {
            __riscv_vse32_v_i32m4(to, x, n);
        }

        // A float's bits as an integer that orders as the floats do, and back.
        static Ints ordered(Ints x, uint32_t n) {
            const Ints sign = __riscv_vsra_vx_i32m4(x, 31, n);
            return (
                __riscv_vxor_vv_i32m4(x, __riscv_vand_vx_i32m4(sign, 0x7FFFFFFF, n), n)
            );
        }

        // The larger key and its place; of equal ones the first place.
        static void earlier(
            Ints& key, Ints& place, Ints key2, Ints place2, uint32_t n
        ) {
            const vbool8_t more = __riscv_vmsgt_vv_i32m4_b8(key2, key, n);
            const vbool8_t same = __riscv_vmseq_vv_i32m4_b8(key2, key, n);
            const vbool8_t before = __riscv_vmslt_vv_i32m4_b8(place2, place, n);
            const vbool8_t take = (
                __riscv_vmor_mm_b8(more, __riscv_vmand_mm_b8(same, before, n), n)
            );
            key = __riscv_vmerge_vvm_i32m4(key, key2, take, n);
            place = __riscv_vmerge_vvm_i32m4(place, place2, take, n);
        }

        // The page's lines folded into 16 lanes of `line_`: half 0 or 1 of a tile's.
        void fold_lines(
            const FoldPage& page,
            uint32_t half,
            float each,
            const int32_t* a,
            const int32_t* b
        ) {
            const bool turned = fold_.shape == kAcross;  // lines are the tile's columns
            const auto line = [&](const int32_t* from, uint32_t number) {
                if (runs(page)) {
                    return get(from + number * 16, 16);
                }
                const uint32_t far = number >> 4, near = number & 15;
                if (turned) {
                    from += (half * 2 + far) * 256 + near;
                    return __riscv_vlse32_v_i32m4(from, 64, 16);
                }
                return get(from + (far * 2 + half) * 256 + near * 16, 16);
            };
            const uint32_t top = page.top, end = top + page.lines;
            Ints value = line(a, top);
            if (fold_.op == kFoldPlace) {
                const auto placed = [&](uint32_t number) {
                    return (
                        __riscv_vadd_vx_i32m4(
                            line(b, number), number * fold_.line_place, 16
                        )
                    );
                };
                Ints place = placed(top);
                for (uint32_t number = top + 1; number < end; ++number) {
                    earlier(value, place, line(a, number), placed(number), 16);
                }
                const Ints lane = (
                    __riscv_vadd_vx_i32m4(
                        __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vid_v_u32m4(16)),
                        half * 16,
                        16
                    )
                );
                place = __riscv_vmacc_vx_i32m4(place, fold_.lane_place, lane, 16);
                put(line_second_ + half * 16, place, 16);
            } else if (fold_.op == kFoldSpread) {
                // the mean from the distances to the first line: exact for equal values
                const Floats first = floats(value);
                Floats far = __riscv_vfmv_v_f_f32m4(0, 16);
                for (uint32_t number = top + 1; number < end; ++number) {
                    const Floats next = floats(line(a, number));
                    far = (
                        __riscv_vfadd_vv_f32m4(
                            far, __riscv_vfsub_vv_f32m4(next, first, 16), 16
                        )
                    );
                }
                const Floats mean = (
                    __riscv_vfmacc_vf_f32m4(first, inverse(page.lines), far, 16)
                );
                value = ints(mean);
                Floats sum = __riscv_vfmv_v_f_f32m4(0, 16);
                for (uint32_t number = top; number < end; ++number) {
                    const Floats apart = (
                        __riscv_vfsub_vv_f32m4(floats(line(a, number)), mean, 16)
                    );
                    const Floats square = __riscv_vfmul_vv_f32m4(apart, apart, 16);
                    sum = __riscv_vfadd_vv_f32m4(sum, floats(line(b, number)), 16);
                    sum = __riscv_vfmacc_vf_f32m4(sum, each, square, 16);
                }
                put(line_second_ + half * 16, ints(sum), 16);
            } else {
                for (uint32_t number = top + 1; number < end; ++number) {
                    value = two(value, line(a, number), 16);
                }
            }
            put(line_ + half * 16, value, 16);
        }

        // The first `lanes` values of `line_`, of `count` elements each, folded into
        // one.
        void fold_across(uint32_t lanes, uint32_t count) {
            Ints value = get(line_, 1), second = get(line_second_, 1);
            const Floats first = floats(value);
            Floats far = __riscv_vfmv_v_f_f32m4(0, 1);
            for (uint32_t lane = 1; lane < lanes; ++lane) {
                const Ints next = get(line_ + lane, 1);
                if (fold_.op == kFoldPlace) {
                    earlier(value, second, next, get(line_second_ + lane, 1), 1);
                } else if (fold_.op == kFoldSpread) {
                    far = (
                        __riscv_vfadd_vv_f32m4(
                            far, __riscv_vfsub_vv_f32m4(floats(next), first, 1), 1
                        )
                    );
                } else {
                    value = two(value, next, 1);
                }
            }
            if (fold_.op == kFoldSpread) {
                const float each = count;
                const Floats mean = (
                    __riscv_vfmacc_vf_f32m4(first, inverse(lanes), far, 1)
                );
                value = ints(mean);
                Floats sum = __riscv_vfmv_v_f_f32m4(0, 1);
                for (uint32_t lane = 0; lane < lanes; ++lane) {
                    const Floats apart = (
                        __riscv_vfsub_vv_f32m4(floats(get(line_ + lane, 1)), mean, 1)
                    );
                    sum = (
                        __riscv_vfadd_vv_f32m4(
                            sum, floats(get(line_second_ + lane, 1)), 1
                        )
                    );
                    sum = (
                        __riscv_vfmacc_vf_f32m4(
                            sum, each, __riscv_vfmul_vv_f32m4(apart, apart, 1), 1
                        )
                    );
                }
                second = ints(sum);
            }
            put(line_, value, 1);
            put(line_second_, second, 1);
        }

        // Where no sum was infinite: what its steps lost is added.
        Ints whole_sum(Ints sum, uint32_t at, uint32_t n) const {
            const Ints exponent = __riscv_vand_vx_i32m4(sum, 0x7F800000, n);
            const vbool8_t finite = __riscv_vmsne_vx_i32m4_b8(exponent, 0x7F800000, n);
            const Ints all = (
                ints(__riscv_vfadd_vv_f32m4(floats(sum), floats(get(left_ + at, n)), n))
            );
            return __riscv_vmerge_vvm_i32m4(sum, all, finite, n);
        }

        // What a result's second value is.
        const int32_t* mean_or_place() const {
            return fold_.op == kFoldSpread ? value_ : second_;
        }

        // Values `at` and on: scaled, or made from their keys.
        Ints finished(Ints x, uint32_t at, uint32_t n) const {
            float scale;
            __builtin_memcpy(&scale, &fold_.scale, 4);
            if (fold_.op == kFoldAdd) {
                return (
                    ints(__riscv_vfmul_vf_f32m4(floats(whole_sum(x, at, n)), scale, n))
                );
            }
            if (fold_.op == kFoldSpread) {
                return (
                    ints(__riscv_vfmul_vf_f32m4(floats(get(second_ + at, n)), scale, n))
                );
            }
            if (fold_.op != kFoldMost && fold_.op != kFoldPlace) {
                return x;
            }
            if (fold_.key == kPlainLeast) {
                return __riscv_vnot_v_i32m4(x, n);
            }
            if (fold_.key == kFloatLeast) {  // the negative of a number that is not 0
                const Ints size = __riscv_vadd_vx_i32m4(x, -1, n);
                const vbool8_t turns = (
                    __riscv_vmsltu_vx_u32m4_b8(
                        __riscv_vreinterpret_v_i32m4_u32m4(size), 0x7F800000, n
                    )
                );
                const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(x, 0, n);
                x = ordered(x, n);
                const Ints turned = __riscv_vxor_vx_i32m4(x, 0x80000000, n);
                return (
                    __riscv_vmerge_vvm_i32m4(
                        x, turned, __riscv_vmor_mm_b8(turns, negative, n), n
                    )
                );
            }
            if (fold_.key == kFloatMost) {
                return ordered(x, n);
            }
            return x;
        }

        // n values as elements of `type`, `step` elements apart from `place` on.
        static void store(
            uint8_t type, uint32_t to, uint32_t place, uint32_t step, Ints x, uint32_t n
        ) {
            if (type == kFp32 || type == kI32) {
                __riscv_vsse32_v_i32m4(
                    reinterpret_cast<int32_t*>(to) + place, step * 4, x, n
                );
                return;
            }
            if (type == kU8) {
                const vint16m2_t half = __riscv_vncvt_x_x_w_i16m2(x, n);
                __riscv_vsse8_v_i8m1(
                    reinterpret_cast<int8_t*>(to) + place,
                    step,
                    __riscv_vncvt_x_x_w_i8m1(half, n),
                    n
                );
                return;
            }
            // to nearest even; a NaN in its one form, a subnormal as 0
            const Ints size = __riscv_vand_vx_i32m4(x, 0x7FFFFFFF, n);
            const Ints last = (
                __riscv_vand_vx_i32m4(__riscv_vsra_vx_i32m4(x, 16, n), 1, n)
            );
            Ints y = (
                __riscv_vadd_vx_i32m4(__riscv_vadd_vv_i32m4(x, last, n), 0x7FFF, n)
            );
            y = (
                __riscv_vmerge_vxm_i32m4(
                    y, 0x7FC00000, __riscv_vmsgt_vx_i32m4_b8(size, 0x7F800000, n), n
                )
            );
            y = (
                __riscv_vmerge_vxm_i32m4(
                    y, 0, __riscv_vmslt_vx_i32m4_b8(size, 0x00800000, n), n
                )
            );
            __riscv_vsse16_v_i16m2(
                reinterpret_cast<int16_t*>(to) + place,
                step * 2,
                __riscv_vnsra_wx_i16m2(y, 16, n),
                n
            );
        }

        const FoldHead& fold_;
        int32_t* const value_;
        int32_t* const second_;
        int32_t* const left_;
        int32_t* const line_;
        int32_t* const line_second_;
        uint32_t lanes_ = 1024;
        uint32_t count_ = 0;  // elements in the totals
    };

}  // namespace nn

#endif
