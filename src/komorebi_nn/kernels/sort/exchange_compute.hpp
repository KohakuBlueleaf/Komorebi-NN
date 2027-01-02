// Compute's part of a sort by exchange. All three CPUs sort, each a third of what the
// core has; pack alone has vectors, so it turns values to keys and back and picks.
#pragma once

#include <stdint.h>

#include "compute.hpp"
#include "exchange.h"

#if defined(COMPILE_FOR_TRISC)

namespace nn {

#if defined(TRISC_UNPACK)
    constexpr uint32_t kThisWay = 0;
#elif defined(TRISC_MATH)
    constexpr uint32_t kThisWay = 1;
#else
    constexpr uint32_t kThisWay = 2;
#endif

    inline uint32_t* words_at(uint32_t address) {
        return reinterpret_cast<uint32_t*>(uintptr_t(address));
    }

    // settle_stores() of copy.hpp, which pack alone has, for all three CPUs.
    inline void stored(uint32_t at) {
        asm volatile("" : : : "memory");
        const uint32_t word = *l1_words(at & ~3u);
        asm volatile("" : : "r"(word));
        invalidate_l1_cache();
    }

    // Until all three CPUs are here; what each stored before is in L1.
    inline void join_ways(km::Compute& compute) {
        using ckernel::ThreadId;
#if defined(TRISC_PACK)
        compute.handed(ThreadId::UnpackThreadId);
        compute.handed(ThreadId::MathThreadId);
        compute.hand(ThreadId::UnpackThreadId, 1);
        compute.hand(ThreadId::MathThreadId, 1);
#else
        compute.hand(ThreadId::PackThreadId, 1);
        compute.handed(ThreadId::PackThreadId);
#endif
        invalidate_l1_cache();
    }

    // Neighbours: their keys; their places lie 4 kExRoom bytes behind.
    struct KeyRun {
        const uint32_t* keys;
        uint32_t n;

        template <typename To>
        __attribute__((always_inline)) void operator()(To to) const {
            to(*this);
        }
    };

    // How many keys have each digit, then where the next one of each goes. On the
    // stack, which is the CPU's own memory: in L1 a count takes 16 cycles, not 4.
    struct DigitTable {
        alignas(4) uint16_t next[256];

        void clear(uint32_t size) {
            for (uint32_t d = 0; d < size; d += 2) {
                *reinterpret_cast<uint32_t*>(next + d) = 0;
            }
        }

        void begin(uint32_t size) {
            uint32_t sum = 0;
            for (uint32_t d = 0; d < size; ++d) {
                const uint32_t count = next[d];
                next[d] = sum;
                sum += count;
            }
        }
    };

    // A digit: `mask` of key - low from `shift` on.
    struct Digit {
        uint32_t low, shift, mask;

        uint32_t of(uint32_t key) const {
            return (key - low) >> shift & mask;
        }
    };

    // Counts a digit of all stretches; the bits in which the keys differ. `each(f)`
    // calls f with every stretch.
    template <typename Each>
    __attribute__((always_inline)) inline uint32_t count_digit(
        Each each, const Digit digit, DigitTable& table
    ) {
        table.clear(digit.mask + 1);
        uint32_t ones = 0, zeros = 0;
        each([&](const KeyRun& some) __attribute__((always_inline)) {
            const uint32_t* key = some.keys;
            const uint32_t* const end = key + some.n;
            for (; key + 4 <= end; key += 4) {  // loads under way together
                const uint32_t a = key[0], b = key[1], c = key[2], d = key[3];
                ++table.next[digit.of(a)];
                ++table.next[digit.of(b)];
                ++table.next[digit.of(c)];
                ++table.next[digit.of(d)];
                ones |= a | b | c | d;
                zeros |= ~(a & b & c & d);
            }
            for (; key < end; ++key) {
                ++table.next[digit.of(*key)];
                ones |= *key;
                zeros |= ~*key;
            }
        });
        return ones & zeros;
    }

    // All stretches, in their order, to `to` in the order of a digit that `table` has
    // counted; `more`: and counts the digit after it, while it has the keys.
    template <bool more, typename Each>
    __attribute__((always_inline)) inline void deal_digit(
        Each each,
        uint32_t* const to,
        const Digit digit,
        DigitTable& table,
        const Digit after,
        DigitTable& counts
    ) {
        table.begin(digit.mask + 1);
        if (more) {
            counts.clear(after.mask + 1);
        }
        const auto put = [&](uint32_t k, uint32_t p) __attribute__((always_inline)) {
            uint16_t& next = table.next[digit.of(k)];
            const uint32_t at = next;
            next = at + 1;
            if (more) {
                ++counts.next[after.of(k)];
            }
            to[at] = k;
            to[at + kExRoom] = p;
        };
        each([&](const KeyRun& some) __attribute__((always_inline)) {
            const uint32_t* key = some.keys;
            const uint32_t* const end = key + some.n;
            for (; key + 4 <= end; key += 4) {
                const uint32_t a = key[0], b = key[1], c = key[2], d = key[3];
                const uint32_t e = key[kExRoom], f = key[kExRoom + 1];
                const uint32_t g = key[kExRoom + 2], h = key[kExRoom + 3];
                put(a, e);
                put(b, f);
                put(c, g);
                put(d, h);
            }
            for (; key < end; ++key) {
                put(*key, key[kExRoom]);
            }
        });
    }

    // A stretch by `count` digits that the table of the first has counted, to and fro
    // between x and y: where it is then. digit_at(i): the i-th.
    template <typename At>
    __attribute__((always_inline)) inline uint32_t* deal_digits(
        uint32_t* x,
        uint32_t* y,
        uint32_t n,
        uint32_t first,
        uint32_t count,
        At digit_at,
        DigitTable (&tables)[2]
    ) {
        for (uint32_t d = first; d < count; ++d) {
            DigitTable &table = tables[d & 1], &next = tables[~d & 1];
            const Digit digit = digit_at(d);
            if (d + 1 < count) {
                deal_digit<true>(KeyRun{x, n}, y, digit, table, digit_at(d + 1), next);
            } else {
                deal_digit<false>(KeyRun{x, n}, y, digit, table, digit, next);
            }
            uint32_t* const was = x;
            x = y;
            y = was;
        }
        return x;
    }

    // How a key's `bits` are dealt: so many digits of so many bits.
    struct Digits {
        uint32_t count, width;

        explicit Digits(uint32_t bits) :
            count((bits + 7) / 8),
            width(count == 0 ? 0 : (bits + count - 1) / count) {
        }
    };

    // ---- the steps ----

    inline Splitter* own_samples(uint32_t arena, uint32_t way) {
        return (
            reinterpret_cast<Splitter*>(
                uintptr_t(arena + kExPartsAt + way * kExPartsBytes)
            )
        );
    }

    // This CPU's run: sorted where it lies, and its samples.
    __attribute__((noinline)) void sort_run(
        const SortExchange& call, const ExchangeJob& job, uint32_t arena
    ) {
        const uint32_t run = job.rank * kSplitWays + kThisWay;
        const uint32_t at = run_start(job.n, call.team, run);
        const uint32_t n = run_start(job.n, call.team, run + 1) - at;
        const uint32_t skip = (
            at - run_start(job.n, call.team, job.rank * kSplitWays)
        );
        uint32_t* const home = words_at(ex_area(arena, 0)) + skip;
        uint32_t* const other = words_at(ex_area(arena, 1)) + skip;
        const uint32_t bytes = call.type == kU8 ? 1 : call.type == kBf16 ? 2 : 4;
        DigitTable tables[2];
        const KeyRun all{home, n};
        uint32_t differ = count_digit(all, Digit{0, 0, 255}, tables[0]);
        uint32_t shifts[4], count = 0;  // of the digits in which keys differ
        for (uint32_t d = 0; d < bytes; ++d) {
            if ((differ >> 8 * d & 255) != 0) {
                shifts[count++] = 8 * d;
            }
        }
        if (count != 0 && shifts[0] != 0) {
            count_digit(all, Digit{0, shifts[0], 255}, tables[0]);
        }
        const uint32_t* const x = deal_digits(
            home,
            other,
            n,
            0,
            count,
            [&](uint32_t d) { return Digit{0, shifts[d], 255}; },
            tables
        );
        if (x != home) {
            for (uint32_t i = 0; i < n; ++i) {
                home[i] = x[i];
                home[i + kExRoom] = x[i + kExRoom];
            }
        }
        const uint32_t samples = call.samples;
        Splitter* const to = own_samples(arena, kThisWay);
        for (uint32_t i = 0; i < samples; ++i) {
            const uint32_t place = sample_at(run, i, n, samples);
            // of an empty run: behind everything
            to[i] = {n == 0 ? 0xFFFFFFFFu : home[place], uint16_t(run), uint16_t(place)};
        }
        stored(reinterpret_cast<uintptr_t>(to + samples) - 4);
    }

    // Where every range begins in this CPU's run.
    inline void cut_run(
        const SortExchange& call, const ExchangeJob& job, uint32_t arena
    ) {
        const uint32_t run = job.rank * kSplitWays + kThisWay;
        const uint32_t at = run_start(job.n, call.team, run);
        const uint32_t n = run_start(job.n, call.team, run + 1) - at;
        const uint32_t* const keys = (
            words_at(ex_area(arena, 0)) + at -
            run_start(job.n, call.team, job.rank * kSplitWays)
        );
        const auto* const splitters = (
            reinterpret_cast<const Splitter*>(uintptr_t(arena + kExSplittersAt))
        );
        auto* const cuts = (
            reinterpret_cast<uint16_t*>(uintptr_t(arena + kExCutsAt)) + kThisWay
        );
        const uint32_t ranges = call.team * kSplitWays;
        uint32_t low = 0;
        cuts[0] = 0;
        for (uint32_t q = 1; q < ranges; ++q) {
            const Splitter s = splitters[q];
            if (s.run == run) {
                low = s.at;
            } else {
                // equal keys of the runs before the splitter's come before it
                const bool equal = run < s.run;
                const auto before = [&](uint32_t i) {
                    return equal ? keys[i] <= s.key : keys[i] < s.key;
                };
                uint32_t step = 1, high = low;
                while (high < n && before(high)) {
                    low = high + 1;
                    high += step;
                    step *= 2;
                }
                high = least(high, n);
                while (low < high) {
                    const uint32_t middle = (low + high) >> 1;
                    if (before(middle)) {
                        low = middle + 1;
                    } else {
                        high = middle;
                    }
                }
            }
            cuts[4 * q] = low;
        }
        cuts[4 * ranges] = n;
        stored(reinterpret_cast<uintptr_t>(cuts + 4 * ranges));
    }

    // This CPU's range, of what came from all runs in their order.
    __attribute__((noinline)) void end_range(
        km::Compute& compute,
        const SortExchange& call,
        const ExchangeJob& job,
        uint32_t arena
    ) {
        const uint32_t runs = call.team * kSplitWays;
        const uint32_t skew = (job.rank * kSplitWays * 8) & 15;
        const uint32_t* const segments = words_at(arena + kExSegmentsAt);
        // its part of every run that has one, listed; the last with no keys
        auto* const parts = (
            reinterpret_cast<KeyRun*>(
                uintptr_t(arena + kExPartsAt + kThisWay * kExPartsBytes)
            )
        );
        KeyRun* part = parts;
        uint32_t n = 0, before = 0, low = 0xFFFFFFFFu, high = 0;
        uint32_t at_cuts = arena + kExTakenAt + skew;
        for (uint32_t run = 0; run < runs; at_cuts += kExTakenBytes) {
            const auto* const cuts = (
                reinterpret_cast<const uint16_t*>(uintptr_t(at_cuts))
            );
            for (uint32_t t = 0; t < kSplitWays; ++t, ++run) {
                const uint32_t first = cuts[t], from = cuts[4 * kThisWay + t];
                const uint32_t count = cuts[4 * kThisWay + 4 + t] - from;
                before += from - first;
                if (count != 0) {
                    const uint32_t* const keys = words_at(segments[run]) + from - first;
                    const uint32_t a = keys[0], b = keys[count - 1];
                    low = a < low ? a : low;
                    high = b > high ? b : high;
                    *part++ = {keys, count};
                    n += count;
                }
            }
        }
        *part = {nullptr, 0};
        const auto taken = [&](auto f) __attribute__((always_inline)) {
            for (const KeyRun* some = parts; some->n != 0; ++some) {
                f(*some);
            }
        };
        // where the range lies: as its place in the unit modulo 16, for the NoC
        const uint32_t start = job.start + before;
        const uint32_t at = (job.start & 15) + before + kThisWay * kExGap;
        uint32_t* const x = words_at(ex_area(arena, 1)) + at;
        uint32_t* const y = words_at(ex_area(arena, 0)) + at;
        const Digits digits(n == 0 || high == low ? 0 : 32 - __builtin_clz(high - low));
        const auto digit_at = [&](uint32_t d) {
            return Digit{low, d * digits.width, (1u << digits.width) - 1};
        };
        DigitTable tables[2];
        count_digit(taken, digit_at(0), tables[0]);
        if (digits.count > 1) {
            deal_digit<true>(taken, y, digit_at(0), tables[0], digit_at(1), tables[1]);
        } else {
            deal_digit<false>(taken, y, digit_at(0), tables[0], digit_at(0), tables[1]);
        }
        stored(reinterpret_cast<uintptr_t>(y));
        join_ways(compute);  // what came is read: its area is free
        const uint32_t data = reinterpret_cast<uintptr_t>(
            deal_digits(y, x, n, 1, digits.count, digit_at, tables)
        );
        auto* const piece = (
            reinterpret_cast<ExchangePiece*>(uintptr_t(arena + kExPiecesAt)) + kThisWay
        );
        *piece = {data, data + 4 * kExRoom, start, n};
        stored(reinterpret_cast<uintptr_t>(&piece->count));
    }

#if defined(TRISC_PACK)
    // The samples of a core's runs in one order, for the others to take.
    inline void merge_samples(const SortExchange& call, uint32_t arena) {
        const Splitter *from[kSplitWays], *end[kSplitWays];
        for (uint32_t t = 0; t < kSplitWays; ++t) {
            from[t] = own_samples(arena, t);
            end[t] = from[t] + call.samples;
        }
        auto* to = reinterpret_cast<Splitter*>(uintptr_t(arena + kExSamplesAt));
        for (uint32_t n = kSplitWays * call.samples; n != 0; --n) {
            uint32_t best = kSplitWays;
            for (uint32_t t = 0; t < kSplitWays; ++t) {
                if (
                    from[t] != end[t] &&
                    (best == kSplitWays || from[t]->key < from[best]->key)
                ) {
                    best = t;
                }
            }
            *to++ = *from[best]++;
        }
        stored(reinterpret_cast<uintptr_t>(to) - 4);
    }

    // `n` values of 32 bits as `type`, closer together: at `to`, which is no more than
    // 15 bytes behind them.
    inline void narrow_items(
        const uint32_t* from, uint32_t to, uint32_t n, uint8_t type
    ) {
        while (n != 0) {
            const size_t vl = __riscv_vsetvl_e32m4(n);
            const Lanes x = __riscv_vle32_v_u32m4(from, vl);
            const auto half = (
                __riscv_vnsrl_wx_u16m2(x, type == kBf16 ? 16 : 0, vl)
            );
            if (type == kBf16) {
                __riscv_vse16_v_u16m2(
                    reinterpret_cast<uint16_t*>(uintptr_t(to)), half, vl
                );
                to += 2 * vl;
            } else {
                __riscv_vse8_v_u8m1(
                    reinterpret_cast<uint8_t*>(uintptr_t(to)),
                    __riscv_vnsrl_wx_u8m1(half, 0, vl),
                    vl
                );
                to += vl;
            }
            from += vl;
            n -= vl;
        }
    }

    // The ranges' keys as values.
    inline void end_values(const SortExchange& call, uint32_t arena) {
        auto* piece = reinterpret_cast<ExchangePiece*>(uintptr_t(arena + kExPiecesAt));
        const uint32_t shift = item_shift(call.type);
        for (uint32_t t = 0; t < kSplitWays; ++t, ++piece) {
            if (piece->count == 0) {
                continue;
            }
            uint32_t* const keys = words_at(piece->data);
            to_values(keys, piece->count, call.type, call.descending);
            if (shift != 2) {
                const uint32_t to = (
                    piece->data + (((piece->start << shift) - piece->data) & 15)
                );
                narrow_items(keys, to, piece->count, call.type);
                piece->data = to;
            }
            stored(piece->data + ((piece->count - 1) << shift));
        }
        stored(reinterpret_cast<uintptr_t>(&piece[-1].count));
    }
#endif

    // The k-th of `n` keys once they are in order, where those from `from` on are behind
    // all others: then it lies in its place, with none larger before it.
    inline uint32_t nth_key(uint32_t* keys, uint32_t from, uint32_t n, uint32_t k) {
        uint32_t low = from, high = n - 1;
        while (low < high) {
            const uint32_t pivot = keys[(low + high) >> 1];
            int32_t i = low, j = high;
            while (i <= j) {
                while (keys[i] < pivot) {
                    ++i;
                }
                while (keys[j] > pivot) {
                    --j;
                }
                if (i <= j) {
                    const uint32_t was = keys[i];
                    keys[i++] = keys[j];
                    keys[j--] = was;
                }
            }
            // none before i is larger than the pivot, none behind j is less
            if (int32_t(k) <= j) {
                high = j;
            } else if (int32_t(k) >= i) {
                low = i;
            } else {
                break;
            }
        }
        return keys[k];
    }

    // Picks the sample with exactly k before it by (key, run, place), out of every
    // core's, each core's being in order. Of what is left a few say between which two
    // keys it lies, nearly always, and halving finds these in every core's samples: a
    // fifth is left. Where many are equal the keys between the two are halved instead.
    class Picker {
    public:
        Picker(const Splitter* all, uint32_t cores, uint32_t each, uint32_t* room) :
            all_(all), cores_(cores), each_(each), inside_(room) {
            for (uint32_t c = 0; c < cores; ++c) {
                inside_[c] = each << 16;
            }
        }

        __attribute__((noinline)) Splitter pick(uint32_t k) {
            uint32_t keys[kFew];  // on the stack, in the CPU's own memory
            uint32_t low = 0, high = 0xFFFFFFFFu, left = cores_ * each_;
            bool halve = false;
            while (left > kFew && low != high) {
                uint32_t a = low + ((high - low) >> 1), b = a;
                if (!halve) {
                    take_few(keys, left);
                    const uint32_t about = k * kFew / left;
                    a = about > kBeside ? about - kBeside : 0;
                    b = least(about + kBeside, kFew - 1);
                    const uint32_t at = a;
                    a = nth_key(keys, 0, kFew, at);
                    b = nth_key(keys, at, kFew, b);
                }
                const uint32_t was = left;
                // below a; from a to b; above b
                uint32_t less = 0, among = 0;
                for (uint32_t c = 0; c < cores_; ++c) {
                    const uint32_t from = inside_[c] & 0xFFFF, to = inside_[c] >> 16;
                    const Splitter* const own = all_ + c * each_;
                    const uint32_t x = before(own, from, to, a, false);
                    const uint32_t y = before(own, x, to, b, true);
                    cuts_()[c] = x | y << 16;
                    less += x - from;
                    among += y - x;
                }
                const uint32_t part = k < less ? 0 : k < less + among ? 1 : 2;
                for (uint32_t c = 0; c < cores_; ++c) {
                    const uint32_t from = inside_[c] & 0xFFFF, to = inside_[c] >> 16;
                    const uint32_t x = cuts_()[c] & 0xFFFF, y = cuts_()[c] >> 16;
                    inside_[c] = (
                        part == 0 ? from | x << 16 : part == 1 ? x | y << 16 : y | to << 16
                    );
                }
                if (part == 0) {
                    high = a - 1;
                    left = less;
                } else if (part == 1) {
                    low = a;
                    high = b;
                    k -= less;
                    left = among;
                } else {
                    low = b + 1;
                    k -= less + among;
                    left -= less + among;
                }
                halve = left > was - was / 4;
            }
            if (low != high) {
                uint32_t n = 0;
                each_left([&](const Splitter* from, uint32_t count) {
                    for (uint32_t i = 0; i < count; ++i) {
                        keys[n++] = from[i].key;
                    }
                    return false;
                });
                low = nth_key(keys, 0, n, k);
                each_left([&](const Splitter* from, uint32_t count) {
                    for (uint32_t i = 0; i < count && from[i].key < low; ++i) {
                        --k;
                    }
                    return false;
                });
            }
            // the k-th of those that are equal, which lie in the order of the runs
            Splitter found{};
            each_left([&](const Splitter* from, uint32_t count) {
                for (; count != 0 && from->key < low; --count) {
                    ++from;
                }
                if (count != 0 && k < count && from[k].key == low) {
                    found = from[k];
                    return true;
                }
                while (count != 0 && from->key == low) {
                    ++from;
                    --count;
                    --k;
                }
                return false;
            });
            return found;
        }

    private:
        static constexpr uint32_t kFew = 256, kBeside = 24;

        uint32_t* cuts_() const {
            return inside_ + kMostTeam;
        }

        // f(samples, how many) for what is left of each core's, until it says so.
        template <typename F>
        void each_left(F f) const {
            for (uint32_t c = 0; c < cores_; ++c) {
                const uint32_t from = inside_[c] & 0xFFFF, to = inside_[c] >> 16;
                if (from != to && f(all_ + c * each_ + from, to - from)) {
                    return;
                }
            }
        }

        // The keys of kFew of the `left`, at even steps.
        void take_few(uint32_t* keys, uint32_t left) const {
            const uint32_t step = (left << 8) / kFew;  // of 256
            uint32_t at = step >> 1, seen = 0, n = 0;
            each_left([&](const Splitter* from, uint32_t count) {
                while (n < kFew && (at >> 8) - seen < count) {
                    keys[n++] = from[(at >> 8) - seen].key;
                    at += step;
                }
                seen += count;
                return n == kFew;
            });
        }

        // The first from `low` to `high` whose key is not less than `key`, or `equal`.
        static uint32_t before(
            const Splitter* own, uint32_t low, uint32_t high, uint32_t key, bool equal
        ) {
            while (low < high) {
                const uint32_t middle = (low + high) >> 1;
                const uint32_t x = own[middle].key;
                if (x < key || (equal && x == key)) {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            return low;
        }

        const Splitter* const all_;
        const uint32_t cores_, each_;
        uint32_t* const inside_;  // of each core's: from | to << 16
    };

    // The first element of this CPU's range.
    inline void pick_splitter(
        const SortExchange& call, const ExchangeJob& job, uint32_t arena
    ) {
        const uint32_t range = job.rank * kSplitWays + kThisWay;
        Picker picker(
            reinterpret_cast<const Splitter*>(uintptr_t(ex_area(arena, 1))),
            call.team,
            kSplitWays * call.samples,
            words_at(arena + kExPartsAt + kThisWay * kExPartsBytes)
        );
        auto* const to = (
            reinterpret_cast<Splitter*>(uintptr_t(arena + kExSplittersAt)) + range
        );
        *to = picker.pick(range * call.samples);
        stored(reinterpret_cast<uintptr_t>(to) + 4);
    }

    inline bool exchange_step(
        km::Compute& compute,
        const SortExchange& call,
        uint32_t arena,
        [[maybe_unused]] uint32_t drained,
        [[maybe_unused]] uint32_t done
    ) {
        const ExchangeJob job = (
            *reinterpret_cast<const ExchangeJob*>(uintptr_t(arena + kExJobAt))
        );
        if (job.step == kSortRuns) {
#if defined(TRISC_PACK)
            const uint32_t at = run_start(job.n, call.team, job.rank * kSplitWays);
            const uint32_t n = (
                run_start(job.n, call.team, (job.rank + 1) * kSplitWays) - at
            );
            uint32_t* const keys = words_at(ex_area(arena, 0));
            to_keys(job.from, keys, n, call.type, call.descending);
            count_up(keys + kExRoom, job.place + at, n);
            stored(reinterpret_cast<uintptr_t>(keys + kExRoom + n));
#endif
            join_ways(compute);
            sort_run(call, job, arena);
            join_ways(compute);
            PACK((merge_samples(call, arena)));
        } else if (job.step == kPickSplitters) {
            pick_splitter(call, job, arena);
        } else if (job.step == kCutRuns) {
            cut_run(call, job, arena);
        } else {
            end_range(compute, call, job, arena);
        }
        join_ways(compute);
#if defined(TRISC_PACK)
        if (job.step == kEndRanges) {
            if (call.last) {
                end_values(call, arena);
            }
            if (!give(compute, done, job.page + 1)) {
                return false;
            }
        }
        return give(compute, drained, 1);
#else
        return true;
#endif
    }

    inline void sort_exchange(
        km::Compute& compute, uint32_t work, uint32_t drained, uint32_t done
    ) {
        uint32_t arena = 0, at = 0;
        if (!take(compute, work, arena)) {
            return;
        }
        while (take(compute, work, at) && at != kEnd) {
            invalidate_l1_cache();
            const SortExchange& call = *reinterpret_cast<const SortExchange*>(arena);
            if (!exchange_step(compute, call, arena, drained, done)) {
                return;
            }
        }
        PACK((give(compute, done, kEnd)));
    }

}  // namespace nn

#endif
