// Mover A's part of a scatter, the sender: blocks of the index made into entries sorted
// by the core that owns their group, or summed into pages where they crowd a few.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "../common/walk.hpp"
#include "scatter.h"

#if !defined(COMPILE_FOR_TRISC)

namespace nn {

    // A DRAM array read forward, a few of its pages in L1.
    template <typename Core>
    class Stream {
    public:
        Stream(
            Core& core,
            uint32_t bank,
            uint32_t l1,
            uint32_t window,
            uint32_t item,
            uint32_t elements
        ) :
            core_(core),
            bank_(bank),
            l1_(l1),
            window_(window),
            item_(item),
            pages_((elements + kPageItems - 1) >> kPageShift) {
        }

        // Where element `j` lies in L1; false: gave up.
        bool at(uint32_t j, uint32_t& address) {
            if (j - first_ >= held_ && !load(j)) {
                return false;
            }
            address = l1_ + ((j - first_) << item_);
            return true;
        }

        // Elements from `j` on that lie in the window, `j` among them.
        uint32_t left(uint32_t j) const {
            return held_ - (j - first_);
        }

    private:
        __attribute__((noinline)) bool load(uint32_t j) {
            const uint32_t page = j >> kPageShift, bytes = kPageItems << item_;
            const uint32_t count = least(pages_ - page, window_);
            for (uint32_t i = 0; i < count; ++i) {
                noc_async_read(
                    page_noc(bank_, page + i, bytes, 0), l1_ + i * bytes, bytes
                );
            }
            if (!core_.flushed(km::kFlushReads, km::kStReader)) {
                return false;
            }
            invalidate_l1_cache();
            first_ = page << kPageShift;
            held_ = count << kPageShift;
            return true;
        }

        Core& core_;
        const uint32_t bank_, l1_, window_, item_, pages_;
        uint32_t first_ = 0, held_ = 0;
    };

    // Source elements an update has where the sender reads them.
    inline uint32_t source_runs(const Scatter& call) {
        return call.place == kAtElement ? call.run : 1;
    }

    template <typename Core>
    class ScatterSender {
    public:
        ScatterSender(
            Core& core,
            const Scatter& call,
            uint32_t sequence,
            uint32_t first_core,
            uint32_t arena,
            uint32_t mail,
            uint32_t ready,
            uint32_t drained,
            uint32_t rank,
            uint64_t outside
        ) :
            core_(core),
            call_(call),
            sequence_(sequence),
            first_core_(first_core),
            arena_(arena),
            mail_(mail),
            ready_(ready),
            drained_(drained),
            rank_(rank),
            outside_(outside),
            magic_(call.owners > 1 ? uint32_t(0xFFFFFFFFu / call.owners) + 1 : 0),
            index_(
                core,
                call.index,
                arena + call.at_read,
                call.window,
                2,
                call.index_first + (call.shared ? call.per : call.lines * call.per)
            ),
            source_(
                core,
                call.source,
                arena + call.at_read + call.window * 4096,
                call.window,
                item_shift(call.type),
                call.source_first +
                    (call.constant ? 1 : call.lines * call.per * source_runs(call))
            ) {
            const uint32_t made = call.block * call.pieces;
            keys_ = (
                arena + call.at_read +
                call.window * 4096 * (is_element(call.place) ? 2 : 1)
            );
            values_ = keys_ + made * 4;
            whose_ = values_ + made * 4;
            notices_ = (whose_ + made + 15) & ~15u;  // a write's ends agree modulo 16
        }

        bool run() {
            uint32_t made = 0;
            for (
                uint32_t b = rank_; rank_ < call_.senders && b < call_.blocks;
                b += call_.senders, ++made
            ) {
                const uint32_t held = made % kBlocksHeld;
                if (
                    made >= kBlocksHeld &&
                    !wait_taken(held, b - kBlocksHeld * call_.senders)
                ) {
                    return false;
                }
                if (!make(b, held)) {
                    return false;
                }
            }
            // the core keeps its blocks until every owner has taken them
            for (
                uint32_t m = made > kBlocksHeld ? made - kBlocksHeld : 0; m < made; ++m
            ) {
                if (!wait_taken(m % kBlocksHeld, rank_ + m * call_.senders)) {
                    return false;
                }
            }
            return give(core_, ready_, kEnd);
        }

    private:
        // ---- a block ----

        __attribute__((noinline)) bool make(uint32_t b, uint32_t held) {
            const uint32_t first = b * call_.block;
            const uint32_t n = least(call_.units - first, call_.block);
            count_ = 0;
            low_ = 0xFFFFFFFFu;
            high_ = 0;
            if (!collect(first, n)) {
                return false;
            }
            const bool element = is_element(call_.place);
            const uint32_t span = count_ == 0 ? 0 : high_ - low_ + 1;
            // a put's last and a product's inf and 0 keep the index's order: not summed
            if (
                element && call_.op != kProduct && call_.op != kPut && span != 0 &&
                span <= kMostSpan && count_ >= kSumsAPage * span
            ) {
                return combine(b, held, span);
            }
            return sort(b, held);
        }

        // keys_, values_ and whose_ of the units from `first` on: global group << 10 |
        // place, the entry's word, its owner; counts_ how many an owner has.
        __attribute__((noinline)) bool collect(uint32_t first, uint32_t n) {
            for (uint32_t o = 0; o < call_.owners; ++o) {
                counts_[o] = 0;
                hot_of_[o] = 0;
            }
            const bool element = is_element(call_.place);
            return (
                element && call_.parts == 1
                    ? collect_elements(first, n)
                    : collect_runs(first, n)
            );
        }

        // An element's units, in stretches that lie in one line and in the windows.
        __attribute__((noinline)) bool collect_elements(uint32_t u, uint32_t n) {
            uint32_t l = u / call_.per, i = u - l * call_.per;
            const uint32_t item = item_shift(call_.type);
            const uint32_t matrix_pages = call_.wide * ((call_.height + 31) / 32);
            while (n != 0) {
                const uint32_t at_index = call_.index_first + (call_.shared ? i : u);
                const uint32_t at_source = (
                    call_.source_first + (call_.constant ? 0 : u)
                );
                uint32_t index = 0, source = 0;
                if (!index_.at(at_index, index) || !source_.at(at_source, source)) {
                    return false;
                }
                uint32_t run = least(n, call_.per - i);
                run = least(run, index_.left(at_index));
                run = call_.constant ? run : least(run, source_.left(at_source));
                Stretch stretch{index, source, call_.constant ? 0 : 1u << item, run};
                if (call_.place == kAtElement) {
                    stretch.base = l * call_.size;
                } else if (call_.place == kAtPlace) {
                    const PlaceSteps& steps = call_.steps;
                    stretch.base = steps.first(l, i, call_.wide, call_.height);
                    // one element after the dim: all entries of the line at one place
                    stretch.row = steps.after != 1;
                    stretch.count = (steps.after == 1 ? run : least(run, steps.run(i)));
                    run = stretch.count;
                } else {
                    const uint32_t matrix = l / call_.height;
                    const uint32_t row = l - matrix * call_.height;
                    stretch.base = matrix * matrix_pages + (row >> 5) * call_.wide;
                    stretch.row = (row & 16) << 5 | (row & 15) << 4;
                }
                if (call_.place == kAtElement) {
                    take_stretch<kAtElement>(item, stretch);
                } else if (call_.place == kAtPlace) {
                    take_stretch<kAtPlace>(item, stretch);
                } else {
                    take_stretch<kAtColumn>(item, stretch);
                }
                u += run;
                i += run;
                n -= run;
                if (i == call_.per) {
                    i = 0;
                    ++l;
                }
            }
            return true;
        }

        // Updates side by side in the index and the source.
        struct Stretch {
            uint32_t index, source, step, count;  // L1 addresses; the source's step
            // the place of x = 0; of a column, its row's; kAtPlace: the next one's step
            uint32_t base = 0, row = 0;
        };

        template <uint8_t place>
        void take_stretch(uint32_t item, const Stretch& stretch) {
            item == 2       ? take_elements<2, place>(stretch)
                : item == 1 ? take_elements<1, place>(stretch)
                            : take_elements<0, place>(stretch);
        }

        template <uint32_t item, uint8_t kind>
        __attribute__((noinline)) void take_elements(const Stretch& stretch) {
            const uint32_t* index = (
                reinterpret_cast<const uint32_t*>(uintptr_t(stretch.index))
            );
            uint32_t source = stretch.source;
            const uint32_t step = stretch.step, row = stretch.row;
            uint32_t base = stretch.base;
            const PlaceSteps steps = call_.steps;
            const uint32_t size = call_.size, first = call_.first_group;
            const uint32_t groups = call_.groups, owners = call_.owners;
            const uint32_t magic = magic_;
            uint32_t* keys = reinterpret_cast<uint32_t*>(uintptr_t(keys_));
            uint32_t* values = reinterpret_cast<uint32_t*>(uintptr_t(values_));
            uint8_t* whose = reinterpret_cast<uint8_t*>(uintptr_t(whose_));
            uint32_t count = count_, low = low_, high = high_;
            const auto one = [&](uint32_t x) __attribute__((always_inline)) {
                const uint32_t at = source, here = base;
                source += step;
                base += kind == kAtPlace ? row : 0;
                if (x >= size) {
                    outside(x);
                    return;
                }
                uint32_t page, place;
                if (kind == kAtColumn) {
                    page = here + (x >> 5);
                    place = row + ((x & 16) << 4) + (x & 15);
                } else if (kind == kAtPlace) {
                    const uint32_t spot = here + steps.along(x);
                    page = spot >> kPageShift;
                    place = spot & (kPageItems - 1);
                } else {
                    page = (here + x) >> kPageShift;
                    place = (here + x) & (kPageItems - 1);
                }
                const uint32_t g = page - first;
                if (g >= groups) {
                    return;
                }
                values[count] = (
                    item == 2
                        ? *reinterpret_cast<const uint32_t*>(uintptr_t(at))
                        : item == 1
                            ? uint32_t(
                                *reinterpret_cast<const uint16_t*>(uintptr_t(at))
                            )
                                << 16
                            : uint32_t(*reinterpret_cast<const uint8_t*>(uintptr_t(at)))
                );
                const uint32_t number = (
                    owners == 1 ? g : uint32_t((uint64_t(g) * magic) >> 32)
                );
                const uint32_t owner = g - number * owners;
                keys[count] = g << kPageShift | place;
                whose[count] = owner;
                ++counts_[owner];
                ++count;
                low = g < low ? g : low;
                high = g > high ? g : high;
            };
            uint32_t k = 0;
            for (; k + 4 <= stretch.count; k += 4) {
                // four loads under way together hide their latency
                const uint32_t a = index[k], b = index[k + 1];
                const uint32_t c = index[k + 2], d = index[k + 3];
                one(a);
                one(b);
                one(c);
                one(d);
            }
            for (; k < stretch.count; ++k) {
                one(index[k]);
            }
            count_ = count;
            low_ = low;
            high_ = high;
        }

        // An index outside its dim is told once, and its update is left out.
        __attribute__((noinline)) void outside(uint32_t x) {
            if (outside_ != 0) {
                tell_outside(outside_, arena_, x, call_.size);
                outside_ = 0;
            }
        }

        __attribute__((noinline)) bool collect_runs(uint32_t first, uint32_t n) {
            uint32_t u = first / call_.parts, part = first - u * call_.parts;
            uint32_t l = u / call_.per, i = u - l * call_.per;
            const uint32_t tile_rows = (call_.height + 31) / 32;
            for (; n != 0; --n) {
                uint32_t at = 0;
                if (!index_.at(call_.index_first + (call_.shared ? i : u), at)) {
                    return false;
                }
                const uint32_t x = *l1_words(at);
                if (x >= call_.size) {
                    outside(x);
                } else if (call_.place == kAtElement) {  // one of a short run
                    const uint32_t pos = (l * call_.size + x) * call_.run + part;
                    if (!element_of(
                        u * call_.run + part,
                        pos >> kPageShift,
                        pos & (kPageItems - 1)
                    )) {
                        return false;
                    }
                } else if (call_.place == kAtRow) {
                    // those of its sections that are in the block
                    const uint32_t group = (l * tile_rows + (x >> 5)) * call_.parts;
                    uint32_t from = (
                        call_.source_first + u * call_.run + part * call_.piece
                    );
                    add(group + part, x & 31, from);
                    for (; part + 1 != call_.parts && n != 1; --n) {
                        from += call_.piece;
                        add(group + ++part, x & 31, from);
                    }
                } else {
                    const uint32_t done = part * kPageItems;
                    const uint32_t length = least(kPageItems, call_.run - done);
                    const uint32_t pos = (l * call_.size + x) * call_.run + done;
                    const uint32_t off = pos & (kPageItems - 1);
                    const uint32_t from = call_.source_first + u * call_.run + done;
                    add(pos >> kPageShift, off, from);
                    if (off + length > kPageItems) {
                        add((pos >> kPageShift) + 1, 0, from + kPageItems - off);
                    }
                }
                if (++part == call_.parts) {
                    part = 0;
                    ++u;
                    if (++i == call_.per) {
                        i = 0;
                        ++l;
                    }
                }
            }
            return true;
        }

        // An update of one element, its value the source's element `j` in 32 bits.
        bool element_of(uint32_t j, uint32_t group, uint32_t place) {
            const uint32_t item = item_shift(call_.type);
            uint32_t at = 0;
            if (!source_.at(call_.source_first + j, at)) {
                return false;
            }
            add(
                group,
                place,
                item == 2
                    ? *l1_words(at)
                    : item == 1
                        ? uint32_t(*reinterpret_cast<volatile uint16_t*>(at)) << 16
                        : uint32_t(*reinterpret_cast<volatile uint8_t*>(at))
            );
            return true;
        }

        void add(uint32_t group, uint32_t place, uint32_t word) {
            const uint32_t g = group - call_.first_group;
            if (g < call_.groups) {
                l1_words(keys_)[count_] = g << kPageShift | place;
                l1_words(values_)[count_] = word;
                const uint32_t owner = g - number_of(g) * call_.owners;
                reinterpret_cast<uint8_t*>(uintptr_t(whose_))[count_] = owner;
                ++counts_[owner];
                ++count_;
                low_ = g < low_ ? g : low_;
                high_ = g > high_ ? g : high_;
            }
        }

        // g / owners: a group's number with its owner.
        __attribute__((always_inline)) uint32_t number_of(uint32_t g) const {
            return call_.owners == 1 ? g : uint32_t((uint64_t(g) * magic_) >> 32);
        }

        uint32_t outbox(uint32_t held) const {
            return arena_ + call_.at_outbox + held * call_.outbox_bytes;
        }

        // The entries, counted by owner and placed; each owner's begin on 16 bytes.
        // ---- rows that many of a block's units reach ----

        struct Seen {
            uint32_t key, count;  // count: kSummed | the sum's place, once chosen
        };

        // Where `key` is in the table, or the free place it takes; kHotTable: none.
        uint32_t seen_at(const Seen* table, uint32_t key) const {
            uint32_t at = (key * 0x9E3779B1u) >> 24;
            for (uint32_t tried = 0; tried < 4; ++tried, ++at) {
                const Seen& one = table[at % kHotTable];
                if (one.count == 0 || one.key == key) {
                    return at % kHotTable;
                }
            }
            return kHotTable;
        }

        // The elements of a unit of the group of `key`.
        uint32_t length_of(uint32_t key) const {
            if (call_.place != kAtRow) {
                return call_.run < kPageItems ? call_.run : kPageItems;
            }
            const uint32_t group = call_.first_group + (key >> kPageShift);
            const uint32_t left = call_.run - group % call_.parts * call_.piece;
            return left < call_.piece ? left : call_.piece;
        }

        // Their units are summed here: each such row goes on as one entry, its sum
        // behind the block's entries.
        __attribute__((noinline)) bool sum_hot(uint32_t held) {
            Seen* table = reinterpret_cast<Seen*>(uintptr_t(arena_ + call_.at_hot));
            for (uint32_t j = 0; j < kHotTable; ++j) {
                table[j] = {0, 0};
            }
            uint32_t* keys = reinterpret_cast<uint32_t*>(uintptr_t(keys_));
            uint32_t* values = reinterpret_cast<uint32_t*>(uintptr_t(values_));
            uint8_t* whose = reinterpret_cast<uint8_t*>(uintptr_t(whose_));
            invalidate_l1_cache();
            for (uint32_t k = 0; k < count_; ++k) {
                const uint32_t at = seen_at(table, keys[k]);
                if (at != kHotTable) {
                    table[at] = {keys[k], table[at].count + 1};
                }
            }
            // the rows with the most units
            uint32_t chosen[kMostHot];
            uint32_t n = 0;
            for (uint32_t j = 0; j < kHotTable; ++j) {
                if (table[j].count < kHotCount) {
                    continue;
                }
                uint32_t i = n;
                for (; i != 0 && table[chosen[i - 1]].count < table[j].count; --i) {
                    if (i < call_.hot) {
                        chosen[i] = chosen[i - 1];
                    }
                }
                if (i < call_.hot) {
                    chosen[i] = j;
                    n += n < call_.hot;
                }
            }
            if (n == 0) {
                return true;
            }
            // no more of an owner than it has places for
            uint32_t m = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t g = table[chosen[i]].key >> kPageShift;
                uint8_t& sums = hot_of_[g - number_of(g) * call_.owners];
                if (sums < call_.partials) {
                    ++sums;
                    chosen[m] = chosen[i];
                    table[chosen[m]].count = kSummed | m;
                    ++m;
                }
            }
            n = m;

            // two jobs and two halves of the stage: pack adds one while the other is
            // read
            RowSumJob* const jobs = (
                reinterpret_cast<RowSumJob*>(
                    uintptr_t(arena_ + call_.at_hot + kHotTableBytes)
                )
            );
            const uint32_t stage = arena_ + call_.at_hot + kHotTableBytes + kJobBytes;
            const uint32_t item = item_shift(call_.type), bytes = kPageItems << item;
            const uint32_t longest = call_.run < call_.piece ? call_.run : call_.piece;
            const uint32_t row_bytes = ((longest << item) + 127) & ~63u;
            const uint32_t most = least(kRowsAtOnce, kStageBytes / 2 / row_bytes);
            uint32_t side = 0, fresh = n;
            const auto add_staged = [&](uint32_t count) {
                jobs[side].rows = 1;
                jobs[side].count = count;
                jobs[side].fresh = fresh;
                jobs[side].sums = outbox(held) + call_.sums_at;
                jobs[side].stride = call_.partial_bytes;
                jobs[side].wide = 0;
                const bool first = fresh != 0;
                fresh = 0;
                side ^= 1;
                return run_pack(&jobs[side ^ 1], first);
            };
            uint32_t kept = 0, staged = 0;
            for (uint32_t k = 0; k < count_; ++k) {
                const uint32_t key = keys[k], at = seen_at(table, key);
                if (at == kHotTable || !(table[at].count & kSummed)) {
                    keys[kept] = key;
                    values[kept] = values[k];
                    whose[kept] = whose[k];
                    ++kept;
                    continue;
                }
                --counts_[whose[k]];
                uint32_t from = values[k];
                const uint32_t length = length_of(key), skew = (from << item) & 63;
                uint32_t to = (
                    stage + side * (kStageBytes / 2) + staged * row_bytes + skew
                );
                jobs[side].row[staged] = {to, table[at].count & ~kSummed, length};
                for (uint32_t left = length; left != 0;) {
                    const uint32_t in = from & (kPageItems - 1);
                    const uint32_t part = least(left, kPageItems - in);
                    noc_async_read(
                        page_noc(call_.source, from >> kPageShift, bytes, in << item),
                        to,
                        part << item
                    );
                    to += part << item;
                    from += part;
                    left -= part;
                }
                if (++staged == most) {
                    if (!add_staged(staged)) {
                        return false;
                    }
                    staged = 0;
                }
            }
            uint32_t word = 0;
            if ((staged != 0 && !add_staged(staged)) || !take(core_, drained_, word)) {
                return false;
            }
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t key = table[chosen[i]].key, g = key >> kPageShift;
                const uint32_t owner = g - number_of(g) * call_.owners;
                keys[kept] = key | kSummed;
                values[kept] = call_.sums_at + i * call_.partial_bytes;
                whose[kept] = owner;
                ++counts_[owner];
                ++kept;
            }
            count_ = kept;
            return true;
        }

        // The staged rows go to pack, once it is done with the job before.
        bool run_pack(RowSumJob* job, bool first) {
            uint32_t word = 0;
            if (
                !core_.flushed(km::kFlushReads, km::kStReader) ||
                (!first && !take(core_, drained_, word))
            ) {
                return false;
            }
            invalidate_l1_cache();
            return (
                give(
                    core_,
                    ready_,
                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(job)) | kSumJob
                )
            );
        }

        static constexpr uint32_t kHotTableBytes = kHotTable * sizeof(Seen);
        static constexpr uint32_t kJobBytes = (2 * sizeof(RowSumJob) + 63) / 64 * 64;

        __attribute__((noinline)) bool sort(uint32_t b, uint32_t held) {
            if (call_.hot && count_ >= kHotCount && !sum_hot(held)) {
                return false;
            }
            const uint32_t owners = call_.owners;
            Notice* notice = reinterpret_cast<Notice*>(notices_);
            uint32_t start = 0;
            for (uint32_t o = 0; o < owners; ++o) {
                const uint32_t mine = counts_[o];
                notice[o] = {sequence_, b + 1, start, mine | hot_of_[o] << 20u};
                counts_[o] = start;
                start = (start + mine + 1) & ~1u;
            }
            const uint32_t* keys = reinterpret_cast<const uint32_t*>(uintptr_t(keys_));
            const uint32_t* values = (
                reinterpret_cast<const uint32_t*>(uintptr_t(values_))
            );
            const uint8_t* whose = reinterpret_cast<const uint8_t*>(uintptr_t(whose_));
            uint32_t* out = reinterpret_cast<uint32_t*>(uintptr_t(outbox(held)));
            invalidate_l1_cache();
            const auto place = [&](
                uint32_t key, uint32_t value, uint32_t owner
            ) __attribute__((always_inline)) {
                const uint32_t at = counts_[owner]++;
                const uint32_t g = (key & ~kSummed) >> kPageShift;
                out[at * 2] = (
                    number_of(g) << kPageShift | (key & (kSummed | (kPageItems - 1)))
                );
                out[at * 2 + 1] = value;
            };
            uint32_t k = 0;
            for (; k + 4 <= count_; k += 4) {
                // the loads under way together hide their latency
                const uint32_t ka = keys[k], kb = keys[k + 1];
                const uint32_t kc = keys[k + 2], kd = keys[k + 3];
                const uint32_t va = values[k], vb = values[k + 1];
                const uint32_t vc = values[k + 2], vd = values[k + 3];
                const uint32_t oa = whose[k], ob = whose[k + 1];
                const uint32_t oc = whose[k + 2], od = whose[k + 3];
                place(ka, va, oa);
                place(kb, vb, ob);
                place(kc, vc, oc);
                place(kd, vd, od);
            }
            for (; k < count_; ++k) {
                place(keys[k], values[k], whose[k]);
            }
            return tell(held);
        }

        __attribute__((noinline)) bool combine(
            uint32_t b, uint32_t held, uint32_t span
        ) {
            *reinterpret_cast<CombineJob*>(arena_ + kCombineAt) = {
                0, keys_, values_, count_, low_, span, outbox(held), 0
            };
            invalidate_l1_cache();
            uint32_t word = 0;
            if (
                !give(core_, ready_, (arena_ + kCombineAt) | kSumJob) ||
                !take(core_, drained_, word)
            ) {
                return false;
            }
            Notice* notice = reinterpret_cast<Notice*>(notices_);
            for (uint32_t o = 0; o < call_.owners; ++o) {
                notice[o] = {sequence_, b + 1, low_, kSummed | span};
            }
            return tell(held);
        }

        __attribute__((noinline)) bool tell(uint32_t held) {
            invalidate_l1_cache();  // the block is in L1 before the notices go
            const uint32_t to = mail_ + (held * kMostCores + rank_) * sizeof(Notice);
            for (uint32_t o = 0; o < call_.owners; ++o) {
                noc_async_write(
                    notices_ + o * sizeof(Notice),
                    core_.core_noc(first_core_ + o, to),
                    sizeof(Notice)
                );
            }
            return core_.flushed(km::kFlushSent, km::kStReader);
        }

        // Every owner has taken block `b`, which lies in place `held`.
        __attribute__((noinline)) bool wait_taken(uint32_t held, uint32_t b) {
            const uint32_t at = mail_ + kTakenAt + held * kMostCores * sizeof(Notice);
            uint32_t o = 0;
            return core_.wait([&] {
                invalidate_l1_cache();
                while (o < call_.owners) {
                    volatile tt_l1_ptr uint32_t* word = (
                        l1_words(at + o * sizeof(Notice))
                    );
                    if (word[0] != sequence_ || word[1] != b + 1) {
                        return false;
                    }
                    ++o;
                }
                return true;
            });
        }

        Core& core_;
        const Scatter& call_;
        const uint32_t sequence_, first_core_, arena_, mail_, ready_, drained_, rank_;
        uint64_t outside_;  // where an index outside is told; 0: it is
        const uint32_t magic_;
        Stream<Core> index_, source_;
        uint32_t keys_ = 0, values_ = 0, whose_ = 0, notices_ = 0;
        uint16_t counts_[kMostCores];  // of a block's entries, by owner
        uint8_t hot_of_[kMostCores];   // and of the sums among them
        uint32_t count_ = 0, low_ = 0, high_ = 0;
    };

    template <typename Core>
    __attribute__((noinline)) bool send_scatter(
        Core& core,
        const km::Block& block,
        uint32_t sequence,
        uint32_t first_core,
        uint32_t arena,
        uint32_t mail,
        uint32_t ready,
        uint32_t drained,
        uint32_t rank,
        uint64_t outside
    ) {
        if (block.bytes != sizeof(Scatter)) {
            return false;
        }
        invalidate_l1_cache();
        const Scatter& call = (
            *reinterpret_cast<const Scatter*>(reinterpret_cast<uintptr_t>(block.words))
        );
        ScatterSender<Core> sender(
            core, call, sequence, first_core, arena, mail, ready, drained, rank, outside
        );
        return sender.run();
    }

}  // namespace nn

#endif
