// The movers' parts of a lookup: mover A brings the index and the source's parts, mover
// B writes the pages pack has made.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "lookup.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    inline Lookup lookup_of(const km::Block& block) {
        return (
            *reinterpret_cast<const Lookup*>(reinterpret_cast<uint32_t>(block.words))
        );
    }

    template <typename Core>
    class LookupReader {
    public:
        LookupReader(
            Core& core,
            const Lookup& p,
            uint32_t arena,
            uint32_t work,
            uint32_t drained,
            uint32_t freed,
            uint64_t outside
        ) :
            core_(core),
            p_(p),
            arena_(arena),
            work_(work),
            drained_(drained),
            freed_(freed),
            page_(kPageItems << p.item),
            outside_(outside) {
            core.consume(drained);
            core.consume(freed);
        }

        bool run(uint32_t first, uint32_t count) {
            for (uint32_t n = 0; n < count; ++n) {
                if (!until([&] {
                    return n - written_ < p_.slots;
                })) {
                    return false;
                }
                const uint32_t slot = n % p_.slots, rest = (first + n) / p_.chunks;
                const Place at{
                    int32_t(rest / p_.lines),
                    int32_t(rest % p_.lines),
                    int32_t((first + n) % p_.chunks)
                };
                LookupUnit& chunk = unit_at(arena_, slot);
                lay(chunk, slot, at);
                const bool asked = (
                    p_.way == kRowsOfRows
                        ? rows(chunk, slot, at, (count - n - 1) / p_.chunks + 1)
                        : p_.way == kRowsByTile
                            ? tiles(chunk, slot, at)
                            : parts(slot, at)
                );
                if (!asked) {
                    return false;
                }
            }
            return until([&] {
                return given_ == asked_ && read_ == given_ && written_ == count;
            }) &&
                give(core_, work_, kEnd);
        }

    private:
        // Waits for what `is` says, while landed batches go on to pack.
        template <typename Is>
        bool until(Is is) {
#if defined(NN_WATCH)
            const watch::Span waits(given_ != asked_ ? watch::kReads : watch::kToken);
#endif
            return core_.wait([&] {
                for (; unread(drained_) != 0; ++read_) {
                    cb_pop_front(drained_, 1);
                }
                for (; unread(freed_) != 0; ++written_) {
                    cb_pop_front(freed_, 1);
                }
                if (
                    given_ != asked_ &&
                    ncrisc_noc_read_with_transaction_id_flushed(
                        noc_index, 1 + given_ % p_.strips
                    )
                ) {
                    if (!give(core_, work_, words_[given_ % p_.strips])) {
                        return false;
                    }
                    ++given_;
                }
                return is();
            });
        }

        // The unit at matrix, line and chunk: where its pages go, and its index asked
        // for.
        __attribute__((noinline)) void lay(
            LookupUnit& chunk, uint32_t slot, const Place& at
        ) {
            const bool across = p_.way == kPickAcross || p_.way == kRowsOfRows;
            const uint32_t begin = at.c * p_.chunk, line = at.r / p_.halves;
            const uint32_t all = p_.pages;
            chunk.pages = all - begin < p_.chunk ? all - begin : p_.chunk;
            chunk.step = across ? 1 : p_.to_wide;
            chunk.page = (
                at.m * p_.to_matrix +
                (across ? line * p_.to_wide + begin : begin * p_.to_wide + line)
            );
            chunk.half = at.r % p_.halves;
            chunk.index = arena_ + p_.at_index + slot * p_.index_bytes;
            chunk.data = (arena_ + p_.at_out + slot * p_.chunk * page_);
            chunk.is_outside = 0;
            if (p_.way == kPickDeep) {
                lay_deep(chunk, at);
                return;
            }
            const uint32_t row = 32 * (across ? line : begin);
            const uint32_t column = across ? 32 * begin : 32 * line + 16 * chunk.half;
            const uint32_t rows = across ? 32 : 32 * chunk.pages;
            const uint32_t columns = across ? 32 * chunk.pages : 32 / p_.halves;
            chunk.rows = p_.high - row < rows ? p_.high - row : rows;
            chunk.columns = p_.wide - column < columns ? p_.wide - column : columns;
            if (p_.way == kRowsOfRows) {
                return;
            }
            uint32_t item = p_.index_first + at.m * p_.index_matrix;
            if (p_.way == kRowsByTile) {
                chunk.start = (item + row) % 16;
                read_run(item + row, chunk.rows, chunk.index);
                return;
            }
            item += column + (p_.shared ? 0 : row * p_.index_row);
            chunk.start = item % 16;
            const uint32_t lines = p_.shared ? 1 : chunk.rows;
            if (chunk.columns == p_.index_row) {  // the rows are one run
                chunk.stride = 4 * p_.index_row;
                chunk.more = 0;
                read_run(item, lines * p_.index_row, chunk.index);
                return;
            }
            chunk.stride = (4 * chunk.columns + 63) / 64 * 64 + 64;
            chunk.more = p_.index_row % 16;
            for (uint32_t r = 0; r < lines; ++r, item += p_.index_row) {
                read_run(item, chunk.columns, chunk.index + r * chunk.stride);
            }
        }

        // The same of a unit that is a tile's place at several steps of the dim.
        __attribute__((noinline)) void lay_deep(LookupUnit& chunk, const Place& at) {
            const uint32_t wide = (p_.wide + 31) / 32, high = (p_.high + 31) / 32;
            const uint32_t rows = at.r / wide, matrix = rows / high;
            const uint32_t column = 32 * (at.r - rows * wide);
            const uint32_t row = 32 * (rows - matrix * high);
            chunk.rows = p_.high - row < 32 ? p_.high - row : 32;
            chunk.columns = p_.wide - column < 32 ? p_.wide - column : 32;
            chunk.stride = (4 * chunk.columns + 63) / 64 * 64 + 64;
            chunk.more = p_.index_row % 16;
            chunk.more_page = p_.index_deep % 16;
            uint32_t item = (
                p_.index_first + at.m * p_.index_matrix + matrix * p_.index_mid +
                at.c * p_.chunk * p_.index_deep + row * p_.index_row + column
            );
            chunk.start = item % 16;
            uint32_t to = chunk.index;
            for (uint32_t i = 0; i < chunk.pages; ++i, item += p_.index_deep) {
                for (uint32_t r = 0; r < chunk.rows; ++r) {
                    read_run(
                        item + r * p_.index_row, chunk.columns, to + r * chunk.stride
                    );
                }
                to += 32 * chunk.stride;
            }
        }

        // Neighbouring elements of the index, the first where its place in 64 bytes is.
        void read_run(uint32_t item, uint32_t items, uint32_t to) {
            const uint32_t end = 4 * (item + items);
            for (uint32_t at = 4 * item & ~63u; at < end;) {
                const uint32_t in = at % 4096, room = 4096 - in;
                const uint32_t bytes = end - at < room ? end - at : room;
                noc_async_read_one_packet(
                    page_noc(p_.index, at / 4096, 4096, in), to, bytes
                );
                to += bytes;
                at += bytes;
            }
        }

        // The value of an index; one outside the dim is told, element 0 taken in its
        // place.
        __attribute__((noinline)) uint32_t known(uint32_t value) {
            if (value < p_.length) {
                return value;
            }
            if (outside_ != 0) {
                tell_outside(outside_, arena_, value, p_.length);
                outside_ = 0;
            }
            return 0;
        }

        // The unit's rows out of a source in rows, and for pack where each lies in L1.
        // lines: at most so many of the index are for this core.
        __attribute__((noinline)) bool rows(
            LookupUnit& unit, uint32_t slot, const Place& at, uint32_t lines
        ) {
            const uint32_t row = 32 * at.r, first = at.m * p_.index_matrix + row;
            if (first < index_from_ || first >= index_end_) {  // up to 1,024 at once
                const uint32_t left = p_.high - row;
                uint32_t count = 32 * lines < left ? 32 * lines : left;
                count = count < kPageItems ? count : kPageItems;
                read_run(p_.index_first + first, count, arena_ + p_.at_heads);
                if (!landed()) {
                    return false;
                }
                invalidate_l1_cache();
                index_from_ = first;
                index_end_ = first + count;
            }
            const auto* const index = (
                reinterpret_cast<const uint32_t*>(arena_ + p_.at_heads) +
                (p_.index_first + index_from_) % 16 + first - index_from_
            );
            auto* const places = reinterpret_cast<uint32_t*>(unit.index);
            const uint32_t base = (
                p_.from_first + at.m * p_.from_matrix + 32 * p_.chunk * at.c
            );
            const uint32_t bytes = unit.columns << p_.item;
            const uint32_t each = p_.strip_bytes / 32, strip = asked_ % p_.strips;
            uint32_t to = arena_ + p_.at_strips + strip * p_.strip_bytes;
            noc_async_read_set_trid(1 + strip);
            uint32_t values[32];
            for (uint32_t r = 0; r < 32; r += 4) {  // a load takes 8 cycles
                const uint32_t a = index[r], b = index[r + 1];
                const uint32_t c = index[r + 2], d = index[r + 3];
                values[r] = a;
                values[r + 1] = b;
                values[r + 2] = c;
                values[r + 3] = d;
            }
            const uint32_t item = p_.item, wide = p_.from_wide, length = p_.length;
            const uint32_t from = p_.from, page = page_, count = unit.rows;
            for (uint32_t r = 0; r < count; ++r, to += each) {
                uint32_t value = values[r];
                if (__builtin_expect(value >= length, 0)) {
                    value = known(value);
                }
                const uint32_t at = base + value * wide;
                uint32_t number = at / kPageItems, in = at % kPageItems << item;
                uint32_t low = in & ~63u, left = in + bytes - low, put = to;
                places[r] = to + in - low;
                for (;;) {  // once, but for a row that goes on in the next page
                    const uint32_t part = left < page - low ? left : page - low;
                    noc_async_read_one_packet(
                        page_noc(from, number, page, low), put, part
                    );
                    left -= part;
                    if (left == 0) {
                        break;
                    }
                    put += part;
                    low = 0;
                    ++number;
                }
            }
            noc_async_read_set_trid(0);  // the last read is counted from here on
            words_[strip] = LookupWork{slot, strip, 0, 1}.word();
            ++asked_;
            return true;
        }

        // The source's page `tile` along the dim, of the unit's line.
        uint32_t source_page(const Place& at, uint32_t tile) const {
            const uint32_t line = at.r / p_.halves;
            return (
                p_.from_first + at.m * p_.from_matrix +
                (
                    p_.way == kPickAcross
                        ? line * p_.from_wide + tile
                        : tile * p_.from_wide + line
                )
            );
        }

        void bring(uint32_t page, uint32_t in, uint32_t to, uint32_t bytes) {
            noc_async_read_one_packet(page_noc(p_.from, page, page_, in), to, bytes);
        }

        bool landed() {
            return NN_TIMED(kReads, core_.flushed(km::kFlushReads, km::kStReader));
        }

        // The unit's picks, a part of the source after the other; a part that lies in
        // L1 already serves again.
        bool parts(uint32_t slot, const Place& at) {
            uint32_t count = p_.parts;
            if (p_.way == kPickAcross) {  // no rows past the matrix' last one
                const uint32_t rows = unit_at(arena_, slot).rows;
                count = (rows + p_.band - 1) / p_.band;
            }
            for (uint32_t part = 0; part < count; ++part) {
                const uint32_t key = ((at.m * p_.lines + at.r) * p_.parts + part + 1);
                uint32_t strip = 0;
                while (strip < p_.strips && held_[strip] != key) {
                    ++strip;
                }
                if (strip == p_.strips) {
                    strip = next_++ % p_.strips;
                    if (!until([&] {
                        return read_ >= used_[strip];
                    })) {
                        return false;
                    }
                    held_[strip] = key;
                    read_part(at, part, arena_ + p_.at_strips + strip * p_.strip_bytes);
                }
                if (!landed() || !until([&] {
                    return given_ - read_ < kLookupStrips;
                })) {
                    return false;
                }
                const LookupWork work{slot, strip, part, part + 1 == count};
                if (!give(core_, work_, work.word())) {
                    return false;
                }
                asked_ = ++given_;
                used_[strip] = given_;
            }
            return true;
        }

        __attribute__((noinline)) void read_part(
            const Place& at, uint32_t part, uint32_t to
        ) {
            const bool along = p_.way == kPickDown || p_.way == kPickDeep;
            const uint32_t first = along ? part * p_.part_tiles : 0;
            const uint32_t left = p_.tiles - first;
            const uint32_t count = left < p_.part_tiles ? left : p_.part_tiles;
            // a tile's piece of a part: the whole of it, or one or two runs of it
            uint32_t bytes = page_, in = 0, runs = 1;
            const uint32_t face = 256 << p_.item;
            uint32_t apart = 2 * face;
            if (p_.way == kPickDown && p_.halves == 2) {
                bytes = face;
                in = at.r % 2 * face;
                runs = 2;
            } else if (p_.way == kPickAcross && p_.band < 32) {
                const uint32_t row = part * p_.band;
                in = (row / 16 * 512 + row % 16 * 16) << p_.item;
                runs = p_.band < 16 ? 2 : 1;
                bytes = p_.band * 32 / runs << p_.item;
                apart = face;
            }
            const uint32_t step = along ? p_.from_wide : 1;
            uint32_t page = source_page(at, first);
            for (uint32_t i = 0; i < count; ++i, page += step) {
                for (uint32_t k = 0; k < runs; ++k, to += bytes) {
                    bring(page, in + k * apart, to, bytes);
                }
            }
        }

        // The unit's rows, the source's tiles in batches one after the other.
        bool tiles(LookupUnit& chunk, uint32_t slot, const Place& at) {
            if (!landed()) {
                return false;
            }
            const uint32_t tiles = link(chunk);
            const auto* const heads = reinterpret_cast<uint16_t*>(arena_ + p_.at_heads);
            const uint16_t* const asked = heads + lookup_heads(p_.tiles);
            for (uint32_t done = 0; done < tiles;) {
                if (!until([&] {
                    return asked_ - read_ < p_.strips;
                })) {
                    return false;
                }
                const uint32_t strip = asked_ % p_.strips;
                uint32_t to = arena_ + p_.at_strips + strip * p_.strip_bytes;
                LookupBatch& batch = batch_of(arena_, strip);
                uint32_t count = 0;
                noc_async_read_set_trid(1 + strip);
                for (; count < p_.part_tiles && done < tiles; ++count, to += page_) {
                    const uint32_t tile = asked[done++];
                    bring(source_page(at, tile), 0, to, page_);
                    batch.first[count] = heads[tile];
                }
                noc_async_read_set_trid(0);  // the last read is counted from here on
                batch.count = count;
                words_[strip] = LookupWork{slot, strip, 0, done == tiles}.word();
                ++asked_;
            }
            return true;
        }

        // Every row into the list of the tile it is asked of, in place of its index;
        // the tiles with a list, behind the heads. Their count.
        __attribute__((noinline)) uint32_t link(LookupUnit& chunk) {
            invalidate_l1_cache();
            auto* const heads = reinterpret_cast<uint16_t*>(arena_ + p_.at_heads);
            uint16_t* const asked = heads + lookup_heads(p_.tiles);
            uint32_t tiles = 0;
            using Pair [[gnu::may_alias]] = uint32_t;
            auto* clear = reinterpret_cast<Pair*>(heads);
            const auto* const end = reinterpret_cast<Pair*>(asked);
            constexpr uint32_t none = kNoRow << 16 | kNoRow;
            for (; clear != end; clear += 8) {
                clear[0] = clear[1] = clear[2] = clear[3] = none;
                clear[4] = clear[5] = clear[6] = clear[7] = none;
            }
            const auto first = [&](uint32_t after, uint32_t value) {
                if (after == kNoRow) {
                    asked[tiles++] = value / 32;
                }
            };
            auto* const index = reinterpret_cast<uint32_t*>(chunk.index) + chunk.start;
            const uint32_t length = p_.length;
            uint32_t row = chunk.rows;
            for (; row % 4 != 0;) {
                const uint32_t a = known(index[--row]);
                const uint32_t next = heads[a / 32];
                heads[a / 32] = row;
                first(next, a);
                index[row] = a % 32 << 16 | next;
            }
            while (row != 0) {  // four together: a load takes 8 cycles
                row -= 4;
                uint32_t* const at = index + row;
                uint32_t d = at[3], c = at[2], b = at[1], a = at[0];
                if (a >= length || b >= length || c >= length || d >= length) {
                    a = known(a);
                    b = known(b);
                    c = known(c);
                    d = known(d);
                }
                uint16_t *hd = heads + d / 32, *hc = heads + c / 32;
                uint16_t *hb = heads + b / 32, *ha = heads + a / 32;
                const uint32_t after_d = *hd;
                *hd = row + 3;
                first(after_d, d);
                const uint32_t after_c = *hc;
                *hc = row + 2;
                first(after_c, c);
                const uint32_t after_b = *hb;
                *hb = row + 1;
                first(after_b, b);
                const uint32_t after_a = *ha;
                *ha = row;
                first(after_a, a);
                at[3] = d % 32 << 16 | after_d;
                at[2] = c % 32 << 16 | after_c;
                at[1] = b % 32 << 16 | after_b;
                at[0] = a % 32 << 16 | after_a;
            }
            return tiles;
        }

        Core& core_;
        const Lookup& p_;
        const uint32_t arena_, work_, drained_, freed_, page_;
        uint64_t outside_;                           // 0: told
        uint32_t asked_ = 0, given_ = 0, read_ = 0;  // tokens: made, given, taken back
        uint32_t written_ = 0;                       // units
        uint32_t next_ = 0, held_[kLookupStrips] = {}, used_[kLookupStrips] = {};
        uint32_t words_[kLookupStrips] = {};
        uint32_t index_from_ = 0, index_end_ = 0;  // rows whose index is in L1
    };

    template <typename Core>
    __attribute__((noinline)) bool read_lookup(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t work,
        uint32_t drained,
        uint32_t freed,
        uint32_t rank,
        uint32_t size,
        uint64_t outside
    ) {
        NN_PART();
        if (block.bytes != sizeof(Lookup)) {
            return false;
        }
        const Lookup p = lookup_of(block);
        *reinterpret_cast<Lookup*>(arena) = p;  // compute has no block of its own
        invalidate_l1_cache();
        if (!give(core, work, arena)) {
            return false;
        }
        LookupReader<Core> reader(core, p, arena, work, drained, freed, outside);
        const uint32_t first = p.units * rank / size;
        return reader.run(first, p.units * (rank + 1) / size - first);
    }

    template <typename Core>
    __attribute__((noinline)) bool write_lookup(
        Core& core,
        const km::Block& block,
        uint32_t arena,
        uint32_t done,
        uint32_t freed,
        uint64_t outside
    ) {
        NN_PART();
        if (block.bytes != sizeof(Lookup)) {
            return false;
        }
        const Lookup p = lookup_of(block);
        const uint32_t bytes = kPageItems << p.item, face = bytes / 4;
        for (uint32_t word = 0;;) {
            if (!take(core, done, word)) {
                return false;
            }
            if (word == kEnd) {
                return true;
            }
            const LookupUnit& chunk = unit_at(arena, word - 1);
            uint32_t page = chunk.page, from = chunk.data;
            for (
                uint32_t i = 0; i < chunk.pages; ++i, page += chunk.step, from += bytes
            ) {
                if (p.halves == 1) {
                    noc_async_write_one_packet(
                        from, page_noc(p.to, page, bytes, 0), bytes
                    );
                    continue;
                }
                for (uint32_t in = chunk.half * face; in < bytes; in += 2 * face) {
                    noc_async_write_one_packet(
                        from + in, page_noc(p.to, page, bytes, in), face
                    );
                }
            }
            if (!NN_TIMED(kWrites, core.flushed(km::kFlushSent, km::kStWriter))) {
                return false;
            }
            if (chunk.is_outside != 0 && outside != 0) {
                tell_outside(outside, arena, chunk.outside, p.length);
                outside = 0;
            }
            if (!give(core, freed, 1)) {
                return false;
            }
        }
    }

}  // namespace nn

#endif
