// What the movers of a product do beside bringing a and b: blocks' bias comes to L1,
// the cores with shares of one band exchange their sums, and results go to their pages.
#pragma once

#include <stdint.h>

#include <algorithm>

#include "../common/watch.hpp"
#include "cells.hpp"
#include "pages.hpp"
#include "stream.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    struct Tokens {
        uint32_t bias;    // the next bias is here, where mover B makes it
        uint32_t summed;  // pack: this core's sums of a block are whole
        uint32_t came;    // mover B: the others' sums are here
        uint32_t made;    // pack: a block's result is ready to be written
        uint32_t plus;    // mover B: what is added to a block's result is here
    };

    // The bias of the columns of each block, or once of all blocks where they have the
    // same: rows for the vector unit to spread, or for a product with ones (`joined`).
    template <typename Core>
    class Biases {
    public:
        Biases(
            Core& core,
            const Product& p,
            const Seat& here,
            uint32_t arena,
            uint32_t token,
            uint32_t mover
        ) :
            p_(p),
            here_(here),
            self_(core.core_noc(core.args().me, 0)),
            bytes_(tile_bytes(p.bias.type)),
            places_(bias_places(p)),
            ones_(arena + p.at_bias),
            tiles_(ones_ + (p.joined ? kOnesBytes : 0)),
            raw_(tiles_ + places_ * p.block_n * bytes_),
            token_(token),
            total_(
                p.biased && here.share == 0 &&
                    bias_by_a(p, here, core.args().me) == (mover == 0)
                    ? blocks_of(p) / bias_serves(p)
                    : 0
            ),
            state_(p.joined ? kClean : kRead) {
            core.produce(token);
        }

        bool done() const {
            return number_ == total_;
        }

        void clear() {
        }

        bool step() {
            if (done()) {
                return false;
            }
            switch (state_) {
                case kClean:
                    clean();
                    state_ = kCleaned;
                    return true;
                case kRead:
                    if (unread(token_) == places_) {
                        return false;
                    }
                    read();
                    state_ = kComes;
                    return true;
                default:
                    if (!ncrisc_noc_read_with_transaction_id_flushed(
                        noc_index, kTagBias
                    )) {
                        return false;
                    }
                    invalidate_l1_cache();
                    if (state_ == kCleaned) {
                        for (uint32_t row = 0; row < 32; ++row) {
                            halves(ones_)[edge_item(row, true)] = 0x3F80;
                            if (p_.flipped) {
                                halves(ones_)[edge_item(row, true) + 1] = 0x3F80;
                            }
                        }
                        state_ = kRead;
                        return true;
                    }
                    lay_out();
                    cb_push_back(token_, 1);
                    ++number_;
                    state_ = kRead;
                    return true;
            }
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return (
                done()
                    ? watch::kDone
                    : state_ == kRead
                        ? watch::kCompute
                        : watch::kDram
            );
        }
#endif

    private:
        // Zeros in the tile of ones and the bias' tiles: a piece, copied to the others.
        void clean() {
            const uint32_t end = raw_, piece = 512;
            for (uint32_t i = 0; i < piece; i += 4) {
                *l1_words(ones_ + i) = 0;
            }
            stored_up_to(ones_ + piece - 4);
            noc_async_read_set_trid(kTagBias);
            ReadRoom room(kTagBias);
            for (uint32_t to = ones_ + piece; to < end; to += piece) {
                room.take(1);
                noc_async_read_one_packet(self_ + ones_, to, piece);
            }
            noc_async_read_set_trid(0);
        }

        // Of the next bias, its first column: which tile of all in L1.
        uint32_t first() const {
            return number_ % places_ * p_.block_n;
        }

        void read() {
            block_ = block_of(p_, here_, number_ * bias_serves(p_));
            // Of a page: all; row 0 of the upper faces; or a line of it.
            const bool line = p_.biased == kBiasLine;
            const uint32_t some = line ? bytes_ / 32 : p_.joined ? 32 : bytes_;
            const uint32_t step = p_.joined ? kRawBytes : bytes_;
            uint32_t to = (p_.joined ? raw_ : tiles_) + first() * step;
            noc_async_read_set_trid(kTagBias);
            for (uint32_t j = 0; j < block_.columns.count; ++j, to += step) {
                const auto [address, page] = (
                    column_of(
                        p_, p_.bias, p_.gate_bias, block_.run, block_.columns.first + j
                    )
                );
                uint64_t from = (
                    line
                        ? page_noc(address, page / 32, bytes_, page % 32 * some)
                        : page_noc(address, page, bytes_, 0)
                );
                for (uint32_t side = 0; side < (p_.joined && !line ? 2 : 1); ++side) {
                    noc_async_read_one_packet(from, to + 64 * side, some);
                    from += 512;
                }
            }
            noc_async_read_set_trid(0);
        }

        void lay_out() {
            const bool lies = p_.biased == kBiasLine, flipped = p_.flipped;
            const uint32_t step = p_.b.turned ? 16 : 1;
            const uint32_t lower = edge_item(16, p_.b.turned);
            uint32_t tile = tiles_ + first() * bytes_, raw = raw_ + first() * kRawBytes;
            for (uint32_t j = 0; j < block_.columns.count; ++j) {
                if (!p_.joined) {
                    spread_line(tile, lies);
                }
                for (uint32_t side = 0; p_.joined && side < 2; ++side) {
                    auto* to = halves(tile) + lower * side;
                    const auto* from = halves(raw) + (lies ? 16 : 32) * side;
                    for (const auto* const end = from + 16; from != end; to += step) {
                        const uint32_t value = *from++;
                        const uint32_t last = flipped ? last_bit(value) : 0;
                        to[0] = value - (last != 0);
                        if (flipped) {
                            to[1] = last;
                        }
                    }
                }
                tile += bytes_;
                raw += kRawBytes;
            }
        }

        // What the last bit of a bf16 number adds to it.
        static uint32_t last_bit(uint32_t value) {
            const uint32_t power = value >> 7 & 0xFF;
            const bool some = (value & 1) != 0 && power > 7 && power != 0xFF;
            return some ? (value & 0x8000) | (power - 7) << 7 : 0;
        }

        // Row 0 of the upper faces also in rows 1 to 3: the vector unit loads four.
        void spread_line(uint32_t tile, bool lies) const {
            const uint32_t line = 16u << item_shift(p_.bias.type);
            for (uint32_t i = 0; lies && i < line; i += 4) {
                *l1_words(tile + 16 * line + i) = *l1_words(tile + line + i);
            }
            for (uint32_t side = 0; side < 2; ++side) {
                const uint32_t at = tile + side * 16 * line;
                for (uint32_t i = 0; i < line; i += 4) {
                    const uint32_t word = *l1_words(at + i);
                    *l1_words(at + line + i) = word;
                    *l1_words(at + 2 * line + i) = word;
                    *l1_words(at + 3 * line + i) = word;
                }
            }
        }

        enum State : uint32_t { kClean, kCleaned, kRead, kComes };

        const Product& p_;
        const Seat& here_;
        const uint64_t self_;
        const uint32_t bytes_, places_;  // of a tile; of biases in L1
        const uint32_t ones_, tiles_, raw_, token_, total_;
        uint32_t number_ = 0;
        ProductBlock block_;
        State state_;
    };

    // The cores that share a band's channels give each other their sums: each adds the
    // others' to its own of its share of every block's tiles.
    template <typename Core>
    class Shares {
    public:
        Shares(
            Core& core,
            const Product& p,
            const Seat& here,
            uint32_t arena,
            uint32_t cells,
            const Tokens& tokens
        ) :
            core_(core),
            p_(p),
            here_(here),
            arena_(arena),
            cells_(cells),
            summed_(tokens.summed),
            came_(tokens.came),
            total_(here.shares > 1 ? blocks_of(p) : 0) {
            core.consume(summed_);
            core.produce(came_);
        }

        bool done() const {
            return number_ == total_;
        }

        void clear() {
        }

        bool step() {
            if (done()) {
                return false;
            }
            invalidate_l1_cache();
            switch (state_) {
                case kSummed:
                    if (
                        unread(summed_) == 0 ||
                        (number_ != 0 && cell(cells_, kEmptied) != here_.shares - 1u)
                    ) {
                        return false;
                    }
                    set_cell(cells_, kEmptied, 0);
                    send();
                    state_ = kSent;
                    return true;
                case kSent:
                    if (!wake_once_sent([&] {
                        for (uint32_t s = 0; s < here_.shares; ++s) {
                            if (s != here_.share) {
                                count(core_, here_.peer(p_, s), cells_, kArrived);
                            }
                        }
                    })) {
                        return false;
                    }
                    state_ = kOthers;
                    return true;
                case kOthers:
                    if (cell(cells_, kArrived) != here_.shares - 1u) {
                        return false;
                    }
                    set_cell(cells_, kArrived, 0);
                    cb_pop_front(summed_, 1);
                    cb_push_back(came_, 1);
                    state_ = kAdded;
                    return true;
                default:
                    if (unread(came_) != 0) {
                        return false;
                    }
                    for (
                        uint32_t s = 0; number_ + 1 < total_ && s < here_.shares; ++s
                    ) {
                        if (s != here_.share) {  // their sums here are added
                            count(core_, here_.peer(p_, s), cells_, kEmptied);
                        }
                    }
                    ++number_;
                    state_ = kSummed;
                    return true;
            }
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return (
                done()
                    ? watch::kDone
                    : state_ == kOthers
                        ? watch::kArrival
                        : watch::kCompute
            );
        }
#endif

    private:
        // To each core of the band the sums of its share of the block's tiles.
        void send() {
            const ProductBlock block = block_of(p_, here_, number_);
            for (uint32_t s = 0; s < here_.shares; ++s) {
                if (s == here_.share) {
                    continue;
                }
                const uint32_t peer = here_.peer(p_, s);
                const Band theirs = sums_of(p_, block, here_.shares, s);
                if (theirs.count != 0) {
                    const uint32_t to = (
                        arena_ + p_.at_came + here_.share * place_sums(p_) * kSumBytes
                    );
                    noc_async_write(
                        arena_ + p_.at_sum + theirs.first * kSumBytes,
                        core_.core_noc(peer, to),
                        theirs.count * kSumBytes
                    );
                }
            }
        }

        enum State : uint32_t { kSummed, kSent, kOthers, kAdded };

        Core& core_;
        const Product& p_;
        const Seat& here_;
        const uint32_t arena_, cells_, summed_, came_, total_;
        uint32_t number_ = 0;
        State state_ = kSummed;
    };

    // Brings what is added to each block's result, of the tiles this core finishes, and
    // before it the factors of the block's columns.
    template <typename Core>
    class Added {
    public:
        Added(
            Core& core,
            const Product& p,
            const Seat& here,
            uint32_t arena,
            uint32_t token,
            const Receiver<Core>& chunks
        ) :
            p_(p),
            here_(here),
            chunks_(chunks),
            at_(arena + plus_place(p, here)),
            at_scale_(arena + scale_place(p)),
            token_(token),
            total_(p.adds ? blocks_of(p) : 0) {
            core.produce(token);
        }

        bool done() const {
            return number_ == total_;
        }

        void clear() {
        }

        bool step() {
            if (done()) {
                return false;
            }
            if (state_ == kFree) {
                if (unread(token_) != 0) {
                    return false;
                }
                block_ = block_of(p_, here_, number_);
                const Band own = results_of(p_, block_, here_.shares, here_.share);
                tile_ = own.first;
                own_ = own.count;
                end_ = own.first + own.count;
                to_ = at_;
                scales_ = p_.scaled ? asked_scales() : 0;
                state_ = scales_ != 0 ? kScales : kReads;
                return true;
            }
            if (state_ == kScales) {
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagPlus)) {
                    return false;
                }
                invalidate_l1_cache();
                lay_scales();
                state_ = kReads;
                return true;
            }
            if (state_ == kReads) {
                const uint32_t to = allowed();
                if (tile_ >= to && tile_ < end_) {
                    return false;
                }
                read_some(to);
                state_ = tile_ < end_ ? kReads : kComes;
                return true;
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kTagPlus)) {
                return false;
            }
            cb_push_back(token_, 1);
            ++number_;
            state_ = kFree;
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return (
                done()
                    ? watch::kDone
                    : state_ == kFree
                        ? watch::kCompute
                        : watch::kDram
            );
        }
#endif

    private:
        // Asks for the factors of the block's columns: how many.
        uint32_t asked_scales() const {
            const uint32_t many = block_.rows.count, wide = block_.columns.count;
            if (many == 0) {
                return 0;
            }
            const uint32_t each = p_.rows / p_.matrix;
            const uint32_t matrix = block_.run * each + block_.rows.first / p_.matrix;
            const uint32_t of = p_.scale_step == 0 ? 0 : matrix;
            const uint32_t count = (scale_of(p_, block_, many - 1) + 1) * wide;
            const uint32_t first = (
                p_.scale_first + of * p_.scale_step + block_.columns.first
            );
            noc_async_read_set_trid(kTagPlus);
            ReadRoom room(kTagPlus);
            for (uint32_t f = 0; f < count; ++f) {
                const uint32_t item = first + f / wide * p_.scale_step + f % wide;
                room.take(1);
                noc_async_read_one_packet(
                    page_noc(p_.scale, item / 32, 2048, item % 32 * kScaleBytes),
                    raw() + f * kScaleBytes,
                    kScaleBytes
                );
            }
            noc_async_read_set_trid(0);
            return count;
        }

        // Where the factors come to.
        uint32_t raw() const {
            return at_scale_ + scale_tiles(p_) * kSumBytes;
        }

        // Each factor's 32 as fp32 in four rows of its tile.
        void lay_scales() const {
            for (uint32_t f = 0; f < scales_; ++f) {
                const uint32_t band = f % kScalesTile;
                const auto* from = halves(raw() + f * kScaleBytes);
                auto* to = l1_words(at_scale_ + f / kScalesTile * kSumBytes);
                to += (band >> 2) * 512 + (band & 3) * 64;
                for (uint32_t side = 0; side < 2; ++side, to += 256, from += 16) {
                    for (uint32_t i = 0; i < 16; ++i) {
                        const uint32_t value = uint32_t(from[i]) << 16;
                        to[i] = to[16 + i] = to[32 + i] = to[48 + i] = value;
                    }
                }
            }
        }

        // Up to which tile the block's may be asked for: as many of them as have come
        // of its chunks of b but the last `ahead`. All cores' at once hold up the
        // chunks.
        uint32_t allowed() const {
            const uint32_t chunks = p_.groups * p_.pieces;
            if (p_.held_b || chunks <= p_.ahead) {
                return end_;
            }
            const uint32_t before = number_ * chunks * p_.parts_b;
            const uint32_t all = (chunks - p_.ahead) * p_.parts_b;
            const uint32_t came = chunks_.came();
            const uint32_t some = came < before ? 0 : std::min(came - before, all);
            const uint32_t first = end_ - own_;
            return first + own_ * some / all;
        }

        // Some of the block's tiles, up to `to`.
        void read_some(uint32_t to) {
            const uint32_t bytes = tile_bytes(p_.plus_type);
            noc_async_read_set_trid(kTagPlus);
            for (uint32_t n = 0; n < 4 && tile_ < to; ++n, ++tile_, to_ += bytes) {
                const uint32_t page = out_page(p_, block_, tile_);
                noc_async_read_one_packet(
                    page_noc(p_.plus, page, bytes, 0), to_, bytes
                );
            }
            noc_async_read_set_trid(0);
        }

        enum State : uint32_t { kFree, kScales, kReads, kComes };

        const Product& p_;
        const Seat& here_;
        const Receiver<Core>& chunks_;
        const uint32_t at_, at_scale_, token_, total_;
        uint32_t scales_ = 0;  // the factors that were asked for
        uint32_t number_ = 0;
        ProductBlock block_;
        uint32_t tile_ = 0, own_ = 0, end_ = 0, to_ = 0;
        State state_ = kFree;
    };

    // Writes the blocks' results that this mover has to write.
    template <typename Core>
    class Results {
    public:
        Results(
            Core& core,
            const Product& p,
            const Seat& here,
            uint32_t arena,
            uint32_t made,
            bool by_a
        ) :
            p_(p),
            here_(here),
            at_(arena + p.at_out + (by_a ? 0 : p.places_a) * place_bytes()),
            places_(by_a ? std::max<uint32_t>(p.places_a, 1) : p.places_b),
            made_(made),
            total_(blocks_of(p)),
            by_a_(by_a) {
            core.consume(made);
            skip();
        }

        // Compute rounds the results up to all places, for its next command's begin
        // where the buffer does.
        bool done() const {
            return number_ == total_ && written_ % places_ == 0 && landed_;
        }

        void clear() {
        }

        bool step() {
            if (done()) {
                return false;
            }
            if (state_ == kMade) {
                if (number_ == total_ && written_ % places_ == 0) {
                    landed_ = (
                        ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                            noc_index, kTagResults
                        )
                    );
                    return landed_;
                }
                if (unread(made_) == 0) {
                    return false;
                }
                if (number_ == total_) {
                    cb_pop_front(made_, kMadeTokens / places_);
                    ++written_;
                    return true;
                }
                begin();
                state_ = kWriting;
                return true;
            }
            if (state_ == kWriting) {
                if (!write_some()) {
                    state_ = kLeaves;
                }
                return true;
            }
            if (!ncrisc_noc_nonposted_write_with_transaction_id_sent(
                noc_index, kTagResults
            )) {
                return false;
            }
            left();
            state_ = kMade;
            return true;
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            return (
                done()
                    ? watch::kDone
                    : state_ == kMade
                        ? watch::kCompute
                        : watch::kSends
            );
        }
#endif

    private:
        uint32_t place_bytes() const {
            return place_tiles(p_) * tile_bytes(p_.out.type);
        }

        void begin() {
            block_ = block_of(p_, here_, number_);
            const Band own = results_of(p_, block_, here_.shares, here_.share);
            tile_ = own.first;
            end_ = own.first + own.count;
            from_ = at_ + written_ % places_ * place_bytes();
        }

        // Some of the block's tiles; false: the last has gone.
        bool write_some() {
            constexpr uint32_t kSome = 4;
            if (noc_available_transactions(noc_index, kTagResults) < kSome) {
                return true;  // its counter holds no more (ReadRoom)
            }
            const uint32_t bytes = tile_bytes(p_.out.type);
            for (
                uint32_t n = 0; n < kSome && tile_ < end_; ++n, ++tile_, from_ += bytes
            ) {
                if (p_.totals != 0 && is_total(p_, block_, tile_)) {
                    write_total();
                    continue;
                }
                const uint32_t page = out_page(p_, block_, tile_);
                noc_async_write_one_packet_with_trid(
                    from_, page_noc(p_.out.address, page, bytes, 0), bytes, kTagResults
                );
            }
            noc_async_write_set_trid(0);
            return tile_ < end_;
        }

        // The tile holds sums of a's rows in its column 0: lined up, they are 32
        // elements of the line they go to.
        __attribute__((noinline)) void write_total() const {
            const uint32_t item = item_shift(p_.out.type), bytes = 32u << item;
            invalidate_l1_cache();
            for (uint32_t i = 1; i < 32; ++i) {
                copy_item(from_, item, edge_item(i, true), i);
            }
            stored_up_to(from_ + bytes - 4);
            const uint32_t place = total_place(block_, tile_);
            noc_async_write_one_packet_with_trid(
                from_,
                page_noc(p_.total, place / 32, 32 * bytes, place % 32 * bytes),
                bytes,
                kTagResults
            );
        }

        // The block's result is on its way: its place is free.
        void left() {
            cb_pop_front(made_, kMadeTokens / places_);
            NN_EVENT(kWritten, number_);
            ++written_;
            ++number_;
            skip();
        }

        void skip() {
            while (number_ < total_ && written_by_a(p_, number_) != by_a_) {
                ++number_;
            }
        }

        enum State : uint32_t { kMade, kWriting, kLeaves };

        const Product& p_;
        const Seat& here_;
        const uint32_t at_, places_, made_, total_;
        const bool by_a_;
        uint32_t number_ = 0, written_ = 0;  // blocks of all, of this mover's
        ProductBlock block_;
        uint32_t tile_ = 0, end_ = 0, from_ = 0;
        State state_ = kMade;
        bool landed_ = false;  // all results are in the DRAM
    };

}  // namespace nn

#endif
