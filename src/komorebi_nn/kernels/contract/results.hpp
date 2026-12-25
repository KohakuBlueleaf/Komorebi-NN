// Mover B's part after the sums: a group's cores exchange their sums, each block's bias
// comes to L1, and finished tiles go to their pages.
#pragma once

#include <stdint.h>

#include "../common/watch.hpp"
#include "cells.hpp"
#include "pages.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    struct Tokens {
        uint32_t summed;  // pack: this core's sums of a block are whole
        uint32_t came;    // mover B: the bias is here; then the others' sums are
        uint32_t made;    // pack: the block's result is ready to be written
    };

    template <typename Core>
    class Results {
    public:
        Results(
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
            tokens_(tokens),
            total_(blocks_of(p)) {
            core.produce(tokens.came);
            core.consume(tokens.summed);
            core.consume(tokens.made);
            start();
        }

        bool done() const {
            return number_ == total_;
        }

        void clear() {
            set_cell(cells_, kEmptied, 0);
        }

        bool step() {
            if (done()) {
                return false;
            }
            invalidate_l1_cache();
            switch (state_) {
                case kBias:
                    read_bias();
                    state_ = kBiasComes;
                    return true;
                case kBiasComes:
                    if (!ncrisc_noc_read_with_transaction_id_flushed(
                        noc_index, kTagBias
                    )) {
                        return false;
                    }
                    spread_bias();
                    cb_push_back(tokens_.came, 1);
                    state_ = here_.shares > 1 ? kSummed : kMade;
                    return true;
                case kSummed:
                    if (
                        unread(tokens_.summed) == 0 || unread(tokens_.came) != 0 ||
                        (number_ != 0 && cell(cells_, kEmptied) != here_.shares - 1)
                    ) {
                        return false;
                    }
                    set_cell(cells_, kEmptied, 0);
                    send_sums();
                    state_ = kOthers;
                    return true;
                case kOthers:
                    if (
                        cell(cells_, kArrived) != here_.shares - 1 ||
                        !ncrisc_noc_nonposted_writes_sent(noc_index)
                    ) {
                        return false;
                    }
                    set_cell(cells_, kArrived, 0);
                    cb_pop_front(tokens_.summed, 1);
                    state_ = kCame;
                    return true;
                case kCame:
                    cb_push_back(tokens_.came, 1);
                    state_ = kMade;
                    return true;
                case kMade:
                    if (unread(tokens_.made) == 0) {
                        return false;
                    }
                    write_tiles();
                    state_ = kWritten;
                    return true;
                default:
                    if (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
                        return false;
                    }
                    cb_pop_front(tokens_.made, 1);
                    NN_EVENT(kWritten, number_);
                    ++number_;
                    start();
                    return true;
            }
        }

#if defined(NN_WATCH)
        uint32_t why() const {
            constexpr uint32_t whys[] = {
                watch::kDram,
                watch::kDram,
                watch::kCompute,
                watch::kArrival,
                watch::kCompute,
                watch::kCompute,
                watch::kSends
            };
            return done() ? watch::kDone : whys[state_];
        }
#endif

    private:
        void start() {
            block_ = ProductBlock(p_, here_, number_);
            own_ = band(block_.tiles(), here_.shares, here_.share);
            state_ = (
                p_.biased && here_.share == 0
                    ? kBias
                    : here_.shares > 1
                        ? kSummed
                        : kMade
            );
        }

        void read_bias() {
            const uint32_t bytes = tile_bytes(p_.bias.type);
            const int32_t first = batch_page(p_.bias, block_.run);
            noc_async_read_set_trid(kTagBias);
            for (uint32_t j = 0; j < block_.tiles() && j < block_.columns.count; ++j) {
                const uint32_t page = (
                    first +
                    static_cast<int32_t>(block_.columns.first + j) * p_.bias.column
                );
                const uint32_t to = arena_ + p_.at_bias + j * bytes;
                if (p_.biased == kBiasLine) {
                    const uint32_t some = bytes / 32, in = page % 32 * some;
                    noc_async_read_one_packet(
                        page_noc(p_.bias.address, page / 32, bytes, in), to, some
                    );
                } else {
                    noc_async_read_one_packet(
                        page_noc(p_.bias.address, page, bytes, 0), to, bytes
                    );
                }
            }
            noc_async_read_set_trid(0);
        }

        // Row 0 of the upper faces also in rows 1 to 3: the vector unit loads four.
        void spread_bias() {
            invalidate_l1_cache();
            const uint32_t line = 16u << item_shift(p_.bias.type);
            const uint32_t bytes = tile_bytes(p_.bias.type);
            for (uint32_t j = 0; j < block_.tiles() && j < block_.columns.count; ++j) {
                const uint32_t tile = arena_ + p_.at_bias + j * bytes;
                for (uint32_t i = 0; p_.biased == kBiasLine && i < line; i += 4) {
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
        }

        // To each core of the group the sums of its share of the block's tiles.
        void send_sums() {
            const uint32_t place = (
                (uint32_t(p_.block_m) * p_.block_n + here_.shares - 1) / here_.shares
            );
            for (uint32_t s = 0; s < here_.shares; ++s) {
                if (s == here_.share) {
                    continue;
                }
                const uint32_t peer = here_.peer(p_, s);
                const Band theirs = band(block_.tiles(), here_.shares, s);
                if (theirs.count != 0) {
                    noc_async_write(
                        arena_ + p_.at_sum + theirs.first * kSumBytes,
                        core_.core_noc(
                            peer, arena_ + p_.at_came + here_.share * place * kSumBytes
                        ),
                        theirs.count * kSumBytes
                    );
                }
                count(core_, peer, cells_, kArrived);
            }
        }

        void write_tiles() {
            const uint32_t bytes = tile_bytes(p_.out.type), wide = block_.columns.count;
            const uint32_t end = own_.first + own_.count;
            uint32_t at = arena_ + p_.at_out;
            for (uint32_t tile = own_.first; tile < end; ++tile, at += bytes) {
                const uint32_t i = tile / wide, j = tile - i * wide;
                const uint32_t page = (
                    batch_page(p_.out, block_.run) +
                    static_cast<int32_t>(block_.rows.first + i) * p_.out.row +
                    static_cast<int32_t>(block_.columns.first + j) * p_.out.column
                );
                noc_async_write(at, page_noc(p_.out.address, page, bytes, 0), bytes);
            }
            for (uint32_t s = 0; number_ + 1 < total_ && s < here_.shares; ++s) {
                if (s != here_.share) {  // their sums here are added
                    count(core_, here_.peer(p_, s), cells_, kEmptied);
                }
            }
        }

        enum State : uint32_t {
            kBias,
            kBiasComes,
            kSummed,
            kOthers,
            kCame,
            kMade,
            kWritten
        };

        Core& core_;
        const Product& p_;
        const Seat& here_;
        const uint32_t arena_, cells_;
        const Tokens tokens_;
        const uint32_t total_;
        uint32_t number_ = 0;
        ProductBlock block_{p_, here_, 0};
        Band own_{};
        State state_ = kMade;
    };

}  // namespace nn

#endif
