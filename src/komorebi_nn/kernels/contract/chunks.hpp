// The parts of an operand's chunks, as a core that makes some of them does.
#pragma once

#include <stdint.h>

#include "gather.hpp"
#include "pages.hpp"
#include "product.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(NN_HOST_CARD)

namespace nn {

    // The chunks of an operand, a Maker's fill: whole pages, or its tiles made of the
    // `rows` of its storage where those are not null. One class for both: the makers'
    // code is in a core once.
    class Chunks {
    public:
        Chunks(
            const Product& p, const Seat& here, Gather* rows, bool left, uint64_t ones
        ) :
            p_(p),
            here_(here),
            pages_(p, left ? p.a : p.b, left, ones),
            rows_(rows),
            left_(left),
            tile_(tile_bytes((left ? p.a : p.b).type)),
            parts_(left ? p.parts_a : p.parts_b),
            each_(part_tiles(
                (left ? p.block_m : p.block_n) * p.block_t * p.block_c, parts_
            )),
            served_(served(p, left ? p.held_a : p.held_b)),
            chunk_(p, here, 0) {
        }

        // Whether a maker may have several parts under way.
        bool several() const {
            return rows_ == nullptr || takes_turns(p_);
        }

        uint32_t begin(uint32_t number, uint32_t to, uint32_t place) {
            if (number / parts_ != at_) {
                at_ = number / parts_;
                chunk_ = Chunk(p_, here_, at_ * served_);
            }
            const Band tiles = tiles_of(tiles_in(chunk_), number);
            if (tiles.count == 0) {
                return 0;
            }
            return (
                rows_
                    ? rows_->begin(chunk_, to, place)
                    : pages_.begin(chunk_, tiles, to, place)
            );
        }

        uint32_t bytes(uint32_t number) {
            if (number / parts_ != sized_) {
                sized_ = number / parts_;
                size_ = tiles_in(Chunk(p_, here_, sized_ * served_));
            }
            return tiles_of(size_, number).count * tile_;
        }

        // Bytes from a chunk's start to its part `part`.
        uint32_t offset(uint32_t part, uint32_t) const {
            return part * each_ * tile_;
        }

        bool issue() {
            return rows_ ? rows_->issue() : pages_.issue();
        }

        bool landed(uint32_t place) const {
            return rows_ ? rows_->made() : pages_.landed(place);
        }

        void finish(uint32_t place) {
            if (rows_) {
                rows_->finish();
            } else {
                pages_.finish(place);
            }
        }

    private:
        uint32_t tiles_in(const Chunk& chunk) const {
            const Band& lines = left_ ? chunk.block.rows : chunk.block.columns;
            return lines.count * chunk.inner();
        }

        // Of a chunk of `tiles`, those of part `number`.
        Band tiles_of(uint32_t tiles, uint32_t number) const {
            return ProductBlock::cut({0, tiles}, false, number % parts_ * each_, each_);
        }

        const Product& p_;
        const Seat& here_;
        Pager pages_;
        Gather* const rows_;
        const bool left_;
        const uint32_t tile_, parts_, each_, served_;
        Chunk chunk_;  // number at_, of the last part begun
        uint32_t at_ = 0;
        uint32_t sized_ = ~0u, size_ = 0;  // a chunk and its tiles, of the last cast
    };

}  // namespace nn

#endif
