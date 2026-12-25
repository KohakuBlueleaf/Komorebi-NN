// Compute's part of a product: each chunk's tiles multiplied into fp32 sums in L1, the
// group's sums added, and the block's result packed with the bias.
#pragma once

#include <stdint.h>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "../common/tokens.hpp"
#include "../common/watch.hpp"
#include "product.h"
#include "vector.hpp"

namespace nn {

    // Buffers that give a tile's format; their pointers are set to where tiles lie.
    struct Formats {
        uint32_t a[2], b[2];  // by Type, bf16 and fp32
        uint32_t b8, b4;
        uint32_t sums;  // fp32 unpacked to Dst
    };

    struct Ready {
        uint32_t words, a, b, packed, summed, came, made;
        uint32_t stepped;  // of an attention: pack's powers of one step are in L1
    };

    constexpr uint32_t kDstTiles = 4;  // fp32, half of Dst

    // Unpack takes a buffer's tiles from `address` on.
    inline void read_at(uint32_t buffer, uint32_t address) {
        UNPACK((get_local_cb_interface(buffer).fifo_rd_ptr = address >> cb_addr_shift));
    }

    // Pack puts a buffer's tiles from `address` on.
    inline void write_at(uint32_t buffer, uint32_t address) {
        PACK((get_local_cb_interface(buffer).fifo_wr_ptr = address >> cb_addr_shift));
    }

    // Where a buffer that is never pushed lies.
    inline uint32_t address_of(uint32_t buffer) {
        uint32_t at = 0;
        UNPACK((at = get_local_cb_interface(buffer).fifo_rd_ptr << cb_addr_shift));
        PACK((at = get_local_cb_interface(buffer).fifo_wr_ptr << cb_addr_shift));
        return at;
    }

    class Multiplier {
    public:
        Multiplier(
            km::Compute& compute,
            const Product& p,
            const Seat& here,
            uint32_t arena,
            const Formats& formats,
            const Ready& ready
        ) :
            compute_(compute),
            p_(p),
            here_(here),
            arena_(arena),
            ready_(ready),
            formats_(formats) {
            a_ = formats.a[p.a.type == kFp32];
            b_ = (
                p.b.type == kBfp8
                    ? formats.b8
                    : p.b.type == kBfp4
                        ? formats.b4
                        : formats.b[p.b.type == kFp32]
            );
            out_ = p.out.type == kFp32 ? formats.sums : formats.a[0];
            // One chunk that needs nothing after it is packed as the result.
            straight_ = (
                p.groups * p.pieces == 1 && here.shares == 1 && !p.biased &&
                p.fidelity != kVector
            );
        }

        bool run() {
            const uint32_t chunks = p_.groups * p_.pieces, blocks = blocks_of(p_);
            uint32_t at = 0;
            for (uint32_t number = 0; number < blocks; ++number) {
                const ProductBlock block(p_, here_, number);
                if (p_.in_place || straight_) {  // the last result is written
                    if (!NN_TIMED(kRoom, compute_.reserve_back(ready_.made, 1))) {
                        return false;
                    }
                }
                // Whether the sums hold something: a share's first chunk can be empty.
                bool summed = p_.biased && here_.share == 0;
                if (summed && !start_with_bias(block)) {
                    return false;
                }
                for (uint32_t i = 0; i < chunks; ++i, ++at) {
                    if (
                        !NN_TIMED(kChunkA, compute_.wait_front(ready_.a, 1)) ||
                        !NN_TIMED(kChunkB, compute_.wait_front(ready_.b, 1))
                    ) {
                        return false;
                    }
                    NN_EVENT(kStarts, at);
                    const Chunk chunk(p_, here_, at);
                    if (!chunk.empty()) {
                        if (!multiply(chunk, at, summed)) {
                            return false;
                        }
                        summed = true;
                    }
                    cb_pop_front(ready_.a, 1);
                    cb_pop_front(ready_.b, 1);
                }
                if (!finish(block)) {
                    return false;
                }
                NN_EVENT(kEnds, number);
            }
            return true;
        }

    private:
        bool pushed(uint32_t buffer) {
            if (!compute_.reserve_back(buffer, 1)) {
                return false;
            }
            cb_push_back(buffer, 1);
            return true;
        }

        // Tells unpack that pack has written what it reads next.
        bool packed() {
            NN_SPAN(kUnits);
            if (!pushed(ready_.packed) || !compute_.wait_front(ready_.packed, 1)) {
                return false;
            }
            cb_pop_front(ready_.packed, 1);
            return true;
        }

        // Copies `count` tiles, `per` at once: from tile `first` at `from` of buffer
        // `in` to tile 0 on at `to` of `out`.
        void copy(
            uint32_t in, uint32_t from, uint32_t out, uint32_t to, uint32_t count
        ) {
            read_at(in, from);
            write_at(out, to);
            for (uint32_t at = 0; at < count; at += kDstTiles) {
                const uint32_t n = count - at < kDstTiles ? count - at : kDstTiles;
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    copy_tile(in, at + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, out, at + i);
                }
                tile_regs_release();
            }
        }

        // The chunk's a, whose tiles hold their transposes, turned back.
        bool turn(uint32_t from, uint32_t count) {
            const uint32_t out = formats_.a[0];
            reconfig_data_format_srca(a_);
            copy_init(a_, 1, 1);
            pack_reconfig_data_format(out);
            pack_reconfig_l1_acc(0);
            copy(a_, from, out, arena_ + p_.at_turned, count);
            return packed();
        }

        // `count` tiles of buffer `in` as fp32 tiles at `to`, transposed or as they
        // are.
        bool widen(
            uint32_t in, uint32_t from, uint32_t to, uint32_t count, bool turned
        ) {
            reconfig_data_format_srca(in);
            pack_reconfig_data_format(formats_.sums);
            pack_reconfig_l1_acc(0);
            read_at(in, from);
            write_at(formats_.sums, to);
            for (uint32_t at = 0; at < count; at += kDstTiles) {
                const uint32_t n = count - at < kDstTiles ? count - at : kDstTiles;
                copy_init(in);
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    copy_tile(in, at + i, i);
                }
                if (turned) {
                    transpose_dest_init<true>();
                    for (uint32_t i = 0; i < n; ++i) {
                        transpose_dest<true>(i);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, formats_.sums, at + i);
                }
                tile_regs_release();
            }
            return packed();
        }

        // The chunk's products in fp32, on the vector unit: a in rows, b transposed.
        bool multiply_wide(const Chunk& chunk, uint32_t a, uint32_t b, bool more) {
            const uint32_t rows = chunk.block.rows.count, inner = chunk.inner();
            const uint32_t columns = chunk.block.columns.count;
            if (p_.a.turned || p_.a.type != kFp32) {
                if (!widen(a_, a, arena_ + p_.at_turned, rows * inner, p_.a.turned)) {
                    return false;
                }
                a = arena_ + p_.at_turned;
            }
            if (!p_.b.turned || p_.b.type != kFp32) {
                const uint32_t to = arena_ + p_.at_turned_b;
                if (!widen(b_, b, to, inner * columns, !p_.b.turned)) {
                    return false;
                }
                b = to;
            }
            const uint32_t channels = chunk.channels.count;
            const uint32_t left = formats_.a[1], right = formats_.b[1];
            reconfig_data_format_srca(left);
            pack_reconfig_data_format(formats_.sums);
            write_at(formats_.sums, arena_ + p_.at_sum);
            for (uint32_t tile = 0; tile < rows * columns; ++tile) {
                const uint32_t i = tile / columns, j = tile - i * columns;
                for (uint32_t pass = 0; pass < 4; ++pass) {
                    // The half of a's tile with the pass's rows comes first in Dst.
                    const uint32_t half = (pass >> 1) * kSumBytes / 2;
                    read_at(left, a + i * inner * kSumBytes + half);
                    read_at(right, b + j * kSumBytes);
                    copy_init(left);
                    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
                    tile_regs_acquire();
                    MATH((clear_partial_sums()));
                    for (uint32_t k = 0; k < inner; ++k) {
                        copy_tile(left, k, 0);
                        copy_tile(right, k * columns, 1);
                        const uint32_t channel = chunk.channels.first + k % channels;
                        if (p_.rest != 0 && (channel + 1) % p_.each == 0) {
                            MATH((mask_columns(p_.rest)));
                        }
                        MATH((add_products(pass)));
                    }
                    transpose_dest_init<true, false>();
                    transpose_dest<true, false>(2);
                    transpose_dest<true, false>(3);
                    MATH((fold_sums(pass)));
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(more || pass != 0);
                    pack_tile<true>(0, formats_.sums, tile);
                    tile_regs_release();
                }
            }
            return true;
        }

        void start(uint32_t wide, uint32_t high, uint32_t inner) {
            const uint32_t transpose = p_.b.turned;
            UNPACK((llk_unpack_AB_matmul_init(a_, b_, transpose, wide, high, inner)));
            if (p_.fidelity == kHiFi2) {
                MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE>(
                    a_, b_, transpose, wide, high
                )));
            } else if (p_.fidelity == kHiFi3) {
                MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE>(
                    a_, b_, transpose, wide, high
                )));
            } else {
                MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(
                    a_, b_, transpose, wide, high
                )));
            }
        }

        // The subblocks of rows [m0, m1) and columns [n0, n1), all of one shape.
        void part(
            uint32_t m0,
            uint32_t m1,
            uint32_t n0,
            uint32_t n1,
            uint32_t high,
            uint32_t wide,
            uint32_t columns,
            uint32_t inner,
            uint32_t out
        ) {
            if (m0 == m1 || n0 == n1) {
                return;
            }
            start(wide, high, inner);
            for (uint32_t m = m0; m < m1; m += high) {
                for (uint32_t n = n0; n < n1; n += wide) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < inner; ++k) {
                        UNPACK((llk_unpack_AB_matmul(
                            a_, b_, m * inner + k, k * columns + n, wide, high, inner
                        )));
                        MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(
                            0, wide, high
                        )));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < high; ++i) {
                        for (uint32_t j = 0; j < wide; ++j) {
                            pack_tile<true>(
                                i * wide + j, out, (m + i) * columns + n + j
                            );
                        }
                    }
                    tile_regs_release();
                }
            }
        }

        bool multiply(const Chunk& chunk, uint32_t at, bool more) {
            const uint32_t rows = chunk.block.rows.count, inner = chunk.inner();
            const uint32_t columns = chunk.block.columns.count;
            const uint32_t each = uint32_t(p_.block_t) * p_.block_c;
            uint32_t a = (
                arena_ + p_.at_a +
                at % p_.slots_a * p_.block_m * each * tile_bytes(p_.a.type)
            );
            const uint32_t b = (
                arena_ + p_.at_b +
                at % p_.slots_b * p_.block_n * each * tile_bytes(p_.b.type)
            );
            if (p_.fidelity == kVector) {
                return multiply_wide(chunk, a, b, more);
            }
            if (p_.a.turned) {
                if (!turn(a, rows * inner)) {
                    return false;
                }
                a = arena_ + p_.at_turned;
            }
            const uint32_t out = straight_ ? out_ : formats_.sums;
            read_at(a_, a);
            read_at(b_, b);
            write_at(out, arena_ + (straight_ ? p_.at_out : p_.at_sum));
            reconfig_data_format<SrcOrder::Reverse>(a_, b_);
            pack_reconfig_data_format(out);
            pack_reconfig_l1_acc(more);
            const uint32_t high = p_.sub_m, wide = p_.sub_n;
            const uint32_t m = rows - rows % high, n = columns - columns % wide;
            part(0, m, 0, n, high, wide, columns, inner, out);
            part(0, m, n, columns, high, columns - n, columns, inner, out);
            part(m, rows, 0, n, rows - m, wide, columns, inner, out);
            part(m, rows, n, columns, rows - m, columns - n, columns, inner, out);
            return true;
        }

        // Adds the sums the group's other cores sent for this core's share.
        bool add(const Band& own) {
            const uint32_t place = (
                (uint32_t(p_.block_m) * p_.block_n + here_.shares - 1) / here_.shares
            );
            pack_reconfig_data_format(formats_.sums);
            pack_reconfig_l1_acc(1);
            for (uint32_t s = 0; s < here_.shares; ++s) {
                if (s != here_.share) {
                    copy(
                        formats_.sums,
                        arena_ + p_.at_came + s * place * kSumBytes,
                        formats_.sums,
                        arena_ + p_.at_sum + own.first * kSumBytes,
                        own.count
                    );
                }
            }
            return packed();
        }

        bool finish(const ProductBlock& block) {
            const bool shared = here_.shares > 1;
            if (straight_) {
                cb_push_back(ready_.made, 1);
                return true;
            }
            if (!(shared ? pushed(ready_.summed) : packed())) {
                return false;
            }
            if (shared && !NN_TIMED(kToken, compute_.wait_front(ready_.came, 1))) {
                return false;
            }
            const Band own = band(block.tiles(), here_.shares, here_.share);
            reconfig_data_format_srca(formats_.sums);
            copy_init(formats_.sums);
            if (shared && !add(own)) {
                return false;
            }
            if (
                !p_.in_place && !NN_TIMED(kRoom, compute_.reserve_back(ready_.made, 1))
            ) {
                return false;
            }
            pack_reconfig_data_format(out_);
            pack_reconfig_l1_acc(0);
            copy(
                formats_.sums,
                arena_ + p_.at_sum + own.first * kSumBytes,
                out_,
                arena_ + p_.at_out,
                own.count
            );
            if (shared) {
                cb_pop_front(ready_.came, 1);
            }
            cb_push_back(ready_.made, 1);
            return true;
        }

        // The block's sums begin as the bias, each column's tile in all rows.
        bool start_with_bias(const ProductBlock& block) {
            if (!NN_TIMED(kToken, compute_.wait_front(ready_.came, 1))) {
                return false;
            }
            const uint32_t bias = p_.bias.type == kFp32 ? formats_.sums : formats_.a[0];
            const uint32_t wide = block.columns.count;
            reconfig_data_format_srca(bias);
            copy_init(bias);
            read_at(bias, arena_ + p_.at_bias);
            pack_reconfig_data_format(formats_.sums);
            pack_reconfig_l1_acc(0);
            write_at(formats_.sums, arena_ + p_.at_sum);
            for (uint32_t at = 0; at < wide; at += kDstTiles) {
                const uint32_t n = wide - at < kDstTiles ? wide - at : kDstTiles;
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    copy_tile(bias, at + i, i);
                }
                MATH((spread_rows_down(n)));
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t row = 0; row < block.rows.count; ++row) {
                    for (uint32_t i = 0; i < n; ++i) {
                        pack_tile<true>(i, formats_.sums, row * wide + at + i);
                    }
                }
                tile_regs_release();
            }
            cb_pop_front(ready_.came, 1);
            return true;
        }

#if defined(TRISC_MATH)
        // The first four rows of tiles 0 .. n - 1 of Dst, all alike, in all their rows.
        static void spread_rows_down(uint32_t n) {
            _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
            for (uint32_t tile = 0; tile < n; ++tile) {
                _llk_math_eltwise_sfpu_start_(tile);
                for (uint32_t half = 0; half < 4; ++half) {  // faces 0 and 1, even, odd
                    const uint32_t at = (half >> 1) * 8 + (half & 1);
                    const sfpi::vFloat row = sfpi::dst_reg[at];
                    for (uint32_t face = 0; face < 2; ++face) {
#pragma GCC unroll 4
                        for (uint32_t band = 0; band < 4; ++band) {
                            sfpi::dst_reg[face * 16 + band * 2 + at] = row;
                        }
                    }
                }
                _llk_math_eltwise_sfpu_done_();
            }
        }
#endif

        km::Compute& compute_;
        const Product& p_;
        const Seat& here_;
        const uint32_t arena_;
        const Ready ready_;
        const Formats formats_;
        uint32_t a_, b_, out_;
        bool straight_;
    };

    // Copies a command's words from where mover A says they are, on all three CPUs; the
    // token goes when each has them.
    template <typename Words>
    inline bool copy_words(km::Compute& compute, uint32_t buffer, Words& p) {
        uint32_t at = 0;
        if (!compute.wait_front(buffer, 1)) {
            return false;
        }
        UNPACK(({
            invalidate_l1_cache();
            at = *l1_words(get_local_cb_interface(buffer).fifo_rd_ptr << cb_addr_shift);
            compute.hand(ckernel::ThreadId::MathThreadId, at);
            compute.hand(ckernel::ThreadId::PackThreadId, at);
        }));
        MATH((at = compute.handed(ckernel::ThreadId::UnpackThreadId)));
        PACK((at = compute.handed(ckernel::ThreadId::UnpackThreadId)));
        invalidate_l1_cache();
        p = *reinterpret_cast<const Words*>(at);
        MATH((compute.hand(ckernel::ThreadId::UnpackThreadId, 1)));
        PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, 1)));
        UNPACK((compute.handed(ckernel::ThreadId::MathThreadId)));
        UNPACK((compute.handed(ckernel::ThreadId::PackThreadId)));
        cb_pop_front(buffer, 1);
        return true;
    }

    // `core`: this core's number on its card.
    __attribute__((noinline)) inline bool make_product(
        km::Compute& compute,
        uint32_t core,
        uint32_t arena,
        const Formats& formats,
        const Ready& ready
    ) {
        NN_PART();
        Product p;
        if (!copy_words(compute, ready.words, p)) {
            return false;
        }
        const Seat here(p, core);
        return !here.in || Multiplier(compute, p, here, arena, formats, ready).run();
    }

}  // namespace nn
