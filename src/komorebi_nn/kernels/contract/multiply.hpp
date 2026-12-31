// Compute's part of a product: each chunk's tiles multiplied into fp32 sums in L1, the
// group's sums added, and the block's result packed with the bias and what else is
// added.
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
#include "../map/short.hpp"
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
        uint32_t stepped = 0;  // of an attention: pack's powers of one step are in L1
        uint32_t bias = 0, made_a = 0;  // a product's: then `made` is mover B's
        uint32_t bias_a = 0;            // the bias where mover A makes it
        uint32_t plus = 0;
        uint32_t selected = 0;  // and then `words` tells of source tiles
        uint32_t owned = 0;     // of an attention: a step of keys that it read itself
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

    // What compute sees of an operand's stream: a chunk's parts, as they come.
    class Feed {
    public:
        Feed(uint32_t buffer, uint32_t tiles, uint32_t parts) :
            buffer_(buffer), parts_(parts), each_(part_tiles(tiles, parts)) {
        }

        // Waits for the chunk's first `tiles` tiles; false: gave up.
        bool need(km::Compute& compute, uint32_t tiles) {
            const uint32_t end = (seen_ * each_ < tiles ? (tiles - 1) / each_ + 1 : 0);
            return end == 0 || wait(compute, end);
        }

        // Waits for all of the chunk, and gives its place back.
        bool drop(km::Compute& compute) {
            if (seen_ != parts_ && !wait(compute, parts_)) {
                return false;
            }
            cb_pop_front(buffer_, parts_);
            seen_ = 0;
            return true;
        }

    private:
        bool wait(km::Compute& compute, uint32_t parts) {
            seen_ = parts;
            return has_tokens<true>(compute, buffer_, parts);
        }

        const uint16_t buffer_, parts_, each_;  // short: pack's stack is all but full
        uint16_t seen_ = 0;
    };

    class Multiplier {
    public:
        Multiplier(
            km::Compute& compute,
            const Product& p,
            const Seat& here,
            uint32_t core,
            uint32_t arena,
            const Formats& formats,
            const Ready& ready
        ) :
            compute_(compute),
            p_(p),
            here_(here),
            arena_(arena),
            ready_(ready),
            told_(bias_by_a(p, here, core) ? ready.bias_a : ready.bias),
            formats_(formats),
            ends_(p.tail != Tail::None || p.pairs != 0 || p.scaled != 0),
            feed_a_(ready.a, p.block_m * p.block_t * p.block_c, p.parts_a),
            feed_b_(ready.b, p.block_n * p.block_t * p.block_c, p.parts_b) {
            a_ = formats.a[p.a.type == kFp32];
            b_ = (
                p.b.type == kBfp8
                    ? formats.b8
                    : p.b.type == kBfp4
                        ? formats.b4
                        : formats.b[p.b.type == kFp32]
            );
            out_ = p.out.type == kFp32 ? formats.sums : formats.a[0];
            in0_ = p.flipped ? b_ : a_;
            in1_ = p.flipped ? a_ : b_;
            // One chunk that needs nothing after it is packed as the result.
            straight_ = (
                p.groups * p.pieces == 1 && here.shares == 1 && p.fidelity != kVector &&
                !p.flipped && !p.adds && (!p.biased || p.joined)
            );
            while (takes_turns(p) && here.a.core(next_, p.grid_x) != core) {
                ++next_;
            }
        }

        bool run() {
            if (ends_) {
                PACK((ckernel::addr_mod_t{
                    .srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}
                }
                          .set(ADDR_MOD_7)));
            }
            const uint32_t blocks = blocks_of(p_);
            for (uint32_t number = 0; number < blocks; ++number) {
                if (!make(number)) {
                    return false;
                }
                NN_EVENT(kEnds, number);
            }
            settle();
            if (ends_) {
                leave_vectors();  // the next command's math may take the vector unit
            }
            // Whole rounds of the places: the next command begins where these do.
            for (uint32_t a = 0; a < 2; ++a) {
                while (made_[a] != 0 && made_[a] % places(a) != 0) {
                    if (!room(a) || !give_out(a)) {
                        return false;
                    }
                }
            }
            return true;
        }

    private:
        bool make(uint32_t number) {
            const uint32_t chunks = p_.groups * p_.pieces, serves = bias_serves(p_);
            const ProductBlock block = block_of(p_, here_, number);
            const bool by_a = written_by_a(p_, number);
            const bool early = p_.in_place || straight_;  // the last result is written
            const bool plus = p_.biased && here_.share == 0;
            if (early && !room(by_a)) {
                return false;
            }
            if (
                plus && number % serves == 0 &&
                !NN_TIMED(kToken, has_tokens(compute_, told_))
            ) {
                return false;
            }
            bias_ = arena_ + p_.at_bias + (p_.joined ? kOnesBytes : 0);
            bias_ += (
                number / serves % bias_places(p_) * p_.block_n *
                tile_bytes(p_.bias.type)
            );
            // Whether the sums hold something: a share's first chunk can be empty.
            bool summed = plus && !p_.joined;
            if (summed) {
                start_with_bias(block);
            }
            for (uint32_t at = number * chunks; at < (number + 1) * chunks; ++at) {
                if (takes_turns(p_) && !select_until(at + p_.slots_a)) {
                    return false;
                }
                const Chunk chunk(p_, here_, at);
                if (!chunk.empty()) {
                    NN_EVENT(kStarts, at);
                    if (!multiply(chunk, at, summed, plus && p_.joined && !summed)) {
                        return false;
                    }
                    summed = true;
                }
                if (
                    (
                        (at + 1) % served(p_, p_.held_a) == 0 && !feed_a_.drop(compute_)
                    ) ||
                    ((at + 1) % served(p_, p_.held_b) == 0 && !feed_b_.drop(compute_))
                ) {
                    return false;
                }
            }
            if (plus && (number + 1) % serves == 0) {
                cb_pop_front(told_, 1);
            }
            return (
                (straight_ || add_up(block)) && (early || room(by_a)) &&
                (straight_ || finish(block, place_at(by_a))) && give_out(by_a)
            );
        }

        uint32_t places(bool by_a) const {
            return by_a ? p_.places_a : p_.places_b;
        }

        // Where this mover's next result goes.
        uint32_t place_at(bool by_a) const {
            const uint32_t place = (
                (by_a ? 0 : p_.places_a) + made_[by_a] % places(by_a)
            );
            return (
                arena_ + p_.at_out + place * place_tiles(p_) * tile_bytes(p_.out.type)
            );
        }

        bool room(bool by_a) {
            const uint32_t buffer = by_a ? ready_.made_a : ready_.made;
            const uint32_t tokens = kMadeTokens / places(by_a);
            return NN_TIMED(kRoom, has_room(compute_, buffer, tokens));
        }

        bool give_out(bool by_a) {
            const uint32_t buffer = by_a ? ready_.made_a : ready_.made;
            cb_push_back(buffer, kMadeTokens / places(by_a));
            ++made_[by_a];
            return true;
        }

        bool pushed(uint32_t buffer) {
            if (!has_room(compute_, buffer)) {
                return false;
            }
            cb_push_back(buffer, 1);
            return true;
        }

        // Tells unpack that pack has written what it reads next.
        bool packed() {
            NN_SPAN(kUnits);
            if (!pushed(ready_.packed) || !has_tokens(compute_, ready_.packed)) {
                return false;
            }
            cb_pop_front(ready_.packed, 1);
            return true;
        }

        // Copies `count` tiles from `from` of buffer `in` to `to` of `out`, transposed
        // or as they are.
        __attribute__((noinline, noclone)) void copy(
            uint32_t in,
            uint32_t from,
            uint32_t out,
            uint32_t to,
            uint32_t count,
            bool turned = false,
            bool ends = false
        ) {
            settle();
            read_at(in, from);
            write_at(out, to);
            const uint32_t pairs = ends ? p_.pairs : 0;
            const bool spare = ends && p_.tail == Tail::Gelu && pairs == 0;
            const uint32_t most = kDstTiles - spare;
            for (uint32_t at = 0; at < count; at += most) {
                const uint32_t n = count - at < most ? count - at : most;
                if (turned) {
                    copy_init(in);
                }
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
                if (ends) {
                    end(n);
                }
                for (uint32_t i = 0; i < n; i += 1 + pairs) {
                    pack_tile<true>(i, out, (at + i) >> pairs);
                }
                tile_regs_release();
            }
        }

        // `tail` of the first `tiles` tiles of the half of Dst that math has handed to
        // pack, by pack: math multiplies into the other half meanwhile. A gelu needs
        // the last tile for itself. With pairs each other tile is made
        // its product with `tail` of the next one.
        void end(uint32_t tiles) {
#if defined(TRISC_PACK)
            const Tail tail = p_.tail;
            TTI_SEMWAIT(
                p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                semaphore::t6_sem(semaphore::MATH_PACK),
                p_stall::STALL_ON_ZERO
            );
            ckernel::math::set_dst_write_addr<
                DstTileShape::Tile32x32,
                UnpackDestination::SrcRegs>(0);
            for (uint8_t i = 0; i < tiles; i += 1 + p_.pairs) {
                const Operand y(i + p_.pairs, nullptr);
                if (tail == Tail::Gelu && p_.pairs != 0) {
                    times_gelu(i * kVectors, y.at);
                    continue;
                }
                if (tail == Tail::Gelu) {
                    gelu_short(y.at, y, (kDstTiles - 1) * kVectors, false);
                } else if (tail == Tail::Silu) {
                    silu_short(y.at, y, false);
                } else if (tail == Tail::Relu) {
                    relu_short(y.at);
                }
                if (p_.pairs != 0) {
                    times(i * kVectors, y.at);
                }
            }
            TTI_STALLWAIT(
                p_stall::STALL_SYNC | p_stall::STALL_PACK, p_stall::WAIT_SFPU
            );
#endif
        }

        // Math goes on once pack has done with the vector unit.
        void leave_vectors() {
            PACK((ckernel::tensix_sync()));
            PACK((compute_.hand(ckernel::ThreadId::MathThreadId, 1)));
            MATH((compute_.handed(ckernel::ThreadId::PackThreadId)));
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

        // The chunk's tiles of what is gathered, at `made`: each a sum of patterns of
        // zeros and ones times tiles of the source at `from`, whose values stay as they
        // are.
        __attribute__((noinline)) bool select(
            const Chunk& chunk, uint32_t from, uint32_t made
        ) {
            settle();
            const bool of_b = p_.gather == kOfB;
            // Math reads the table's counts too, and has no buffer's address, so not
            // the arena's either: unpack tells it where.
            uint32_t table = part_at(p_, arena_, from, chunk.block.row_block);
            UNPACK((compute_.hand(ckernel::ThreadId::MathThreadId, table)));
            MATH((table = compute_.handed(ckernel::ThreadId::UnpackThreadId)));
            invalidate_l1_cache();
            const uint32_t left = formats_.b4, right = formats_.a[0];
            const uint32_t patterns = table + p_.patterns;
            const Band& columns = chunk.block.columns;
            const Band held = of_b ? channels_of(p_, columns) : chunk.channels;
            const uint32_t lines = of_b ? chunk.channels.count : chunk.block.rows.count;
            const uint32_t taps = of_b ? p_.fan : chunk.taps.count;
            const uint32_t line = held.count * tile_bytes(kBf16);
            const uint32_t* at = (reinterpret_cast<const uint32_t*>(uintptr_t(table)));
#if !defined(TRISC_PACK)
            at += at[takes_turns(p_) ? 0 : chunk.piece];
            at += 1 + *at;
#endif
            set_formats(left, right, right);
            pack_reconfig_l1_acc(0);
            write_at(right, made);
            uint32_t shape = 0;
            for (uint32_t tile = 0; tile < lines * taps; ++tile) {
#if defined(TRISC_PACK)
                const uint32_t count = 0;  // not pack's, which does not wait for them
#else
                const uint32_t count = *at++;
#endif
                // Its channels side by side, or those of b's columns `taps` apart.
                uint32_t c = 0, end = held.count, to = tile * end, step = 1;
                if (of_b) {
                    const uint32_t row = tile / taps, tap = tile - row * taps;
                    const uint32_t before = columns.first - held.first * taps;
                    c = tap < before;
                    end -= (end - 1) * taps + tap >= before + columns.count;
                    to = (tap - before) * lines + row;
                    step = taps * lines;
                }
                for (; c < end; c += kDstTiles) {
                    const uint32_t some = end - c;
                    const uint32_t wide = some < kDstTiles ? some : kDstTiles;
                    if (wide != shape) {
                        shape = wide;
                        set_units(left, right, 2, 0, wide, 1, 1);
                    }
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < count; ++k) {
                        UNPACK(({
                            read_at(left, patterns + (at[k] >> 16) * kPatternBytes);
                            read_at(
                                right,
                                from + (at[k] & 0xFFFF) * line + c * tile_bytes(kBf16)
                            );
                            llk_unpack_AB_matmul(left, right, 0, 0, wide, 1, 1);
                        }));
                        MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(
                            0, wide, 1
                        )));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < wide; ++i) {
                        pack_tile<true>(i, right, to + (c + i) * step);
                    }
                    tile_regs_release();
                }
                at += count;
            }
            return packed();
        }

        // Makes this core's chunks of a up to number `last`, for its whole row. The
        // plan alone says when, or the three CPUs could differ; `slots_a` ahead of the
        // products no core waits for one that waits for it.
        bool select_until(uint32_t last) {
            const uint32_t cores = here_.a.count();
            for (; next_ <= last && next_ < chunks_of(p_); next_ += cores) {
                const Chunk chunk(p_, here_, next_);
                if (chunk.block.rows.count * chunk.inner() == 0) {
                    continue;
                }
                const uint32_t stage = next_ / cores % p_.stages_a;
                const uint32_t from = arena_ + p_.at_raw + stage * raw_bytes(p_);
                const uint32_t made = arena_ + p_.stage_a + stage * p_.chunk_a;
                // `words` tells of source tiles, `selected` of the chunk.
                if (
                    !NN_TIMED(kToken, has_tokens<true>(compute_, ready_.words)) ||
                    !select(chunk, from, made) || !pushed(ready_.selected)
                ) {
                    return false;
                }
                cb_pop_front(ready_.words, 1);
            }
            return true;
        }

        // `count` tiles of buffer `in` as fp32 tiles at `to`, transposed or as they
        // are.
        bool widen(
            uint32_t in, uint32_t from, uint32_t to, uint32_t count, bool turned
        ) {
            reconfig_data_format_srca(in);
            pack_reconfig_data_format(formats_.sums);
            pack_reconfig_l1_acc(0);
            copy_init(in);
            copy(in, from, formats_.sums, to, count, turned);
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
                    read_at(right, b + j * inner * kSumBytes);
                    copy_init(left);
                    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
                    tile_regs_acquire();
                    MATH((clear_partial_sums()));
                    for (uint32_t k = 0; k < inner; ++k) {
                        copy_tile(left, k, 0);
                        copy_tile(right, k, 1);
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

        // The units set for subblocks of `high` lines of what SrcB takes and `wide` of
        // SrcA's, where they are not. b's tiles lie as a's do, a line's channels side
        // by side: the next line is `inner` tiles on. `all`: with all bits of SrcB.
        void start(uint32_t wide, uint32_t high, uint32_t inner, bool all) {
            const uint32_t shape = inner << 16 | high << 8 | uint32_t(all) << 7 | wide;
            if (shape == shape_) {
                return;
            }
            shape_ = shape;
            const uint32_t turned = p_.flipped || p_.b.turned;
            uint32_t phases = p_.fidelity != kHiFi4 ? 3 : 4;
            if (p_.fidelity == kHiFi2 && !all) {
                phases = 2;
            }
            uint32_t left = in0_, right = in1_;
            MATH((left = a_, right = b_));
            set_units(left, right, phases, turned, wide, high, inner);
        }

        // For products of buffer `left`, in SrcB, and `right`, in SrcA, whose next line
        // is `inner` tiles on.
        __attribute__((noinline, noclone)) static void set_units(
            uint32_t left,
            uint32_t right,
            uint32_t phases,
            uint32_t turned,
            uint32_t wide,
            uint32_t high,
            uint32_t inner
        ) {
            UNPACK((llk_unpack_AB_matmul_init(left, right, turned, wide, high, inner)));
            UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(right, inner)));
            if (phases == 2) {
                MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE>(
                    left, right, turned, wide, high
                )));
            } else if (phases == 3) {
                MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE>(
                    left, right, turned, wide, high
                )));
            } else {
                MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(
                    left, right, turned, wide, high
                )));
            }
        }

        // The formats of these, packed to buffer `out`.
        __attribute__((noinline, noclone)) static void set_formats(
            uint32_t left, uint32_t right, uint32_t out
        ) {
            reconfig_data_format<SrcOrder::Reverse>(left, right);
            pack_reconfig_data_format(out);
        }

        // The units are set for something else next.
        void settle() {
            if (shape_ != 0) {
                UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(in1_, 1)));
                shape_ = 0;
            }
        }

        // One more channel in Dst: ones in column 0, the same tile for every row, times
        // the bias in row 0, one tile a column; in a flipped product the bias in column
        // 0, and what seven bits leave of it in column 1.
        void add_bias(uint32_t n, uint32_t wide, uint32_t high, uint32_t inner) {
            UNPACK(({
                const uint32_t a = get_local_cb_interface(a_).fifo_rd_ptr;
                const uint32_t b = get_local_cb_interface(b_).fifo_rd_ptr;
                const uint32_t left = p_.flipped ? n : 0, step = p_.flipped;
                read_at(a_, arena_ + p_.at_bias);
                read_at(b_, bias_);
                llk_unpack_AB_matmul_set_in1_column_stride(in1_, 1 - step);
                TT_SETDMAREG(0, step, 0, LO_16(p_gpr_unpack::KT_DIM));
                llk_unpack_AB_matmul(in0_, in1_, left, n - left, wide, high, step);
                TT_SETDMAREG(0, LOWER_HALFWORD(inner), 0, LO_16(p_gpr_unpack::KT_DIM));
                llk_unpack_AB_matmul_set_in1_column_stride(in1_, inner);
                get_local_cb_interface(a_).fifo_rd_ptr = a;
                get_local_cb_interface(b_).fifo_rd_ptr = b;
            }));
            MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(0, wide, high)));
        }

        // The chunk's subblocks of `rows` and columns `some`, all of one shape; `plus`:
        // and the bias; `all`: as start() says. False: gave up.
        __attribute__((noinline)) bool part(
            const Chunk& chunk,
            const Band& rows,
            const Band& some,
            uint32_t high,
            uint32_t wide,
            bool plus,
            bool all
        ) {
            if (rows.count == 0 || some.count == 0) {
                return true;
            }
            const uint32_t columns = chunk.block.columns.count, inner = chunk.inner();
            const uint32_t out = straight_ ? out_ : formats_.sums;
            const bool flipped = p_.flipped;
            const uint32_t pairs = straight_ ? p_.pairs : 0;  // of sums, one result
            const uint32_t across = flipped ? high : wide, down = flipped ? wide : high;
            start(across, down, inner, all);
            for (uint32_t m = rows.first; m < rows.first + rows.count; m += high) {
                if (!NN_TIMED(kChunkA, feed_a_.need(compute_, (m + high) * inner))) {
                    return false;
                }
                for (uint32_t n = some.first; n < some.first + some.count; n += wide) {
                    if (!NN_TIMED(
                        kChunkB, feed_b_.need(compute_, (n + wide) * inner)
                    )) {
                        return false;
                    }
                    tile_regs_acquire();
                    if (plus) {
                        add_bias(n, across, down, inner);
                    }
                    const uint32_t left = (flipped ? n : m) * inner;
                    const uint32_t right = (flipped ? m : n) * inner;
                    const uint32_t in0 = in0_, in1 = in1_;  // read once from L1
                    for (uint32_t k = 0; k < inner; ++k) {
                        UNPACK((llk_unpack_AB_matmul(
                            in0, in1, left + k, right + k, across, down, inner
                        )));
                        MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(
                            0, across, down
                        )));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if (straight_ && ends_) {
                        end(high * wide);
                    }
                    for (uint32_t i = 0; i < high; ++i) {
                        for (uint32_t j = 0; j < wide; j += 1 + pairs) {
                            const uint32_t at = flipped ? j * high + i : i * wide + j;
                            const uint32_t to = (m + i) * columns + n + j;
                            pack_tile<true>(at, out, to >> pairs);
                        }
                    }
                    tile_regs_release();
                }
            }
            return true;
        }

        // Chunk `at` into the sums, or into a result: `more` onto what they hold,
        // `plus` with the bias.
        bool multiply(const Chunk& chunk, uint32_t at, bool more, bool plus) {
            const uint32_t rows = chunk.block.rows.count, inner = chunk.inner();
            const uint32_t columns = chunk.block.columns.count;
            uint32_t a = (
                arena_ + p_.at_a + at / served(p_, p_.held_a) % p_.slots_a * p_.chunk_a
            );
            uint32_t b = (
                arena_ + p_.at_b + at / served(p_, p_.held_b) % p_.slots_b * p_.chunk_b
            );
            const bool wide_sums = p_.fidelity == kVector;
            if (wide_sums || p_.a.turned) {
                if (
                    !NN_TIMED(kChunkA, feed_a_.need(compute_, rows * inner)) ||
                    (
                        wide_sums &&
                        !NN_TIMED(kChunkB, feed_b_.need(compute_, columns * inner))
                    )
                ) {
                    return false;
                }
            }
            if (wide_sums) {
                return multiply_wide(chunk, a, b, more);
            }
            if (selects_a(p_) && !takes_turns(p_)) {
                const uint32_t made = arena_ + p_.at_turned;
                if (
                    !NN_TIMED(kChunkA, feed_a_.need(compute_, 1)) ||
                    !select(chunk, a, made)
                ) {
                    return false;
                }
                a = made;
            }
            if (selects_b(p_)) {
                // One chunk may serve many blocks, and is selected for the first.
                const uint32_t made = arena_ + p_.at_turned_b;
                if (
                    at % served(p_, p_.held_b) == 0 &&
                    (
                        !NN_TIMED(kChunkB, feed_b_.need(compute_, 1)) ||
                        !select(chunk, b, made)
                    )
                ) {
                    return false;
                }
                b = made;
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
            write_at(
                out,
                straight_
                    ? place_at(written_by_a(p_, chunk.number()))
                    : arena_ + p_.at_sum
            );
            if (shape_ == 0) {
                set_formats(in0_, in1_, out);
            }
            pack_reconfig_l1_acc(more);
            const uint32_t high = p_.sub_m, wide = p_.sub_n;
            // A column of ones comes last, its sums with all bits of a.
            const uint32_t last = has_totals(p_, chunk.block.columns);
            const uint32_t many = columns - last;
            const uint32_t m = rows - rows % high, n = many - many % wide;
            for (uint32_t i = 0; i < 4 + 2 * last; ++i) {
                const bool bottom = i < 4 ? i >> 1 : i & 1, ones = i >= 4;
                const Band down = bottom ? Band{m, rows - m} : Band{0, m};
                const Band across = ones ? Band{many, 1}
                    : i & 1              ? Band{n, many - n}
                                         : Band{0, n};
                if (!part(
                    chunk,
                    down,
                    across,
                    bottom ? rows - m : high,
                    i & 1 || ones ? across.count : wide,
                    plus,
                    ones
                )) {
                    return false;
                }
            }
            return true;
        }

        // Adds the sums the group's other cores sent for this core's share.
        void add(const Band& own) {
            const uint32_t place = place_sums(p_);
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
        }

        // Adds `plus` to this core's share; a flipped product's sums are transposes.
        void add_plus(const Band& own) {
            const bool wide = p_.plus_type == kFp32, turned = p_.flipped;
            const uint32_t in = wide ? formats_.sums : formats_.a[0];
            reconfig_data_format_srca(in);
            copy_init(in, turned && !wide, turned && !wide);
            pack_reconfig_data_format(formats_.sums);
            pack_reconfig_l1_acc(1);
            copy(
                in,
                arena_ + plus_place(p_, here_),
                formats_.sums,
                arena_ + p_.at_sum + own.first * kSumBytes,
                own.count,
                turned && wide
            );
        }

        // This core's share of the block's sums times the factors of their columns, in
        // place: up to three tiles a time beside the tile that has the factors of all.
        __attribute__((noinline, noclone)) void scale(
            const ProductBlock& block, const Band& own
        ) {
            constexpr uint32_t kFactors = kDstTiles - 1;
            const uint32_t sums = formats_.sums, wide = block.columns.count;
            const uint32_t behind = uint32_t(p_.block_m) * p_.block_n;  // scale_place()
            settle();
            pack_reconfig_l1_acc(0);  // to the sums' format it is set already
            read_at(sums, arena_ + p_.at_sum);
            write_at(sums, arena_ + p_.at_sum);
            const uint32_t end = own.first + own.count;
            uint32_t row = own.first / wide, column = own.first - row * wide;
            for (uint32_t tile = own.first, n; tile < end; tile += n) {
                const uint32_t first = scale_of(p_, block, row) * wide + column;
                n = kScalesTile - first % kScalesTile;
                n = n < kFactors ? n : kFactors;
                n = n < wide - column ? n : wide - column;
                n = n < end - tile ? n : end - tile;
                tile_regs_acquire();
                for (uint32_t i = 0; i <= n; ++i) {
                    copy_tile(
                        sums,
                        i < n ? tile + i : behind + first / kScalesTile,
                        i < n ? i : kFactors
                    );
                }
                tile_regs_commit();
                tile_regs_wait();
#if defined(TRISC_PACK)
                TTI_SEMWAIT(
                    p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                    semaphore::t6_sem(semaphore::MATH_PACK),
                    p_stall::STALL_ON_ZERO
                );
                ckernel::math::set_dst_write_addr<
                    DstTileShape::Tile32x32,
                    UnpackDestination::SrcRegs>(0);
                for (uint32_t i = 0; i < n; ++i) {
                    times_columns(i, kFactors, first % kScalesTile + i);
                }
                TTI_STALLWAIT(
                    p_stall::STALL_SYNC | p_stall::STALL_PACK, p_stall::WAIT_SFPU
                );
#endif
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, sums, tile + i);
                }
                tile_regs_release();
                column += n;
                if (column == wide) {
                    column = 0;
                    ++row;
                }
            }
        }

        // The block's sums are whole: with the others' for this core's share of tiles,
        // taken times their factors and with `plus`.
        __attribute__((always_inline)) bool add_up(const ProductBlock& block) {
            const bool shared = here_.shares > 1;
            if (!(shared ? pushed(ready_.summed) : packed())) {
                return false;
            }
            if (!shared && !p_.adds) {
                return true;
            }
            const Band own = sums_of(p_, block, here_.shares, here_.share);
            if (shared && !NN_TIMED(kToken, has_tokens(compute_, ready_.came))) {
                return false;
            }
            if (shared || p_.scaled) {
                reconfig_data_format_srca(formats_.sums);
                copy_init(formats_.sums);
            }
            if (shared) {
                add(own);
            }
            if (p_.adds) {
                if (!NN_TIMED(kToken, has_tokens(compute_, ready_.plus))) {
                    return false;
                }
                if (p_.scaled) {
                    if (shared && !packed()) {
                        return false;
                    }
                    scale(block, own);
                }
                add_plus(own);
            }
            if (!packed()) {
                return false;
            }
            if (shared) {
                cb_pop_front(ready_.came, 1);
            }
            if (p_.adds) {
                cb_pop_front(ready_.plus, 1);
            }
            return true;
        }

        // The result made of the sums, at `to`.
        bool finish(const ProductBlock& block, uint32_t to) {
            const Band own = sums_of(p_, block, here_.shares, here_.share);
            reconfig_data_format_srca(formats_.sums);
            copy_init(formats_.sums);
            pack_reconfig_data_format(out_);
            pack_reconfig_l1_acc(0);
            const uint32_t from = arena_ + p_.at_sum + own.first * kSumBytes;
            const bool ends = ends_ && !p_.scaled;
            copy(formats_.sums, from, out_, to, own.count, p_.flipped, ends);
            if (ends_ && (p_.fidelity == kVector || (p_.biased && !p_.joined))) {
                leave_vectors();  // the next block's math takes it
            }
            return true;
        }

        // The block's sums begin as the bias, each column's tile in all rows.
        void start_with_bias(const ProductBlock& block) {
            settle();
            const uint32_t bias = p_.bias.type == kFp32 ? formats_.sums : formats_.a[0];
            const uint32_t wide = block.columns.count;
            reconfig_data_format_srca(bias);
            copy_init(bias);
            read_at(bias, bias_);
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
        const Ready& ready_;
        const uint32_t told_;  // the bias' token
        const Formats& formats_;
        uint8_t a_, b_, out_;
        uint8_t in0_, in1_;  // of these, what SrcB takes, and SrcA
        bool straight_;
        const bool ends_;  // the result is a function of the sums
        Feed feed_a_, feed_b_;
        uint32_t shape_ = 0;     // the units are set for these subblocks
        uint32_t bias_ = 0;      // the block's, in L1
        uint32_t made_[2] = {};  // results for mover B, for mover A
        uint32_t next_ = 0;      // the chunk of a that this core selects next
    };

    // Copies a command's words from where mover A's token says they are, an address for
    // each of `words`, on all three CPUs; the token goes when each has them.
    template <typename... Words>
    inline bool copy_words(km::Compute& compute, uint32_t buffer, Words&... words) {
        constexpr uint32_t count = sizeof...(Words);
        uint32_t at[count] = {};
        if (!has_tokens(compute, buffer)) {
            return false;
        }
        UNPACK((invalidate_l1_cache()));
        for (uint32_t i = 0; i < count; ++i) {
            UNPACK(({
                const uint32_t token = (
                    get_local_cb_interface(buffer).fifo_rd_ptr << cb_addr_shift
                );
                at[i] = l1_words(token)[i];
                compute.hand(ckernel::ThreadId::MathThreadId, at[i]);
                compute.hand(ckernel::ThreadId::PackThreadId, at[i]);
            }));
            MATH((at[i] = compute.handed(ckernel::ThreadId::UnpackThreadId)));
            PACK((at[i] = compute.handed(ckernel::ThreadId::UnpackThreadId)));
        }
        invalidate_l1_cache();
        const uint32_t* from = at;
        ((words = *reinterpret_cast<const Words*>(*from++)), ...);
        MATH((compute.hand(ckernel::ThreadId::UnpackThreadId, 1)));
        PACK((compute.hand(ckernel::ThreadId::UnpackThreadId, 1)));
        UNPACK((compute.handed(ckernel::ThreadId::MathThreadId)));
        UNPACK((compute.handed(ckernel::ThreadId::PackThreadId)));
        cb_pop_front(buffer, 1);
        return true;
    }

    // `core`: this core's number on its card; `place`: where the product lies (Seat).
    __attribute__((noinline)) inline bool make_product(
        km::Compute& compute,
        uint32_t core,
        uint32_t place,
        uint32_t arena,
        const Formats& formats,
        const Ready& ready
    ) {
        NN_PART();
        Product p;
        if (!copy_words(compute, ready.words, p)) {
            return false;
        }
        core = from_place(p, core, place);  // so do its groups' cores here
        const Seat here(p, core);
        return (
            !here.in || Multiplier(compute, p, here, core, arena, formats, ready).run()
        );
    }

}  // namespace nn
