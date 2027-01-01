"""Every kernel of the device as one program, so that its handlers share a core's
memory: the arena, which each command lays out itself, and the tokens. A size is a word
of a command, never of the build."""

import komorebi as km

from komorebi_nn.kernels.local import Local, arena_bytes


class Kernels(
    Local,
    compute={"enable_trisc2_rvv": "if_present", "fp32_dest_acc_en": True},
):
    """Local's moves, maps and reductions; `product`: out = a b + bias, a's tiles whole
    pages or made of its rows; `attention`: softmax(q k^T) v; `attention_backward`: its
    gradients, `attention_long_backward` those of long keys; `normalize_backward`: a
    normalisation's; `normalize_groups`: one of groups of columns,
    `normalize_groups_backward` its gradients; `window`: an image's pixels weighed, or
    the largest of them; `send`: pages of a tensor to any card; `poison`:
    the arena filled, to find what reads it unwritten; `clear`:
    runs once on every core after the load, before any other."""

    # The command's block; of an attention, then blocks of its mask.
    words: km.L1[km.u32, 2, 4] = km.own(push="mover_a", raw=True)
    # Tokens: parts of a, of b; a bias, by its mover (an attention's `bias_a`:
    # a step of keys that mover A read, not a core beside); sums packed, whole (an
    # attention's: a row's state, to be handed on), come; a chunk that compute selected
    # for its row (`words` says that its source tiles are here); what is added; an
    # attention's result (of its gradients, one of the two places for them); a product's
    # results for mover A, for mover B.
    ready_a: km.L1[km.u32, 16, 4] = km.own(push="mover_a", raw=True)
    ready_b: km.L1[km.u32, 16, 4] = km.own(push="mover_b", raw=True)
    bias: km.L1[km.u32, 2, 4] = km.own(push="mover_b", raw=True)
    bias_a: km.L1[km.u32, 16, 4] = km.own(push="mover_a", raw=True)
    packed: km.L1[km.u32, 2, 4] = km.own(push="pack", raw=True)
    stepped: km.L1[km.u32, 16, 4] = km.own(push="pack", raw=True)
    selected: km.L1[km.u32, 2, 4] = km.own(push="pack", raw=True)
    summed: km.L1[km.u32, 1, 4] = km.own(push="pack", raw=True)
    came: km.L1[km.u32, 1, 4] = km.own(push="mover_b", raw=True)
    plus: km.L1[km.u32, 1, 4] = km.own(push="mover_b", raw=True)
    made: km.L1[km.u32, 1, 4] = km.own(push="pack", raw=True)
    results_a: km.L1[km.u32, 16, 4] = km.own(push="pack", raw=True)
    results_b: km.L1[km.u32, 16, 4] = km.own(push="pack", raw=True)
    given: km.L1[km.u32, 2, 4] = km.own(push="pack", raw=True)
    # Formats: compute points these at tiles in the arena.
    a_bf16: km.L1[km.bf16, 1, 32, 32] = km.own(push=None)
    b_bf16: km.L1[km.bf16, 1, 32, 32] = km.own(push=None)
    b_bfp8: km.L1[km.bfp8_b, 1, 32, 32] = km.own(push=None)
    b_bfp4: km.L1[km.bfp4_b, 1, 32, 32] = km.own(push=None)
    sums: km.L1[km.fp32, 1, 32, 32] = km.own(push=None)
    factor_a: km.L1[km.fp32, 1, 32, 32] = km.own(push=None)
    factor_b: km.L1[km.fp32, 1, 32, 32] = km.own(push=None)

    @km.handler
    def product(self):
        """One nn::Product, the command's block; command.a2: its place on the grid."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../contract/movers.hpp"
            const km::Block block = movement.block(command);
            const uint32_t at = reinterpret_cast<uint32_t>(block.words);
            if (block.bytes < sizeof(nn::Product) || !nn::alone(movement, left_a)) {
                return false;
            }
            const nn::Product p = *reinterpret_cast<const nn::Product*>(at);
            return nn::bring_a(
                    movement,
                    p,
                    command.a2,
                    at,
                    get_write_ptr(arena),
                    get_write_ptr(cells),
                    words,
                    selected,
                    ready_a,
                    bias_a,
                    results_a,
                    [&] {
                        return nn::has_left(movement, command);
                    },
                    [&] {
                        return nn::wait_early(movement, command);
                    },
                    [&] {
                        return nn::wait_before(movement, command);
                    }
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.words,
                self.selected,
                self.ready_a,
                self.bias_a,
                self.results_a,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../contract/multiply.hpp"
            // not on the stack, of which pack has little to spare
            static constexpr nn::Formats kFormats{
                {a_bf16, factor_a}, {b_bf16, factor_b}, b_bfp8, b_bfp4, sums
            };
            static constexpr nn::Ready kReady{
                words, ready_a, ready_b, packed, summed, came, results_b, 0,
                bias, results_a, bias_a, plus, selected
            };
            nn::make_product(
                compute,
                rank,
                command.a2,
                nn::address_of(arena),
                kFormats,
                kReady
            );
            """,
            takes=[
                self.arena,
                self.words,
                self.ready_a,
                self.ready_b,
                self.bias,
                self.bias_a,
                self.packed,
                self.summed,
                self.came,
                self.plus,
                self.selected,
                self.results_a,
                self.results_b,
                self.a_bf16,
                self.b_bf16,
                self.b_bfp8,
                self.b_bfp4,
                self.factor_a,
                self.factor_b,
                self.sums,
                rank,
            ],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../contract/movers.hpp"
            const km::Block block = movement.block(command);
            if (block.bytes < sizeof(nn::Product)) {
                return false;
            }
            const nn::Product p = *reinterpret_cast<const nn::Product*>(
                reinterpret_cast<uint32_t>(block.words)
            );
            return nn::bring_b(
                    movement,
                    p,
                    command.a2,
                    get_write_ptr(arena),
                    get_write_ptr(cells),
                    ready_b,
                    {bias, summed, came, results_b, plus},
                    [&] {
                        return nn::has_left(movement, command);
                    },
                    [&] {
                        return nn::wait_early(movement, command);
                    },
                    [&] {
                        return nn::enter(movement, command);
                    }
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.ready_b,
                self.bias,
                self.summed,
                self.came,
                self.plus,
                self.results_b,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler
    def attention(self):
        """One nn::Attention, the command's block."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../attention/flow_movers.hpp"
            const km::Block block = movement.block(command);
            const uint32_t at = reinterpret_cast<uint32_t>(block.words);
            if (block.bytes != sizeof(nn::Attention)) {
                return false;
            }
            const nn::Attention p = *reinterpret_cast<const nn::Attention*>(at);
            const auto before = [&] {
                return nn::wait_before(movement, command);
            };
            return nn::alone(movement, left_a) && nn::bring_keys(
                    movement,
                    p,
                    at,
                    get_write_ptr(arena),
                    get_write_ptr(flow) + command.a6 * nn::kFlowLine,
                    words,
                    ready_a,
                    bias_a,
                    before
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.flow,
                self.words,
                self.ready_a,
                self.bias_a,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../attention/attend.hpp"
            // not on the stack, of which pack has little to spare
            static constexpr nn::Formats kFormats{
                {a_bf16, factor_a}, {b_bf16, factor_b}, b_bfp8, b_bfp4, sums
            };
            static constexpr nn::Ready kReady{
                words, ready_a, ready_b, packed, summed, came, made, stepped,
                0, 0, 0, 0, 0, bias_a
            };
            nn::make_attention(
                compute,
                rank,
                nn::address_of(arena),
                kFormats,
                kReady
            );
            """,
            takes=[
                self.arena,
                self.words,
                self.ready_a,
                self.ready_b,
                self.bias_a,
                self.packed,
                self.stepped,
                self.summed,
                self.came,
                self.made,
                self.a_bf16,
                self.b_bf16,
                self.b_bfp8,
                self.b_bfp4,
                self.factor_a,
                self.factor_b,
                self.sums,
                rank,
            ],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../attention/flow_movers.hpp"
            const km::Block block = movement.block(command);
            if (block.bytes != sizeof(nn::Attention)) {
                return false;
            }
            const nn::Attention p = *reinterpret_cast<const nn::Attention*>(
                reinterpret_cast<uint32_t>(block.words)
            );
            const auto before = [&] {
                return nn::wait_before(movement, command);
            };
            const uint32_t words = get_write_ptr(flow) + command.a6 * nn::kFlowLine;
            if (!nn::bring_values(
                    movement,
                    p,
                    get_write_ptr(arena),
                    words,
                    ready_b,
                    came,
                    summed,
                    made,
                    before
                ) || !nn::leave(movement, left_a, left_b)) {
                return false;
            }
            nn::clear_flow(words);
            """,
            takes=[
                self.arena,
                self.flow,
                self.ready_b,
                self.came,
                self.summed,
                self.made,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def attention_backward(self):
        """One nn::AttentionBackward, the command's block."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../attention/backward_movers.hpp"
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const km::Block block = movement.block(command);
            const uint32_t at = reinterpret_cast<uint32_t>(block.words);
            if (block.bytes != sizeof(nn::AttentionBackward)) {
                return false;
            }
            const auto p = *reinterpret_cast<const nn::AttentionBackward*>(at);
            return nn::bring_backward_rows(
                    movement,
                    p,
                    at,
                    get_write_ptr(arena),
                    words,
                    ready_a
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.words,
                self.ready_a,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../attention/backward.hpp"
            // not on the stack, of which pack has little to spare
            static constexpr nn::Formats kFormats{
                {a_bf16, factor_a}, {b_bf16, factor_b}, b_bfp8, b_bfp4, sums
            };
            static constexpr nn::Ready kReady{
                words, ready_a, ready_b, packed, summed, came, made
            };
            nn::make_backward(
                compute,
                rank,
                nn::address_of(arena),
                kFormats,
                kReady,
                given
            );
            """,
            takes=[
                self.arena,
                self.words,
                self.ready_a,
                self.ready_b,
                self.packed,
                self.summed,
                self.came,
                self.made,
                self.given,
                self.a_bf16,
                self.b_bf16,
                self.b_bfp8,
                self.b_bfp4,
                self.factor_a,
                self.factor_b,
                self.sums,
                rank,
            ],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../attention/backward_movers.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            const km::Block block = movement.block(command);
            if (block.bytes != sizeof(nn::AttentionBackward)) {
                return false;
            }
            const auto p = *reinterpret_cast<const nn::AttentionBackward*>(
                reinterpret_cast<uint32_t>(block.words)
            );
            return nn::bring_backward_keys(
                    movement,
                    p,
                    get_write_ptr(arena),
                    get_write_ptr(cells),
                    ready_b,
                    made,
                    given,
                    summed,
                    came
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.ready_b,
                self.made,
                self.given,
                self.summed,
                self.came,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def attention_long_backward(self):
        """One nn::LongBackward, the command's block."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../attention/long_movers.hpp"
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const km::Block block = movement.block(command);
            const uint32_t at = reinterpret_cast<uint32_t>(block.words);
            if (block.bytes != sizeof(nn::LongBackward)) {
                return false;
            }
            const nn::LongBackward p = *reinterpret_cast<const nn::LongBackward*>(at);
            return nn::bring_long_rows(
                    movement,
                    p,
                    at,
                    get_write_ptr(arena),
                    words,
                    ready_a
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.words,
                self.ready_a,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../attention/long.hpp"
            // not on the stack, of which pack has little to spare
            static constexpr nn::Formats kFormats{
                {a_bf16, factor_a}, {b_bf16, factor_b}, b_bfp8, b_bfp4, sums
            };
            static constexpr nn::Ready kReady{
                words, ready_a, ready_b, packed, 0, 0, made
            };
            nn::make_long(
                compute,
                rank,
                nn::address_of(arena),
                kFormats,
                kReady
            );
            """,
            takes=[
                self.arena,
                self.words,
                self.ready_a,
                self.ready_b,
                self.packed,
                self.made,
                self.a_bf16,
                self.b_bf16,
                self.b_bfp8,
                self.b_bfp4,
                self.factor_a,
                self.factor_b,
                self.sums,
                rank,
            ],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../attention/long_movers.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            const km::Block block = movement.block(command);
            if (block.bytes != sizeof(nn::LongBackward)) {
                return false;
            }
            const nn::LongBackward p = *reinterpret_cast<const nn::LongBackward*>(
                reinterpret_cast<uint32_t>(block.words)
            );
            return nn::cast_long_blocks(
                    movement,
                    p,
                    get_write_ptr(arena),
                    get_write_ptr(cells),
                    ready_b,
                    made
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.ready_b,
                self.made,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def normalize_backward(self):
        """One nn::RowGrad, the command's block."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/grad_movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_gradients(movement, block, at, work, freed, rank, size) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.freed,
                rank,
                size,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../norm/grad_compute.hpp"
            nn::make_gradients(compute, rank, work, done, ready_b);
            """,
            takes=[self.work, self.done, self.ready_b, rank],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/grad_movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena), words = get_write_ptr(cells);
            return nn::write_gradients(
                    movement, block, at, words, done, freed, ready_b
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.done,
                self.freed,
                self.ready_b,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def normalize_groups(self):
        """One nn::GroupNorm, the command's block."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/group_movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_groups<nn::GroupNorm>(
                movement, block, at, get_write_ptr(cells), work, drained, freed, rank
            ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.work,
                self.drained,
                self.freed,
                rank,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../norm/group_compute.hpp"
            nn::make_groups(compute, {work, done, drained});
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/group_movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::write_groups<nn::GroupNorm>(
                movement,
                block,
                get_write_ptr(arena),
                get_write_ptr(cells),
                done,
                freed,
                ready_b
            ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.done,
                self.freed,
                self.ready_b,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def normalize_groups_backward(self):
        """One nn::GroupGrad, the command's block."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/group_movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_groups<nn::GroupGrad>(
                movement, block, at, get_write_ptr(cells), work, drained, freed, rank
            ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.work,
                self.drained,
                self.freed,
                rank,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../norm/group_grad_compute.hpp"
            nn::make_group_gradients(compute, rank, {work, done, drained}, ready_b);
            """,
            takes=[self.work, self.done, self.drained, self.ready_b, rank],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/group_movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::write_groups<nn::GroupGrad>(
                movement,
                block,
                get_write_ptr(arena),
                get_write_ptr(cells),
                done,
                freed,
                ready_b
            ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.done,
                self.freed,
                self.ready_b,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def window(self):
        """One nn::Window, the command's block."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../window/movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_window(movement, block, at, work, ready, drained,
                                   results_a, rank) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.ready,
                self.drained,
                self.results_a,
                rank,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../window/compute.hpp"
            nn::make_window(
                compute, rank, {work, orders, done, drained, results_a, a_bf16, b_bf16}
            );
            """,
            takes=[
                self.work,
                self.orders,
                self.done,
                self.drained,
                self.results_a,
                self.a_bf16,
                self.b_bf16,
                rank,
            ],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../window/movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::write_window(movement, block, at, ready, orders, done, rank) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.ready,
                self.orders,
                self.done,
                rank,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def poison(self):
        """The whole arena set to the command's first word. Gives up where a command
        before left a buffer in the middle whose places a product takes several at
        once."""
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/poison.hpp"
            if (!nn::alone(movement, left_a)) {
                return false;
            }
            nn::fill_arena(get_write_ptr(arena), kFieldArenaPageBytes, command.a0);
            if (!movement.wait([&] {
                return nn::at_first(results_a) && nn::at_first(results_b);
            })) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.results_a,
                self.results_b,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler
    def send(self):
        """This core's share of a run of pages of this card's tensor into any card's."""
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../exchange/send.hpp"
            const uint32_t at = get_write_ptr(arena);
            return nn::alone(movement, left_a) &&
                nn::send_pages(movement, command, at, ready, freed) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[self.arena, self.ready, self.freed, self.left_a, self.left_b],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../exchange/send.hpp"
            return nn::store_pages(movement, command, ready, freed) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[self.ready, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )


class KernelsOfSeveral(
    Kernels,
    compute={"enable_trisc2_rvv": "if_present", "fp32_dest_acc_en": True},
):
    """Kernels as a load over several cards has room for them."""

    arena: km.L1[km.u32, 1, arena_bytes(2) // 4] = km.own(push=None, raw=True)


def kernels_for(cards):
    """The program that a load over so many cards runs."""
    return Kernels if cards == 1 else KernelsOfSeveral
