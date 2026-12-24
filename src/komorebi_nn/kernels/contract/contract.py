"""Matrix products and convolutions: one handler for both, every size a word of the
command. The planner (plan/contract.hpp) picks its cores and blocks by time."""

import komorebi as km

from komorebi_nn.kernels.arena import ARENA_WORDS


class Contract(
    km.Program,
    compute={"enable_trisc2_rvv": "if_present", "fp32_dest_acc_en": True},
):
    """`product`: out = a b + bias, a's tiles whole pages or made of its rows.
    `clear`: runs once on every core after the load, before any product."""

    arena: km.L1[km.u32, 1, ARENA_WORDS] = km.own(push=None, raw=True)
    cells: km.L1[km.u32, 1, 256] = km.own(push=None, raw=True)  # contract/cells.hpp
    words: km.L1[km.u32, 1, 4] = km.own(push="mover_a", raw=True)  # the command's
    # Tokens: a chunk of a, of b; sums packed, whole, come; a block's result made.
    ready_a: km.L1[km.u32, 8, 4] = km.own(push="mover_a", raw=True)
    ready_b: km.L1[km.u32, 8, 4] = km.own(push="mover_b", raw=True)
    packed: km.L1[km.u32, 1, 4] = km.own(push="pack", raw=True)
    summed: km.L1[km.u32, 1, 4] = km.own(push="pack", raw=True)
    came: km.L1[km.u32, 1, 4] = km.own(push="mover_b", raw=True)
    made: km.L1[km.u32, 1, 4] = km.own(push="pack", raw=True)
    # Formats: compute points these at tiles in the arena.
    a_bf16: km.L1[km.bf16, 1, 32, 32] = km.own(push=None)
    b_bf16: km.L1[km.bf16, 1, 32, 32] = km.own(push=None)
    b_bfp8: km.L1[km.bfp8_b, 1, 32, 32] = km.own(push=None)
    b_bfp4: km.L1[km.bfp4_b, 1, 32, 32] = km.own(push=None)
    result: km.L1[km.bf16, 1, 32, 32] = km.own(push=None)
    sums: km.L1[km.fp32, 1, 32, 32] = km.own(push=None)
    factor_a: km.L1[km.fp32, 1, 32, 32] = km.own(push=None)
    factor_b: km.L1[km.fp32, 1, 32, 32] = km.own(push=None)

    @km.handler
    def clear(self):
        """The words other cores write set to zero."""
        km.cxx(
            """
            #include "../../cells.hpp"
            for (uint32_t i = 0; i < nn::kCells; ++i) {
                nn::set_cell(get_write_ptr(cells), i, 0);
            }
            """,
            takes=[self.cells],
            on="mover_a",
        )

    @km.handler
    def product(self):
        """One nn::Product, the command's block."""
        rank = self.rank
        km.cxx(
            """
            #include "../../movers.hpp"
            const km::Block block = movement.block(command);
            const uint32_t at = reinterpret_cast<uint32_t>(block.words);
            if (block.bytes != sizeof(nn::Product)) {
                return false;
            }
            const nn::Product p = *reinterpret_cast<const nn::Product*>(at);
            if (!nn::bring_a(
                    movement,
                    p,
                    at,
                    get_write_ptr(arena),
                    get_write_ptr(cells),
                    words,
                    ready_a
                )) {
                return false;
            }
            """,
            takes=[self.arena, self.cells, self.words, self.ready_a],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../multiply.hpp"
            nn::make_product(
                compute,
                rank,
                nn::address_of(arena),
                {{a_bf16, factor_a}, {b_bf16, factor_b}, b_bfp8, b_bfp4, sums, result},
                {words, ready_a, ready_b, packed, summed, came, made}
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
                self.a_bf16,
                self.b_bf16,
                self.b_bfp8,
                self.b_bfp4,
                self.factor_a,
                self.factor_b,
                self.sums,
                self.result,
                rank,
            ],
        )
        km.cxx(
            """
            #include "../../movers.hpp"
            const km::Block block = movement.block(command);
            if (block.bytes != sizeof(nn::Product)) {
                return false;
            }
            const nn::Product p = *reinterpret_cast<const nn::Product*>(
                reinterpret_cast<uint32_t>(block.words)
            );
            if (!nn::bring_b(
                    movement,
                    p,
                    get_write_ptr(arena),
                    get_write_ptr(cells),
                    ready_b,
                    {summed, came, made}
                )) {
                return false;
            }
            """,
            takes=[
                self.arena,
                self.cells,
                self.ready_b,
                self.summed,
                self.came,
                self.made,
            ],
            on="mover_b",
        )
