"""Strided moves: a view of one tensor written through a view of another. The planner
(plan/move.hpp) picks the handler and fills its block; no size is known to the build."""

import komorebi as km


class Move(
    km.Program, compute={"enable_trisc2_rvv": "if_present", "fp32_dest_acc_en": True}
):
    """`copy`: any strided view, element by element where it must be. `pages`: a move
    of whole pages, which the movers do alone."""

    arena: km.L1[km.u32, 1, 180224] = km.own(push=None, raw=True)  # move/lists.hpp
    work: km.L1[km.u32, 34, 16] = km.own(push="mover_a", raw=True)  # lists to copy
    done: km.L1[km.u32, 66, 16] = km.own(push="pack", raw=True)  # pages to write
    drained: km.L1[km.u32, 4, 16] = km.own(push="pack", raw=True)  # lists read
    ready: km.L1[km.u32, 66, 16] = km.own(push="mover_a", raw=True)  # pages to write
    freed: km.L1[km.u32, 66, 16] = km.own(push="mover_b", raw=True)  # slots to use

    @km.handler
    def copy(self):
        """A region of the output, its bytes gathered from strided runs of the input."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../read.hpp"
            const km::Block block = movement.block(command);
            if (block.bytes != sizeof(nn::Move)) {
                return false;
            }
            const nn::Move move = *reinterpret_cast<const nn::Move*>(
                reinterpret_cast<uint32_t>(block.words)
            );
            const uint32_t pages = move.count_m * move.count_tr * move.count_tc;
            nn::Mover<km::Reader> mover(
                movement, move, get_write_ptr(arena), {work, done, freed, drained}
            );
            mover.run(pages * rank / size, pages * (rank + 1) / size);
            """,
            takes=[
                self.arena,
                self.work,
                self.done,
                self.freed,
                self.drained,
                rank,
                size,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../copy.hpp"
            nn::copy_lists(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../write.hpp"
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            """,
            takes=[self.done, self.freed],
            on="mover_b",
        )

    @km.handler
    def pages(self):
        """Whole pages to other places."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../read.hpp"
            const km::Block block = movement.block(command);
            if (block.bytes != sizeof(nn::Move)) {
                return false;
            }
            const nn::Move move = *reinterpret_cast<const nn::Move*>(
                reinterpret_cast<uint32_t>(block.words)
            );
            const uint32_t pages = move.count_m * move.count_tr * move.count_tc;
            nn::read_pages(
                movement,
                move,
                get_write_ptr(arena),
                ready,
                freed,
                pages * rank / size,
                pages * (rank + 1) / size
            );
            """,
            takes=[self.arena, self.ready, self.freed, rank, size],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../write.hpp"
            if (!nn::write_slots(movement, ready, freed)) {
                return false;
            }
            """,
            takes=[self.ready, self.freed],
            on="mover_b",
        )
