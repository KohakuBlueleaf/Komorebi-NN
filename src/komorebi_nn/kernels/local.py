"""The kernels that work on each core's own pages: moves, maps and
reductions. One class, for they share a core's memory. The planners (plan/) pick the
handler and fill its block; no size, dtype or operation is known here."""

import komorebi as km
from komorebi_nn.kernels.arena import ARENA_WORDS


class Local(
    km.Program,
    compute={"enable_trisc2_rvv": "if_present", "fp32_dest_acc_en": True},
):
    """`copy`: any strided view, element by element where it must be. `pages`: a move
    of whole pages, which the movers do alone. `map`: a program of steps on elements.
    `reduce`: such a program's values gathered over dimensions."""

    arena: km.L1[km.u32, 1, ARENA_WORDS] = km.own(push=None, raw=True)  # */arena.hpp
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
            #include "../../move/read.hpp"
            const km::Block block = movement.block(command);
            if (block.bytes != sizeof(nn::Move)) {
                return false;
            }
            const nn::Move move = *reinterpret_cast<const nn::Move*>(
                reinterpret_cast<uint32_t>(block.words)
            );
            const uint32_t pages = move.count_m * move.count_tr * move.count_tc;
            const uint32_t at = get_write_ptr(arena);
            nn::Lists<km::Reader> lists(movement, at, nn::kMoveRoom, work, drained);
            nn::Mover<km::Reader> mover(
                movement, move, at, {work, done, freed, drained}, lists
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
            #include "../../common/copy.hpp"
            nn::copy_lists(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/write.hpp"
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
            #include "../../move/read.hpp"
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
            #include "../../common/write.hpp"
            if (!nn::write_slots(movement, ready, freed)) {
                return false;
            }
            """,
            takes=[self.ready, self.freed],
            on="mover_b",
        )

    @km.handler
    def map(self):
        """A program of steps on each element of its inputs."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../map/read.hpp"
            const km::Block block = movement.block(command);
            if (block.bytes == 0 || block.bytes > nn::kBlockBytes) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            const uint32_t words = (block.bytes + 3) / 4;
            for (uint32_t i = 0; i < words; ++i) {
                nn::l1_words(at + nn::kBlockAt)[i] = block.words[i];
            }
            const uint32_t pages = (
                reinterpret_cast<const nn::MapHead*>(at + nn::kBlockAt)->pages
            );
            nn::MapReader<km::Reader> reader(movement, at, {work, freed, drained});
            reader.run(pages * rank / size, pages * (rank + 1) / size);
            """,
            takes=[self.arena, self.work, self.freed, self.drained, rank, size],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../map/compute.hpp"
            using nn::MapCompute;
            nn::run_block<
                MapCompute<ckernel::DstSync::SyncFull>,
                MapCompute<ckernel::DstSync::SyncHalf>>(
                compute, {work, 0, drained}, done
            );
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/write.hpp"
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            """,
            takes=[self.done, self.freed],
            on="mover_b",
        )

    @km.handler
    def reduce(self):
        """A program's values gathered over some of their dimensions."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../reduce/read.hpp"
            const km::Block block = movement.block(command);
            if (block.bytes == 0 || block.bytes > nn::kBlockBytes) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            const uint32_t words = (block.bytes + 3) / 4;
            for (uint32_t i = 0; i < words; ++i) {
                nn::l1_words(at + nn::kBlockAt)[i] = block.words[i];
            }
            nn::FoldReader<km::Reader> reader(movement, at, {work, freed, drained});
            reader.run(rank, size);
            """,
            takes=[self.arena, self.work, self.freed, self.drained, rank, size],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../reduce/compute.hpp"
            using nn::FoldCompute;
            nn::run_block<FoldCompute, FoldCompute>(compute, {work, 0, drained}, done);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/write.hpp"
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            """,
            takes=[self.done, self.freed],
            on="mover_b",
        )
