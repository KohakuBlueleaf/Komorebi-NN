"""The kernels that work on each core's own pages: moves, maps and
reductions. One class, for they share a core's memory. The planners (plan/) pick the
handler and fill its block; no size, dtype or operation is known here."""

from pathlib import Path

import komorebi as km

MAP = Path(__file__).with_name("map")


def arena_bytes(cards):
    """Bytes of a core's arena in a load over so many cards: several leave less of L1,
    for the runtime's kernels between them. kArenaLeast (common/nn_abi.h) at least."""
    return 819200 if cards == 1 else 802816


def with_rare_steps(program):
    """`program`, a Local, with the code of a map's rare steps as two overlays:
    compute's part alone, which `map` loads and calls. Their numbers, one after the
    other, come after the handlers'."""
    number = max(each.number for each in program.overlays.values()) + 1
    program.defines["NN_RARE_STEPS"] = str(number)
    program.overlay("rare_steps", {"compute": MAP / "functions.cpp"}, number)
    special = {"compute": MAP / "special.cpp"}
    return program.overlay("special_steps", special, number + 1)


class Local(
    km.Program,
    compute={"enable_trisc2_rvv": "if_present", "fp32_dest_acc_en": True},
):
    """`copy` any strided view, `blocks` and `uneven_blocks` pages made of others, `map`
    steps on elements, `reduce` and `reduce_tiles` sums, `normalize` rows, `softmax`
    over them, `scatter` updates by an index, `sort` and `topk_tiles` orders, `search`
    places in sorted lines, `scan` and
    `scan_tiles` running sums, `nonzero` places, `nms` which boxes stay, `solve`
    triangular systems, `recode` block floats, `pool` windows' largest."""

    # laid out by each command, a family's own way: */arena.hpp
    arena: km.L1[km.u32, 1, arena_bytes(1) // 4] = km.own(push=None, raw=True)
    work: km.L1[km.u32, 34, 16] = km.own(push="mover_a", raw=True)  # lists to copy
    done: km.L1[km.u32, 66, 16] = km.own(push="pack", raw=True)  # pages to write
    drained: km.L1[km.u32, 4, 16] = km.own(push="pack", raw=True)  # lists read
    ready: km.L1[km.u32, 66, 16] = km.own(push="mover_a", raw=True)  # pages to write
    freed: km.L1[km.u32, 66, 16] = km.own(push="mover_b", raw=True)  # slots to use
    cells: km.L1[km.u32, 1, 352] = km.own(push=None, raw=True)  # contract/cells.hpp
    left_a: km.L1[km.u32, 1, 16] = km.own(push="mover_a", raw=True)  # common/leave.hpp
    left_b: km.L1[km.u32, 1, 16] = km.own(push="mover_b", raw=True)
    # A buffer's pointers live in the CPUs that use it: one pair of CPUs a buffer, in
    # every handler. scatter's jobs for pack, from mover B:
    orders: km.L1[km.u32, 66, 16] = km.own(push="mover_b", raw=True)
    # Words other cores write, which `clear` sets to zero: scatter/scatter.h.
    mail: km.L1[km.u32, 1, 2048] = km.own(push=None, raw=True)
    # attention/flow.h: words of others and of its movers, for each command in flight.
    flow: km.L1[km.u32, 8, 20] = km.own(push=None, raw=True)

    @km.handler
    def clear(self):
        """The words other cores write set to zero: after the first load, and after a
        program that had their place."""
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../contract/cells.hpp"
            #include "../../scatter/scatter.h"
            static_assert(nn::kCells * nn::kCellBytes <= kFieldCellsPageBytes);
            for (uint32_t i = 0; i < 8 * 20; ++i) {
                nn::l1_words(get_write_ptr(flow))[i] = 0;
            }
            for (uint32_t i = 0; i < nn::kCells * nn::kCellBytes / 4; ++i) {
                nn::l1_words(get_write_ptr(cells))[i] = 0;
            }
            // from the core's own page of zeros: a store a word takes 9 us
            const uint32_t to = get_write_ptr(mail);
            for (uint32_t at = 0; at < nn::kMailBytes; at += MEM_ZEROS_SIZE) {
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), to + at, MEM_ZEROS_SIZE);
            }
            noc_async_read_barrier();
            nn::begin_alone(left_a);
            """,
            takes=[self.cells, self.mail, self.flow, self.left_a],
            on="mover_a",
        )

    @km.handler
    def settle(self):
        """Before the load of another program: every core has left every command, and
        no buffer holds a token, as a load needs. Mover A's words are as after `clear`:
        they stay where the other program leaves them alone."""
        km.cxx(
            """
            #include "../../common/leave.hpp"
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            nn::begin_alone(left_a);
            """,
            takes=[self.left_a],
            on="mover_a",
        )

    @km.handler(overlay=True)
    def copy(self):
        """A region of the output, its bytes gathered from strided runs of the input."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../move/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            km::Reader& core = movement;
            const nn::MoveTokens tokens{work, done, freed, drained};
            const uint64_t outside = nn::outside_noc(command);
            return nn::read_move(core, block, at, tokens, rank, size, outside) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.done,
                self.freed,
                self.drained,
                rank,
                size,
                self.left_a,
                self.left_b,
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
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def lookup(self):
        """One nn::Lookup: rows or elements of tiles where an index says."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../lookup/movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            return nn::read_lookup(
                       movement,
                       block,
                       get_write_ptr(arena),
                       work,
                       drained,
                       freed,
                       rank,
                       size,
                       nn::outside_noc(command)
                   ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.drained,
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
            #include "../../lookup/pick.hpp"
            nn::look_up(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../lookup/movers.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::write_lookup(
                       movement,
                       block,
                       get_write_ptr(arena),
                       done,
                       freed,
                       nn::outside_noc(command)
                   ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[self.arena, self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler
    def blocks(self):
        """One nn::Blocks, the command's block: tiles turned, copies as loops."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../move/blocks.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            const nn::BlockTokens tokens{work, drained, freed};
            return nn::read_blocks(
                    movement, block, at, tokens, rank, size
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.drained,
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
            #include "../../move/turn.hpp"
            nn::move_blocks<false>(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../move/blocks.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::write_blocks(
                    movement, block, at, done, freed, rank, size
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.done,
                self.freed,
                rank,
                size,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def uneven_blocks(self):
        """One nn::Blocks, the command's block: copies that are no loops, by tables."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../move/blocks.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            const nn::BlockTokens tokens{work, drained, freed};
            return nn::read_blocks(
                    movement, block, at, tokens, rank, size
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.drained,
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
            #include "../../move/turn.hpp"
            nn::move_blocks<true>(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../move/blocks.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::write_blocks(
                    movement, block, at, done, freed, rank, size
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.done,
                self.freed,
                rank,
                size,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler
    def map(self):
        """A program of steps on each element of its inputs; command.a1: whole pages
        that go as they are, from mover to mover."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../map/read.hpp"
            const km::Block block = movement.block(command);
            const uint32_t at = get_write_ptr(arena), all = nn::kArenaLeast;
            km::Reader& core = movement;
            const nn::Way way(movement, left_a, freed, drained);
            // Without a part for this mover a load() looks at all five again: 1 us.
            const uint32_t control = movement.args().control;
            const auto load = [&](uint32_t which) {
                const uint32_t number = NN_RARE_STEPS + which;
                return (
                    km::overlay_members_held(control, number + KM_OVERLAY_SHIFT) ||
                    km::Overlay(movement, number).load()
                );
            };
            const auto before = [&] {
                return nn::wait_before(movement, command);
            };
            const nn::MapTokens tokens{work, freed, drained, ready};
            const uint32_t batches = command.a0;
            const bool as_they_are = command.a1 != 0;
            return nn::read_map(
                core,
                block,
                at,
                batches,
                all,
                way,
                tokens,
                as_they_are,
                command.sequence % 2 != 0,
                rank,
                size,
                load,
                before
            );
            """,
            takes=[
                self.arena,
                self.work,
                self.ready,
                self.freed,
                self.drained,
                rank,
                size,
                self.left_a,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../map/compute.hpp"
            using nn::MapCompute;
            if (command.a1 == 0) {
                nn::run_block<
                    MapCompute<ckernel::DstSync::SyncFull>,
                    MapCompute<ckernel::DstSync::SyncHalf>>(
                    compute, {work, 0, drained}, done, NN_RARE_STEPS
                );
            }
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            const bool as_they_are = command.a1 != 0;
            const uint32_t slots = as_they_are ? ready : done;
            // the last token: this mover is out of the command's room
            return nn::write_slots(movement, slots, freed, as_they_are) &&
                nn::give(movement, freed, 1);
            """,
            takes=[self.done, self.ready, self.freed],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def reduce(self):
        """A program's values gathered over some of their dimensions: what
        `reduce_tiles` does not take."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../reduce/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            km::Reader& core = movement;
            const nn::MapTokens tokens{work, freed, drained};
            const uint32_t words = get_write_ptr(cells);
            return nn::read_fold(core, block, at, words, tokens, rank, size) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.work,
                self.freed,
                self.drained,
                rank,
                size,
                self.left_a,
                self.left_b,
            ],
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
            #include "../../common/leave.hpp"
            #include "../../reduce/send.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena), words = get_write_ptr(cells);
            return nn::send_folds(movement, at, words, done, freed, rank, size) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.done,
                self.freed,
                rank,
                size,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler
    def reduce_tiles(self):
        """One nn::TileFold, the command's block: tiles as they lie summed, or their
        largest."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../reduce/tiles_read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena), words = get_write_ptr(cells);
            return nn::read_tiles(
                    movement, block, at, words, work, freed, rank, size
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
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
            #include "../../reduce/tiles_compute.hpp"
            nn::fold_tiles(compute, work, done);
            """,
            takes=[self.work, self.done],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../reduce/tiles_write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena), words = get_write_ptr(cells);
            return nn::write_tiles(movement, at, words, done, freed, rank, size) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.done,
                self.freed,
                rank,
                size,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler
    def normalize(self):
        """One nn::RowNorm, the command's block."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena), words = get_write_ptr(cells);
            return nn::read_rows(
                    movement, block, at, work, drained, freed, rank, size, words
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.work,
                self.drained,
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
            #include "../../norm/compute.hpp"
            nn::make_rows<nn::RowCompute>(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def softmax(self):
        """One nn::RowNorm, the command's block: `normalize` with other values."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena), words = get_write_ptr(cells);
            return nn::read_rows(
                    movement, block, at, work, drained, freed, rank, size, words
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.work,
                self.drained,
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
            #include "../../norm/softmax.hpp"
            nn::make_rows<nn::SoftmaxRows>(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def softmax_backward(self):
        """One nn::RowNorm, the command's block: a softmax's gradient."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_rows(
                    movement, block, at, work, drained, freed, rank, size
                ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.drained,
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
            #include "../../norm/softmax_grad.hpp"
            nn::make_rows<nn::SoftmaxGrad>(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def scatter(self):
        """One nn::Scatter, the command's block: mover A sends, mover B takes in."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../scatter/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            return nn::send_scatter(
                       movement,
                       block,
                       command.sequence,
                       movement.args().me - rank,
                       get_write_ptr(arena),
                       get_write_ptr(mail),
                       ready,
                       drained,
                       rank,
                       nn::outside_noc(command)
                   ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.mail,
                self.ready,
                self.drained,
                rank,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../scatter/compute.hpp"
            nn::apply_scatter(compute, orders, done, drained);
            """,
            takes=[self.orders, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../scatter/write.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::own_scatter(
                       movement,
                       block,
                       command.sequence,
                       movement.args().me - rank,
                       get_write_ptr(arena),
                       get_write_ptr(mail),
                       ready,
                       orders,
                       done,
                       rank
                   ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.mail,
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
    def scatter_images(self):
        """One nn::ScatterImage: each core sums its updates into an image of the target,
        then the images are summed."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../scatter/image_read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            return nn::read_image(
                       movement,
                       block,
                       get_write_ptr(arena),
                       work,
                       drained,
                       rank,
                       size,
                       nn::outside_noc(command)
                   ) && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.drained,
                rank,
                size,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../scatter/image_compute.hpp"
            nn::apply_images(compute, rank, work, done, drained, orders);
            """,
            takes=[self.work, self.done, self.drained, self.orders, rank],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../norm/sums.hpp"
            #include "../../scatter/image.h"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (block.bytes != sizeof(nn::ScatterImage)) {
                return false;
            }
            const nn::Sums sums = reinterpret_cast<const nn::ScatterImage*>(
                reinterpret_cast<uint32_t>(block.words)
            )->sums;
            const uint32_t at = get_write_ptr(arena), words = get_write_ptr(cells);
            uint32_t whole = 0;
            if (!nn::take(movement, done, whole)) {
                return false;
            }
            nn::send_line(movement, sums, at, words);
            return nn::join_sums(movement, sums, at, words, done, orders) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.cells,
                self.done,
                self.orders,
                self.left_a,
                self.left_b,
            ],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def sort(self):
        """One nn::Sort, the command's block."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../sort/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_sort(movement, block, at, work, freed, rank, size) &&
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
            #include "../../sort/compute.hpp"
            nn::sort_runs(compute, work, done);
            """,
            takes=[self.work, self.done],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def sort_exchange(self):
        """One nn::SortExchange, the command's block."""
        rank = self.rank
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../sort/exchange_move.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            return nn::read_sort_exchange(
                       movement,
                       block,
                       command.sequence,
                       rank,
                       get_write_ptr(arena),
                       get_write_ptr(mail),
                       work,
                       drained,
                       freed
                   ) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.mail,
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
            #include "../../sort/exchange_compute.hpp"
            nn::sort_exchange(compute, work, drained, done);
            """,
            takes=[self.work, self.drained, self.done],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../sort/exchange_move.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::write_sort_exchange(movement, get_write_ptr(arena), done, freed) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[self.arena, self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def search(self):
        """One nn::Search, the command's block."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../search/move.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_search(
                       movement, block, rank, size, at, work, drained, freed
                   ) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.drained,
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
            #include "../../search/compute.hpp"
            nn::search(compute, work, drained, done);
            """,
            takes=[self.work, self.drained, self.done],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../search/move.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::write_search(movement, get_write_ptr(arena), done, freed) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[self.arena, self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def scan(self):
        """One nn::Scan, the command's block."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../scan/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_scan(
                       movement, block, at, work, drained, freed, rank, size
                   ) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.drained,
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
            #include "../../scan/compute.hpp"
            nn::scan_lines(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def scan_tiles(self):
        """One nn::TileScan, the command's block: running sums of tiles as they lie."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../scan/tiles_move.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_scan_tiles(movement, block, at, work, freed, rank, size) &&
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
            #include "../../scan/tiles_compute.hpp"
            nn::scan_tiles(compute, work, done);
            """,
            takes=[self.work, self.done],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../scan/tiles_move.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::write_scan_tiles(movement, get_write_ptr(arena), done, freed) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[self.arena, self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def topk_tiles(self):
        """One nn::TileBests, the command's block: the best of rows of tiles."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../sort/best_tiles_move.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_topk_tiles(movement, block, at, work, freed, rank, size) &&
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
            #include "../../sort/best_tiles_compute.hpp"
            nn::topk_tiles(compute, work, done);
            """,
            takes=[self.work, self.done],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../sort/best_tiles_move.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::write_topk_tiles(movement, get_write_ptr(arena), done, freed) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[self.arena, self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def solve(self):
        """One nn::TileSolve, the command's block: triangular systems."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../solve/move.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_solve(movement, block, at, work, freed, rank, size) &&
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
            #include "../../solve/compute.hpp"
            nn::solve(compute, work, done);
            """,
            takes=[self.work, self.done],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../solve/move.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            return nn::write_solve(movement, get_write_ptr(arena), done, freed) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[self.arena, self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def nonzero(self):
        """One nn::Nonzero or nn::Nms, the command's block."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../nms/read.hpp"
            #include "../../nonzero/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            const bool made = (
                block.bytes == sizeof(nn::Nms)
                    ? nn::read_nms(
                          movement, block, at, work, freed, drained, rank, size
                      )
                    : nn::read_nonzero(movement, block, at, work, freed, rank, size)
            );
            return made && nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.freed,
                self.drained,
                rank,
                size,
                self.left_a,
                self.left_b,
            ],
            on="mover_a",
        )
        km.cxx(
            """
            #include "../../nms/compute.hpp"
            #include "../../nonzero/compute.hpp"
            uint32_t arena = 0;
            if (!nn::take(compute, work, arena)) {
                return;
            }
            if (arena & nn::kNmsBlock) {
                nn::suppress(compute, arena - nn::kNmsBlock, work, done, drained);
            } else {
                nn::find_nonzero(compute, arena, work, done);
            }
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def recode(self):
        """One nn::Recode, the command's block."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../recode/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_recode(movement, block, at, work, freed, rank, size) &&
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
            #include "../../recode/compute.hpp"
            nn::recode(compute, work, done);
            """,
            takes=[self.work, self.done],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )

    @km.handler(overlay=True)
    def pool(self):
        """One nn::Pool, the command's block."""
        rank = self.rank
        size = self.size
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../pool/read.hpp"
            const km::Block block = movement.block(command);
            if (!nn::enter(movement, command, left_a)) {
                return false;
            }
            const uint32_t at = get_write_ptr(arena);
            return nn::read_pool(
                       movement, block, at, work, drained, freed, rank, size
                   ) &&
                nn::leave(movement, left_a, left_b);
            """,
            takes=[
                self.arena,
                self.work,
                self.drained,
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
            #include "../../pool/compute.hpp"
            nn::pool_windows(compute, work, done, drained);
            """,
            takes=[self.work, self.done, self.drained],
        )
        km.cxx(
            """
            #include "../../common/leave.hpp"
            #include "../../common/write.hpp"
            if (!nn::enter(movement, command)) {
                return false;
            }
            if (!nn::write_slots(movement, done, freed)) {
                return false;
            }
            return nn::leave(movement, left_a, left_b);
            """,
            takes=[self.done, self.freed, self.left_a, self.left_b],
            on="mover_b",
        )
