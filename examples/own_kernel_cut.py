"""One computation written in three ways, the gated product of a SwiGLU layer,
(x @ w1) * silu(x @ w2): by what one element is, by what one tile is, and by what each
core does, this one twice, its tiles cut in columns and in blocks.

    kmr prebuild --cards 0 examples/own_kernel_cut.py   # builds them off the card
    python examples/own_kernel_cut.py
"""

import komorebi as km
import torch
import torch.nn.functional as F

import komorebi_nn

# 1. One element.


@km.tile_function
def gated(a, b):
    """The gate; the two products before it are torch's."""
    return a * km.silu(b)


gate = komorebi_nn.kernel(gated)


# 2. One tile.


class GatedProduct(km.Program):
    """y = (x @ w1) * silu(x @ w2)."""

    K = km.constant()  # the tiles in a row of x
    x: km.Tensor
    w1: km.Tensor
    w2: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        """The tile (i, j) of y."""
        a = km.Held[km.fp32, 32, 32]()  # a tile of sums, zero at first
        b = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            a += self.x.tiles[i, k] @ self.w1.tiles[k, j]
            b += self.x.tiles[i, k] @ self.w2.tiles[k, j]
        self.y.tiles[i, j] = gated(a, b)


product = komorebi_nn.kernel(
    GatedProduct,
    y=lambda x, w1, w2: (x.shape[0], w1.shape[1]),
    K=lambda x, w1, w2: -(-x.shape[1] // 32),
)


# 3. One core: two cuts of the same tiles.


class ByColumn(km.Program):
    """Each core keeps a column of both weights and makes that column of y."""

    K = km.constant(32)  # the tiles in a row of x
    mine1: km.L1[km.bf16, K, 1, 32, 32]  # in the core's own memory
    mine2: km.L1[km.bf16, K, 1, 32, 32]

    @km.tile_function(fidelity="HiFi2")
    def times(x, w):
        """The matrix unit's work, at the precision the other kernels have."""
        return x @ w

    @km.handler
    def column(
        self,
        x: km.Tensor,
        w1: km.Tensor,
        w2: km.Tensor,
        y: km.Tensor,
        rows: int,
        columns: int,
    ):
        """What the core self.rank of 120 does."""
        if self.rank < columns:
            j = self.rank
            self.mine1.fill(km.Stream(w1.tiles[0 : self.K, j : j + 1]))
            self.mine2.fill(km.Stream(w2.tiles[0 : self.K, j : j + 1]))
            for i in range(rows):
                a = km.tile.zeros(km.fp32)
                for xs in km.Stream(x.tiles[i : i + 1, 0 : self.K], block=4):
                    a += self.times(xs, self.mine1)
                b = km.tile.zeros(km.fp32)
                for xs in km.Stream(x.tiles[i : i + 1, 0 : self.K], block=4):
                    b += self.times(xs, self.mine2)
                y.tiles[i : i + 1, j : j + 1].write(gated(a, b))


class ByBlock(km.Program):
    """Each core makes a block of y in each round; x is cast along the rows of cores,
    the weights down the columns."""

    K = km.constant(32)
    HIGH = km.constant(13)  # a block of y, in tiles
    WIDE = km.constant(6)
    STEP = km.constant(2)  # the tiles of k in one cast
    a: km.L1[km.fp32, HIGH, WIDE, 32, 32]
    b: km.L1[km.fp32, HIGH, WIDE, 32, 32]

    @km.tile_function(fidelity="HiFi2")
    def times(x, w):
        """The matrix unit's work, at the precision the other kernels have."""
        return x @ w

    @km.handler
    def block(
        self,
        x: km.Tensor,
        w1: km.Tensor,
        w2: km.Tensor,
        y: km.Tensor,
        rows: int,
        columns: int,
        rounds: int,
    ):
        """What the core in column self.x and row self.y of the grid does."""
        across = km.Broadcast(self, along="row", window=2)
        down = km.Broadcast(self, along="column", window=2)
        j = min(self.x * self.WIDE, columns - 1)
        for turn in range(rounds):
            i = min((turn * 10 + self.y) * self.HIGH, rows - 1)
            for step in range(self.K // self.STEP):
                k = step * self.STEP
                if across.sender():  # one core of the row reads, the others receive
                    xs = across.cast(
                        x.tiles[i : min(i + self.HIGH, rows), k : k + self.STEP].read()
                    )
                else:
                    xs = across.arrive()
                if down.sender():
                    ws = down.cast(
                        w1.tiles[
                            k : k + self.STEP, j : min(j + self.WIDE, columns)
                        ].read()
                    )
                else:
                    ws = down.arrive()
                self.a += self.times(xs, ws)
                # w2 in the same way, into self.b
                if down.sender():
                    ws = down.cast(
                        w2.tiles[
                            k : k + self.STEP, j : min(j + self.WIDE, columns)
                        ].read()
                    )
                else:
                    ws = down.arrive()
                self.b += self.times(xs, ws)
            y.tiles[
                i : min(i + self.HIGH, rows), j : min(j + self.WIDE, columns)
            ].write(gated(self.a, self.b))


def up(a, b):
    """a / b, rounded up."""
    return -(-a // b)


def cut(x, w1, w2):
    """(a block's tiles down, across, rounds): as many rounds as the sums need to fit in
    a core's memory, 80 tiles of each."""
    wide = up(w1.shape[1] // 32, 12)
    high = up(x.shape[0] // 32, 10)
    rounds = up(high * wide, 80)
    high = up(high, rounds)
    return high, wide, up(x.shape[0] // 32, 10 * high)


by_column = komorebi_nn.kernel(
    ByColumn,
    y=lambda x, w1, w2: (x.shape[0], w1.shape[1]),
    K=lambda x, w1, w2: x.shape[1] // 32,
    rows=lambda x, w1, w2: x.shape[0] // 32,
    columns=lambda x, w1, w2: w1.shape[1] // 32,
)
by_block = komorebi_nn.kernel(
    ByBlock,
    y=lambda x, w1, w2: (x.shape[0], w1.shape[1]),
    K=lambda x, w1, w2: x.shape[1] // 32,
    HIGH=lambda *given: cut(*given)[0],
    WIDE=lambda *given: cut(*given)[1],
    rounds=lambda *given: cut(*given)[2],
    rows=lambda x, w1, w2: x.shape[0] // 32,
    columns=lambda x, w1, w2: w1.shape[1] // 32,
)

WAYS = {
    "torch's calls": lambda x, w1, w2: (x @ w1) * F.silu(x @ w2),
    "one element": lambda x, w1, w2: gate(x @ w1, x @ w2),
    "one tile": product,
    "one core, by columns": by_column,
    "one core, by blocks": by_block,
}


def inputs(rows, inner=1024, columns=2048):
    """x, w1 and w2 on the CPU."""
    x = torch.randn(rows, inner)
    w1, w2 = torch.randn(2, inner, columns) / inner**0.5
    return [t.to(torch.bfloat16) for t in (x, w1, w2)]


def main():
    """Every way at two sizes, beside float64 on the CPU."""
    torch.manual_seed(0)
    sizes = [inputs(rows) for rows in (1024, 16384)]
    for given in sizes:
        for kernel in (product, by_column, by_block):
            kernel.build(*given)
    print(product.planned(*sizes[-1]).made[0].report())
    for given in sizes:
        x, w1, w2 = (t.double() for t in given)
        right = (x @ w1) * F.silu(x @ w2)
        for name, way in WAYS.items():
            y = way(*(t.to("tt") for t in given)).cpu().double()
            error = (y - right).norm() / right.norm()
            print(f"{len(x)} rows, {name}: relative error {error:.1e}")
            assert error < 2e-2


if __name__ == "__main__":
    main()
