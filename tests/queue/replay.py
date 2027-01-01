"""Random calls on random tensors against the same calls in numpy: the ordering rule
of docs/internals/queue.md, on simulated cards or real ones."""

import numpy as np

PAGE = 4096  # bytes of a page of 1024 fp32 elements
LARGEST = 2.0**22  # sums stay exact in fp32 below


class Pair:
    """A tensor on the cards and what it holds: an array a card, `bound` the largest
    magnitude in it, `bad` when a call that failed wrote it or it was made from one."""

    def __init__(self, tensor, values, bound, bad=False):
        self.tensor, self.values, self.bound, self.bad = tensor, values, bound, bad


class Replay:
    """`calls` random calls drawn from `seed` on `queue` (probe.Calls), at most `live`
    tensors of at most `most` pages; every `check`-th compares one tensor."""

    def __init__(self, probe, queue, seed, live=24, most=24):
        self.probe, self.queue = probe, queue
        self.dice = np.random.default_rng(seed)
        self.live, self.most = live, most
        self.pairs, self.compared, self.wrong = [], 0, []
        self.failed_seen, self.full = 0, 0

    def make(self, pages):
        """A new tensor; when the cards are full, older ones are dropped for it."""
        while True:
            try:
                return self.queue.empty(pages, True)
            except self.probe.OutOfMemory:
                self.full += 1
                if not self.pairs:
                    raise
                self.pairs.pop(int(self.dice.integers(len(self.pairs))))

    def add(self, pair):
        """Keeps `pair`, dropping one at random when there are too many."""
        if len(self.pairs) >= self.live:
            self.pairs.pop(int(self.dice.integers(len(self.pairs))))
        self.pairs.append(pair)

    def pick(self, pages=None):
        """A random tensor (of `pages` pages), or None."""
        found = [p for p in self.pairs if pages is None or p.tensor.pages == pages]
        return found[int(self.dice.integers(len(found)))] if found else None

    def upload(self):
        """A new tensor of random integers, different on every card."""
        pages = int(self.dice.integers(1, self.most + 1))
        tensor = self.make(pages)
        values = []
        for card in range(self.queue.cards):
            data = self.dice.integers(-1000, 1000, pages * 1024).astype(np.float32)
            self.queue.upload(tensor, card, data.view(np.uint8))
            values.append(data)
        self.add(Pair(tensor, values, 1000.0))

    def fill(self):
        """One value over a new tensor or one there is."""
        value = float(self.dice.integers(-1000, 1000))
        word = int(np.float32(value).view(np.uint32))
        target = self.pick() if self.dice.random() < 0.5 else None
        if target is None:
            tensor = self.make(int(self.dice.integers(1, self.most + 1)))
            target = Pair(tensor, None, 0.0)
            self.add(target)
        self.queue.fill(target.tensor, word)
        shape = target.tensor.pages * 1024
        target.values = [
            np.full(shape, value, np.float32) for _ in range(self.queue.cards)
        ]
        target.bound = abs(value)

    def sum(self):
        """out = a + b, `out` new, a, b or another tensor; half of them read b early."""
        a = self.pick()
        if a is None:
            return self.upload()
        b = self.pick(a.tensor.pages)
        if a.bound + b.bound > LARGEST:
            return self.fill()
        out = self.pick(a.tensor.pages) if self.dice.random() < 0.6 else None
        if out is None:
            out = Pair(self.make(a.tensor.pages), None, 0.0)
            self.add(out)
        gives = self.queue.take if self.dice.random() < 0.5 else self.queue.add
        gives(out.tensor, a.tensor, b.tensor)
        out.values = [x + y for x, y in zip(a.values, b.values, strict=True)]
        out.bound, out.bad = a.bound + b.bound, out.bad or a.bad or b.bad

    def send(self):
        """out on card c is `a` on card c + 1."""
        a = self.pick()
        if a is None:
            return self.upload()
        out = Pair(self.make(a.tensor.pages), a.values[1:] + a.values[:1], a.bound)
        out.bad = a.bad
        self.add(out)
        self.queue.send(out.tensor, a.tensor)

    def block(self):
        """Calls with blocks, one after another and half of them of the largest size:
        every element is the sum of the block's words."""
        for _ in range(int(self.dice.integers(1, 5))):
            count = 256 if self.dice.random() < 0.5 else int(self.dice.integers(1, 257))
            words = self.dice.integers(0, 1 << 20, count)
            pages = int(self.dice.integers(1, self.most + 1))
            # bits, not a number: a sum with it could be a denormal, which cards flush
            out = Pair(self.make(pages), None, 2 * LARGEST, False)
            total = np.uint32(int(words.sum())).view(np.float32)
            out.values = [np.full(pages * 1024, total)] * self.queue.cards
            self.add(out)
            self.queue.sum(out.tensor, words.tolist())

    def compare(self, pair=None):
        """Downloads one tensor: its values, or its failure when it is bad."""
        pair = pair or self.pick()
        if pair is None:
            return
        self.compared += 1
        got = np.empty(pair.tensor.pages * 1024, np.float32)
        for card in range(self.queue.cards):
            self.queue.download(pair.tensor, card, got.view(np.uint8))
            failure = pair.tensor.failure()
            if (failure is not None) != pair.bad:
                self.wrong.append((self.queue.last(), "failure", failure))
            elif pair.bad:
                self.failed_seen += 1
            elif not np.array_equal(got, pair.values[card]):
                off = np.flatnonzero(got != pair.values[card])
                self.wrong.append((self.queue.last(), card, off.size, off[:4].tolist()))

    def bad(self):
        """A call that fails; what it writes, and all made from that, is bad."""
        a = self.pick()
        if a is None:
            return
        out = Pair(self.make(a.tensor.pages), a.values, a.bound, True)
        self.add(out)
        self.queue.fail(out.tensor, a.tensor, 7)

    def run(self, calls, bad=(), check=40):
        """Until `calls` more calls are given, a failing one after each count in `bad`;
        then every tensor left is compared. Stops at 10 wrong ones."""
        first, bad = self.queue.last(), sorted(bad)
        kinds = [self.sum, self.fill, self.send, self.upload, self.block]
        odds = np.cumsum([0.57, 0.18, 0.15, 0.05, 0.05])
        while (given := self.queue.last() - first) < calls and len(self.wrong) < 10:
            if bad and given >= bad[0]:
                bad.pop(0)
                self.bad()
            kinds[int(np.searchsorted(odds, self.dice.random()))]()
            if self.dice.integers(check) == 0:
                self.compare()
        for pair in list(self.pairs):
            self.compare(pair)
        return self.queue.last() - first
