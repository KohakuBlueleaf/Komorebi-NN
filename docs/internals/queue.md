---
title: The queue
summary: How a call becomes work the cards run by themselves - the order calls run in, the list, memory, errors, and what is left when a process dies.
---

# The queue

`src/komorebi_nn/native/queue/` turns a call into an entry of a list on each card. A thread on
the card's X280 runs the list; the host only appends to it.

| File | What |
|---|---|
| `abi.h` | what the host and the thread share: the list's lines, the entry, the status page, the error records |
| `thread/queue.c` | the thread |
| `queue.hpp` `queue.cpp` | `Queue`: order, append, completions, errors, upload and download |
| `uses.hpp` `arena.hpp` | which calls used a piece of memory; the allocator |
| `places.hpp` | the queue made from the numbers a loaded session gives |
| `../cards/cards.cpp` | the only file with tt-metal's types: the window onto the list, the status page. A module of its own (`_cards`), built when cards are first opened |
| `../bridge/card/` | the Device on the cards: `memory.*` storage, transfers, exchanges; `device.*` the calls |
| `../../session.py` | the Komorebi session under it; what is asked of the card's driver |

## The order of calls

Calls have one number each, the same on every card, in the order the host gave them
(calls from several threads: the order in which they took the queue's lock).

**The rule.** A call sees the values left by the calls given before it that write what it
reads, and by no later one. For that, call *n* reads and writes on
a card only when these are done:

1. every earlier call that writes a storage *n* reads or writes, or that reads a storage *n*
   writes: on that card;
2. the same calls on **every** card, when *n* itself works on other cards' memory, or when one
   of them did (so no card uses pages that another is still writing);
3. every earlier call that used memory now part of a storage *n* writes for the first time;
4. call *n* - 31 and all before it, on that card.

Everything else may run at the same time and end in any order. The
unit is the storage: two calls that write different parts of one storage run one after
the other, unless they are given `together`, as the parts of an exchange within the cards are.
Pages that cross to another card go `alone`: beside calls that load the DRAM they can stop the network on the
chip for good (Komorebi's `docs/reference/hazards.md`), so nothing runs while they cross.

A call that works on other cards must say so (`crosses`), and it may touch there only what
its `reads` and `writes` name. Whoever writes a call names every
tensor its kernels touch in `reads` or `writes`; the queue cannot see more than that.

Seen from the host: `upload` has read its data when it returns, and later calls see it;
`download` waits for the calls that write the tensor; `done(event)` is true once every call
up to the event is done on every card.

**How it is kept.** A storage has two sets, the calls that wrote it and those that read it
since (`Uses`: the last call and a bit for each of the 31 before it). A call takes the union
of the sets rule 1 names; that is a 32-bit mask in its entry, and the thread clears a bit when
that call ends. A call that writes a storage has waited for all of its earlier calls, so it
replaces both sets. A freed range of memory keeps the sets of the storages that were there,
and a new storage starts with them (rule 3): nothing waits when memory is freed or taken.
For rule 2 the entry names the other cards, and the thread reads their word of the status page.

**Who waits.** The thread gives a card's commands to the dispatcher in the order of their calls, and
every core takes them one after another by itself (Komorebi's `ordered=True`). A call of one card is
*chained*: the thread gives it at once, and its cores wait before they read, cast or write
(`nn::wait_before`); what is the core's own they prepare before that. The queue writes into the
command which of the card's commands before it those are, as distances: bit *d* for the *d*-th
before it. A core reads from the first core of its row whether every core has left that command, its
writes acknowledged. The dispatcher numbers the commands in 32 bits and leaves out 0 when they go round,
after some hours of a full queue; `km::wait_left` counts the distance across that, the thread's check of the
order (`in_turn`) too, and since a place of the ring is left out with the number, one call less than the ring
has places is in flight (rule 4). A command whose cores write into one another's memory (`exclusive`) waits so
for all before it. A command that one of these has itself waited for is not asked for again
(`Queue::before`). What is done on another card (rule 2) no core sees: for that the thread waits,
and with it what comes after, while the cores still wait for this card's commands by themselves. So
does it for a transfer.

**One operand sooner.** What a command waits for is mostly the one result that the call before it still
writes, while its other operand, a weight, depends on nothing under way. So a planner may name one of its
`reads` (`Command::early`), and the queue writes a second mask beside the first (`KNQ_A_EARLY`): what that
operand alone waits for by rule 1, its writers, with the barrier that every call has. A mover waits for that
(`nn::wait_early`), asks for the operand's pages, and only then waits for the rest (`nn::wait_before`). Nobody
who calls the device says anything of it.

- It is a mask and not one bit for "nothing under way". The host knows late that a call is done, and in a list it
  knows distances alone: behind an optimizer's step, or with a factor made in the list, a bit would be off for
  up to 31 calls though the writer has long left. Asking for a command that all have left costs the core one look.
- The readers of a storage do not hold up one who reads it. Where its memory was another's a moment ago,
  its writer has waited for all who used that (rule 3), and who waits for the writer waits for them.
- A list keeps the distances of the named operand apart (`Recording::Part::early`), a kept plan which of the
  reads it is. A call given to several cards at once has a mask a card.
- What the thread waits for (rule 2, a transfer) it still waits for before it gives the command at all: there
  nothing comes sooner.
- Where nothing is under way any more there is nothing to gain, and a mover may lose by it: it fills its room with the one
  operand before it asks for the other. `nn::has_left` tells by one look whether all have left what this command waits
  for. A yes holds. A no may be out of date, and then the waits answer as ever.
- Bit 0 says that the mask is there. Without it `wait_early` waits for everything, so a kernel that a planner
  gave no name is slow and not wrong.

Between the two waits a mover does nothing that another core can see: it reads DRAM into room of its own. That
room is the command's from `alone` or `claim` on for mover A, and from its first line for mover B, which the
runtime lets end a command only behind compute and mover A. No other core writes there: a core leaves a
command only when all that others send it has come, which a map behind a product counts on as well.

**A class of the user's own.** Its program takes the place of the device's on the cores
(`Queue::own`) and stays there until a call of the device's own is given, from whatever thread or list:
`give` puts the load of the device's program before it (`put_back`), and so do `hold` and `close`, for
the session's commands are the device's too. So a class called again is one command. When it comes, four
are chained, and no one waits in the thread:

1. `settle`, the device's: waits for every command before it, on several cards on every one, and
   takes the tokens a core still owes, for a load wants every buffer empty;
2. the class's load, at once behind it on each core (`KM_LOAD_AT_ONCE`): nobody has anything to come;
3. the class's command. It begins on a core while others still load; what its cores tell one another
   bears the command's number, in words that no load touches;
4. before the next call of the device's, its load. This one the cores take when all have left the
   class (`KM_FLAG_AFTER`), and so does a class behind itself, or another's load behind it: a class's
   handler has no line that waits, so the runtime does it for the one command before.

Every call after the last of these waits for it. The words that commands leave for the next (`cells`,
`mail`, `flow`, mover A's own) outlive this, for a class's buffers lie from the arena on; only behind a
class that takes nearly all of a core's memory `clear` sets them to zero (`free_bytes` in `own.py`).

A call that has no command on a card is looked through there: who waits for it waits for what it
waited for; if that is another card, the thread waits until the call is done. Nobody can wait in a
ring: a core waits only for commands before its own, and the oldest one can always go on.

**Where a command stands.** Plans are made for cores 0 and on; `Queue::place` says where a command goes, from the cores that
the card's last command was given. It does so as an entry is written, so calls planned, kept and replayed all pass it, and
a kept call has no place of its own. Each card has its own. `test_pretended.py` holds the rules.

*Products.* The core that ends a command has yet to report it when the others go on, so in the next
command it begins some 3 us late. With a part in that one too it is the last again, and so on through a whole run of calls.
So a product goes where none of them is: to the right end of the grid, its left end, the same two in the lowest rows. Is
none free, it goes to the other end than the last one moved. The place is an argument of the command (`KNQ_A_PLACE`); its
count of cores grows by those in front, which have no part.

*Small commands*, up to half the grid: a third of a training step's commands have one core, and all on core 0 they
wait there for one another. So they take turns: each begins at the first run of free cores behind the last small one, round the
end of the grid; is there none, for the last command took all, right behind the last small one. One that waits for the last command
begins at core 0, and so does one on an idle card: neither would begin sooner elsewhere, and the count of a command's cores
is made up at core 0, so a chain of calls away from it took 0.1 to 0.4 us more a call. One tile, independent
calls: 1.9 us instead of 2.7. A command moves so only if its planner says `anywhere`; everything else stays, for a kernel may take its rank for
its core's number and write into strangers. `tests/queue/turns_in_torch.py` gives each kernel that moves at many places.

`tests/queue/test_queue.py` runs the thread's own code on simulated cards that end commands in
any order, each reading its inputs at one moment and writing its output in two later ones.
Leaving out any one of the four parts of the rule makes it fail. Half of its sums read one input early,
by plans, kept plans and lists too, and the simulated card tells when a command before is still to write what is
read: so it does where a call names its other input, or a list forgets the distances.

## From a call to the queue

`CardDevice::run` (`bridge/card/device.cpp`) is the way every call takes: for each card it has
the family's planner (`kernels/plan/`) give its commands, finds the tensors each command names
by their bank addresses, and gives the i-th commands of all cards to the queue as one call.
Scratch a planner asks for is a storage, freed with the call and used again only after it.

**Plans are kept.** A training step gives the same calls at every step, on other storages. So
`run` keeps what a planner made, all but the addresses (`bridge/card/plans.hpp`):

- A call's `CallKey` is everything its planner reads but the addresses: the operands' types,
  shapes, views and placements, which of them are the same memory, the numbers of the call and a
  map's program with its scalars. A call with a key met before gets that plan with its own
  addresses, and new scratch.
- Where a block holds an address is found, not declared. The call is planned a second time with
  every storage at an address shifted by a number of its own: a word that differs by one of those
  numbers is that storage's address, one that is the same is part of the plan, and with any other
  the plan is not kept.
- The words that say which random numbers a draw has are found in the same way and set at each call;
  the key has all else of the draw. So are a map's changing numbers (`Program::changing`), an
  optimizer's rate and corrections: two fp32 go as the seed of a draw. The planner chooses nothing
  by their values.
- A plan is kept at a call's second time: many come once.
- All that is kept of calls lies in tables of one kind (`kernels/plan/recent.hpp`): the plans, the kept calls below, the
  hashes of those seen once, the products and the windows with their tables in the card's memory. Each has two
  generations. What is new or asked for goes into the young one; when that is full the old one is dropped and the young
  one is the old. So what a loop uses stays, and no table is ever emptied whole. What fills a generation is its bytes.
- Two operands that share a storage at different places may overlap, and no word of the key would
  say so: such a call is planned every time, and so is one whose plan could not be kept.
- A planner may read one thing of the addresses themselves, whether two lie whole pages apart: a
  concat joins such parts. Its key has which do.
- Products keep their plans themselves (`Products` in `kernels/plan/contract.hpp`).
- Python runs a signal's handler between bytecodes only, so what goes on for long asks: a wait for the cards, and a
  planner in its outer loops (`plan::Card::look`), once it has run for 50 ms and again after as long. Both call
  `QueueSpec::waiting`, which on the main thread takes the GIL and raises what the handler did; nothing was given to a
  card and nothing is kept of the plan. A planner asks while it holds the lock of the products and windows, so a thread
  that waits for that lock lets go of the GIL meanwhile (`CardDevice::planning`, `QueueSpec::aside`).

**Eager calls are kept whole.** A plan is only the last part of a call: before it an operator writes its formula, and
the bridge finds the shapes, the order and the place of the result, all the same again for tensors that lie alike.
So an operator's commands are kept at its second call, as a graph's are (`face/listed.hpp`), and given from then on
without it (`face/kept.hpp`):

- What a call depends on is written out as words: the operator, the numerics and the other state of the thread that
  operators read, every number, and of each tensor its sizes, strides and type, how its storage lies and which others
  share that. Only a call with the same words is given from what is kept.
- A call may write a tensor that holds something (`copy_`, `out=`, in place). Its words then also say whether another
  tensor shares that memory, which inputs are views of it, and how a weight lies (`Words::add_held`). Its list writes in
  place or makes new memory, as the operator did, and drops the copies kept beside what it writes. Not kept are one that
  resizes it, and one after which a weight lies otherwise.
- Not kept are a call that reads or writes the host's memory (a number on the host is a word), one across cards, one
  whose result is a view, and one below which autograd has a graph to make. The forwards and backwards of a training
  step are kept: autograd calls them with nothing left for it to do. So are, while gradients are off, calls on weights
  that learn. Under a dispatch mode, which is to see what a call is made of, nothing is given from what is kept.
  Nor is one with a type of argument or result that `Words::add` or `Results` does not take, as a list of tensors for
  the result.
- A part of an operator can be a kept call of its own. The fused optimizers' is one parameter's step (`kept::into`),
  which writes the parameter and its states, with the step's numbers as numbers of the host (`Changing`); a list of
  norms is one call for each dtype.
- Random numbers are drawn anew at each call, in the generator's order. An attention gives the seed and the offset of
  its dropout to its gradient as numbers of the host, others at every call: the key says that they are there, not what
  they are (`kept::Drawn` where the operator is registered), and the list sets them at each run.
- `KOMOREBI_NN_KEPT_CALLS=off` gives every call by its operator, and so does `KOMOREBI_NN_CHECK_PLANS=1`. `checked`
  makes each call both ways and raises where a bit differs: `tests/face/operators_on_cards.py` runs torch's samples of
  every operator so, and `tests/face/kept_on_cards.py` what changes between two calls.
- An operator that torch gives in two calls, a new tensor and then `out=` into it, is registered as one too
  (`face/whole.cpp`): its kept call makes the result itself.
- A call's list of tensors may be of any length. What is kept is bounded by its bytes: a generation of calls holds 128 MB
  of the host's memory and 768 MB of tables on a card, one of plans 32 MB. A language model trained on texts of 512
  lengths in turn takes some 90 and 20 MB of the host's and 400 MB of the card's. A card without room for a tensor gets
  all tables back first (`Bridge::drop_plans`).
- A copy kept beside a weight, laid as a convolution takes it, is made anew after each step. How it is made is kept as
  well, by how the weight lies (`Device::made_of`).
- On several cards every call goes by its operator: the roles of its tensors (bridge.md) say where it runs too.

**Calls held.** A kept call whose commands are maps, products, convolutions, norms, sums or means, and whose results are
all new, is held while the card has others to do, and given joined with those that go on from it (`face/line.hpp`):
torch.compile's joining ([graphs](graphs.md#maps-joined)) without a graph. `linear_backward` is such a call, of two
products and up to three results; a call with any other command in it is given at once.

- **A line** is up to eight held calls of one thread and one precision, in their order. Nothing overtakes it. It begins
  with eight calls open on the card and goes on with two, so a card that waits is given each call at once.
- **Who gives it.** A map that reads what a cast to bf16 in it makes, for that is to be rounded; the ninth call, another thread's or precision's; every other call of the device, before it takes the
  planners' lock (`waiting::give`); whoever waits, reads, writes from the host or asks for memory or time; the close.
- **Its result** is a storage without an address (`Queue::promise`), which gets one when its call is given. Asking for the
  address sooner gives the line too, but is a fault: `kept_calls()` counts it as `asked late`, and a list that is given
  such a storage raises.
- **What is joined** is found once for a line: a tree has a node for each line so far, and at it the joint lists by which
  results somebody else still refers to when it is given. Those are written, the others need no memory. Python drops the
  argument of `gelu(fc1(x))` only after `gelu` has returned: so it falls at the call after it. Therefore a product that
  reads what the line makes goes on with it, though it joins nothing: the norm in `fc1(norm(x))` is free only behind it.
- **Casts.** A cast between bf16 and float32 that alone reads a product, a convolution or a layer norm gives that one's
  result its type, and a sum behind it is then joined too. The planner makes a weight's gradient and the bias' in one
  type: both are cast or neither. A norm is made in bf16 out of float32, not the other way round.
- **What gains nothing** is soon not held: a cut between two calls that in sixteen lines no command spans ends the line
  there, and a call that never begins a gain is given at once from then on. A cut before which somebody still read a
  result that the joint list leaves out counts as spanned.
- **Memory.** An eighth of the card's stays free beside what is promised; a tensor that would take of it has the line
  given first.
- **An interrupt** while it is given leaves the rest, and what was given is given again: the results are new.

`tests/queue/held_in_torch.py` holds random programs against the CPU, `held_ends.py` how a script may end.

**Two threads that read one tensor.** A read may change what a tensor lies in: a constant or a file's bytes get their
place, an open sum is closed, a convolution lays its weight by patches or an image by channels, a view that does not fit
has the elements laid in their own order. So a storage has a latch (`face/tensor.hpp`), taken for a few words and never
while anything is waited for:

- who reads takes `lies()` once and works on that; who has laid the elements anew calls `relay()`, which does nothing where
  another thread was first. Both did the work then, and both hold the right values;
- a kept call's words hold the storages that they were made from, and the call is given those, not what the tensors lie
  in by then; a compiled graph's list takes them where it compares how its inputs lie;
- a call is not kept where another thread has laid any tensor anew since its first word: the next one like it is.

A thread that writes a tensor while another reads it is the script's own race, as everywhere in torch.
`tests/queue/first_steps.py` has two threads take the first step of a new model at once.

`counters()["kept_plans"]` counts the calls that ran so. With `KOMOREBI_NN_CHECK_PLANS=1` each of
them is planned anew too and must be the same, word for word: run a test so after a change to a
planner or a key. `tests/queue/again.py` does it for every family at drawn shapes.

A new family is three places:

1. its kernels in `KERNELS` (`session.py`), in the order of `nn::plan::Kernel`: its class is
   loaded with the rest;
2. the Device's method, with the planner's call inside `run` and all that it reads in the key;
3. its views in `CardDevice::takes`.

Its commands begin at core 0. If its cores go by `self.rank` alone and write to no other core, its planner may set
`Command::anywhere`, and the queue lets small ones take turns over the grid.

A call that has no kernel raises an error that names it. `mesh()`, `device()` and the first use of `"tt"` open Tenstorrent cards; with
`KOMOREBI_NN_DEVICE=host` the calls run on the host reference.

## The list

The list is 2048 lines of 64 bytes in the X280's local memory, written by the host through a
write-combined window. A line carries its number in each of its four 16-byte
parts, so the thread sees when it is whole, in whatever order they come. An entry has 18 words and those
of a kernel's descriptor (at most 256, which the cores read as the command's block), 12 to a line, filled
up to a whole four of lines: the driver writes 256 bytes in one go, 0.16 us for the first and 0.07 for the next, while lines
written one by one took 0.18 us each. Only an entry over the list's end is written in two calls. The thread
reads the lines with words alone, and each costs it time, so a descriptor's arrays go with the entries in use alone.
A place is used again once its call is done; a host that is 2048 lines ahead, 512 of the shortest entries, waits.
Numbers wrap at 2^32. The host gives calls only once every card's thread says it serves: until
then its done word is 0, which reads as "done" for numbers just below 2^32.

The thread's state and its stack lie in the card's memory behind the blocks, where the core's cache holds them: the
X280's local memory, where an image's own data and stack are, is not cached and takes 17 ns a load. The thread drops
these lines when it begins and writes them back before it returns, which a run's stop, a killed process and the next
open all wait for. Only one that traps or stands leaves lines behind, and then no open takes the card before a reset.

Done calls are told in one 64-bit word a card on a page of host memory that every card maps: the
last call before which all are done, and a bit for each of the 32 after it.

## Memory

Each card's memory is one tensor made before the load. An allocation is a range of bank
bytes, a multiple of 64, the same in every bank. The smallest free range that fits is taken,
the one unused for longest among equals. Allocations of 1 MiB or more come from the high end of a
range, smaller ones from the low end. When there is no room, `allocate` throws `OutOfMemory` with the
bytes asked, free, and free in one piece; nothing has changed then, so the caller can drop
something and ask again.

## Errors

A call fails when its kernel reports an error (a result word that is not 0 on a command with
`KM_FLAG_RESULT`), when an index is outside its dim, when it is not done by the run's deadline, or when the dispatcher refuses its
command. The failure is the call's: its results and everything made from them carry a message
with the operator, the tensors and the card, and other calls go on.

An index is a value on the card, so a gather or a scatter meets one outside its dim while it runs.
The core writes the index and the dim's size behind the command's block, in the card's memory,
before the command ends, takes element 0 (a scatter: writes nothing) and goes on. The thread
looks there when the command is done: the call fails as soon as it is done, and the next read
of its result raises, naming the operator, the index and the size. A gather and a scatter alone
are looked after (`KNQ_INDEXED`).

A command has 20 s (`session.Cards(deadline=)`) from when it is the oldest on its card, however long those
before it took. At their end the dispatcher reads where each of its
cores waits, and asks them to leave. When they do, the call is given up and the queue goes on: the
error names the operator, the cores and what they waited for, and for a class of the user's the line of
the class (`stuck.py`). The queue sees it at its next call or wait, whichever thread's, and says it on stderr
then, once a call; `synchronize()` raises it, once, as soon as the call is given up, and so does a
read of its result or of anything made from it; neither waits for the calls behind it. A failure is a storage's:
a call that reads one fails what it writes, a tensor written in place too, and it stays until the storage goes.

Some failures are the card's. Then `lost()` says why, every open call's results
carry it, and every later call raises it, `synchronize()` too:

- the dispatcher ended by itself: a kernel did not leave its command, or the load of a program did not
  end, which is given 20 s like any command. No event tells the thread, so a wait asks for the
  dispatcher's state four times a second once no call was done for a quarter of one. The cards are stopped
  then, the cores' last waits read and written into the log;
- no call was done for twice the deadline and 10 s;
- the thread met a line or an event that cannot be.

Every wait of the host ends in one of these ways or with the calls done.

## Where the time goes

`komorebi_nn.profile()` tells it (`profiling.py`):

```python
with komorebi_nn.profile(steps=20) as p:
    for _ in range(20):
        step()
print(p)  # by operator; p.table("kernel") by kernel
p.save("trace.json")  # for ui.perfetto.dev
```

While it is on, an entry carries `KNQ_TIMED`, and the thread writes three times of its own clock
behind the error records: when it took the entry, when it gave the command to the cores and
when it had its event. The host reads them as it settles the call. Off, it costs a test of a bit.

- A command starts on its cores when those before it there are done: its time runs from then to
  its event, the launch and the completion (about 3 us) included.
- Where several run at once each has an equal part of the time, so the column adds up.
- "Idle: no call given yet" is the time in which nothing ran and the card did not have the next
  command: it waited for Python. "Idle: between calls" is the rest: the next command was there
  and waited for an event, or for another card.
- The cards' clocks are not set to each other: each card's times begin with its first command.
- Between two calls that end more than 40 s apart the times are wrong: the clock's word wraps.

## When a process dies

The driver writes one word to the card when a process's file on it closes, a killed process's
too, and before the process's memory is unmapped. The queue has it write `KNQ_GONE` beside the
thread's stop word: the thread ends at its next pass and, unlike at a stop, writes nothing more
into the host's memory. The status page and the error records lie in the card's host channel: the
driver's hugepage file, or, where an IOMMU translates the cards' addresses, memory of the process
that the driver has pinned.

Cards that nobody closed, a script's that raised half way, are closed at the interpreter's exit;
until then what the threads write into stays (`Cards.close`).

Komorebi's own transfers use the same channel, and one happens while the queue runs: a class added
to the live run (`komorebi_nn.kernel`) is written through it. They keep to what lies before
`KNQ_CHANNEL_AT` (`session.keep_channel`); the status page, the records and the staging follow it.

Every opening of the driver's file sets the card's clocks anew, the X280's to 800 MHz instead of
the session's 1350, but for a file opened as one that asks for power itself (`held`). Komorebi's
files for a mesh's link routers are opened after the mesh and are held. The first file, which stops
the thread, is an ordinary one opened before the session: the kernel closes a dying process's
last file first, and when only held files are left the driver cuts the power at once.
So a card that another process holds is refused before any file is opened (`refuse_held`): an
opening beside a running process would leave that one's X280 at 800 MHz until it ends.

The next process that opens the card finds the X280's two clusters in a program that is
over, ends them by the runtime's own protocol (Komorebi's open does) and starts as usual; no reset is
needed. A process that is stopped and continued (Ctrl-Z) keeps its card.

## Tests and costs

Without a card (a tt-metal tree is needed): `pytest tests/queue`. The simulated cards run the
thread's own code, the test's calls, the exchange, and the moves by their own reader.

On cards, through whatever shares them on the machine, with `PYTHONPATH=src:tests/queue`:

`on_cards.py` loads kernels of its own, which `python -m komorebi_nn.prebuild` does not build. Build them before
a card is taken, with the options of the run to come: `kmr prebuild --cards 0,1 tests/queue/on_cards.py
--cards 0,1 --build DIR ..`, after one `python -c "import builds; builds.module('DIR')"` for the native module.

| Command | What |
|---|---|
| `python tests/queue/on_cards.py --cards 0,1 --build DIR --calls 100000` | random calls against numpy, bad ones among them |
| `.. --calls 0 --moves 2000 --exchanges 500 --rounds 8` | the Device against the host reference, bit for bit |
| `.. --calls 0 --costs 5000`, `--account`, `--rates`, `--bulk`, `--programs 60` | the numbers below |
| `python tests/queue/moves_in_torch.py --cards 2 --split-from 4096` | fifteen torch operators against the CPU, and what one costs |
| `python tests/queue/reductions_in_torch.py --cards 2` | torch's reductions at a model's shapes against the CPU, and what one costs |
| `python tests/queue/pools_in_torch.py --cards 2` | pools, resizings and their gradients against the CPU, a small network trained on both, and what one costs |
| `python tests/queue/groups_in_torch.py --cards 2 --part 1/4` | convolutions of groups, average pools and their gradients on images split over the cards, one image by its channels, against the CPU |
| `python tests/queue/scans_in_torch.py --cards 2` | cumsum, cumprod, cummax, cummin and sampling against the CPU, and what one costs |
| `python tests/queue/lines_in_torch.py --cards 2` | look-ups, scans, searches, bags and turned operands along every dim and over long lines, against the CPU |
| `python tests/queue/solves_in_torch.py --cards 2` | triangular systems: the residual and the gradients against float64, empty ones, what is refused, and what one costs |
| `python tests/queue/block_floats_in_torch.py --cards 2` | bfp8 and bfp4: the conversion and the way back bit for bit, every form of product by such a weight against float64, every other use of one; `--large` a transformer's sizes, `--part costs` what the conversion costs |
| `python tests/queue/sorts_in_torch.py --cards 2` | sort and topk against the CPU, and what one costs |
| `python tests/queue/scatters_in_torch.py --cards 2` | scatters, index writes and the gradient of the cross entropy against the CPU, and what one costs |
| `python tests/queue/places_in_torch.py` | the same product again and again behind itself and behind calls on few and on many cores: at each place the same bits, and the CPU's values |
| `python tests/queue/turns_in_torch.py --cards 2` | maps, moves and reductions on 1 to 60 cores in turns over the grid, between products, attention, norms and maps on all cores, with kept calls off and on: at each place the same bits, and the CPU's values |
| `python tests/queue/folded_in_torch.py` | views that fold a product's result otherwise, read by calls of each family and written in part, against the CPU |
| `python tests/queue/bits_in_torch.py` | whether a bf16 image passes a convolution at HiFi2 with all eight bits, for one channel and for many, bit for bit |
| `python tests/queue/layouts_in_torch.py --cards 2` | the normalisations, two pools, a linear, a map and their gradients by how an image or rows lie in memory, against the CPU; `--only images --part 1/6` to `6/6` `--only rows --part 1/4` to `4/4` and `--only pools` take under a minute each |
| `python tests/queue/chains_in_torch.py --cards 2` | random programs of a few operators on tensors with many sides of 1, complex ones too, each result used by the next, with kept calls off and on, against the CPU |
| `python tests/queue/held_in_torch.py` | random programs of maps, products and convolutions with writes in place, views, gradients, threads, precisions and errors between them, with holding off and on, against the CPU; `--memory 256 --filled` with little memory, which holds NaN |
| `python tests/queue/held_ends.py` | scripts that end, raise, fork, close or are interrupted with calls held |
| `python tests/face/optimizer_steps.py --cards 2` | ten steps of every fused optimizer with something changed between two (a rate, a weight laid anew, tied weights, a group added, states that share memory, a skipped step and more, alone and mixed), with kept calls off and on, against the CPU |
| `python tests/queue/shared_in_torch.py --cards 2` | what several cards add up: the gradients of the weights of every layer that has some, once and twice, and reductions over the split dimension, against the CPU |
| `python tests/queue/models_in_torch.py --cards 2` | a language model, a ViT, a net with a group norm and a ResNet-18: every parameter's gradient from two cards against one card's |
| `python tests/queue/split_in_torch.py` | every kind of call with its input split along each dimension in turn, results and gradients against the CPU, a single row and a split that leaves a card nothing among them |
| `python tests/queue/attention_in_torch.py --cards 2 --part 1/2`, `2/2` | attention under masks and dropout, its output and gradients, against the CPU |
| `python tests/queue/randoms_in_torch.py --cards 2` | random numbers against their definition, into tensors split along each dimension too |
| `python tests/face/integers_on_cards.py` | products of integer matrices of every type, bit for bit against the CPU, and the matrix unit's sums of digits that they rest on |
| `python tests/face/operators_on_cards.py run DIR --cards 2` | torch's own samples of every operator and their gradients against the CPU (`expect` first; before a release) |
| `python tests/face/dtypes_on_cards.py run FILE` | every kernel of an `out=` form with inputs, results and `dtype=` of each dtype against the CPU (`expect FILE` first), 20 s |
| `python tests/queue/norms_in_torch.py --cards 2` | the norms, softmax and their gradients at a model's shapes against the CPU, and what one costs |

**Which script holds a call over several cards.** That a script takes `--cards 2` says little: a small tensor
stays whole on every card, and nothing is then tried across them. These split it, along the first dimension and along
others, and hold the numbers against the CPU's. `operators_on_cards.py` has them all as well, at small sizes.

| Call | Script |
|---|---|
| all of those below but random numbers and a user's kernels, results and gradients | `split_in_torch.py` |
| maps, casts, fills | `maps_in_torch.py` |
| copies, concatenations, writes to views | `moves_in_torch.py` |
| reductions | `reductions_in_torch.py` (the first dimension), `shared_in_torch.py` |
| norms of many tensors | `split_in_torch.py` alone |
| the normalisations, softmax | `layouts_in_torch.py`, `norms_in_torch.py` (the first dimension) |
| products and convolutions | `shared_in_torch.py` (the weights' gradients), `layouts_in_torch.py` (linear), `in_a_row.py` |
| products by a block float, whole and split | `block_floats_in_torch.py` |
| average pooling, resizing | `split_in_torch.py`, `pools_in_torch.py` |
| attention | `attention_in_torch.py` |
| max pooling | `pools_in_torch.py` |
| scatters and index writes, the cross entropy | `scatters_in_torch.py` |
| gathers, embeddings | `split_in_torch.py` alone |
| running sums, products and extremes | `scans_in_torch.py` |
| sort, topk | `sorts_in_torch.py` |
| triangular systems | `solves_in_torch.py`, `split_in_torch.py` |
| random numbers | `randoms_in_torch.py` |
| `nonzero` and masks | `scans_in_torch.py`; it is gathered first, never split |
| torchvision's `nms` and `roi_align` | `vision_in_torch.py`; the boxes are gathered first, never split |
| kernels of a user's own | `own_on_card.py`; their tensors are whole on every card |
| what the cards add up, alone and several at once | `shared_in_torch.py`; `models_in_torch.py`, against one card |

A new kernel gets a line in `split_in_torch.py`, and a row here. The host device runs the same scripts and finds what
is wrong above the kernels: a tensor is told to lie there as it would on a card, in tiles or in rows, so the calls take
the same ways and the same tensors cross. What a kernel does with the pages is seen on the cards alone.

A call that waits for the one before it and does nothing, on one core of a Blackhole P150A, medians
in microseconds (`--account`):

| Part | one card | two cards |
|---|---|---|
| the thread, from an event to the next submit | 0.74 | 1.20 |
| the submit itself | 0.52 | 0.52 |
| from there to the core's first instruction (dispatcher and launch) | 1.45 | 2.13 |
| the kernel | 0.02 | 0.02 |
| from its last instruction to the event in the thread's hand (completion) | 1.46 | 2.17 |
| a whole call | 4.20 | 6.00 |

When a call ends, the thread first starts what waited for it and only then takes the next entry,
so the copy of that entry's block mostly runs beside a kernel. One entry takes the thread 1.8 to 2.7 us on one card (16
to 55 words); a small map in a row 4.8, for its cores. Before the state was cached (`--costs`, one core, one page, in a
chain):

| Words of the block | one card | two cards |
|---|---|---|
| 1 | 8.1 | 11.8 |
| 32 | 8.1 | 11.8 |
| 128 | 9.2 | 11.8 |
| 256 | 14.1 | 16.8 |

A torch operator, microseconds: waited for, in a chain, and what Python and the host take
to give it (`moves_in_torch.py`, bf16):

| Operator | one card | two cards |
|---|---|---|
| `cat` that copies whole pages, 32 x 32 | 39.2 / 27.6 / 17.3 | 60.6 / 46.3 / 23.6 |
| `flip(0)`, 32 x 32 | 37.3 / 32.8 / 8.6 | 62.1 / 50.6 / 15.9 |
| `cat` that copies whole pages, 1024 x 1024 | 73.0 / 66.8 / 22.1 | 109.5 / 98.0 / 38.6 |
| `flip(0)`, 1024 x 1024 | 94.9 / 89.9 / 8.3 | 100.7 / 81.2 / 16.6 |
