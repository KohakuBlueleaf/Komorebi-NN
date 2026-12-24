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
| `metal_port.hpp` | the only file with tt-metal's types: the window onto the list, the status page |
| `../../session.py` `../../driver.py` | the Komorebi session under it; what is asked of the card's driver |

## The order of calls

Calls have one number each, the same on every card, in the order the host gave them
(calls from several threads: the order in which they took the queue's lock).

**The rule.** A call sees the values left by the calls given before it that write what it
reads, and by no later one. For that, call *n* starts on a card only when these are done:

1. every earlier call that writes a storage *n* reads or writes, or that reads a storage *n*
   writes: on that card;
2. the same calls on **every** card, when *n* itself reads other cards' memory, or when one
   of them did (so a card does not overwrite what another is still reading);
3. every earlier call that used memory now part of a storage *n* writes for the first time;
4. call *n* - 32 and all before it, on that card.

Everything else may run at the same time and end in any order, at most 8 commands a card. The
unit is the storage: two calls that write different parts of one storage run one after
the other.

A call that reads other cards must say so (`crosses`), and it may read there only what its
`reads` name. A call never writes another card's memory. Whoever writes a call names every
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

`tests/queue/test_queue.py` runs the thread's own code on simulated cards that end commands in
any order, each reading its inputs at one moment and writing its output in two later ones.
Leaving out any one of the four parts of the rule makes it fail.

## The list

The list is 2048 lines of 64 bytes in the X280's local memory, written by the host through a
write-combined window, 0.25 us a line. A line carries its number in each of its four 16-byte
parts, so the thread sees when it is whole. An entry is two lines, and one more for each 12
words of a kernel's descriptor (at most 256 words, which the cores read as the command's
block). A place is used again once its call is done; a host that is 2048 lines ahead waits.
Numbers wrap at 2^32.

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
`KM_FLAG_RESULT`), when it is not done by the run's deadline, or when the dispatcher refuses its
command. The failure is the call's: its results and everything made from them carry a message
with the operator, the tensors and the card, and other calls go on.

Some failures are the card's. Then `lost()` says why, every open call's results
carry it, and every later call raises it:

- no call was done for twice the deadline and 10 s;
- a kernel hangs without looking at its stop word while another command waits on the same
  cores (Komorebi resets a core only when no other command is on it);
- the thread met a line or an event that cannot be.

Every wait of the host ends in one of these ways or with the calls done.

## When a process dies

The driver writes one word to the card when a process's file on it closes, a killed process's
too, and before the process's memory is unmapped. The queue has it write the thread's stop
word, so the thread ends within microseconds. The status page and the error records lie in the
driver's own hugepage, not in the process's memory.

The next process that opens the card finds the X280's two clusters in a program that is
over, ends them by the runtime's own protocol (`driver.take_back`) and starts as usual; no reset is
needed. A process that is stopped and continued (Ctrl-Z) keeps its card.
