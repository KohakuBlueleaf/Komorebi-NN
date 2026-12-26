# Graphs

What `torch.compile` does for a model on tt: `src/komorebi_nn/compiled.py`, and below it `native/bridge/recorder.hpp`,
`native/face/recorded.cpp` and `native/queue/recording.hpp`. No backend has to be named: torch's default chooses this
one for a graph with a tensor on tt, and its own for any other.

## A list of calls

torch's tracer gives a graph of aten operators, for inference one, for training one forward and one backward. Its first
run goes operator by operator through the device as in eager, and a recorder keeps the commands of every call: each
command's block with the places of its addresses, and which storage each address is of. There is no second planner,
so a list holds what eager gives, and the results are the same to the bit.

From the second run on the commands are given at once:

- **Memory.** A storage is given to the list (an input, a weight), made for others (an output), or inside. All that is
  inside lies in one block, laid out once: a value's room is used again after its last reader. A run takes that block
  and the outputs' storages, and nothing else.
- **Order.** Which calls of the list a call waits for is found once and kept as distances. Only the storages given to
  the list are asked for their earlier calls.
- **Copies kept beside a tensor**, such as a convolution's weight in the kernel's order, are not made by the list but
  looked up at each run: they are made again when the weight was written.

For each node of the graph the list has the commands it became, its operands' types and shapes, and its readers
(`Made`).

## What a list does not hold

Random numbers, a value read by the host or sent by it, a call across cards, a class of one's own
(`komorebi_nn.own`) and a shape that the values decide. Such a node runs as in eager between two lists. The first run
finds out which they are, and the second is recorded around them. A result whose terms still lie on several cards
stays outside too, with what reads it: when they are summed decides how the sum is rounded. So the backward graph of
two cards is mostly outside its lists.

A list is for tensors that lie as they did: shape, type, strides, layout, and the numerics around the call. Another
shape records a list of its own, and up to 16 are kept for a graph. When a tensor lies in another way than in every
list, the graph is recorded again.

## Against eager

- A functional graph copies where eager writes in place. A write into a part of a tensor that nobody reads later is
  made in place here too. Left over are the running means of a batch norm, three small commands more a layer and
  training step, and an input that the script writes into, which torch copies back after the graph.
- Operators that torch's tracer takes apart in Python although the device has them whole (`interpolate`, `dropout`)
  are kept whole. `a, b, c = x` is traced as three selects; their gradients are stacked in one call as in eager.
- The tensors that a backward graph reads last are freed when its list has been given, not one after another: a
  training step's peak of memory is higher.
- An error of a card names the operator and the script's line, also from a list.

`python tests/face/compiled_on_cards.py` holds it against eager on the cards.
