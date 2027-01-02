# Graphs

What `torch.compile` does for a model on tt: `src/komorebi_nn/compiled.py`, and below it `native/bridge/recorder.hpp`,
`native/face/recorded.cpp` and `native/queue/recording.hpp`. No backend has to be named: torch's default chooses this
one for a graph with a tensor on tt, and its own for any other.

## A list of calls

torch's tracer gives a graph of aten operators, for inference one, for training one forward and one backward. Its first
run goes operator by operator through the device as in eager, and a recorder keeps the commands of every call: each
command's block with the places of its addresses, and which storage each address is of. There is no second planner:
a list holds what eager gives, but for the maps that are joined.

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

## Maps joined

A map that reads what another map has just made continues its program (`native/bridge/joined.hpp`): the result between
them is not written when nobody else reads it, and is a second result of the one command when somebody does. While a
graph is recorded a map is held back until another kind of call reads it. The formulas are the operators' own. Joined
are maps whose results have the same places in the same pages (the stride of a dim of one element, a batch of one
image, is not asked: `View::operator==`), up to 8 inputs, 4 results and what a program holds; a
small value that is broadcast is made by itself, not once more for each element.

- **A sum or a mean ends a program** when it alone reads what the maps before it make: the elements are summed as they
  are made. What somebody else reads too is written by the maps, and the sum reads it from memory.
- **Order.** Before the first run a map is moved up to the map it reads, over at most 32 nodes and only where all else
  it needs is there, and so is a sum that alone reads one. The distance is bounded since what is made earlier lies in
  memory for longer.
- **A product or a convolution makes a sum** where one add alone reads its result: `x + linear(y)` is one call that adds
  x to its own sums in float32. The other term has the result's shape, not a broadcast one. Views and permutations
  between the product and the add are undone on the other term, and a factor of exactly 1 is taken out.
- **A weight's gradient** that only a cast to float32 reads, as under autocast, is made in float32: a product and a
  convolution over images have summed it so. Written as bf16 first it would be rounded once more, for one command more.
- **A group norm ends with silu, gelu or relu** in one call where that function is the only reader of its result and
  nobody reads its mean or deviation. In training the backward graph reads them, and the norm stays by itself.
- **An RMS norm written out** is one call. transformers' Llama, and the models that copy it, have it as a cast to
  float32, `pow(2).mean(-1, keepdim=True)`, `rsqrt` of that plus eps, a product, the cast back and the weight: eight calls
  in eager. `src/komorebi_nn/rms_norms.py` finds this formula in the graph that torch gives before autograd and puts
  torch's own RMS norm there, so its gradient is one call too. It is known by what it computes, not by its words: any call
  that changes a type alone is a cast, x may be cast twice, the square may be `square()` or `x * x`, the root a divisor, the
  weight before the cast back, behind it or missing. Under autocast x may
  be bf16 and the weight fp32: y is cast to fp32 then, as the formula has it. Another dimension, a root in bf16, or a
  step that somebody else reads too stays as written, and `1 + weight` a product behind the norm. Its result is rounded to bf16 once, after the weight; written out
  it is rounded before the weight and again after. With `"join": False` the graph stays as it is.
- **Turned halves**, `torch.cat((-b, a), -1)` of the halves (a, b) of one x's last dimension, are one step of a map
  (`src/komorebi_nn/turned_halves.py`), so that a rotary embedding as transformers' models write it is one command with the
  products around it. The halves are known by what they are, views of x that begin and stride as its halves do, however
  they were taken: `chunk`, `split` or slices. Where x is written between the two reads of it all stays as it is. In
  eager the five operators stay five commands; a formula with `turn_halves` is one there too. A turn alone lies as what
  it reads, heads side by side where a projection has made them, and the products beside it lie heads first, so the two
  would not join. Where maps of its shape alone read the turn it is told to lie heads first too (`turns_beside_maps`,
  `Hints::heads_first`). What reads the embedding then finds it as it always did.
- **What stands behind a layer norm or an RMS norm** is made by its call (`src/komorebi_nn/norm_ends.py`): a product with
  a scale or with 1 + scale, a sum with a shift, and the cast to bf16 that autocast puts before a linear, once for each
  that reads y. Scale and shift have a row for each matrix, as a diffusion transformer computes them, or one for all. A
  shift is taken behind a norm that has a weight and no bias too; a scale behind a weight is not.
  Where somebody else reads the norm's own result, as DiT's backward does, all stays as it is. The result is rounded to
  bf16 once. One card, wall ms, without and with it: DiT of `examples/diffusion.py`, 128 images, forward 16.9 and 14.2;
  a Llama of 4 layers, 1,024 wide, on 2 x 1,024 tokens under autocast 9.1 and 8.7, its training step 30.5 and 30.1.
- **A norm's mean and deviation** are made where something reads them, as a gradient does; else y is all that the call
  makes.
- **A linear layer ends with the formula behind it** where that alone reads it: a silu, `a * gelu(b)` of its two halves in
  either order, `silu(gate(x)) * up(x)` of two layers of one x, or any product of short functions, written in torch or as a
  [kernel of one's own](../own_kernels.md). No pass looks for it: the device does it as the graph is recorded
  ([how](kernels.md#a-product-that-ends-its-result)), and takes a product and a map where those are sooner done. The result
  is bf16. Left as they are: the tanh form of gelu, erf, halves of two sizes, a product that the backward reads.
- **A residual with a gate** is one call of its product: `x + linear(y) * g`, its terms and factors in either order, or
  `torch.addcmul(x, linear(y), g)` ([how](kernels.md#a-gate-before-the-sum)). g is a row of the result's width, for all
  matrices or for each, as a diffusion transformer computes it. All of it is bf16, though the weight may be a block
  float, and nobody else reads the product. Left as they are: a `value` or an `alpha`, a gate for each token, one number
  for a row, a result in fp32, and training where the gate or what it is made of has a gradient, which reads the
  product. On several cards a row for each matrix is taken by a map, for the matrices are parted between the cards. A
  step of a diffusion transformer of 42 blocks, 3,072 wide, on 2 x 4,396 tokens, whose 84 residuals it takes, in turns
  on one card: 1,034 and 995 ms, with weights in bfp8 977 and 945.
- **Functions right for a bf16** (`src/komorebi_nn/short_forms.py`). Between two bf16 `tanh`, `sigmoid`, `exp`, `silu`
  and `gelu` take their [short forms](kernels.md#a-map). A script that casts to float32 first and back at the end would
  have the full ones. The graph sees both casts, and takes the short form where all of this holds: the argument is made of bf16
  tensors and numbers by casts, factors, signs, sums and views (`h + 1` counts, another function does not); every way
  from the result ends in a bf16, with factors, signs and views alone between; the functions behind one such bf16 are off by 2^-10 of it at most
  together, four of 2^-12 or two of 2^-11, where a bf16 itself is off by up to 2^-8. So a value that is summed,
  compared or returned in float32, or kept for a gradient, has the full function. The forms hold for arguments
  between the bf16 values: 2^-12.8 at worst over 2^24 of them for each range. At HiFi4 none is taken.
- **A division by a number** is a product with its reciprocal: by a power of two anywhere, which is exact, and by
  another number where the result ends in a bf16 as above or in the argument of such a function.
- **What needs no input** is made once, when the graph is compiled, and kept by it (`src/komorebi_nn/constants.py`): up
  to 64 MiB, not what the script itself gets or writes, nor a tensor of one number. `x.new_zeros(..)` and
  `zeros_like(x)` need of x its type alone, so the mask of shifted windows that Swin writes part by part is made once.
  It ends with the device, as weights do: a function compiled before `mesh()` opens other cards is compiled again. A
  call that stands twice in the graph is made once a run. A mask made so that proves to be causal becomes `is_causal`.
  transformers builds one under torch.compile from the positions, since it cannot read there that they are 0, 1, 2,
  ..: for a Llama of 4 layers, 1,024 wide, with 2 x 1,024 tokens, 7.1 ms instead of 11.0, and eager's 10.5.
- **A write** into what a held map reads gives that map first. Nothing is held past the end of a list.

Values between joined maps stay float32, so the results are not eager's to the bit: they are rounded less often.
`torch.compile(model, backend="tt", options={"join": False})` keeps every call by itself, to compare. The same holds for
a cast there and back that the script writes itself, `x.bfloat16().float()`, in a straight-through estimator or a
quantiser made of casts: between joined maps it does not round, and with `"join": False` it does.
Eager joins as well, while the card has other calls to do ([calls held](queue.md#from-a-call-to-the-queue)); there such a
cast rounds.

## What a list does not hold

Numbers of a generator that a script brings, a value read by the host or sent by it, a call across cards, a class of one's own
(`komorebi_nn.own`) and a shape that the values decide. Such a node runs as in eager between two lists. The first run
finds out which they are, and the second is recorded around them. A result whose terms still lie on several cards
stays outside too, with what reads it: when they are summed decides how the sum is rounded. So the backward graph of
two cards is mostly outside its lists.

A list is for tensors that lie as they did: shape, type, strides, layout, and the numerics around the call. Another
shape records a list of its own, and up to 16 are kept for a graph. When a tensor lies in another way than in every
list, the graph is recorded again.

An input that is a part of a larger tensor may be in another place of it at each call, such as a sampler's
`timesteps[i]` or a loader's `data[i : i + n]`. One of up to 1,024 elements is copied before each run, which is one
command. A larger one is copied from the call on that finds it in another place; that call records the graph once more.

Random numbers do lie in a list. The words of a command that say which numbers it draws are written anew at each run, in
the order in which the graph draws, so the numbers are eager's and the generator ends where eager leaves it. A dropout
keeps which numbers it drew and no mask; its gradient draws them again, also in a list. A dropout and the maps before
and behind it are one program.

## Against eager

- A functional graph copies where eager writes in place. A write into a part of a tensor that nobody reads later is
  made in place here too. What a script changes among its inputs, such as a batch norm's running means, torch copies
  back after the graph: where the new value lies as the old one did, the tensor takes its memory and nothing is
  copied. `x.copy_(y)` does so in eager too; the first write to one of the two gives it memory of its own.
- Operators that torch's tracer takes apart in Python although the device has them whole (`interpolate`, `dropout`)
  are kept whole. `a, b, c = x` is traced as three selects; their gradients are stacked in one call as in eager.
- The tensors that a backward graph reads last are freed when its list has been given, not one after another: a
  training step's peak of memory is higher.
- torch checks its guards before each call, one by one for the weights: for SDXL's 1,685 inputs 1.2 ms on a quiet
  host, 3 to 8 on a busy one, and the card has nothing of the call yet. We set nothing against it; a user may:
  - `torch._dynamo.config.use_recursive_dict_tags_for_guards = True`, with
    `torch._dynamo.config.max_saved_pointers_for_recursive_dict_tags_check` above the number of the model's tensors
    (its default is 256): 0.9 ms. In one run on a busy host a U-Net's step was 5.3 ms quicker than eager's with it, and
    2.5 without. Torch takes tensors to be unchanging then, so a `p.data` replaced by one of another type or shape may
    go unnoticed, and the setting holds for the whole process, for models on other devices too.
  - `options={"guard_filter_fn": torch.compiler.skip_guard_on_all_nn_modules_unsafe}` for a script that never changes
    its modules: 0.2 ms.
- Where there is no room for a list's block, its calls are given one by one as in eager.
- An error of a card names the operator and the script's line, also from a list.
- A failure is that of a call's results, so a check that torch puts into a trace (`one_hot`'s classes) is read by what
  reads the checked value after it: the result of `one_hot` raises, as in eager.

`python tests/face/compiled_on_cards.py` holds it against eager on the cards.
