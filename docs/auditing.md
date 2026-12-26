---
title: Which call is wrong
summary: The audit - a loss that is NaN, a model that differs from the GPU's, and what its verdicts mean.
---

# Which call is wrong

## My loss is NaN

```python
with komorebi_nn.audit("nan"):
    loss = model(x).square().mean()
    loss.backward()
```

It stops at the first call that makes a NaN out of numbers, or an infinity out of finite ones, in the forward or in the
backward, and names it:

```
NotFinite: call 7, div.Tensor, at backward of loss.py:24, made the first inf:
  made  float32 32, none finite, 32 not finite
  from  float32 32, from 1 to 1
  from  float32 32, from 0 to 0
```

Of a call of the backward the line is the forward's that it belongs to. An infinity that came in excuses one that goes
out, so masks of `-inf` are no fault; a NaN made of them is, such as a softmax of a row with nothing to attend to. Where a
division by 0 is meant, `audit("nan", stop=False)` goes on and lists every such call: `print(a)`. Everything stays on the
card.

## My model differs from the GPU's

```python
with komorebi_nn.audit() as a:
    loss = model(x).square().mean()
    loss.backward()
    optimizer.step()
print(a)
```

Every call is made on the CPU too, with the inputs that the card had, in float64 (in float32 where all of them are bf16:
2^15 times finer than what is judged), and the results are compared. `print(a)`
gives the first call that is wrong with its line, module and shapes, a table of the calls that are furthest off, and what
was not checked and why. A compiled model runs call by call inside it, and a [kernel of your own](own_kernels.md) that is
a formula is checked like any operator.

**The verdicts.** A bf16 has 8 bits, so every result is off by something. To tell that from a fault the call is made twice
more on the CPU with every input moved by one step of its type. As far as the exact result moves then, rounding explains
an error; there is no list of tolerances. A call whose inputs are all fp32 may be off by four times as much: it rounds at
each of its own steps as they were.

| | |
|---|---|
| `rounding` | within what rounding explains: 5 times it over all elements, 30 times at the worst one. The calls of a step of SDXL's U-Net stay below 1.3 and 12 |
| `fidelity` | too far off, and right when it is made again at HiFi4: `numerics(fidelity="HiFi4")` around it mends it |
| `changes` | too far off, and right when it is made again by itself: a fault that depends on what runs beside it, or on how its inputs lie |
| `fault` | too far off, and so again at HiFi4: please report it, with these lines |

**What it does not say.** Each call is judged alone. Where none is wrong, the model still differs from the CPU's or a
GPU's by all the right errors together. `audit(feed="cpu")` gives every next call the CPU's result in place of the
card's: what the model returns then, beside what it returns without the audit, is what they add up to. If your model
differs by much more, look for a difference in the script: other weights, a dropout, `eval()`.

**A real model.** The audit costs three runs of each call on the CPU. `where=` takes only the calls of a module
(`"blocks.3"`), of a line (`"model.py:120"`), of an operator (`"linear"`), or a list of these; the others run as they do
without it. Of a result with more than 4 million elements a sample is compared, which the table says; `elements=` sets
that. `a.table(rows=50, by="module")` has a row a module, `by="operator"` one an operator, and `a.calls` is the list.

**What it can miss.** An error of less than about five steps of the type over a whole result, which is 1 to 2 % in bf16.
A fault that is so small is not told from rounding.

**What it does not see.** Random numbers, classes of Komorebi and packed attention are not compared. The table counts them.
