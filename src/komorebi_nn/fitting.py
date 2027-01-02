"""Weights that no card has room for whole: which are split over the cards, and how.

Module.to("tt") asks plan() before anything goes up. Where all weights fit whole on
every card beside the share left for the work, nothing is done. Else as few as needed
are split, those first that save the most memory for what then crosses: an embedding by
its features, and linears in pairs, those up by their outputs and the one down by its
inputs, for then the wide middle never crosses between the cards. What the user
placed stays.

An optimizer asks once more when it is made, for its state and the gradients.
"""

import contextlib
import sys
import weakref
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn.parameter import is_lazy

from komorebi_nn import _C, device, placing
from komorebi_nn.block_float import FORMATS

#: Smaller tensors are not worth a crossing, in bytes.
LEAST = 1 << 20
#: More linears of one width side by side are no attention's: blocks of such.
MOST_OF_ATTENTION = 12
GB = 1e9
CONVS = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
TURNED_CONVS = (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)


@dataclass
class Held:
    """A tensor of a model: who holds it, and its place."""

    sizes: tuple
    dtype: torch.dtype
    stored: str  # as this block float, or ""
    owners: list
    dim: int | None = None  # it is split on
    fixed: bool = False  # by the user
    stays: bool = False  # it is on tt and not moved now
    now: int = 0  # bytes on a card already
    times: float = 1  # with its gradient and the optimizer's state
    group: bool = False  # it is in a Group
    kind: str = "other"

    def on_a_card(self, dim=None):
        """Bytes that the fullest card holds of it, split on `dim`."""
        return self.times * _C.bytes_on_card(self.sizes, self.dtype, self.stored, dim)


@dataclass
class Group:
    """Tensors that are split together, and what then crosses, in elements for each
    token or pixel."""

    parts: list  # (Held, dim)
    crosses: float

    def saves(self):
        """Bytes less on a card."""
        return sum(h.on_a_card() - h.on_a_card(d) for h, d in self.parts)


@dataclass
class Plan:
    """What was split. str() is the message."""

    cards: int
    need: float  # bytes of all tensors, whole
    room: float  # bytes of a card for them
    work: float  # bytes of a card left free
    each: float = 0  # bytes on a card with the plan
    split: list = field(default_factory=list)  # of Held
    training: bool = False

    def __str__(self):
        counts = {}
        for h in self.split:
            counts[h.kind] = counts.get(h.kind, 0) + 1
        parts = ", ".join(f"{n} {kind}{'s'[: n > 1]}" for kind, n in counts.items())
        size = sum(h.on_a_card() / h.times for h in self.split)
        what = "weights"
        if self.training:
            what = "weights, their gradients and the optimizer's state"
        left = self.room + self.work - self.each
        text = (
            f"the {what} take {_gb(self.need)} and a card has room for "
            f"{_gb(self.room)}: {parts} of {_gb(size)} are split over the {self.cards} "
            f"cards. Each holds {_gb(self.each)} and has {_gb(left)} left for the "
            "work. What crosses between the cards in a step: komorebi_nn.profile(), "
            "crossings(). To choose otherwise: komorebi_nn.colwise, rowwise or "
            'replicate on a module before .to("tt"), or mesh(work=), the '
            "part of a card left free"
        )
        if left < self.work:
            text += (
                f". All that can be split is, and less than {_gb(self.work)} is left"
            )
        return text


def _gb(size):
    return f"{size / GB:.3g} GB"


# ---- what a model holds


def _tensors(modules):
    """(owner, name, tensor) of every tensor of `modules`, a tied one for each owner."""
    for owner in modules:
        for name, tensor in (*owner._parameters.items(), *owner._buffers.items()):
            if tensor is not None and not is_lazy(tensor):
                yield owner, name, tensor


def _held(modules, dtypes=None):
    """{id of a tensor: Held}. `dtypes`: what each dtype becomes on tt."""
    all_held = {}
    for owner, name, tensor in _tensors(modules):
        held = all_held.get(id(tensor))
        if held is None:
            to = (dtypes or {}).get(tensor.dtype, tensor.dtype)
            stored, stays = placing.formats(owner).get(name, ""), False
            if _on_tt(tensor) and to == tensor.dtype:
                stays = dtypes is not None
                now = (
                    _C.format_of(tensor.detach()) if tensor.is_floating_point() else ""
                )
                stored = now if now in FORMATS else ""
            held = Held(tuple(tensor.shape), to, stored, [], stays=stays)
            held.now = _C.held_bytes(tensor.detach()) if _on_tt(tensor) else 0
            held.dim = placing.fit_places(owner).get(name) if _on_tt(tensor) else None
            all_held[id(tensor)] = held
        held.owners.append((owner, name))
        places = placing.places(owner)
        if name in places and not held.fixed:
            held.dim, held.fixed = places[name], True
            if held.dim is not None:
                held.dim %= tensor.dim()
    return all_held


def _may_split(h, dim, cards, least=None):
    """Whether `h` can be split on `dim`; a block float's 16 neighbours stay so."""
    least = LEAST if least is None else least
    if h.fixed or h.stays or h.group or h.dim is not None:
        return False
    if h.sizes[dim] < cards or h.on_a_card() < least:
        return False
    part = -(-h.sizes[dim] // cards)
    return not h.stored or dim != len(h.sizes) - 1 or part % 32 == 0


# ---- what is split together


class _Grouping:
    """Finds every Group of `model`, each tensor in one."""

    def __init__(self, model, all_held, cards):
        self.all_held, self.cards = all_held, cards
        self.groups, self.names = [], {m: name for name, m in model.named_modules()}

    def find(self, model):
        """All of them: linears in pairs, then other layers, then any large tensor."""
        self.open_linears(model)
        for m in self.names:
            h = self.weight(m)
            if h is None or h.group:
                continue
            if isinstance(m, nn.Embedding) and len(h.owners) == 1:
                self.add(h.sizes[1], (h, 1))
            elif isinstance(m, nn.Linear):
                # nothing follows its outputs' split: the terms are summed, or the
                # weight gathered, whichever is sooner
                dim = 1 if _may_split(h, 1, self.cards) else 0
                self.add(h.sizes[0] + h.sizes[1], (h, dim))
            elif isinstance(m, CONVS):
                crosses = h.sizes[0] + h.sizes[1]
                self.add(crosses, (h, 0), beside=self.biases([m]))
            elif isinstance(m, TURNED_CONVS) and m.groups == 1:
                self.add(h.sizes[0] + h.sizes[1], (h, 1))
        for h in self.all_held.values():  # whatever reads them
            if len(h.sizes) > 1 and not h.group:
                self.add(4 * sum(h.sizes), (h, _longest(h.sizes)))
        for m in self.names:
            for name, t in (*m._parameters.items(), *m._buffers.items()):
                if t is not None and id(t) in self.all_held:
                    kind = type(m).__name__ if name == "weight" else f"{name} tensor"
                    self.all_held[id(t)].kind = kind
        return self.groups

    def add(self, crosses, *parts, beside=()):
        """A group of those of `parts` that can be split, the biases with them."""
        parts = [(h, d) for h, d in parts if _may_split(h, d, self.cards)]
        if parts:
            parts += [(h, 0) for h in beside if _may_split(h, 0, self.cards, 0)]
            self.groups.append(Group(parts, crosses))
        for h, _ in parts:
            h.group = True

    def weight(self, m):
        weight = m._parameters.get("weight")
        return None if weight is None else self.all_held.get(id(weight))

    def sides(self, m):
        """A linear's outputs and inputs."""
        return self.weight(m).sizes

    def biases(self, ups):
        found = (m._parameters.get("bias") for m in ups)
        return [self.all_held[id(bias)] for bias in found if bias is not None]

    def pair(self, ups, downs):
        """Up by their outputs, down by their inputs: what is between stays split."""
        parts = [(self.weight(m), 0) for m in ups] + [
            (self.weight(m), 1) for m in downs
        ]
        # what goes in, and the terms of what comes out, in fp32 each way
        crosses = self.sides(ups[0])[1] + 4 * sum(self.sides(m)[0] for m in downs)
        self.add(crosses, *parts, beside=self.biases(ups))

    def is_open(self, m):
        """Whether `m` is a linear that is in no group and may be."""
        h = self.weight(m) if isinstance(m, nn.Linear) else None
        taken = h is None or h.fixed or h.stays or h.group or h.dim is not None
        return not taken and len(h.owners) == 1

    def open_linears(self, module):
        """Pairs the linears inside `module`, the innermost first; gives the rest."""
        if self.is_open(module):
            return [module]
        inner = [m for child in module.children() for m in self.open_linears(child)]
        return self.paired(list(dict.fromkeys(inner)))

    def paired(self, left):
        """Pairs what belongs together of linears in their order; gives the rest."""
        for down in list(left):  # a wide middle: up from and down to one width
            if down not in left:
                continue
            n, wide = self.sides(down)
            before = left[: left.index(down)]
            ups = [m for m in before if self.sides(m) == (wide, n)]
            if ups and wide != n:
                self.pair(ups, [down])
                left = [m for m in left if m is not down and m not in ups]
        # attention: the queries, keys and values up, the results down
        same = [m for m in left if self.sides(m)[1] == self.sides(left[0])[1]]
        if 4 <= len(same) <= MOST_OF_ATTENTION:
            downs = [m for m in same if _gives_out(self.names[m])] or same[-1:]
            ups = [m for m in same if m not in downs]
            if ups and all(self.sides(m)[1] == self.sides(ups[0])[0] for m in downs):
                self.pair(ups, downs)
                left = [m for m in left if m not in ups and m not in downs]
        return left


def _longest(sizes):
    return max(range(len(sizes)), key=sizes.__getitem__, default=None)


def _gives_out(name):
    """Whether a linear of an attention makes its result, by the usual names."""
    last = name.split(".")[-2:]
    return any("out" in part or part in ("o_proj", "o", "wo", "proj") for part in last)


def _choose(model, all_held, room, work, cards):
    """Sets the dims of `all_held` and gives the Plan; None: all fit whole."""

    def total():
        return sum(h.on_a_card(h.dim) for h in all_held.values())

    need = sum(h.on_a_card() for h in all_held.values())
    if total() <= room:
        return None
    if cards == 1:
        return Plan(cards, need, room, work, need)
    groups = _Grouping(model, all_held, cards).find(model)
    groups.sort(key=lambda g: -g.saves() / g.crosses)  # equal ones in their order
    taken, over = [], total() - room
    for group in groups:
        if over <= 0:
            break
        taken.append(group)
        over -= group.saves()
    for group in sorted(taken, key=Group.saves):  # as few as needed
        if over + group.saves() <= 0:
            over += group.saves()
            taken.remove(group)
    for group in taken:
        for h, dim in group.parts:
            h.dim = dim
    split = [h for group in taken for h, _ in group.parts if len(h.sizes) > 1]
    return Plan(cards, need, room, work, total(), split)


# ---- when it is asked


def _free():
    """(bytes free on the fullest card, its bytes in all)."""
    allocated, _, total = _C.memory()
    return total - allocated, total


def _no_room(plan, free, total, cards):
    """The error of a model that does not fit."""
    size, each = plan.need, plan.each
    held = f", {_gb(total - free)} of them in use" if total - free > total / 100 else ""
    if cards == 1:
        what = f"the card has {_gb(total)}{held}"
        helps = (
            "With two cards, komorebi_nn.mesh([0, 1]) before the first use, the "
            "library splits what does not fit; "
        )
    else:
        what = (
            f"split as far as they can be, they take {_gb(each)} of each card, which "
            f"has {_gb(total)}{held}"
        )
        helps = ""
    return torch.OutOfMemoryError(
        f"komorebi_nn: the model's weights take {_gb(size)}, and {what}. Nothing was "
        f'moved. {helps}komorebi_nn.block_float_linears(model) before .to("tt") stores '
        "the linears' weights in half of bfloat16's bytes, and "
        "model.to(torch.bfloat16) takes half of float32's"
    )


def _goes_to(fn, tensors):
    """{dtype: what `fn` makes of it on tt}, or None when it gives no tt tensors."""
    made = {}
    for t in tensors:
        if t.dtype not in made:
            out = fn(torch.empty(0, dtype=t.dtype, device=t.device))
            if not isinstance(out, torch.Tensor) or out.device.type != "tt":
                return None
            made[t.dtype] = out.dtype
    return made


def _said(plan):
    print(f"komorebi_nn: {plan}", file=sys.stderr, flush=True)


_models = weakref.WeakSet()  # what was moved to tt, and modules made there
_opening = None  # of the cards on which that was


def _known():
    """_models, without those of cards that have been closed."""
    global _models, _opening
    if _opening != device.openings():
        _models, _opening = weakref.WeakSet(), device.openings()
    return _models


@contextlib.contextmanager
def _along(dim, placed):
    _C.along_scope(dim, placed)
    try:
        yield
    finally:
        _C.along_scope(None, False)


def moving(model, fn):
    """Module._apply's `fn` for the outermost module, with each tensor made at its place
    and in its format. Raises, with nothing moved, where the model has no room."""
    modules = list(model.modules())
    tensors = [t for *_, t in _tensors(modules)]
    if not tensors:
        return fn
    try:
        dtypes = _goes_to(fn, tensors)
    except (RuntimeError, TypeError, ValueError):  # as it will for the tensors
        return fn
    if dtypes is None:
        for m in modules:
            m.__dict__.pop("_tt_fit", None)
        return fn
    _known().add(model)
    cards = _C.cards()
    all_held = _held(modules, dtypes)
    if all(h.stays for h in all_held.values()):  # nothing moves
        return _placed(modules, all_held, fn)
    free, total = _free()
    free += sum(h.now for h in all_held.values())
    work = device.work_share() * total if cards > 1 else 0
    plan = _choose(model, all_held, free - work, work, cards)
    if plan is not None and (cards == 1 or plan.each > free):
        raise _no_room(plan, free, total, cards)
    _mark(all_held)
    if plan is not None and plan.split:
        _said(plan)
    return _placed(modules, all_held, fn)


def _mark(all_held):
    for h in all_held.values():
        for owner, name in h.owners:
            marks = owner.__dict__.setdefault("_tt_fit", {})
            marks.pop(name, None)
            if h.dim is not None and not h.fixed:
                marks[name] = h.dim
            if not marks:
                del owner.__dict__["_tt_fit"]


def _placed(modules, all_held, fn):
    """`fn` that makes each tensor of `all_held`, and its gradient, where it goes."""
    where = {}
    for owner, name, tensor in _tensors(modules):
        h, stored = all_held[id(tensor)], placing.formats(owner).get(name)
        if h.dim is None and stored is None:
            continue
        where[id(tensor)] = h.dim, h.fixed, stored
        if h.dim is not None and tensor.grad is not None:
            where[id(tensor.grad)] = h.dim, h.fixed, None

    def placed(tensor):
        dim, fixed, stored = where.get(id(tensor), (None, False, None))
        if dim is None:
            out = fn(tensor)
        else:
            with _along(dim, fixed):
                out = fn(tensor)
        if stored is not None and out.is_floating_point():
            _C.block_float_(out.detach(), stored)
        return out

    return placed if where else fn


def _replanned(models, work, training=None, in_place=False):
    """Chooses anew for what lies on tt already, and moves it. `training`: {id of a
    parameter: how many more tensors of its size come with it}. in_place: one after the
    other, for a model that is being made."""
    cards = _C.cards()
    modules = list(dict.fromkeys(m for model in models for m in model.modules()))
    modules = [m for m in modules if any(_on_tt(t) for *_, t in _tensors([m]))]
    if cards < 2 or not modules:
        return None
    all_held = _held(modules)
    tensors = {id(t): t for *_, t in _tensors(modules) if _on_tt(t)}
    grads = 0
    for key, t in tensors.items():
        if training is not None:
            all_held[key].times = 1 + training.get(key, 0)
        if t.grad is not None and training is not None:
            grads += _C.held_bytes(t.grad)
    before = {key: h.dim for key, h in all_held.items()}
    if training is None:  # else what is split stays so
        for h in all_held.values():
            h.dim = h.dim if h.fixed else None
    free, total = _free()
    free += sum(h.now for h in all_held.values()) + grads
    work = device.work_share() * total if work is None else work * total
    root = models[0] if len(models) == 1 else nn.ModuleList(models)
    plan = _choose(root, all_held, free - work, work, cards)
    if plan is not None:
        plan.training = training is not None
    if before == {key: h.dim for key, h in all_held.items()}:
        return plan
    _mark(all_held)
    if in_place or (plan is not None and plan.each > free):
        for key in sorted(tensors, key=lambda key: all_held[key].dim is None):
            _put(tensors[key], all_held[key])
    else:
        _laid_anew(tensors, all_held)
    return plan


def _put(t, h):
    for each in (t, t.grad):
        if each is not None and _on_tt(each):
            _C.place_(each.detach(), h.dim, h.fixed)


def _laid_anew(tensors, all_held):
    """Puts them in their places by way of the host: moved one by one they would leave
    the free memory in pieces that no large tensor fits into."""
    held = []
    for key, t in tensors.items():
        h = all_held[key]
        for each in (t, t.grad):
            if each is not None and _on_tt(each):
                storage = each.untyped_storage()
                stored = h.stored if each is t else ""
                held.append((each.detach(), each.detach().cpu(), h, stored))
                storage.resize_(0)
    while held:
        t, values, h, stored = held.pop(0)
        t.untyped_storage().resize_(values.numel() * values.itemsize)
        _C.place_(t, h.dim, h.fixed)
        t.copy_(values)
        if stored:
            _C.block_float_(t, stored)


def _on_tt(tensor):
    return tensor.device.type == "tt"


def _outermost(models):
    """Those of `models` that are in no other."""
    models = list(models)
    inner = {id(m) for model in models for m in model.modules() if m is not model}
    return [model for model in models if id(model) not in inner]


def fit(model, work=None):
    """Chooses anew which weights of `model`, on tt, are split over the cards: as few as
    needed for all to fit with `work` of each card left free, a part of 1 (None: that of
    mesh()). For a model that was made on tt layer by layer, or beside which there is
    now more or less room. What you placed stays. Returns what was split, or
    None."""
    _known().add(model)
    plan = _replanned([model], work)
    return plan if plan is not None and plan.split else None


def made_on_tt(module, name, param):
    """A parameter is made in `module` on tt: it lies as the module's places say, else
    whole, or split where whole ones have no room any more."""
    _known().add(module)
    places = {**placing.fit_places(module), **placing.places(module)}
    if name in places:
        fixed = name in placing.places(module)
        _C.place_(param.detach(), places[name], fixed)
        return
    if _has_room(param):
        _C.keep_everywhere(param, True)
    else:
        _squeeze(module, name, param)


def _has_room(param):
    if _C.cards() < 2:
        return True
    free, total = _free()
    held = _C.held_bytes(param.detach())
    size = _C.bytes_on_card(param.shape, param.dtype, "", None)
    return free + held - size >= device.work_share() * total


_squeezed = False  # said once


def _squeeze(module, name, param):
    """Splits `param`, and of what was made before it what is still whole."""
    global _squeezed
    h = Held(tuple(param.shape), param.dtype, "", [(module, name)])
    dim = _longest(h.sizes)
    if isinstance(module, (nn.Linear, *CONVS)) and len(h.sizes) > 1:
        dim = 0
    if dim is None or not _may_split(h, dim, _C.cards()):
        _C.keep_everywhere(param, True)
        return
    module.__dict__.setdefault("_tt_fit", {})[name] = dim
    _C.place_(param.detach(), dim, False)
    free, total = _free()
    work = device.work_share() * total
    if free - h.on_a_card(dim) < work:
        others = [m for m in _outermost(_known()) if m is not module]
        if others:
            _replanned(
                others, min(1.0, (work + 2 * h.on_a_card()) / total), in_place=True
            )
    if not _squeezed:
        _squeezed = True
        _said(
            "the parameters made on tt have no room whole on every card: from here on "
            "they are split over the cards as they come. Call komorebi_nn.fit(model) "
            "once the model is made: it chooses with the whole model in view, so that "
            "less crosses; or make the model on the CPU and move it"
        )


def _states(optimizer):
    """Tensors of a parameter's size that `optimizer` keeps for it."""
    options = optimizer.defaults
    if "betas" in options:
        return 2 + bool(options.get("amsgrad"))
    if "momentum" in options:
        plain = isinstance(optimizer, torch.optim.SGD)
        return (not plain) + bool(options["momentum"]) + bool(options.get("centered"))
    return 1


def training(optimizer):
    """An optimizer is made: its state and the gradients need room too."""
    if _C.cards() < 2:
        return
    more = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.device.type == "tt":
                more[id(p)] = 1 + _states(optimizer)
    if not more:
        return
    models = [
        m for m in _outermost(_known()) if any(id(p) in more for p in m.parameters())
    ]
    if models and (plan := _replanned(models, None, more)) and plan.split:
        _said(plan)
