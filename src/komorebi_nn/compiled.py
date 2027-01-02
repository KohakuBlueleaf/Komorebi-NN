"""torch.compile on tt: a graph's calls are given as lists of commands kept from its
first run, which goes operator by operator as in eager.

A list holds what eager would give, with every address left open. A call that cannot be
in one (random numbers, a value read by the host, a call across cards, a class of one's
own) runs as in eager between two lists."""

import contextlib
import functools
import itertools
import operator
from collections import deque
from dataclasses import dataclass, field

import torch
from torch import fx
from torch._decomp.decompositions import upsample_compute_output_size
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

from komorebi_nn import _C
from komorebi_nn.constants import ATTENTION, ITS_GRADIENT, make_once
from komorebi_nn.norm_ends import end_layer_norms
from komorebi_nn.product_ends import gated_sum, gated_sums
from komorebi_nn.rms_norms import rms_norms
from komorebi_nn.short_forms import short_forms
from komorebi_nn.turned_halves import turned_halves, turns_beside_maps

#: The recorded runs a graph keeps: one for each way its inputs lie.
MOST_RUNS = 16

#: An input of so many elements at most that is a part of another tensor is copied for
#: each run: a sampler's `times[i]` lies one element further at every step.
FEW = 1024

#: Operators that write a part of what they are given: the form that writes in place,
#: for one whose input nobody reads later.
IN_PLACE = {
    "index_put.default": "index_put_",
    "index_copy.default": "index_copy_",
    "index_add.default": "index_add_",
    "index_fill.int_Scalar": "index_fill_",
    "scatter.src": "scatter_",
    "scatter.value": "scatter_",
    "scatter_add.default": "scatter_add_",
    "scatter_reduce.two": "scatter_reduce_",
}


def _copied(over, value, non_blocking=False):
    """`value` as `over` is, which torch copies first to write over it."""
    return value.to(over.dtype).expand(over.shape).clone()


#: What is called in an operator's place. The trace takes every result to lie in
#: row-major order, where the device may leave it as it is made: a view of it may have
#: to be a copy, which does as well, since nothing here writes through a view.
CALLED = {
    torch.ops.aten.view.default: torch.reshape,
    torch.ops.aten._unsafe_view.default: torch.reshape,
    torch.ops.aten.copy.default: _copied,
}

#: Functions that a group norm makes of its y as it writes it, by the number of
#: `_C.group_norm`'s tail.
TAILS = {
    torch.ops.aten.silu.default: 1,
    torch.ops.aten.gelu.default: 2,
    torch.ops.aten.relu.default: 3,
}

#: Where the inputs of a product are that can add a tensor to its result.
LINEAR = torch.ops.aten.linear.default
CONVOLUTION = torch.ops.aten.convolution.default
BMM = torch.ops.aten.bmm.default

#: Casts, which are maps that torch does not mark as pointwise.
CASTS = {torch.ops.aten._to_copy.default, torch.ops.aten.copy.default}

#: Sums that may end a map's program.
SUMS = {torch.ops.aten.sum.dim_IntList, torch.ops.aten.mean.dim}

#: Over so many nodes a map is moved to the one it reads: what it makes is alive for
#: as many more.
NEAR = 32


def _linear_plus(x, weight, bias, plus, dtype):
    return _C.matmul_plus(x, weight.t(), bias, plus, dtype)


#: What calls the device by itself, and gives new tensors.
CALLS = {
    _C.asserted,
    _C.group_norm,
    _C.norm_of_rows,
    _C.matmul_plus,
    _C.conv_plus,
    _C.linear_gradients,
    _C.convolution_gradients,
    _linear_plus,
    gated_sum,
}

#: A dropout of a trace, and its gradient, which draws the numbers again.
DROPOUT = torch.ops.komorebi_nn.dropout_drawn.default
DROPOUT_AGAIN = torch.ops.komorebi_nn.dropout_again.default

#: What reads the numbers that a forward's call drew.
AGAIN = {DROPOUT_AGAIN, ITS_GRADIENT}

#: Where torch keeps the Python forms that a trace uses in place of an operator.
TAKEN_APART = {
    torch._C.DispatchKey.Autograd,
    torch._C.DispatchKey.CompositeImplicitAutograd,
}

#: The view that these write their second argument through.
WRITTEN_VIEW = {
    "slice_scatter.default": torch.ops.aten.slice.Tensor,
    "select_scatter.default": torch.ops.aten.select.int,
    "diagonal_scatter.default": torch.ops.aten.diagonal.default,
    "as_strided_scatter.default": torch.ops.aten.as_strided.default,
}


@dataclass
class Made:
    """What a node of a graph became: numbers of commands in its list, those that maps
    make together at each of them, and its tensors (dtype, shape). Its readers are
    places in the graph; the last of them, and of those of its views, is `last_read`
    (-1: nobody)."""

    node: fx.Node
    place: int
    commands: list
    operands: list
    results: list
    readers: list
    last_read: int


@dataclass
class Stretch:
    """Nodes that run together: as `listed`, or each as in eager where it is None."""

    nodes: range
    listed: object = None
    inputs: list = field(default_factory=list)
    numbers: list = field(default_factory=list)  # inputs that are _told
    outputs: list = field(default_factory=list)
    told: list = field(default_factory=list)  # outputs that are
    made: list = field(default_factory=list)


@dataclass(eq=False)
class Run:
    """A recorded run: `key` is all it depends on that no tensor says."""

    key: tuple
    stretches: list


def _tensors(values):
    """Those among the values of nodes, some of which have several."""
    for value in values:
        for one in value if isinstance(value, (list, tuple)) else [value]:
            if _on_tt(one):
                yield one


def _on_tt(value):
    return isinstance(value, torch.Tensor) and value.device.type == "tt"


def _described(values):
    return [(v.dtype, tuple(v.shape)) for v in values if isinstance(v, torch.Tensor)]


def _line(node):
    """Where the script calls what `node` came from: " at FILE:LINE"."""
    calls = [
        line.strip()
        for line in (node.meta.get("stack_trace") or "").splitlines()
        if line.strip().startswith('File "')
    ]
    if not calls:
        return ""
    file, line = calls[-1].split(", ")[:2]
    tail = node.meta.get("tail")  # the node whose function it makes too
    ends = f"+{tail.target.__name__.partition('.')[0]}{_line(tail)}" if tail else ""
    return f" at {file[6:-1]}:{line.removeprefix('line ')}{ends}"


def _told(value):
    """Whether it is what the host keeps of a dropout for its gradient: which numbers
    were drawn."""
    host = isinstance(value, torch.Tensor) and value.device.type == "cpu"
    return host and value.dtype == torch.int64


class Graph:
    """A graph of aten operators as a function of its inputs."""

    def __init__(self, module, joins=True, backward=False):
        self.module = module
        self.few = 0 if backward else FEW  # what a forward leaves lies as it did
        self.joins = joins  # maps that read each other's results are one call
        self.nodes = list(module.graph.nodes)
        self.place = {node: i for i, node in enumerate(self.nodes)}
        self.inputs = [i for i, n in enumerate(self.nodes) if n.op == "placeholder"]
        self.where = [_line(node) for node in self.nodes]
        self.last = {}  # by place: the last node that reads it
        for i, node in enumerate(self.nodes):
            for read in node.all_input_nodes:
                self.last[self.place[read]] = i
        self.drops = [[] for _ in self.nodes]  # what no node after this one reads
        for read, i in self.last.items():
            self.drops[i].append(read)
        self.loose = {}  # nodes that no list holds, and why
        #: Inputs that say which numbers a forward drew, read to draw them again.
        self.numbers = {
            i for i in self.inputs if {n.target for n in self.nodes[i].users} & AGAIN
        }
        self.root, self.last_read = self._values()
        self.dies = self._dying()
        #: Attention whose gradient follows: its second result is read.
        self.trains = {
            i
            for i, node in enumerate(self.nodes)
            if node.target is ATTENTION and any(n.args[1] == 1 for n in node.users)
        }
        #: What a call is told that it cannot see (_C.hint), where there is something.
        self.hints = {
            i: hint
            for i, node in enumerate(self.nodes)
            if any(
                hint := (
                    node.meta.get("short", False),
                    node.meta.get("heads_first", False),
                )
            )
        }
        self.runs = deque(maxlen=MOST_RUNS)
        self.moving = set()  # inputs that lie in another place of a tensor each time
        self._boxed_call = True  # what torch looks for: the arguments come as one list

    def _values(self):
        """By place: the node whose value one is or is a view of, and of such a node
        the last that reads its value, by whatever view."""
        root, last = {}, {}
        for i, node in enumerate(self.nodes):
            root[i] = i
            schema = getattr(node.target, "_schema", None)
            views = node.target not in CALLS and (
                schema is None
                or any(
                    a.alias_info is not None and not a.alias_info.is_write
                    for a in schema.arguments
                )
            )
            if node.op == "call_function" and views and node.all_input_nodes:
                root[i] = root[self.place[node.all_input_nodes[0]]]
            for read in node.all_input_nodes:
                last[root[self.place[read]]] = i
        return root, last

    def _dying(self):
        """The nodes that may write into their first argument: made in this graph, with
        no reader of it, or of a view of it, after them."""
        found = set()
        for i, node in enumerate(self.nodes):
            name = str(node.target).removeprefix("aten.")
            if node.op != "call_function" or name not in {*IN_PLACE, *WRITTEN_VIEW}:
                continue
            first = node.args[0]
            of = self.root[self.place[first]]
            made = self.nodes[of].op == "call_function"
            alone = self.place[first] == of and self.last_read[of] == i
            if made and alone and node.all_input_nodes.count(first) == 1:
                found.add(i)
        return found

    # ---- one node ----

    def _call(self, i, values):
        node = self.nodes[i]
        if node.op == "get_attr":
            value = self.module
            for name in node.target.split("."):
                value = getattr(value, name)
            return value
        args = fx.node.map_arg(node.args, lambda n: values[self.place[n]])
        kwargs = fx.node.map_arg(node.kwargs, lambda n: values[self.place[n]])
        if node.op == "output":
            return args[0]
        if node.op != "call_function":
            raise NotImplementedError(f"tt: a graph with a {node.op} node")
        try:
            if i in self.dies:
                return self._written(node, args, kwargs)
            if i in self.trains:
                outer = _C.keep_sums(True)
                try:
                    return node.target(*args, **kwargs)
                finally:
                    _C.keep_sums(outer)
            if i in self.hints:
                outer = _C.hint(*self.hints[i])
                try:
                    return node.target(*args, **kwargs)
                finally:
                    _C.hint(*outer)
            return CALLED.get(node.target, node.target)(*args, **kwargs)
        except Exception as error:
            if self.where[i] and hasattr(error, "add_note"):
                name = getattr(node.target, "__name__", None) or node.target
                error.add_note(f"{name}{self.where[i]}")
            raise

    @staticmethod
    def _written(node, args, kwargs):
        name = str(node.target).removeprefix("aten.")
        if name in IN_PLACE:
            form = getattr(torch.ops.aten, IN_PLACE[name])
            return getattr(form, name.partition(".")[2])(*args, **kwargs)
        into, value, *rest = args
        WRITTEN_VIEW[name](into, *rest, **kwargs).copy_(value)
        return into

    def _free(self, i, values):
        for read in self.drops[i]:
            values[read] = None

    # ---- the runs ----

    def __call__(self, args):
        """The outputs. It takes the arguments as one list and empties it, so that what
        only the graph reads is freed on the way."""
        values = [None] * len(self.nodes)
        copied = {self.inputs[k] for k in _C.small_parts(args, self.few)}
        for i, value in zip(self.inputs, args, strict=True):
            values[i] = value
        args.clear()
        for i in copied | self.moving:
            if _C.is_part(values[i]):
                values[i] = values[i].clone()
        plain = tuple(
            values[i] for i in self.inputs if not isinstance(values[i], torch.Tensor)
        )
        key = (plain, _C.numerics())
        moved = set()
        for run in self.runs:
            if run.key == key and self._again(run, values, moved):
                return values[-1]
        if moved:
            self._copy_from_now(moved)
            for i in moved:
                values[i] = values[i].clone()
        return self._first(key, values)

    def _copy_from_now(self, moved):
        """Has every later call copy these inputs: parts of a tensor that are in another
        place of it each time. The runs were made with them as they lay."""
        self.moving |= moved
        self.runs.clear()

    def _moved(self, stretch, values):
        """The inputs of the graph that are seen as this stretch had them, but are in
        another place of a tensor."""
        found = stretch.listed.moved([values[i] for i in stretch.inputs])
        found = {stretch.inputs[k] for k in found}.intersection(self.inputs)
        return {i for i in found if _C.is_part(values[i])}

    def _give(self, stretch, values):
        """Gives a stretch's list; False, with nothing done, where a value lies in
        another way than it did."""
        made = stretch.listed.run(
            [values[i] for i in stretch.inputs], [values[i] for i in stretch.numbers]
        )
        if made is None:
            return False
        for i, value in zip(
            stretch.outputs + stretch.told, itertools.chain(*made), strict=True
        ):
            values[i] = value
        for i in stretch.nodes:
            self._free(i, values)
        return True

    def _again(self, run, values, moved):
        """Gives a run again; False, with nothing done, where the inputs of its first
        list lie in another way than they did: `moved` gets those in another place."""
        began = False
        for stretch in run.stretches:
            listed = stretch.listed is not None
            if listed and self._give(stretch, values):
                began = True
                continue
            # the values lie as they did: there is no room for it, but one by one
            crowded = listed and stretch.listed.fits(
                [values[i] for i in stretch.inputs]
            )
            if listed and not crowded:
                elsewhere = self._moved(stretch, values)
                if not began:
                    moved |= elsewhere
                    return False
                if elsewhere:
                    self._copy_from_now(elsewhere)
                elif run in self.runs:
                    self.runs.remove(run)  # what it was made with is laid anew since
            for i in stretch.nodes:
                values[i] = self._call(i, values)
                self._free(i, values)
            began = True
        return True

    # ---- the first run ----

    def _first(self, key, values):
        """Runs node by node and keeps the commands. A node that turns out not to fit in
        a list is remembered: the next run is recorded around it."""
        loose = self._read_by_host(values)
        stretches, whole = [], True
        body = [i for i, n in enumerate(self.nodes) if n.op != "placeholder"]
        for alone, group in itertools.groupby(body, loose.__contains__):
            nodes = list(group)
            stretch = Stretch(range(nodes[0], nodes[-1] + 1))
            if alone:
                for i in nodes:
                    values[i] = self._call(i, values)
                    self._free(i, values)
            else:
                whole &= self._record(stretch, values)
            stretches.append(stretch)
        if whole:
            self.runs.appendleft(Run(key, stretches))
        return values[-1]

    def _read_by_host(self, values):
        """The nodes that no list holds: those known not to, those that read a tensor
        of the host's, and those that read what these make for it."""
        if _C.kind() == "host":
            return set(range(len(self.nodes)))
        loose = set(self.loose)
        host = {
            i
            for i in self.inputs
            if isinstance(values[i], torch.Tensor)
            and not _on_tt(values[i])
            and not (i in self.numbers and _told(values[i]))
        }
        for i, node in enumerate(self.nodes):
            reads = {self.place[n] for n in node.all_input_nodes}
            if node.op in ("get_attr", "output"):
                loose.add(i)
            elif node.op == "call_function" and reads & host:
                loose.add(i)
            elif node.target is operator.getitem and reads & loose:
                loose.add(i)  # a list is given tensors, not a node's several results
            if i in loose or reads & host:
                value = node.meta.get("val")
                some = value if isinstance(value, (list, tuple)) else [value]
                if not all(_on_tt(v) for v in some):
                    host.add(i)
        return loose

    @staticmethod
    def _give_held(recorder):
        _C.record(recorder)
        try:
            recorder.give_held()
            recorder.broken()  # no node's own
        finally:
            _C.record(None)

    def _leave_out(self, i, stretch, why):
        """No list holds what made the value of node `i`: the node, or the one with
        commands that it is a view of."""
        while True:
            self.loose[i] = why
            made, reads = stretch.made[i - stretch.nodes.start], None
            for node in self.nodes[i].all_input_nodes[:1]:
                reads = self.place[node]
            if made.commands or reads is None or reads < stretch.nodes.start:
                return
            i = reads

    def _record(self, stretch, values):
        """Runs a stretch with its calls recorded and makes its list; False where one of
        its nodes broke it."""
        nodes = stretch.nodes
        read = {self.place[n] for i in nodes for n in self.nodes[i].all_input_nodes}
        before = sorted(i for i in read if i < nodes.start)
        single = all(
            _on_tt(v) or not isinstance(v, (list, tuple))
            for v in map(values.__getitem__, before)
        )
        stretch.inputs = [
            i for i in before if _on_tt(values[i]) and not _C.is_open(values[i])
        ]
        stretch.numbers = [i for i in before if _told(values[i])]
        inputs = [_C.note(values[i]) for i in stretch.inputs]
        recorder = _C.Recorder()
        recorder.joins = self.joins
        recorder.know_numbers([values[i] for i in stretch.numbers])
        for value in _tensors(values):
            recorder.know(value)
        whole = True
        for i in nodes:
            node = self.nodes[i]
            reads = [values[self.place[n]] for n in node.all_input_nodes]
            operands = _described(reads)
            # what the cards hold terms of is neither given to a list nor made by one:
            # when it is summed decides how it is rounded
            is_open = any(map(_C.is_open, _tensors(reads)))
            first = recorder.steps
            recorder.where, recorder.node = self.where[i], i
            del reads  # a result that nobody holds any more is not written
            _C.record(recorder)
            try:
                values[i] = self._call(i, values)
            finally:
                _C.record(None)
            is_open = is_open or any(map(_C.is_open, _tensors([values[i]])))
            if why := recorder.broken() or (is_open and "terms on several cards"):
                self.loose[i] = why
                whole = False
                self._give_held(recorder)
                for value in _tensors(values):  # those after it start from here
                    recorder.know(value)
            results = _described(_tensors([values[i]]))
            readers = sorted(self.place[n] for n in node.users)
            stretch.made.append(
                Made(
                    node,
                    i,
                    list(range(first, recorder.steps)),
                    operands,
                    results,
                    readers,
                    self.last_read.get(self.root[i], -1),
                )
            )
            self._free(i, values)
        self._give_held(recorder)
        if not whole:
            return False
        for first, last, places in recorder.together:
            for made in stretch.made:  # who asked for a map did not make it
                made.commands = [k for k in made.commands if not first <= k < last]
            for place in places:
                stretch.made[place - nodes.start].commands += range(first, last)
        later = [i for i in nodes if self.last.get(i, -1) >= nodes.stop]
        told = [i for i in later if _told(values[i]) and recorder.tells(values[i])]
        later = [i for i in later if i not in told]
        single = single and all(_on_tt(values[i]) for i in later)
        if recorder.steps == 0 or not single:
            return True  # views alone, or a node's several results: as in eager
        stretch.outputs, stretch.told = later, told
        outputs = []
        for i in later:
            outputs.append(_C.note(values[i]))
            if not recorder.holds(values[i]):
                self._leave_out(i, stretch, "a value that no call makes")
                whole = False
        if not whole:
            return False
        stretch.listed = _C.Listed(recorder, inputs, outputs, [values[i] for i in told])
        return True


def _stack_selected(graph):
    """A script that takes a tensor apart by `a, b, c = x` is traced as a select for
    each, whose gradients are each put into zeros and added up: one stack of them."""
    add, back = torch.ops.aten.add.Tensor, torch.ops.aten.select_backward.default

    def parts(node, top):
        if not isinstance(node, fx.Node):
            return None
        if node.target is add and not node.kwargs and (top or len(node.users) == 1):
            found = [parts(n, False) for n in node.args]
            return None if None in found else sum(found, [])
        alone = node.target is back and len(node.users) == 1
        return [node] if alone else None

    for node in reversed(list(graph.nodes)):
        if node.target in (add, back) and not node.users:
            graph.erase_node(node)
            continue
        found = parts(node, True) if node.target is add else None
        if not found:
            continue
        _, sizes, dim, _ = found[0].args
        order = {n.args[3]: n for n in found}
        alike = all(n.args[1:3] == (sizes, dim) for n in found)
        if (
            not alike
            or len(order) != len(found)
            or set(order) != set(range(sizes[dim]))
        ):
            continue
        with graph.inserting_before(node):
            pieces = [order[i].args[0] for i in range(sizes[dim])]
            whole = graph.call_function(torch.ops.aten.stack.default, (pieces, dim))
        whole.meta = dict(node.meta)
        node.replace_all_uses_with(whole)
        graph.erase_node(node)


def _checks_are_read(graph):
    """What reads a value after a check of it reads it by way of the check: a call's
    failure is its results', and nobody reads a check's."""
    aten = torch.ops.aten
    place = {node: i for i, node in enumerate(graph.nodes)}
    for node in [n for n in graph.nodes if n.target is aten._assert_async.msg]:
        right, message = node.args
        checked = right
        while checked.meta["val"].dtype == torch.bool and checked.op != "placeholder":
            if len(checked.all_input_nodes) != 1:
                break
            (checked,) = checked.all_input_nodes
        value = checked.meta["val"]
        later = [n for n in checked.users if place.get(n, -1) > place[node]]
        if not later or value.dtype == torch.bool:
            continue
        with graph.inserting_before(node):
            zero = graph.call_function(_C.asserted, (right, message, value.dtype))
            zero.meta = {**node.meta, "val": value.new_zeros(())}
            read = graph.call_function(aten.add.Tensor, (checked, zero))
            read.meta = {**node.meta, "val": value}
        place[zero] = place[read] = place[node]
        for user in later:
            user.replace_input_with(checked, read)
        graph.erase_node(node)


def _end_norms(graph):
    """A group norm whose y one function alone reads makes that function's result."""
    norm = torch.ops.aten.native_group_norm.default
    for node in [n for n in graph.nodes if n.target is norm]:
        read = [n for n in node.users if n.users]
        if len(read) != 1 or read[0].target is not operator.getitem or read[0].args[1]:
            continue  # its mean and deviation are read: by a backward graph
        (y,) = read
        end = next(iter(y.users))
        if len(y.users) != 1 or end.target not in TAILS or end.args != (y,):
            continue
        a, b = y.meta["val"], end.meta["val"]
        exact = end.kwargs.get("approximate", "none") == "none"
        if not exact or a.dtype != b.dtype or a.shape != b.shape:
            continue
        x, weight, bias, *_, groups, eps = node.args
        with graph.inserting_before(end):
            given = (x, groups, weight, bias, eps, TAILS[end.target])
            whole = graph.call_function(_C.group_norm, given)
        whole.meta = {**node.meta, "val": b, "tail": end}
        end.replace_all_uses_with(whole)
        for gone in (end, *node.users, node):
            graph.erase_node(gone)


def _drop_places(graph):
    """A max pool whose places nobody reads gives its values alone."""
    aten = torch.ops.aten
    alone = {
        aten.max_pool2d_with_indices.default: aten.max_pool2d.default,
        aten.max_pool3d_with_indices.default: aten.max_pool3d.default,
    }
    for node in [n for n in graph.nodes if n.target in alone]:
        if any(n.target is not operator.getitem or n.args[1] for n in node.users):
            continue
        with graph.inserting_before(node):
            values = graph.call_function(alone[node.target], node.args, node.kwargs)
        values.meta = {**node.meta, "val": node.meta["val"][0]}
        for read in list(node.users):
            read.replace_all_uses_with(values)
            graph.erase_node(read)
        graph.erase_node(node)


def _drop_ones(graph):
    """Takes out `x * 1` and `x / 1`, which libraries write for a factor that is a
    setting."""
    aten = torch.ops.aten
    for node in list(graph.nodes):
        if node.target not in (aten.mul.Tensor, aten.div.Tensor, aten.mul.Scalar):
            continue
        x, by = node.args if len(node.args) == 2 else (None, None)
        if isinstance(by, torch.fx.Node) or isinstance(by, bool) or by != 1:
            continue
        x_is, is_ = x.meta["val"], node.meta["val"]
        # what a script is given or gives must stay a tensor of its own
        own = x.op == "call_function" and all(n.op != "output" for n in node.users)
        if own and x_is.dtype == is_.dtype and x_is.shape == is_.shape:
            node.replace_all_uses_with(x)
            graph.erase_node(node)


def _behind(node):
    """What `node` shows, itself or through calls that only put elements in another
    order, and these calls, the last first; each is read by the next one alone."""
    aten, through = torch.ops.aten, []
    orders = {aten.view.default, aten.permute.default, aten.transpose.int}
    while (
        node.op == "call_function"
        and len(node.users) == 1
        and node.target in {*orders, aten.clone.default, aten._unsafe_view.default}
    ):
        sizes = node.args[0].meta["val"].shape
        if not all(isinstance(size, int) for size in sizes):
            break  # a symbol, which only a node of the graph can say
        through.append(node)
        node = node.args[0]
    return node, through


def _undone(graph, plus, through):
    """`plus` in the order of what `through` begins with."""
    for node in through:
        before = node.args[0].meta["val"]
        if node.target is torch.ops.aten.permute.default:
            dims = [d % before.dim() for d in node.args[1]]
            back = sorted(range(len(dims)), key=dims.__getitem__)
            call = (torch.ops.aten.permute.default, (plus, back))
        elif node.target is torch.ops.aten.transpose.int:
            call = (torch.ops.aten.transpose.int, (plus, *node.args[1:]))
        elif node.target is torch.ops.aten.clone.default:
            continue
        else:
            call = (torch.ops.aten.view.default, (plus, list(before.shape)))
        value = plus.meta["val"]
        plus = graph.call_function(*call)
        plus.meta = {**node.meta, "val": before.to(value.dtype)}
    return plus


def _with_sum(product, dtype):
    """The call that makes `product` and adds to it, as a function, and its arguments
    around the tensor that is added; None: it has none."""
    if product.target is LINEAR:
        x, weight, bias = (*product.args, None)[:3]
        if x.meta["val"].dim() < 2 or weight.meta["val"].dim() != 2:
            return None
        return _linear_plus, (x, weight, bias), (dtype,)
    if product.target is BMM:
        return _C.matmul_plus, (*product.args, None), (dtype,)
    if product.target is CONVOLUTION and not product.args[6]:  # not transposed
        x, weight, bias, stride, padding, dilation, _, _, groups = product.args
        return (
            _C.conv_plus,
            (x, weight, bias),
            (stride, padding, dilation, groups, dtype),
        )
    return None


def _sums_in_products(graph):
    """A product or convolution whose result one add alone reads makes the sum: where
    the add stood, so that what it adds is there."""
    place = {node: i for i, node in enumerate(graph.nodes)}
    real = (torch.bfloat16, torch.float32)
    for add in [n for n in graph.nodes if n.target is torch.ops.aten.add.Tensor]:
        if add.kwargs or len(add.all_input_nodes) != 2 or len(add.args) != 2:
            continue  # by a factor, or of a number
        made = add.meta["val"]
        vals = [n.meta["val"] for n in add.args]
        if made.dtype not in real or any(
            v.shape != made.shape or v.dtype not in real for v in vals
        ):
            continue
        # of two products the later one, which the other's result waits for less long
        for term in sorted(add.args, key=place.__getitem__, reverse=True):
            product, through = _behind(term)
            alone = product.op == "call_function" and len(product.users) == 1
            call = _with_sum(product, made.dtype) if alone else None
            if call is None:
                continue
            (plus,) = (n for n in add.args if n is not term)
            function, before, after = call
            with graph.inserting_before(add):
                plus = _undone(graph, plus, through)
                whole = graph.call_function(function, (*before, plus, *after))
                shown = product.meta["val"].to(made.dtype)
                whole.meta = {**product.meta, "val": shown, "tail": add}
                last = whole
                for node in reversed(through):
                    if node.target is not torch.ops.aten.clone.default:
                        again = graph.call_function(node.target, (last, *node.args[1:]))
                        shown = node.meta["val"].to(made.dtype)
                        again.meta = {**node.meta, "val": shown}
                        last = again
            place[last] = place[add]
            add.replace_all_uses_with(last)
            for gone in (add, *through, product):
                graph.erase_node(gone)
            break


def _wide_gradients(graph):
    """The gradients of a weight and a bias that casts to float32 alone read, as under
    autocast, are made in float32: the product has summed them so."""
    aten = torch.ops.aten
    calls = {aten.linear_backward.default, aten.convolution_backward.default}
    for node in [n for n in graph.nodes if n.target in calls]:
        parts = [n for n in node.users if n.args[1] in (1, 2)]
        casts = [user for part in parts for user in part.users]
        if not casts or any(
            n.target is not aten._to_copy.default
            or n.meta["val"].dtype != torch.float32
            or n.args[0].meta["val"].dtype != torch.bfloat16
            for n in casts
        ):
            continue
        if node.target is aten.linear_backward.default:
            call = (_C.linear_gradients, (*node.args, torch.float32))
        elif node.args[0].meta["val"].dim() == 4:
            grad, x, w, _, *how, _, groups, wanted = node.args
            given = (grad, x, w, *how, groups, wanted, torch.float32)
            call = (_C.convolution_gradients, given)
        else:
            continue
        with graph.inserting_before(node):
            whole = graph.call_function(*call)
        dx, *wide = node.meta["val"]
        wide = [v if v is None else v.to(torch.float32) for v in wide]
        whole.meta = {**node.meta, "val": (dx, *wide)}
        for cast in casts:
            cast.replace_all_uses_with(cast.args[0])
            graph.erase_node(cast)
        for part in parts:
            part.meta = {**part.meta, "val": wide[part.args[1] - 1]}
        node.replace_all_uses_with(whole)
        graph.erase_node(node)


def _is_map(node):
    random = torch.Tag.nondeterministic_seeded in getattr(node.target, "tags", ())
    marked = torch.Tag.pointwise in getattr(node.target, "tags", ())
    return node.target in CASTS | {DROPOUT_AGAIN} or (marked and not random)


def _maps_together(graph):
    """Moves maps, and sums that alone read one, up to the map that they read, so that
    they are given as one: any order of the graph gives the same values."""
    nodes = list(graph.nodes)
    schemas = [getattr(n.target, "_schema", None) for n in nodes]
    if any(schema is not None and schema.is_mutable for schema in schemas):
        return
    place = {node: i for i, node in enumerate(nodes)}
    done = set()

    def alike(a, b):
        a, b = a.meta.get("val"), b.meta.get("val")
        both = isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
        return both and a.shape == b.shape

    def missing(node):
        """The views that `node` waits for alone; None: it waits for something else."""
        found = []
        for read in node.all_input_nodes:
            if read in done or read in found:
                continue
            view = read.target is operator.getitem or getattr(
                read.target, "is_view", False
            )
            before = missing(read) if view else None
            if before is None:
                return None
            found += [n for n in before if n not in found] + [read]
        return found

    for node in nodes:
        if node in done:
            continue
        done.add(node)
        last, reads = node, deque([node] if _is_map(node) else [])
        if node.target is DROPOUT:  # it stays, so that numbers are drawn in order
            for y in [n for n in node.users if n.args[1] == 0 and n not in done]:
                last.append(y)
                last = y
                done.add(y)
                reads.append(y)
        while reads:
            made = reads.popleft()
            for user in sorted(made.users, key=place.__getitem__):
                joins = (_is_map(user) and alike(made, user)) or (
                    user.target in SUMS and len(made.users) == 1
                )
                near = place[user] - place[node] <= NEAR
                if user in done or not joins or not near:
                    continue
                views = missing(user)
                if views is None:
                    continue
                for moved in (*views, user):
                    last.append(moved)
                    last = moved
                    done.add(moved)
                if _is_map(user):
                    reads.append(user)


def compile_graph(module, example_inputs, joins=True, backward=False):
    """A graph of aten operators as a function; on the host device each operator runs
    as it does in eager."""
    graph = module.graph
    _stack_selected(graph)
    first = next(node for node in graph.nodes if node.op != "placeholder")
    for node in [n for n in graph.nodes if n.op == "get_attr"]:
        if node is not first:
            first.prepend(node)  # a constant among the calls would part a list
    _checks_are_read(graph)
    _drop_places(graph)
    if joins:
        _end_norms(graph)
        end_layer_norms(graph)
        _drop_ones(graph)
        gated_sums(graph)
        _sums_in_products(graph)
        _wide_gradients(graph)
        short_forms(graph)
        turns_beside_maps(graph, _is_map)
        _maps_together(graph)
    return Graph(module, joins, backward)


@functools.cache
def _own_kernels():
    """The operators that torch has a trace take apart in Python, though tt runs them
    whole: those with a kernel here, and the forms of theirs that lead to one."""
    listed = torch._C._dispatch_get_registrations_for_dispatch_key
    names = {*listed("PrivateUse1"), *listed("AutogradPrivateUse1")}
    found = []
    names = {n.partition("::")[2].partition(".")[0] for n in names}
    for name in names - {"native_batch_norm"}:  # it writes its running means unsaid
        packet = getattr(torch.ops.aten, name, None)
        forms = [getattr(packet, form) for form in packet.overloads()] if packet else ()
        found += [f for f in forms if TAKEN_APART & f.py_kernels.keys()]
    return found


def _resized(whole, apart, x, output_size, *how):
    """A resize by its "vec" form as `whole`, the form with a kernel, for sizes that are
    numbers: its gradient takes no symbol. A size that is read from a tensor stays one;
    then a resize with a gradient is `apart`, torch's Python form, picks by an index."""
    *corners, factors = how
    size = upsample_compute_output_size(x.shape, output_size, factors)
    try:
        size = [int(n) for n in (*x.shape, *size)][x.dim() :]
    except GuardOnDataDependentSymNode:
        if x.requires_grad:
            return apart(x, output_size, *how)
    return whole(x, size, *corners, *(factors or [None] * len(size)))


@contextlib.contextmanager
def _whole_operators():
    """While it is on a trace keeps the operators that tt runs whole."""
    kept = []
    for form in _own_kernels():
        kept.append((form, dict(form.py_kernels)))
        for key in TAKEN_APART:
            form.py_kernels.pop(key, None)
        if form._overloadname == "vec":
            key = torch._C.DispatchKey.CompositeImplicitAutograd
            whole, apart = form.overloadpacket.default, kept[-1][1].get(key)
            form.py_kernels[key] = functools.partial(_resized, whole, apart)
        form._dispatch_cache.clear()
    try:
        yield
    finally:
        for form, kernels in kept:
            form.py_kernels.clear()
            form.py_kernels.update(kernels)
            form._dispatch_cache.clear()


def backend(module, example_inputs, options=None):
    """The torch.compile backend "tt", and its default for a module on tt. With the
    option "join" False its results are eager's to the bit, to compare the two."""
    from torch._dynamo.backends.common import aot_autograd  # noqa: PLC0415
    from torch._functorch.partitioners import (  # noqa: PLC0415
        default_partition,
        has_recomputable_ops,
    )

    joins = (options or {}).get("join", True)
    build = functools.partial(compile_graph, joins=joins)
    module = turned_halves(rms_norms(module)) if joins else module

    def infer(module, inputs):
        if joins:
            make_once(module)
        return build(module, inputs)

    def part(module, inputs, **known):
        if joins and not has_recomputable_ops(module):
            make_once(module)
        return default_partition(module, inputs, **known)

    with _whole_operators():
        return aot_autograd(
            fw_compiler=build,
            bw_compiler=functools.partial(build, backward=True),
            inference_compiler=infer,
            partition_fn=part,
        )(module, example_inputs)
