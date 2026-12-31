"""The sizes a class of your own takes (own.py). A tensor lies in whole tiles, each
matrix of a batch by itself, and what its last tiles hold past its edge is anything. A
thread's reads are kept from it by Komorebi; a handler says itself what it reads, so
one that is not seen to go element by element takes whole tiles alone."""

import ast
import functools
import inspect
import textwrap

from komorebi.dsl.front.front import TileFunction

from komorebi_nn.formula import STEPS, Traced

TILE = 32
WALKS = ("zip", "self.partition", "km.Stream")  # with .push(), all a handler may call
SYNTAX = (
    *(ast.arguments, ast.arg, ast.FunctionDef, ast.Assign, ast.Expr, ast.For),
    *(ast.Name, ast.Attribute, ast.Subscript, ast.Tuple, ast.Call, ast.keyword),
    *(ast.Constant, ast.BinOp, ast.UnaryOp, ast.Compare, ast.operator, ast.unaryop),
    *(ast.cmpop, ast.expr_context, ast.Pass),
)


def check(kernel, form, sides):
    """Refuses tensors of `sides` ({name: (shape, dtype)}) that `form`'s class cannot be
    shown to take."""
    for name, (shape, _) in sides.items():
        if len(shape) < 2 or 0 in shape:
            raise ValueError(
                f"{kernel!r}: {name} is {list(shape)}: a class takes tensors of two "
                "dims or more, none of them 0"
            )
    if form.any_size is None:
        return
    result = next(iter(kernel.shapes))
    given = sides[result][0]
    for name, (shape, _) in sides.items():
        for dim in (-1, -2):
            if shape[dim] % TILE == 0:
                continue
            why = form.any_size()
            if why is None and shape != given:
                why = f"it is not of {result}'s shape, {list(given)}"
            if why is not None:
                raise ValueError(
                    f"{kernel!r}: {name} is {list(shape)}, and dim {dim} is no "
                    f"multiple of 32. A handler takes such a size where it goes "
                    f"element by element over tensors of one shape: {why}"
                )


def by_elements(method):
    """None where a handler gives each element of its result from the same element of
    its tensors, whatever their size; else what in it is not seen to do so."""
    function = inspect.unwrap(method.function)
    try:
        ((definition),) = ast.parse(textwrap.dedent(inspect.getsource(function))).body
    except (OSError, SyntaxError):
        return "its source is not to be read"
    definition.decorator_list = []
    tensors = {a.arg for a in definition.args.args[1:]}
    parts, others = set(), set()  # the names of a partition, and of anything else
    for node in ast.walk(definition):
        if isinstance(node, ast.Assign) and is_part(node.value):
            parts |= {ast.unparse(target) for target in node.targets}
        elif isinstance(node, (ast.Assign, ast.For)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            others |= {n.id for t in targets for n in ast.walk(t) if hasattr(n, "id")}
    for node in ast.walk(definition):
        why = refused(node, tensors - others, parts - others, function.__globals__)
        if why is not None:
            return f"line {node.lineno}, `{ast.unparse(node)}`, {why}"
    return None


def is_part(node):
    """Whether it is `self.partition(..)`."""
    return isinstance(node, ast.Call) and ast.unparse(node.func) == "self.partition"


def refused(node, tensors, parts, names):
    """What stands against one node of a handler's text, or None."""
    if isinstance(node, (ast.MatMult, ast.FunctionDef, ast.arguments, ast.arg)):
        return None  # a product is refused with its operands
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        return "is a product of tiles"
    if not isinstance(node, SYNTAX):
        return "is no walk over the tensors' tiles" if hasattr(node, "lineno") else None
    if isinstance(node, ast.Subscript):
        whole = ast.unparse(node.value) in tensors and ast.unparse(node.slice) in parts
        return None if whole else "picks tiles"
    if isinstance(node, ast.Attribute):
        text = ast.unparse(node)
        known = text in WALKS or node.attr in ("push", "pages")
        return None if known or text.startswith(("km.", "self.")) else "is not known"
    if not isinstance(node, ast.Call):
        return None
    called = ast.unparse(node.func)
    if is_part(node):
        (*given,) = map(ast.unparse, node.args)
        whole = len(given) == 1 and given[0] in {f"{t}.pages" for t in tensors}
        return None if whole and not node.keywords else "is no part of all the tiles"
    if called in WALKS or called.endswith(".push"):
        known = {each.arg for each in node.keywords} <= {"block", "write"}
        return None if known else "walks in a way of its own"
    function = names.get(called)
    if called.startswith("km."):
        return None if called[3:] in STEPS else "is not element by element"
    if not isinstance(function, TileFunction):
        return "is not known"
    try:
        Traced(function, [True] * len(node.args))
    except Exception as error:  # a trace runs what its author wrote
        return f"is not element by element ({error})"
    return None


@functools.cache
def of_handler(method):
    """by_elements(), once a method."""
    return by_elements(method)
