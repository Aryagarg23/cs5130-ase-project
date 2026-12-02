"""Small first-order AST mutator (the mutant set TOGLL-style oracle strength is measured on).

Operators: arithmetic swap, comparison flip, and/or swap, `not` removal, integer +1,
True<->False, non-empty string -> "", `return x` -> `return None`. Docstrings are never
mutated. Mutant k changes exactly one site, numbered in ast.walk order of the original
tree, so the same index always means the same mutant.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Iterator
from dataclasses import dataclass

BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.Div: ast.Mult,
       ast.FloorDiv: ast.Mult, ast.Mod: ast.FloorDiv}
CMP = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE, ast.GtE: ast.Lt,
       ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.In: ast.NotIn, ast.NotIn: ast.In,
       ast.Is: ast.IsNot, ast.IsNot: ast.Is}


@dataclass(frozen=True)
class Mutant:
    index: int
    line: int
    op: str
    source: str


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def _sites(tree: ast.AST) -> list[tuple[ast.AST, str]]:
    skip = _docstring_ids(tree)
    in_fstring: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            in_fstring.update(id(v) for v in node.values)
    sites: list[tuple[ast.AST, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and type(node.op) in BIN:
            sites.append((node, "arith"))
        elif isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                if type(op) in CMP:
                    sites.append((node, f"cmp{i}"))
        elif isinstance(node, ast.BoolOp):
            sites.append((node, "boolop"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            sites.append((node, "not"))
        elif isinstance(node, ast.Constant) and id(node) not in skip and id(node) not in in_fstring:
            v = node.value
            if isinstance(v, bool):
                sites.append((node, "bool"))
            elif isinstance(v, int):
                sites.append((node, "int"))
            elif isinstance(v, str) and v:
                sites.append((node, "str"))
        elif isinstance(node, ast.Return) and node.value is not None \
                and not (isinstance(node.value, ast.Constant) and node.value.value is None):
            sites.append((node, "return"))
    return sites


def _apply(node: ast.AST, kind: str) -> None:
    if kind == "arith":
        node.op = BIN[type(node.op)]()
    elif kind.startswith("cmp"):
        i = int(kind[3:])
        node.ops[i] = CMP[type(node.ops[i])]()
    elif kind == "boolop":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif kind == "not":
        # `not x` -> `x`: replace the operator with unary plus on a bool() call
        node.op = ast.UAdd()
        node.operand = ast.Call(ast.Name("bool", ast.Load()), [node.operand], [])
    elif kind == "bool":
        node.value = not node.value
    elif kind == "int":
        node.value = node.value + 1
    elif kind == "str":
        node.value = ""
    elif kind == "return":
        node.value = ast.Constant(None)


def count_sites(source: str) -> int:
    return len(_sites(ast.parse(source)))


def mutants(source: str) -> Iterator[Mutant]:
    original = ast.parse(source)
    n = len(_sites(original))
    for k in range(n):
        tree = copy.deepcopy(original)
        node, kind = _sites(tree)[k]
        line = getattr(node, "lineno", 0)
        _apply(node, kind)
        ast.fix_missing_locations(tree)
        yield Mutant(k, line, kind, ast.unparse(tree))
