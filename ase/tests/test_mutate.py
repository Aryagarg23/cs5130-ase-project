"""Mutator properties. Mutation score only compares oracle sets fairly if every oracle set
faces the identical mutant list: each mutant must compile, differ from the original in
exactly one site, and be reproducible by index."""

import ast
from pathlib import Path

import pytest

from ase.mutate import count_sites, mutants

SRC = Path(__file__).resolve().parents[2] / "subjects" / "stormcloud"
TARGETS = ["log_scrub.py", "nlp.py", "tagging_input.py", "evidence.py"]


@pytest.mark.parametrize("name", TARGETS)
def test_every_mutant_compiles_and_differs(name):
    src = (SRC / name).read_text()
    baseline = ast.unparse(ast.parse(src))
    ms = list(mutants(src))
    assert len(ms) == count_sites(src) > 0
    for m in ms:
        compile(m.source, name, "exec")
        assert m.source != baseline, (m.index, m.op, m.line)


@pytest.mark.parametrize("name", TARGETS)
def test_mutants_are_deterministic(name):
    src = (SRC / name).read_text()
    assert [m.source for m in mutants(src)] == [m.source for m in mutants(src)]


def test_docstrings_are_never_mutated():
    src = 'def f():\n    """doc"""\n    return "x"\n'
    kinds = [m.op for m in mutants(src)]
    assert kinds.count("str") == 1  # only "x", never "doc"


def test_each_operator_is_semantic():
    src = "def f(a, b):\n    return a + b if a < b and not a else 1\n"
    outs = {m.op: m.source for m in mutants(src)}
    ns = {}
    for op, code in outs.items():
        exec(code, ns)  # noqa: S102
        inputs = [(0, 1), (1, 2), (2, 1), (0, 0), (3, 5)]
        orig = {}
        exec(src, orig)  # noqa: S102
        assert any(ns["f"](*i) != orig["f"](*i) for i in inputs), op
