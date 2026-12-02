"""Oracle stripping must remove the expected value, not just the `assert` keyword.
`assert scrub(u) == "x"` turned into `_ = scrub(u) == "x"` would hand the LLM the answer
and make the generated oracles look stronger than they are."""

import ast
from collections import Counter
from pathlib import Path

from ase.togll import TARGETS, count_oracles, drop_tests, strip_oracles


def test_compare_keeps_only_the_subject():
    out = strip_oracles('def test_a():\n    assert scrub(u) == "redacted"\n')
    assert "redacted" not in out
    assert "_ = scrub(u)" in out


def test_literal_on_the_left_keeps_the_non_literal_side():
    out = strip_oracles('def test_a():\n    assert "token" not in scrub(u)\n')
    assert "_ = scrub(u)" in out and "token" not in out


def test_assert_message_is_dropped():
    out = strip_oracles('def test_a():\n    assert f(x), "expected 42"\n')
    assert "42" not in out


def test_raises_becomes_try_except_without_the_exception_type():
    src = "import pytest\ndef test_a():\n    with pytest.raises(ValueError):\n        f(1)\n"
    out = strip_oracles(src)
    assert "ValueError" not in out and "f(1)" in out
    assert count_oracles(out) == 0


def test_stripped_file_has_no_oracles_and_same_tests():
    src = "import pytest\ndef test_a():\n    assert f() == 1\n    with pytest.raises(E):\n        g()\n"
    out = strip_oracles(src)
    assert count_oracles(src) == 2 and count_oracles(out) == 0
    assert [n.name for n in ast.parse(out).body if isinstance(n, ast.FunctionDef)] == ["test_a"]


def test_drop_tests_removes_only_named_functions():
    src = "def test_a():\n    pass\ndef test_b():\n    pass\ndef helper():\n    pass\n"
    out = drop_tests(src, {"test_a"})
    assert "test_a" not in out and "test_b" in out and "helper" in out


def _module_calls(src: str, module_names: set[str]) -> Counter:
    c = Counter()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in module_names:
            c[n.func.id] += 1
    return c


def test_generated_oracles_call_the_code_under_test_exactly_as_the_prefix_does():
    # The comparison with developer oracles is only fair if the LLM added checks, not
    # extra exercise of the module: same calls into stormcloud, same counts.
    gen = Path(__file__).resolve().parents[1] / "togll_generated"
    for name in TARGETS:
        prefix = (gen / f"test_prefix_{name}.py").read_text()
        llm = (gen / f"test_llm_{name}.py").read_text()
        imported = {a.asname or a.name for n in ast.walk(ast.parse(prefix))
                    if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("stormcloud")
                    for a in n.names}
        assert _module_calls(llm, imported) == _module_calls(prefix, imported), name
