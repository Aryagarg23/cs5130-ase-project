"""TOGLL-style oracle generation on Stormcloud (Hossain & Dwyer, ICSE 2025).

TOGLL's question: given a test *prefix* (the calls, no assertions) and the code under
test, can an LLM write the oracle (assertions / expected exceptions), and how strong are
those oracles? Strength is the mutation score; correctness is the false-positive rate
(generated assertions that fail on the unmodified code).

Here, for each target module:
  dev     the developer's own test file, unchanged
  prefix  that file with every oracle stripped (assert X -> `_ = <subject of X>`,
          pytest.raises blocks -> try/except). Only crashes can kill mutants.
  llm     prefix + assertions written by a local LLM: Qwen4-35B-A3B served by llama.cpp
          on my own GPU machine (zero-shot, sees the module source; TOGLL fine-tunes its
          own models, which this does not). The prompt is togll_generated/prompt_<name>.md;
          the reply is cached as test_llm_<name>.py, and the raw response with the model id,
          server build and sampling settings as raw_llm_<name>.json.
  llm_ok  llm with every test function that fails on the original code removed (TOGLL
          keeps only correct oracles before measuring strength)

The four subject modules and their developer tests are copied from Stormcloud into
subjects/ (they need only the standard library and pydantic), so this runs without it.

Usage: python -m ase.togll  -> results/togll.json
A missing reply is generated from ASE_LLM_URL (an OpenAI-compatible endpoint, default
http://127.0.0.1:8000/v1) with model ASE_LLM_MODEL.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from urllib.request import Request, urlopen

from ase.mutate import mutants

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = ROOT / "subjects"
OUT = ROOT / "results"
GEN = ROOT / "togll_generated"
PY = os.environ.get("ASE_PYTHON", sys.executable)
TARGETS = {
    "log_scrub": "subjects/tests/test_log_scrub.py",
    "nlp": "subjects/tests/test_nlp.py",
    "tagging_input": "subjects/tests/test_tagging_input.py",
    "evidence": "subjects/tests/test_evidence.py",
}
WORKERS = 8
LLM_URL = os.environ.get("ASE_LLM_URL", "http://127.0.0.1:8000/v1")
LLM_MODEL = os.environ.get("ASE_LLM_MODEL", "qwen4-35b-a3b-abliterated")
# Greedy decoding and a fixed seed, so a rerun on the same server build gives the same reply.
LLM_PARAMS = {"temperature": 0, "seed": 0, "max_tokens": 16384}


def _is_literal(node: ast.AST) -> bool:
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False


def _subject(expr: ast.expr) -> ast.expr:
    """The part of an assertion that exercises the code, without the expected value."""
    if isinstance(expr, ast.Compare):
        for cand in [expr.left, *expr.comparators]:
            if not _is_literal(cand):
                return cand
        return expr.left
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return _subject(expr.operand)
    if isinstance(expr, ast.BoolOp):
        return _subject(expr.values[0])
    return expr


class _Strip(ast.NodeTransformer):
    def visit_Assert(self, node: ast.Assert) -> ast.AST:
        return ast.copy_location(
            ast.Assign([ast.Name("_", ast.Store())], _subject(node.test)), node)

    def visit_With(self, node: ast.With) -> ast.AST:
        self.generic_visit(node)
        raises = [i for i in node.items if isinstance(i.context_expr, ast.Call)
                  and ast.unparse(i.context_expr.func).endswith("raises")]
        if not raises:
            return node
        handler = ast.ExceptHandler(ast.Name("Exception", ast.Load()), None, [ast.Pass()])
        return ast.copy_location(ast.Try(node.body, [handler], [], []), node)


def strip_oracles(source: str) -> str:
    tree = _Strip().visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def count_oracles(source: str) -> int:
    n = 0
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assert):
            n += 1
        elif isinstance(node, ast.With) and any(
                isinstance(i.context_expr, ast.Call)
                and ast.unparse(i.context_expr.func).endswith("raises") for i in node.items):
            n += 1
    return n


PROMPT = """You are generating test oracles (TOGLL task). Below is a Python module under test and a
pytest file whose tests have had every assertion removed. Lines like `_ = expr` mark where a
value was produced. For each test function, add oracles: `assert` statements on the produced
values, or wrap a call in `with pytest.raises(SomeError):` when it should raise. Rules:
- Do not add, remove, rename, or reorder test functions or change their calls/arguments.
- You may replace a `_ = expr` line with assertions about expr.
- Do not use any tools. Reply with only the complete test file in one ```python block.

### Module under test: src/stormcloud/{name}.py
```python
{module}
```

### Test prefixes: {test_path}
```python
{prefix}
```
"""


def generate_llm_tests(name: str, module_src: str, prefix: str, test_path: str) -> str:
    cache = GEN / f"test_llm_{name}.py"
    if cache.exists():
        return cache.read_text()
    prompt = PROMPT.format(name=name, module=module_src, prefix=prefix, test_path=test_path)
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / f"prompt_{name}.md").write_text(prompt)
    body = {"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}], **LLM_PARAMS}
    req = Request(f"{LLM_URL}/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=1800) as resp:
        reply = json.load(resp)
    out = reply["choices"][0]["message"]["content"]
    code = extract_code(out)
    ast.parse(code)
    (GEN / f"raw_llm_{name}.json").write_text(json.dumps(
        {"url_model": LLM_MODEL, "params": LLM_PARAMS, "model": reply.get("model"),
         "server_build": reply.get("system_fingerprint"), "usage": reply.get("usage"),
         "finish_reason": reply["choices"][0].get("finish_reason"), "content": out}, indent=1))
    cache.write_text(code)
    return code


def extract_code(reply: str) -> str:
    """The last ```python block of the reply, or the whole reply if it has none."""
    blocks = re.findall(r"```python\n(.*?)```", reply, re.S)
    return blocks[-1] if blocks else reply


def test_names(source: str) -> list[str]:
    return [n.name for n in ast.parse(source).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]


def drop_tests(source: str, names: set[str]) -> str:
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not (
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names)]
    return ast.unparse(tree)


def run_files(src_root: Path, test_dir: Path, junit: Path) -> dict[str, dict[str, bool]]:
    """{file_stem: {test_function: passed}} ; parametrized cases fold into their function."""
    env = {**os.environ, "PYTHONPATH": str(src_root)}
    junit.unlink(missing_ok=True)
    try:
        subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist",
                        "--noconftest", "--junitxml", str(junit), str(test_dir)],
                       cwd=test_dir, env=env, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return {}
    if not junit.exists():
        return {}
    res: dict[str, dict[str, bool]] = {}
    for tc in ET.parse(junit).getroot().iter("testcase"):
        stem = tc.get("classname", "").rsplit(".", 1)[-1]
        fn = tc.get("name", "").split("[", 1)[0]
        ok = tc.find("failure") is None and tc.find("error") is None
        res.setdefault(stem, {})
        res[stem][fn] = res[stem].get(fn, True) and ok
    return res


def evaluate(name: str, files: dict[str, str]) -> dict:
    module_path = SUBJECTS / "stormcloud" / f"{name}.py"
    module_src = module_path.read_text()
    with tempfile.TemporaryDirectory(prefix=f"togll-{name}-") as tmp:
        tmp = Path(tmp)
        tdir = tmp / "t"
        tdir.mkdir()
        for kind, code in files.items():
            (tdir / f"test_{kind}_{name}.py").write_text(code)
        roots = []
        for w in range(WORKERS):
            r = tmp / f"src{w}"
            shutil.copytree(SUBJECTS / "stormcloud", r / "stormcloud")
            roots.append(r)

        baseline = run_files(roots[0], tdir, tmp / "base.xml")
        muts = list(mutants(module_src))

        def kill(i_m):
            i, m = i_m
            root = roots[i % WORKERS]
            target = root / "stormcloud" / f"{name}.py"
            wdir = tmp / f"w{i % WORKERS}"
            if not wdir.exists():
                shutil.copytree(tdir, wdir)
            target.write_text(m.source)
            try:
                res = run_files(root, wdir, tmp / f"j{i % WORKERS}.xml")
            finally:
                target.write_text(module_src)
            killed = {}
            for kind in files:
                stem = f"test_{kind}_{name}"
                per = res.get(stem)
                # timeout or crash of the whole run counts as a kill for every set
                killed[kind] = True if per is None else not all(per.values())
            return m, killed

        # one mutant per worker slot at a time: slot i % WORKERS is never shared
        results = []
        for start in range(0, len(muts), WORKERS):
            batch = list(enumerate(muts))[start:start + WORKERS]
            with ThreadPoolExecutor(WORKERS) as ex:
                results.extend(ex.map(kill, batch))

    per_kind = {}
    for kind in files:
        k = [m for m, killed in results if killed[kind]]
        per_kind[kind] = {"killed": len(k), "killed_ids": sorted(m.index for m in k)}
    return {"mutants": len(muts), "baseline": baseline, "kills": per_kind,
            "by_operator": _by_op(results, list(files))}


def _by_op(results, kinds):
    ops: dict[str, dict[str, int]] = {}
    for m, killed in results:
        d = ops.setdefault(m.op, {"total": 0, **{k: 0 for k in kinds}})
        d["total"] += 1
        for k in kinds:
            d[k] += killed[k]
    return ops


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, test_path in TARGETS.items():
        dev = (ROOT / test_path).read_text()
        prefix = strip_oracles(dev)
        (GEN / f"test_prefix_{name}.py").write_text(prefix)
        module_src = (SUBJECTS / "stormcloud" / f"{name}.py").read_text()
        llm = generate_llm_tests(name, module_src, prefix, test_path)

        # correctness pass: which generated test functions fail on the original code
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "t"
            tdir.mkdir()
            (tdir / f"test_llm_{name}.py").write_text(llm)
            res = run_files(SUBJECTS, tdir, Path(tmp) / "c.xml").get(f"test_llm_{name}", {})
        false_pos = {fn for fn, ok in res.items() if not ok}
        llm_ok = drop_tests(llm, false_pos)
        (GEN / f"test_llmok_{name}.py").write_text(llm_ok)

        files = {"dev": dev, "prefix": prefix, "llm": llm, "llmok": llm_ok}
        ev = evaluate(name, files)
        dev_k = set(ev["kills"]["dev"]["killed_ids"])
        llm_k = set(ev["kills"]["llmok"]["killed_ids"])
        report[name] = {
            "test_file": test_path,
            "test_functions": len(test_names(dev)),
            "oracles": {"dev": count_oracles(dev), "llm": count_oracles(llm),
                        "llmok": count_oracles(llm_ok)},
            "llm_test_functions": len(test_names(llm)),
            "llm_false_positive_functions": sorted(false_pos),
            "llm_test_functions_run": len(res),
            **ev,
            "llmok_kills_dev_misses": sorted(llm_k - dev_k),
            "dev_kills_llmok_misses": sorted(dev_k - llm_k),
            "union_dev_llmok": len(dev_k | llm_k),
        }
        r = report[name]
        print(f"{name}: mutants {r['mutants']} | dev {r['kills']['dev']['killed']} "
              f"prefix {r['kills']['prefix']['killed']} llm {r['kills']['llm']['killed']} "
              f"llm_ok {r['kills']['llmok']['killed']} | FP fns {len(false_pos)}/{len(res)}",
              flush=True)
    (OUT / "togll.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
