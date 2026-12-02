"""Score RTP and RTS techniques on the collected PR backtest.

Techniques (each sees only what CI would see before running tests):

  original        pytest's collection order (alphabetical by file)
  random          mean of 200 shuffles
  changed_tests   test files touched by the PR first (the trivial but strong baseline)
  ir_tfidf        TF-IDF cosine between the PR's source diff and each test file
                  (Peng et al., ISSTA 2020; one of the Cheng et al. 2024 baselines)
  ir_cost         ir_tfidf score divided by test duration (cost-aware, the
                  long-running-suite angle of Cheng et al. 2024)
  history_ir      tests that were fault-revealing in earlier PRs first, then ir_tfidf
  import_rts      static import-graph test selection: run only test files whose
                  transitive import closure reaches a changed module (graph-reachability
                  in the spirit of the static-analysis-graph debloating/slicing papers)

Usage: python ase/analyze.py  -> ase/results/rtp_rts.json
"""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

from ase.metrics import apfdc, order_by_score, random_apfdc, time_to_first_failure

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "ase" / "data"
OUT = REPO / "ase" / "results"
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
STOP = set("self def return import from none true false class for not and the with".split())


def tokens(text: str) -> list[str]:
    out = []
    for tok in TOKEN.findall(text):
        for part in re.split(r"_|(?<=[a-z])(?=[A-Z])", tok):
            p = part.lower()
            if len(p) > 2 and p not in STOP:
                out.append(p)
    return out


def diff_query(diff: str) -> str:
    keep = []
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            keep.append(line.replace("/", " ").replace(".py", ""))
        elif line.startswith(("+", "-")):
            keep.append(line[1:])
    return "\n".join(keep)


def tfidf_scores(query: str, docs: dict[str, str]) -> dict[str, float]:
    tf = {k: Counter(tokens(v)) for k, v in docs.items()}
    df = Counter()
    for c in tf.values():
        df.update(c.keys())
    n = len(docs)
    idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
    q = Counter(tokens(query))
    qv = {t: c * idf.get(t, math.log(1 + n) + 1) for t, c in q.items()}
    qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    out = {}
    for k, c in tf.items():
        dv = {t: v * idf[t] for t, v in c.items()}
        dn = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        out[k] = sum(qv[t] * dv.get(t, 0.0) for t in qv) / (qn * dn)
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True,
                          text=True).stdout


def module_name(path: str) -> str | None:
    if not path.endswith(".py"):
        return None
    if path.startswith("src/"):
        mod = path[4:-3].replace("/", ".")
    else:
        mod = path[:-3].replace("/", ".")
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


def imports_of(src: str, mod: str, is_pkg: bool) -> set[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    pkg = mod if is_pkg else mod.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                root = ".".join(base + ([node.module] if node.module else []))
            else:
                root = node.module or ""
            out.add(root)
            out.update(f"{root}.{a.name}" for a in node.names)
    return out


def import_graph(commit: str) -> dict[str, set[str]]:
    files = [f for f in git("ls-tree", "-r", "--name-only", commit).split()
             if f.endswith(".py") and (f.startswith(("src/stormcloud/", "tests/"))
                                        or f == "conftest.py")]
    mods = {module_name(f): f for f in files}
    graph: dict[str, set[str]] = {}
    for mod, f in mods.items():
        src = git("show", f"{commit}:{f}")
        raw = imports_of(src, mod, f.endswith("__init__.py"))
        resolved = set()
        for r in raw:
            # an import of a.b.c also executes a/__init__ and a/b/__init__
            parts = r.split(".")
            for i in range(1, len(parts) + 1):
                cand = ".".join(parts[:i])
                if cand in mods and cand != mod:
                    resolved.add(cand)
        graph[mod] = resolved
    return graph


def closure(graph: dict[str, set[str]], start: str) -> set[str]:
    seen, stack = set(), [start]
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        stack.extend(graph.get(m, ()))
    return seen


def test_file(test_id: str) -> str:
    return test_id.split("::", 1)[0]


def analyze_pr(rec: dict, history: set[str]) -> dict | None:
    head = rec["head_results"]
    tests = sorted(t for t, r in head.items() if r["outcome"] == "passed")
    failing = set(rec["fault_revealing"]) & set(tests)
    if not failing or len(tests) < 50:
        return None
    costs = {t: head[t]["time"] for t in tests}
    total = sum(costs.values())
    files = {test_file(t) for t in tests}
    docs = {f: rec["test_sources"].get(f, "") for f in files}

    ir = tfidf_scores(diff_query(rec["src_diff"]), docs)
    changed = set(rec["changed"])
    orders = {
        "original": tests,
        "changed_tests": order_by_score(tests, {t: 1.0 for t in tests if test_file(t) in changed}),
        "ir_tfidf": order_by_score(tests, {t: ir[test_file(t)] for t in tests}),
        "ir_cost": order_by_score(
            tests, {t: ir[test_file(t)] / max(costs[t], 1e-3) for t in tests}),
        "history_ir": order_by_score(
            tests, {t: (1.0 if t in history else 0.0) + ir[test_file(t)] / 2 for t in tests}),
    }
    row = {"pr": rec["pr"], "subject": rec["subject"], "tests": len(tests),
           "fault_revealing": len(failing), "suite_seconds": round(total, 2),
           "fault_revealing_in_changed_test_files":
               sum(test_file(t) in changed for t in failing)}
    row["apfdc"] = {k: round(apfdc(o, costs, failing), 4) for k, o in orders.items()}
    row["apfdc"]["random"] = round(random_apfdc(tests, costs, failing), 4)
    row["ttff_seconds"] = {k: round(time_to_first_failure(o, costs, failing), 3)
                           for k, o in orders.items()}

    graph = import_graph(rec["head"])
    changed_mods = {module_name(f) for f in changed
                    if f.startswith("src/stormcloud/") and f.endswith(".py")}
    conftests = [m for m in graph if m == "conftest" or m.endswith(".conftest")]
    global_reach = set().union(*(closure(graph, c) for c in conftests)) if conftests else set()
    if changed_mods & global_reach:
        selected_files = files
    else:
        selected_files = {f for f in files
                          if closure(graph, module_name(f)) & changed_mods}
    sel = [t for t in tests if test_file(t) in selected_files]
    caught = failing & set(sel)
    row["rts"] = {
        "selected_tests": len(sel),
        "selected_fraction": round(len(sel) / len(tests), 4),
        "selected_seconds": round(sum(costs[t] for t in sel), 2),
        "time_fraction": round(sum(costs[t] for t in sel) / total, 4) if total else 1.0,
        "safe": caught == failing,
        "missed": sorted(failing - caught),
        "selected_all_via_conftest": bool(changed_mods & global_reach),
    }
    return row


def summarize(rows: list[dict]) -> dict:
    techs = list(rows[0]["apfdc"])
    mean = lambda xs: round(sum(xs) / len(xs), 4)  # noqa: E731
    return {
        "prs_scored": len(rows),
        "mean_apfdc": {k: mean([r["apfdc"][k] for r in rows]) for k in techs},
        "wins_vs_random": {k: sum(r["apfdc"][k] > r["apfdc"]["random"] for r in rows)
                           for k in techs if k != "random"},
        "median_ttff_seconds": {
            k: sorted(r["ttff_seconds"][k] for r in rows)[len(rows) // 2]
            for k in rows[0]["ttff_seconds"]},
        "median_suite_seconds": sorted(r["suite_seconds"] for r in rows)[len(rows) // 2],
        "rts_safe_prs": sum(r["rts"]["safe"] for r in rows),
        "rts_mean_selected_fraction": mean([r["rts"]["selected_fraction"] for r in rows]),
        "rts_mean_time_fraction": mean([r["rts"]["time_fraction"] for r in rows]),
        "fault_revealing_share_in_changed_test_files": round(
            sum(r["fault_revealing_in_changed_test_files"] for r in rows)
            / sum(r["fault_revealing"] for r in rows), 4),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recs = sorted((json.loads(p.read_text()) for p in DATA.glob("pr_*.json")),
                  key=lambda r: r["pr"])
    history: set[str] = set()
    rows, skipped = [], []
    for rec in recs:
        row = analyze_pr(rec, history)
        if row is None:
            h = rec["head_results"]
            skipped.append({"pr": rec["pr"], "head_tests": len(h),
                            "head_passed": sum(r["outcome"] == "passed" for r in h.values()),
                            "fault_revealing": len(rec["fault_revealing"])})
        else:
            rows.append(row)
        history |= set(rec["fault_revealing"])
    result = {"summary": summarize(rows) if rows else {}, "prs": rows, "skipped": skipped}
    (OUT / "rtp_rts.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["summary"], indent=1))
    print("skipped:", skipped)


if __name__ == "__main__":
    main()
