"""Score test-case prioritization (RTP) orders on the Stormcloud PR backtest.

Each order sees only what CI sees before the tests run: the PR's changed files, its
source diff, the test files, and the test times from the head run.

  original        pytest collection order (alphabetical by file)
  random          mean APFDc of 200 shuffles
  changed_tests   test files that the PR touched first
  ir_tfidf        TF-IDF cosine between the PR's source diff and each test file
                  (the IR technique of Peng et al., ISSTA 2020; a baseline in Cheng et al.)
  ir_cost         ir_tfidf score divided by the test's run time (cost-aware)
  history_ir      tests that revealed a fault in an earlier sampled PR first, then ir_tfidf

Input: data/prioritization/pr_*.json (made by ase/collect.py, then ase/redact.py).
Output: results/rtp.json

Usage: python -m ase.rtp
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from ase.metrics import apfdc, order_by_score, random_apfdc, time_to_first_failure

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "prioritization"
OUT = ROOT / "results"


def tfidf_scores(query: list[str], docs: dict[str, list[str]]) -> dict[str, float]:
    """Cosine similarity of TF-IDF vectors. Inputs are token lists, so hashed tokens work."""
    tf = {k: Counter(v) for k, v in docs.items()}
    df: Counter = Counter()
    for c in tf.values():
        df.update(c.keys())
    n = len(docs)
    idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
    q = Counter(query)
    qv = {t: c * idf.get(t, math.log(1 + n) + 1) for t, c in q.items()}
    qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    out = {}
    for k, c in tf.items():
        dv = {t: v * idf[t] for t, v in c.items()}
        dn = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        out[k] = sum(qv[t] * dv.get(t, 0.0) for t in qv) / (qn * dn)
    return out


def test_file(test_id: str) -> str:
    return test_id.split("::", 1)[0]


def orders_for(rec: dict, history: set[str]) -> tuple[list[str], dict, set[str], dict]:
    head = rec["head_results"]
    tests = sorted(t for t, r in head.items() if r["outcome"] == "passed")
    failing = set(rec["fault_revealing"]) & set(tests)
    costs = {t: head[t]["time"] for t in tests}
    files = {test_file(t) for t in tests}
    ir = tfidf_scores(rec["diff_tokens"], {f: rec["test_tokens"].get(f, []) for f in files})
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
    return tests, costs, failing, orders


def analyze_pr(rec: dict, history: set[str]) -> dict | None:
    tests, costs, failing, orders = orders_for(rec, history)
    if not failing or len(tests) < 50:
        return None
    changed = set(rec["changed"])
    row = {"pr": rec["pr"], "subject": rec["subject"], "collected": len(rec["head_results"]),
           "tests": len(tests),
           "fault_revealing": len(failing), "suite_seconds": round(sum(costs.values()), 2),
           "fault_revealing_in_changed_test_files":
               sum(test_file(t) in changed for t in failing)}
    row["apfdc"] = {k: round(apfdc(o, costs, failing), 4) for k, o in orders.items()}
    row["apfdc"]["random"] = round(random_apfdc(tests, costs, failing), 4)
    row["ttff_seconds"] = {k: round(time_to_first_failure(o, costs, failing), 3)
                           for k, o in orders.items()}
    return row


def summarize(rows: list[dict]) -> dict:
    techs = list(rows[0]["apfdc"])
    mean = lambda xs: round(sum(xs) / len(xs), 4)  # noqa: E731
    median = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    without = [r for r in rows if r["pr"] != 267]
    return {
        "prs_scored": len(rows),
        "mean_apfdc": {k: mean([r["apfdc"][k] for r in rows]) for k in techs},
        "mean_apfdc_without_pr267": {k: mean([r["apfdc"][k] for r in without]) for k in techs},
        "wins_vs_random": {k: sum(r["apfdc"][k] > r["apfdc"]["random"] for r in rows)
                           for k in techs if k != "random"},
        "median_ttff_seconds": {k: median([r["ttff_seconds"][k] for r in rows])
                                for k in rows[0]["ttff_seconds"]},
        "median_suite_seconds": median([r["suite_seconds"] for r in rows]),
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
            skipped.append(rec["pr"])
        else:
            rows.append(row)
        history |= set(rec["fault_revealing"])
    result = {"summary": summarize(rows), "prs": rows, "skipped": skipped}
    (OUT / "rtp.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
