"""Build the PR backtest dataset.

For each sampled PR merged into dev (merge commit M, parents BASE and HEAD):

  head run : the PR head as merged, full suite.
  base run : BASE source with HEAD's tests/ and conftest.py overlaid.

A test is *fault-revealing* for the PR when it passes on the head run and fails
on the base run: the PR's own tests detect the behaviour the PR changed. That is
the stand-in for "a regression CI would have caught" used by every RTP/RTS
analysis in this directory.

Usage: python ase/collect.py --sample 20 --seed 7
Needs STORMCLOUD_TEST_DATABASE_URL pointing at a local Postgres.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "ase" / "data"
PY = os.environ.get("ASE_PYTHON", str(REPO / ".ase-suite" / "bin" / "python"))


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def eligible_prs(ref: str = "origin/dev") -> list[dict]:
    out = []
    log = git("log", "--merges", "--first-parent", ref, "--format=%H %P %s")
    for line in log.splitlines():
        parts = line.split(" ", 3)
        if len(parts) < 4 or "Merge pull request #" not in parts[3]:
            continue
        merge, base, head, subject = parts
        if subject.endswith("from Aryagarg23/dev") or subject.endswith("from Aryagarg23/main"):
            continue
        changed = git("diff", "--name-only", f"{base}...{head}").split()
        src = [f for f in changed if f.startswith("src/stormcloud/") and f.endswith(".py")]
        tst = [f for f in changed if f.startswith("tests/") and f.endswith(".py")]
        if src and tst:
            number = int(subject.split("#", 1)[1].split()[0])
            out.append(
                {"pr": number, "merge": merge, "base": base, "head": head,
                 "subject": subject, "changed": changed}
            )
    return out


def parse_junit(path: Path) -> dict[str, dict]:
    root = ET.parse(path).getroot()
    results: dict[str, dict] = {}
    for tc in root.iter("testcase"):
        cls = tc.get("classname", "")
        test_id = f"{cls.replace('.', '/')}.py::{tc.get('name')}"
        if tc.find("skipped") is not None:
            outcome = "skipped"
        elif tc.find("failure") is not None or tc.find("error") is not None:
            # A setup error and a call failure both mean "this test went red".
            outcome = "failed"
        else:
            outcome = "passed"
        prev = results.get(test_id)
        if prev and prev["outcome"] == "failed":
            continue
        results[test_id] = {"outcome": outcome, "time": float(tc.get("time") or 0.0)}
    return results


PG_NAME = "sc-ase-pg"


def fresh_postgres() -> None:
    """Every run gets an empty database: the conftest reuses per-worker databases, and a
    schema left by a newer commit breaks an older commit's tests (users.role missing)."""
    subprocess.run(["docker", "rm", "-f", PG_NAME], capture_output=True)
    subprocess.run(
        ["docker", "run", "-d", "--name", PG_NAME, "-p", "55432:5432",
         "-e", "POSTGRES_DB=stormcloud", "-e", "POSTGRES_USER=stormcloud",
         "-e", "POSTGRES_PASSWORD=change-me", "pgvector/pgvector:0.8.1-pg17-bookworm"],
        check=True, capture_output=True)
    for _ in range(60):
        ok = subprocess.run(["docker", "exec", PG_NAME, "pg_isready", "-U", "stormcloud",
                             "-h", "127.0.0.1"], capture_output=True)
        if ok.returncode == 0:
            return
        time.sleep(1)
    raise RuntimeError("local postgres did not become ready")


def run_suite(workdir: Path, junit: Path) -> dict[str, dict]:
    fresh_postgres()
    env = dict(os.environ)
    env.setdefault(
        "STORMCLOUD_TEST_DATABASE_URL",
        "postgresql+psycopg://stormcloud:change-me@localhost:55432/stormcloud",
    )
    # Old commits may predate the root conftest's non-local-DB guard. The worktrees
    # carry no .env (it is untracked), and both URLs are pinned to the local container
    # so no historical config path can reach the production database.
    env["STORMCLOUD_DATABASE_URL"] = env["STORMCLOUD_TEST_DATABASE_URL"]
    if (workdir / ".env").exists():
        raise RuntimeError(f"refusing to run with a .env present in {workdir}")
    env["PYTHONPATH"] = str(workdir / "src")
    base_cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                # One historical import error must not abort the whole session.
                "--continue-on-collection-errors", "--junitxml", str(junit), "tests",
                # PR #279 hung at 0% CPU on a socket wait; a hung test counts as failed.
                "-p", "timeout", "--timeout", "60"]
    subprocess.run([*base_cmd, "-n", "8"], cwd=workdir, env=env,
                   capture_output=True, text=True, timeout=1200)
    results = parse_junit(junit) if junit.exists() else {}
    if len(results) < 50:
        # Older suites parametrize with uuid4() ids, so xdist workers collect different
        # lists and the session aborts. Fall back to a serial run on a fresh database.
        fresh_postgres()
        junit.unlink(missing_ok=True)
        subprocess.run([*base_cmd, "-p", "no:xdist"], cwd=workdir, env=env,
                       capture_output=True, text=True, timeout=2400)
        results = parse_junit(junit) if junit.exists() else {}
    return results


def read_tests(workdir: Path) -> dict[str, str]:
    return {
        str(p.relative_to(workdir)): p.read_text(errors="replace")
        for p in (workdir / "tests").rglob("*.py")
    }


def collect_one(pr: dict, scratch: Path) -> dict:
    head_wt = scratch / f"head-{pr['pr']}"
    base_wt = scratch / f"base-{pr['pr']}"
    git("worktree", "add", "--detach", "-f", str(head_wt), pr["head"])
    git("worktree", "add", "--detach", "-f", str(base_wt), pr["base"])
    try:
        head = run_suite(head_wt, scratch / f"head-{pr['pr']}.xml")
        overlay = [x for x in ("tests", "conftest.py") if (head_wt / x).exists()]
        if (base_wt / "conftest.py").exists() and "conftest.py" not in overlay:
            (base_wt / "conftest.py").unlink()
        git("checkout", pr["head"], "--", *overlay, cwd=base_wt)
        base = run_suite(base_wt, scratch / f"base-{pr['pr']}.xml")
        diff = git("diff", f"{pr['base']}...{pr['head']}", "--", "src")
        tests_src = read_tests(head_wt)
    finally:
        git("worktree", "remove", "--force", str(head_wt))
        git("worktree", "remove", "--force", str(base_wt))
    revealing = sorted(
        t for t, r in head.items()
        if r["outcome"] == "passed" and base.get(t, {"outcome": "failed"})["outcome"] == "failed"
    )
    return {**pr, "head_results": head, "base_results": base,
            "fault_revealing": revealing, "src_diff": diff, "test_sources": tests_src}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    prs = eligible_prs()
    picked = sorted(random.Random(args.seed).sample(prs, min(args.sample, len(prs))),
                    key=lambda p: p["pr"])
    (DATA / "sample.json").write_text(json.dumps(
        {"eligible": len(prs), "seed": args.seed, "picked": [p["pr"] for p in picked]}, indent=1))
    with tempfile.TemporaryDirectory(prefix="ase-") as tmp:
        for pr in picked:
            out = DATA / f"pr_{pr['pr']}.json"
            if out.exists():
                continue
            rec = collect_one(pr, Path(tmp))
            out.write_text(json.dumps(rec))
            h = rec["head_results"]
            print(f"PR #{pr['pr']}: head {sum(r['outcome']=='passed' for r in h.values())}/{len(h)} "
                  f"pass, fault-revealing {len(rec['fault_revealing'])}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
