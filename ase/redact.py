"""Make the public prioritization dataset from the private collector output.

ase/collect.py stores each PR's source diff and the full text of every test file. That
text is Stormcloud source code, which is private. The prioritization analysis only uses
that text through `tokens()`: it turns the text into a bag of tokens and scores TF-IDF
cosine similarity. TF-IDF depends only on which tokens are equal, not on what they say.
So this script replaces every token with a keyed hash (HMAC-SHA256, first 12 hex chars)
and drops the raw text. The analysis gives the same scores on the hashed tokens.

The key comes from ASE_REDACT_KEY, or is random and thrown away. Without the key, a
dictionary attack on the hashes does not work.

Usage: python -m ase.redact PRIVATE_DATA_DIR data/prioritization
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sys
from pathlib import Path

TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
STOP = set("self def return import from none true false class for not and the with".split())
KEEP = ("pr", "merge", "base", "head", "subject", "changed",
        "head_results", "base_results", "fault_revealing")


def tokens(text: str) -> list[str]:
    """Identifiers of 3+ chars, split on snake_case and camelCase, lowercased, stop words out."""
    out = []
    for tok in TOKEN.findall(text):
        for part in re.split(r"_|(?<=[a-z])(?=[A-Z])", tok):
            p = part.lower()
            if len(p) > 2 and p not in STOP:
                out.append(p)
    return out


def diff_query(diff: str) -> str:
    """The changed lines of a unified diff, plus the file paths as words."""
    keep = []
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            keep.append(line.replace("/", " ").replace(".py", ""))
        elif line.startswith(("+", "-")):
            keep.append(line[1:])
    return "\n".join(keep)


def hasher(key: bytes):
    def h(tok: str) -> str:
        return hmac.new(key, tok.encode(), hashlib.sha256).hexdigest()[:12]
    return h


def redact(rec: dict, h) -> dict:
    out = {k: rec[k] for k in KEEP}
    out["diff_tokens"] = [h(t) for t in tokens(diff_query(rec["src_diff"]))]
    out["test_tokens"] = {f: [h(t) for t in tokens(src)]
                          for f, src in sorted(rec["test_sources"].items())}
    return out


def main(src: str, dst: str) -> None:
    key = os.environ.get("ASE_REDACT_KEY", "").encode() or secrets.token_bytes(32)
    h = hasher(key)
    Path(dst).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(src).glob("pr_*.json")):
        rec = json.loads(p.read_text())
        (Path(dst) / p.name).write_text(json.dumps(redact(rec, h)))
        print(p.name)


if __name__ == "__main__":
    main(*sys.argv[1:3])
