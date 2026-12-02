"""Pins the two facts the public prioritization data depends on.

1. Hashing tokens does not change TF-IDF scores. The public data has hashed tokens in
   place of Stormcloud source text. If hashing changed the scores, the published
   results/rtp.json could not be reproduced from the published data.
2. results/rtp.json is exactly what ase/rtp.py computes from data/prioritization/.
"""

import json
import random
import string
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from ase.redact import diff_query, hasher, redact, tokens
from ase.rtp import DATA, analyze_pr, summarize, tfidf_scores

ROOT = Path(__file__).resolve().parents[2]

words = st.lists(st.sampled_from(["alpha", "beta", "gamma", "delta", "scrub", "token",
                                  "secret", "evidence", "hash", "url"]), max_size=30)


@settings(max_examples=200, deadline=None)
@given(query=words, docs=st.dictionaries(st.sampled_from(list("abcdef")), words, min_size=1))
def test_hashing_tokens_keeps_tfidf_scores(query, docs):
    h = hasher(b"any key")
    plain = tfidf_scores(query, docs)
    hashed = tfidf_scores([h(t) for t in query], {k: [h(t) for t in v] for k, v in docs.items()})
    assert plain.keys() == hashed.keys()
    for k in plain:
        assert abs(plain[k] - hashed[k]) < 1e-12


def test_redact_drops_all_source_text():
    secret = "def leak_this_function_name():\n    return private_value\n"
    rec = {"pr": 1, "merge": "m", "base": "b", "head": "h", "subject": "s",
           "changed": ["src/x.py"], "head_results": {}, "base_results": {},
           "fault_revealing": [], "src_diff": "+" + secret,
           "test_sources": {"tests/test_x.py": secret}}
    out = json.dumps(redact(rec, hasher(b"k")))
    for word in ("leak", "function", "private", "value"):
        assert word not in out


def test_tokens_split_snake_and_camel():
    assert {"highlight", "approval", "bundle", "edit"} <= set(tokens("highlight_approval BundleEdit"))


def test_diff_query_keeps_only_changed_lines_and_paths():
    d = "--- a/src/x/api.py\n+++ b/src/x/api.py\n@@ -1 +1 @@\n context_line\n-old_name\n+new_name\n"
    q = diff_query(d)
    assert "old_name" in q and "new_name" in q and "context_line" not in q
    assert "api" in q


def test_tfidf_ranks_the_matching_doc_first():
    s = tfidf_scores(tokens("tombstone highlight approve"), {
        "tests/test_highlight.py": tokens("def test_approve(): highlight tombstone"),
        "tests/test_backup.py": tokens("def test_backup(): sync throttle"),
    })
    assert s["tests/test_highlight.py"] > s["tests/test_backup.py"]


def test_published_results_match_published_data():
    recs = sorted((json.loads(p.read_text()) for p in DATA.glob("pr_*.json")),
                  key=lambda r: r["pr"])
    history, rows = set(), []
    for rec in recs:
        row = analyze_pr(rec, history)
        if row is not None:
            rows.append(row)
        history |= set(rec["fault_revealing"])
    saved = json.loads((ROOT / "results" / "rtp.json").read_text())
    assert rows == saved["prs"]
    assert summarize(rows) == saved["summary"]


def test_random_key_hash_is_stable_within_a_run():
    key = "".join(random.choice(string.ascii_letters) for _ in range(16)).encode()
    h = hasher(key)
    assert h("scrub") == h("scrub") and h("scrub") != h("token")
