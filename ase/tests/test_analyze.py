"""Pins the two choices in analyze.py that decide RTS safety: a package import pulls in
every parent __init__, and relative imports resolve against the importing package. Get
either wrong and import_rts would report 'safe' on selections that miss tests."""

from ase.analyze import closure, imports_of, tfidf_scores, tokens


def test_relative_import_resolves_against_package():
    got = imports_of("from .models import Bundle\nfrom ..cache import x", "stormcloud.api.routes", False)
    assert "stormcloud.api.models" in got
    assert "stormcloud.cache" in got


def test_package_init_relative_import_uses_the_package_itself():
    got = imports_of("from .core import run", "stormcloud.worker", True)
    assert "stormcloud.worker.core" in got


def test_closure_is_transitive_and_includes_start():
    g = {"t": {"a"}, "a": {"b"}, "b": {"a"}, "c": set()}
    assert closure(g, "t") == {"t", "a", "b"}


def test_tokens_split_snake_and_camel():
    assert {"highlight", "approval", "bundle", "edit"} <= set(tokens("highlight_approval BundleEdit"))


def test_tfidf_ranks_the_matching_doc_first():
    s = tfidf_scores("tombstone highlight approve", {
        "tests/test_highlight.py": "def test_approve(): highlight tombstone",
        "tests/test_backup.py": "def test_backup(): s3 sync throttle",
    })
    assert s["tests/test_highlight.py"] > s["tests/test_backup.py"]
