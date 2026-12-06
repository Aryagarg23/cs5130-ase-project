You are generating test oracles (TOGLL task). Below is a Python module under test and a
pytest file whose tests have had every assertion removed. Lines like `_ = expr` mark where a
value was produced. For each test function, add oracles: `assert` statements on the produced
values, or wrap a call in `with pytest.raises(SomeError):` when it should raise. Rules:
- Do not add, remove, rename, or reorder test functions or change their calls/arguments.
- You may replace a `_ = expr` line with assertions about expr.
- Do not use any tools. Reply with only the complete test file in one ```python block.

### Module under test: src/stormcloud/tagging_input.py
```python
"""Prepare captured source text for classification without changing stored bytes."""
from __future__ import annotations

import re


def prepare_source(text: str, metadata: dict) -> tuple[str, str | None]:
    """Abstain on failed captures, not on legitimate short posts or media warnings."""
    quality = metadata.get("source_quality") or {}
    warnings = " ".join(str(w) for w in quality.get("warnings", [])).casefold()
    extra = (metadata.get("tmep_metadata") or {}).get("extra") or {}
    if metadata.get("source_status") in {"failed", "preserved"} or not text.strip():
        return "", "No captured article text"
    if re.match(r"\s*(?:<!doctype\s+html|<html\b|<script\b)", text, re.I):
        return "", "Raw page markup or scripts instead of source text"
    if (str(extra.get("og:title", "")).strip() == "404"
            or re.search(r"/errors?/404(?:[/?#]|$)", str(extra.get("og:url", "")))):
        return "", "Captured an error page"
    if "chrome/nav share dominates body" in warnings:
        return "", "Navigation dominates the captured body"
    if "challenge suspected" in warnings and (len(text.strip()) < 800 or "empty markdown body" in warnings):
        return "", "Blocked or empty capture"
    if len(text.strip()) < 800 and re.search(
        r"please enable (?:javascript|js)|verify (?:that )?you are human|checking your browser|access denied", text, re.I
    ):
        return "", "Access challenge instead of source content"
    # Remove repeated paragraph/chrome blocks before sampling. Do not mistake
    # short social posts or partial image/heading fidelity for unusable content.
    seen, paragraphs = set(), []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        key = " ".join(paragraph.split()).casefold()
        if key in {"log in", "sign up", "post", "note", "$", "$?", "/$"} or key in seen:
            continue
        if key in {"related articles", "recommended stories", "you may also like", "how to listen"} and sum(map(len, paragraphs)) > 500:
            break
        seen.add(key)
        paragraphs.append(paragraph.strip())
    return "\n\n".join(paragraphs), None

```

### Test prefixes: subjects/tests/test_tagging_input.py
```python
import pytest
from stormcloud.tagging_input import prepare_source

@pytest.mark.parametrize(('body', 'metadata'), [('<!DOCTYPE html><script>window.config={}</script>' * 100, {}), ('Navigation careers leadership investors' * 100, {'tmep_metadata': {'extra': {'og:url': 'https://example.com/errors/404'}}}), ('Please enable JS and disable any ad blocker', {'source_status': 'complete', 'source_quality': {'warnings': ['challenge suspected']}}), ('Careers\n\nLeadership\n\nSustainability', {'source_quality': {'warnings': ['boilerplate suspected: chrome/nav share dominates body']}}), ('', {'title': 'Plausible article title'})])
def test_bad_captures_abstain_even_with_plausible_titles(body, metadata):
    cleaned, reason = prepare_source(body, {'title': 'AI transforms retail', **metadata})
    _ = cleaned

def test_short_posts_and_partial_media_are_still_classifiable():
    body = 'AI can generate personalized television while changing scenes live.'
    _ = prepare_source(body, {'source_status': 'partial', 'source_quality': {'warnings': ['figcaption loss suspected']}})

def test_sampling_input_deduplicates_paragraphs_without_changing_source():
    body = 'Log in\n\nA substantive source paragraph.\n\nA substantive source paragraph.\n\nSign up'
    _ = prepare_source(body, {})
```
