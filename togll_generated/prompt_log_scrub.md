You are generating test oracles (TOGLL task). Below is a Python module under test and a
pytest file whose tests have had every assertion removed. Lines like `_ = expr` mark where a
value was produced. For each test function, add oracles: `assert` statements on the produced
values, or wrap a call in `with pytest.raises(SomeError):` when it should raise. Rules:
- Do not add, remove, rename, or reorder test functions or change their calls/arguments.
- You may replace a `_ = expr` line with assertions about expr.
- Do not use any tools. Reply with only the complete test file in one ```python block.

### Module under test: src/stormcloud/log_scrub.py
```python
"""Tiny PII/token redaction for log lines and URL values.

Keeps host + path for debugging; redacts query-string secrets (and URL
fragments, which often carry implicit-flow tokens) and truncates long values
so tokens cannot hide in logs.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

MAX_URL_LEN = 200
MAX_TEXT_LEN = 500
MAX_VALUE_LEN = 64

# Broad hints for URL query params (param names are short and often terse,
# e.g. Google's `?key=`), narrower ones for structlog dict keys below.
_QUERY_SECRET_HINTS = (
    "token",
    "auth",
    "secret",
    "pass",
    "pwd",
    "key",
    "sess",
    "cookie",
    "bearer",
    "jwt",
    "invite",
    "code",
    "sig",
    "credential",
    "api",
    "access",
    "refresh",
    "state",
    "client",
)
_KEY_SECRET_HINTS = (
    "token",
    "auth",
    "secret",
    "pass",
    "pwd",
    "cookie",
    "bearer",
    "jwt",
    "invite",
    "credential",
    "private",
)

_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_PAIR_RE = re.compile(
    r"(token|passwd|password|secret|api[_-]?key|refresh_token|access_token"
    r"|authorization|auth|invite\w*|session\w*|code)\s*([:=])\s*([^\s,&;'\"\]}]+)",
    re.IGNORECASE,
)


def _is_secret_query_param(name: str) -> bool:
    lowered = name.lower()
    return any(hint in lowered for hint in _QUERY_SECRET_HINTS)


def _is_secret_key(name: str) -> bool:
    lowered = str(name).lower()
    return any(hint in lowered for hint in _KEY_SECRET_HINTS)


def scrub_url(value: object, max_len: int = MAX_URL_LEN) -> str:
    """Redact secret query params, drop the fragment, truncate to max_len."""
    text = str(value)
    try:
        parts = urlsplit(text)
    except Exception:
        return text[:max_len]
    if not parts.scheme and not parts.netloc:
        return text[:max_len]
    try:
        params = parse_qsl(parts.query, keep_blank_values=True)
    except Exception:
        params = []
    cleaned = [
        (k, ("…" if _is_secret_query_param(k) else v[:MAX_VALUE_LEN])) for k, v in params
    ]
    # Fragments (#...) often carry implicit-flow tokens: never log them.
    rebuilt = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(cleaned), ""))
    return rebuilt[:max_len]


def scrub_text(value: object, max_len: int = MAX_TEXT_LEN) -> str:
    """Redact embedded URLs and lone `key=value` secrets, then truncate."""
    redacted = _URL_RE.sub(lambda m: scrub_url(m.group(0)), str(value))
    redacted = _PAIR_RE.sub(lambda m: m.group(1) + m.group(2) + "…", redacted)
    return redacted[:max_len]


def scrub_value(value: object) -> object:
    """Recursively scrub a structlog event value."""
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, dict):
        return {
            key: ("…" if _is_secret_key(key) else scrub_value(item))
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [scrub_value(item) for item in value]
    return value


def scrub_processor(_logger: object, _method: str, event_dict: dict) -> dict:
    """structlog processor: redact secrets from every event value."""
    return {
        key: ("…" if _is_secret_key(key) else scrub_value(item))
        for key, item in event_dict.items()
    }

```

### Test prefixes: subjects/tests/test_log_scrub.py
```python
"""Tiny tests for the log/PII scrub helper."""
from stormcloud.log_scrub import scrub_processor, scrub_text, scrub_url

def test_scrub_url_redacts_secret_query_keeps_host_path() -> None:
    out = scrub_url('https://example.com/article?token=abc123&page=2')
    _ = out
    _ = out
    _ = out
    _ = out

def test_scrub_url_drops_fragment_and_truncates() -> None:
    out = scrub_url('https://example.com/a#access_token=secret-value', max_len=40)
    _ = out
    _ = len(out)

def test_scrub_text_redacts_embedded_url_and_pairs() -> None:
    out = scrub_text('fetch failed for https://x.test/p?api_key=K refresh_token=R ok')
    _ = out
    _ = out
    _ = out

def test_scrub_processor_redacts_secret_keys() -> None:
    event = scrub_processor(None, 'info', {'error': 'boom', 'refresh_token': 'raw-value'})
    _ = event['refresh_token']
    _ = event['error']
```
