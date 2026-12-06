You are generating test oracles (TOGLL task). Below is a Python module under test and a
pytest file whose tests have had every assertion removed. Lines like `_ = expr` mark where a
value was produced. For each test function, add oracles: `assert` statements on the produced
values, or wrap a call in `with pytest.raises(SomeError):` when it should raise. Rules:
- Do not add, remove, rename, or reorder test functions or change their calls/arguments.
- You may replace a `_ = expr` line with assertions about expr.
- Do not use any tools. Reply with only the complete test file in one ```python block.

### Module under test: src/stormcloud/evidence.py
```python
import hashlib
import json
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class EvidenceSpan(BaseModel):
    id: str
    source_id: str
    source_kind: Literal["description", "document"]
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    origin: Literal["human", "auto", "nlp"]
    tombstoned: bool = False
    suppressed: bool = False

    @model_validator(mode="after")
    def offsets(self):
        if self.end <= self.start:
            raise ValueError("evidence span end must be after start")
        return self


class AssembledEvidence(BaseModel):
    recipe_version: str
    evidence_text: str
    manifest: dict[str, Any]
    content_sha256: str
    object_key: str


class BundleMemberEvidence(BaseModel):
    signal_id: str
    evidence_version_id: str
    evidence_text: str
    note: str | None = None
    position: int = Field(ge=0)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def content_addressed_key(namespace: str, content: bytes | str, suffix: str = "json") -> str:
    payload = content.encode() if isinstance(content, str) else content
    digest = hashlib.sha256(payload).hexdigest()
    return f"{namespace.strip('/')}/sha256/{digest[:2]}/{digest}.{suffix.lstrip('.')}"


def validate_span(span: EvidenceSpan, sources: dict[str, str]) -> None:
    source = sources.get(span.source_id)
    if source is None or span.end > len(source) or source[span.start : span.end] != span.text:
        raise ValueError(f"span {span.id} is not an exact source span")


def assemble_signal_evidence(
    *,
    signal_id: str,
    description_verbatim: str,
    document_id: str,
    document_text: str,
    human_highlights: Sequence[EvidenceSpan] = (),
    auto_highlights: Sequence[EvidenceSpan] = (),
    extraction: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    recipe_version: str = "signal-evidence-v1",
) -> AssembledEvidence:
    sources = {
        f"signal:{signal_id}:description": description_verbatim,
        f"document:{document_id}": document_text,
    }
    active = []
    for span in [*human_highlights, *auto_highlights]:
        validate_span(span, sources)
        if not span.tombstoned and not span.suppressed:
            active.append(span)
    active.sort(key=lambda item: (item.source_kind, item.start, item.end, item.id))
    sections = [f"RESEARCHER DESCRIPTION\n{description_verbatim}"] if description_verbatim else []
    selected = [span.text for span in active if span.origin in {"human", "auto"}]
    if selected:
        sections.append("KEPT PASSAGES\n" + "\n".join(selected))
    manifest = {
        "kind": "signal",
        "signal_id": signal_id,
        "document_id": document_id,
        "description_sha256": hashlib.sha256(description_verbatim.encode()).hexdigest(),
        "active_spans": [item.model_dump(mode="json") for item in active],
        "extraction": extraction or {},
        "provenance": provenance or {},
        "recipe_version": recipe_version,
    }
    evidence_text = "\n\n".join(sections)
    envelope = _canonical({"manifest": manifest, "evidence_text": evidence_text})
    digest = hashlib.sha256(envelope).hexdigest()
    return AssembledEvidence(
        recipe_version=recipe_version,
        evidence_text=evidence_text,
        manifest=manifest,
        content_sha256=digest,
        object_key=content_addressed_key("evidence/signals", envelope),
    )


def assemble_bundle_evidence(
    *,
    bundle_id: str,
    members: Sequence[BundleMemberEvidence],
    thesis: str | None = None,
    ordered: bool = False,
    provenance: dict[str, Any] | None = None,
    recipe_version: str = "bundle-evidence-v1",
) -> AssembledEvidence:
    if not members or any(not member.evidence_text.strip() for member in members):
        raise ValueError("all bundle members must have usable evidence")
    members = sorted(members, key=lambda member: member.position)
    sections = [f"BUNDLE THESIS\n{thesis}"] if thesis and thesis.strip() else []
    sections.extend(
        f"MEMBER {m.position + 1} [{m.signal_id}]\n"
        + (f"NOTE: {m.note}\n" if m.note else "")
        + m.evidence_text
        for m in members
    )
    manifest = {
        "kind": "bundle",
        "bundle_id": bundle_id,
        "thesis": thesis,
        "ordered": ordered,
        "members": [m.model_dump(exclude={"evidence_text"}) for m in members],
        "provenance": provenance or {},
        "recipe_version": recipe_version,
    }
    evidence_text = "\n\n".join(sections)
    envelope = _canonical({"manifest": manifest, "evidence_text": evidence_text})
    return AssembledEvidence(
        recipe_version=recipe_version,
        evidence_text=evidence_text,
        manifest=manifest,
        content_sha256=hashlib.sha256(envelope).hexdigest(),
        object_key=content_addressed_key("evidence/bundles", envelope),
    )

```

### Test prefixes: subjects/tests/test_evidence.py
```python
from __future__ import annotations
import pytest
from stormcloud.evidence import BundleMemberEvidence, EvidenceSpan, assemble_bundle_evidence, assemble_signal_evidence, content_addressed_key, validate_span

def span(*, id: str, source_id: str, start: int, end: int, text: str, origin: str='human'):
    return EvidenceSpan(id=id, source_id=source_id, source_kind='document', start=start, end=end, text=text, origin=origin)

def test_exact_span_must_match_source_text_and_offsets() -> None:
    source_id = 'document:doc-1'
    valid = span(id='h1', source_id=source_id, start=6, end=11, text='world')
    validate_span(valid, {source_id: 'hello world'})
    try:
        validate_span(valid.model_copy(update={'text': 'WORLD'}), {source_id: 'hello world'})
    except Exception:
        pass
    try:
        validate_span(valid.model_copy(update={'end': 12}), {source_id: 'hello world'})
    except Exception:
        pass

def test_signal_evidence_is_deterministic_and_excludes_inactive_spans() -> None:
    source_id = 'document:doc-1'
    active = span(id='b', source_id=source_id, start=6, end=11, text='world')
    suppressed = span(id='a', source_id=source_id, start=0, end=5, text='hello').model_copy(update={'suppressed': True})
    kwargs = {'signal_id': 'sig-1', 'description_verbatim': 'Research note', 'document_id': 'doc-1', 'document_text': 'hello world', 'human_highlights': [active, suppressed]}
    first = assemble_signal_evidence(**kwargs)
    second = assemble_signal_evidence(**kwargs)
    _ = first.content_sha256
    _ = first.object_key
    _ = first.evidence_text
    _ = first.evidence_text
    _ = [item['id'] for item in first.manifest['active_spans']]

def test_bundle_evidence_preserves_explicit_position_order() -> None:
    members = [BundleMemberEvidence(signal_id='sig-2', evidence_version_id='ev-2', evidence_text='second', position=1), BundleMemberEvidence(signal_id='sig-1', evidence_version_id='ev-1', evidence_text='first', position=0)]
    result = assemble_bundle_evidence(bundle_id='bundle-1', members=members, ordered=True)
    _ = result.evidence_text.index('sig-1')
    _ = [member['signal_id'] for member in result.manifest['members']]
    _ = result.manifest['ordered']

def test_bundle_requires_usable_evidence_for_every_member() -> None:
    try:
        assemble_bundle_evidence(bundle_id='bundle-1', members=[BundleMemberEvidence(signal_id='sig-1', evidence_version_id='ev-1', evidence_text=' ', position=0)])
    except Exception:
        pass

def test_content_addressed_key_is_stable_and_namespace_safe() -> None:
    first = content_addressed_key('/raw/source/', b'same bytes')
    second = content_addressed_key('raw/source', b'same bytes')
    _ = first
    _ = first.startswith('raw/source/sha256/')
```
