You are generating test oracles (TOGLL task). Below is a Python module under test and a
pytest file whose tests have had every assertion removed. Lines like `_ = expr` mark where a
value was produced. For each test function, add oracles: `assert` statements on the produced
values, or wrap a call in `with pytest.raises(SomeError):` when it should raise. Rules:
- Do not add, remove, rename, or reorder test functions or change their calls/arguments.
- You may replace a `_ = expr` line with assertions about expr.
- Do not use any tools. Reply with only the complete test file in one ```python block.

### Module under test: src/stormcloud/nlp.py
```python
import hashlib
import re
from typing import Literal

from pydantic import BaseModel, Field


class TextSegment(BaseModel):
    id: str
    kind: Literal["paragraph", "sentence"]
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str


class FeatureSpan(BaseModel):
    id: str
    kind: Literal["entity", "date", "number", "noun_phrase"]
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str


class NLPResult(BaseModel):
    text_sha256: str
    recipe_version: str = "deterministic-nlp-v1"
    segments: list[TextSegment]
    features: list[FeatureSpan]


# Compiled once: re.finditer/sub recompile their pattern on every call otherwise.
_BLANK_RUN_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")
_PARAGRAPH_RE = re.compile(r"[^\n](?:.*?[^\n])?(?=\n\s*\n|$)", re.DOTALL)
_SENTENCE_RE = re.compile(r".+?(?:[.!?]+(?=\s|$)|$)", re.DOTALL)
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{4})\b")
_NUMBER_RE = re.compile(r"(?<!\w)[+-]?(?:\d[\d,]*)(?:\.\d+)?%?")
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:[ \t]+(?:[A-Z][a-z]+|[A-Z]{2,})){0,4}\b")
_NOUN_PHRASE_RE = re.compile(r"\b(?:[A-Za-z][A-Za-z'-]{2,}[ \t]+){1,3}[A-Za-z][A-Za-z'-]{2,}\b")
_FEATURE_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("date", _DATE_RE),
    ("number", _NUMBER_RE),
    ("entity", _ENTITY_RE),
    ("noun_phrase", _NOUN_PHRASE_RE),
)


def normalize_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _BLANK_RUN_RE.sub("\n\n", text)
    return text.strip()


def _id(kind: str, start: int, end: int, text: str) -> str:
    source = f"{kind}|{start}|{end}|{text}".encode()
    return f"{kind[:1]}_{hashlib.sha256(source).hexdigest()[:20]}"


def _segment(
    kind: Literal["paragraph", "sentence"], text: str, start: int, end: int
) -> TextSegment:
    return TextSegment(
        id=_id(kind, start, end, text[start:end]),
        kind=kind,
        start=start,
        end=end,
        text=text[start:end],
    )


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def segment_text(text: str) -> list[TextSegment]:
    # Single scan for paragraphs, then one sentence scan per paragraph.
    # Sentences stay inside their paragraph so spans/ids match the old output.
    segments: list[TextSegment] = []
    paragraphs: list[tuple[int, int]] = []
    for match in _PARAGRAPH_RE.finditer(text):
        start, end = _trim(text, *match.span())
        if end > start:
            paragraphs.append((start, end))
            segments.append(_segment("paragraph", text, start, end))
    for p_start, p_end in paragraphs:
        paragraph = text[p_start:p_end]
        for match in _SENTENCE_RE.finditer(paragraph):
            start, end = _trim(text, p_start + match.start(), p_start + match.end())
            if end > start:
                segments.append(_segment("sentence", text, start, end))
    return sorted(segments, key=lambda item: (item.start, item.kind != "paragraph", item.end))


def analyze_text(raw: str) -> NLPResult:
    text = normalize_text(raw)
    # Separate passes per kind are intentional: spans overlap
    # (e.g. "2023" is both date and number), so a single alternation
    # pass would drop matches and change ids. Compiled patterns keep
    # each pass to one linear scan.
    features = []
    for kind, pattern in _FEATURE_RES:
        for match in pattern.finditer(text):
            features.append(
                FeatureSpan(
                    id=_id(kind, *match.span(), match.group()),
                    kind=kind,
                    start=match.start(),
                    end=match.end(),
                    text=match.group(),
                )
            )
    features.sort(key=lambda item: (item.start, item.end, item.kind))
    return NLPResult(
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        segments=segment_text(text),
        features=features,
    )

```

### Test prefixes: subjects/tests/test_nlp.py
```python
import hashlib
from stormcloud.nlp import FeatureSpan, NLPResult, _id, analyze_text, normalize_text, segment_text

def test_normalize_text():
    raw_text = '  Hello World!\r\n\r\nThis is a test.   \r\n\n\n\nAnother line.  '
    normalized = normalize_text(raw_text)
    _ = normalized
    _ = normalize_text('  line1   \r\nline2\t  ')
    _ = normalize_text('')

def test_id_generation():
    id1 = _id('entity', 0, 6, 'Google')
    id2 = _id('entity', 0, 6, 'Google')
    id3 = _id('date', 0, 6, 'Google')
    _ = id1.startswith('e_')
    _ = len(id1)
    _ = id1
    _ = id1

def test_segment_text():
    text = 'Paragraph one sentence one. Sentence two!\n\nParagraph two sentence three?'
    segments = segment_text(text)
    paragraphs = [s for s in segments if s.kind == 'paragraph']
    sentences = [s for s in segments if s.kind == 'sentence']
    _ = len(paragraphs)
    _ = len(sentences)
    _ = paragraphs[0].text
    _ = paragraphs[0].start
    _ = paragraphs[0].end
    _ = paragraphs[1].text
    _ = paragraphs[1].start
    _ = sentences[0].text
    _ = sentences[1].text
    _ = sentences[2].text
    _ = segments[0]
    _ = segments[1]

def test_segment_text_whitespace_handling():
    text = '\n  Paragraph with leading whitespace. \n\n'
    segments = segment_text(text)
    _ = len(segments)
    p = [s for s in segments if s.kind == 'paragraph'][0]
    _ = p.text

def test_analyze_text_full():
    raw = '\n    In 2023-05-12, Acme Corp released model with +1,500.50% growth.\n\n    The artificial intelligence system scored 99% in tests.\n    '
    result = analyze_text(raw)
    _ = isinstance(result, NLPResult)
    expected_sha = hashlib.sha256(normalize_text(raw).encode()).hexdigest()
    _ = result.text_sha256
    _ = result.recipe_version
    kinds = [f.kind for f in result.features]
    texts = [f.text for f in result.features]
    _ = kinds
    _ = texts
    _ = kinds
    _ = texts
    _ = texts
    _ = kinds
    _ = texts
    _ = kinds
    _ = texts
    for feat in result.features:
        _ = isinstance(feat, FeatureSpan)
        _ = feat.start
        _ = feat.end

def test_analyze_text_empty():
    result = analyze_text('')
    _ = result.segments
    _ = result.features
    _ = result.text_sha256

def test_analyze_text_feature_sorting():
    raw = 'Google announced in 2023'
    result = analyze_text(raw)
    _ = result.features[0].text
    _ = result.features[0].start
    for f in result.features[1:]:
        _ = f.start
```
