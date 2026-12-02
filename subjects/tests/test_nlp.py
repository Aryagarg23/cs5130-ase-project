import hashlib

from stormcloud.nlp import (
    FeatureSpan,
    NLPResult,
    _id,
    analyze_text,
    normalize_text,
    segment_text,
)


def test_normalize_text():
    raw_text = "  Hello World!\r\n\r\nThis is a test.   \r\n\n\n\nAnother line.  "
    normalized = normalize_text(raw_text)
    assert normalized == "Hello World!\n\nThis is a test.\n\nAnother line."

    # Test single line with trailing spaces
    assert normalize_text("  line1   \r\nline2\t  ") == "line1\nline2"

    # Test empty string
    assert normalize_text("") == ""


def test_id_generation():
    # Verify ID format and determinism
    id1 = _id("entity", 0, 6, "Google")
    id2 = _id("entity", 0, 6, "Google")
    id3 = _id("date", 0, 6, "Google")

    assert id1.startswith("e_")
    assert len(id1) == 22  # 'e_' + 20 hex chars
    assert id1 == id2
    assert id1 != id3


def test_segment_text():
    text = "Paragraph one sentence one. Sentence two!\n\nParagraph two sentence three?"
    segments = segment_text(text)

    # We expect 2 paragraphs and 3 sentences
    paragraphs = [s for s in segments if s.kind == "paragraph"]
    sentences = [s for s in segments if s.kind == "sentence"]

    assert len(paragraphs) == 2
    assert len(sentences) == 3

    assert paragraphs[0].text == "Paragraph one sentence one. Sentence two!"
    assert paragraphs[0].start == 0
    assert paragraphs[0].end == 41

    assert paragraphs[1].text == "Paragraph two sentence three?"
    assert paragraphs[1].start == 43

    assert sentences[0].text == "Paragraph one sentence one."
    assert sentences[1].text == "Sentence two!"
    assert sentences[2].text == "Paragraph two sentence three?"

    # Check order: paragraph before its sentences if same start
    assert segments[0] == paragraphs[0]
    assert segments[1] == sentences[0]


def test_segment_text_whitespace_handling():
    text = "\n  Paragraph with leading whitespace. \n\n"
    segments = segment_text(text)
    assert len(segments) > 0
    p = [s for s in segments if s.kind == "paragraph"][0]
    assert p.text == "Paragraph with leading whitespace."


def test_analyze_text_full():
    raw = """
    In 2023-05-12, Acme Corp released model with +1,500.50% growth.

    The artificial intelligence system scored 99% in tests.
    """
    result = analyze_text(raw)

    assert isinstance(result, NLPResult)
    expected_sha = hashlib.sha256(normalize_text(raw).encode()).hexdigest()
    assert result.text_sha256 == expected_sha
    assert result.recipe_version == "deterministic-nlp-v1"

    # Check features extraction
    kinds = [f.kind for f in result.features]
    texts = [f.text for f in result.features]

    assert "date" in kinds
    assert "2023-05-12" in texts

    assert "number" in kinds
    assert "+1,500.50%" in texts
    assert "99%" in texts

    assert "entity" in kinds
    assert "Acme Corp" in texts

    assert "noun_phrase" in kinds
    assert "The artificial intelligence system" in texts

    # Verify FeatureSpan structure
    for feat in result.features:
        assert isinstance(feat, FeatureSpan)
        assert feat.start >= 0
        assert feat.end > feat.start


def test_analyze_text_empty():
    result = analyze_text("")
    assert result.segments == []
    assert result.features == []
    assert result.text_sha256 == hashlib.sha256(b"").hexdigest()


def test_analyze_text_feature_sorting():
    raw = "Google announced in 2023"
    result = analyze_text(raw)
    # Google is entity at index 0..6
    # 2023 is date/number at index 20..24
    assert result.features[0].text == "Google"
    assert result.features[0].start == 0
    # Features starting at index 20 come after index 0
    for f in result.features[1:]:
        assert f.start >= result.features[0].start
