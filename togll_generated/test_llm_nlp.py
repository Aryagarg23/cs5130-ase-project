import hashlib
from stormcloud.nlp import FeatureSpan, NLPResult, _id, analyze_text, normalize_text, segment_text

def test_normalize_text():
    raw_text = '  Hello World!\r\n\r\nThis is a test.   \r\n\n\n\nAnother line.  '
    normalized = normalize_text(raw_text)
    assert normalized == 'Hello World!\n\nThis is a test.\n\nAnother line.'
    assert normalize_text('  line1   \r\nline2\t  ') == 'line1\nline2'
    assert normalize_text('') == ''

def test_id_generation():
    id1 = _id('entity', 0, 6, 'Google')
    id2 = _id('entity', 0, 6, 'Google')
    id3 = _id('date', 0, 6, 'Google')
    assert id1.startswith('e_')
    assert len(id1) == 22
    assert id1 == id2
    assert id1 != id3
    assert id3.startswith('d_')

def test_segment_text():
    text = 'Paragraph one sentence one. Sentence two!\n\nParagraph two sentence three?'
    segments = segment_text(text)
    paragraphs = [s for s in segments if s.kind == 'paragraph']
    sentences = [s for s in segments if s.kind == 'sentence']
    assert len(paragraphs) == 2
    assert len(sentences) == 3
    assert paragraphs[0].text == 'Paragraph one sentence one. Sentence two!'
    assert paragraphs[0].start == 0
    assert paragraphs[0].end == 41
    assert paragraphs[1].text == 'Paragraph two sentence three?'
    assert paragraphs[1].start == 43
    assert sentences[0].text == 'Paragraph one sentence one.'
    assert sentences[1].text == 'Sentence two!'
    assert sentences[2].text == 'Paragraph two sentence three?'
    assert segments[0].kind == 'paragraph'
    assert segments[1].kind == 'sentence'

def test_segment_text_whitespace_handling():
    text = '\n  Paragraph with leading whitespace. \n\n'
    segments = segment_text(text)
    assert len(segments) == 2
    p = [s for s in segments if s.kind == 'paragraph'][0]
    assert p.text == 'Paragraph with leading whitespace.'

def test_analyze_text_full():
    raw = '\n    In 2023-05-12, Acme Corp released model with +1,500.50% growth.\n\n    The artificial intelligence system scored 99% in tests.\n    '
    result = analyze_text(raw)
    assert isinstance(result, NLPResult)
    expected_sha = hashlib.sha256(normalize_text(raw).encode()).hexdigest()
    assert result.text_sha256 == expected_sha
    assert result.recipe_version == 'deterministic-nlp-v1'
    kinds = [f.kind for f in result.features]
    texts = [f.text for f in result.features]
    expected_kinds = [
        'entity', 'number', 'date', 'number', 'number', 'entity',
        'noun_phrase', 'number', 'entity', 'noun_phrase', 'number',
    ]
    expected_texts = [
        'In', '2023', '2023-05-12', '05', '12', 'Acme Corp',
        'Acme Corp released model', '+1,500.50%', 'The',
        'The artificial intelligence system', '99%',
    ]
    assert kinds == expected_kinds
    assert texts == expected_texts
    assert kinds == expected_kinds
    assert texts == expected_texts
    assert texts == expected_texts
    assert kinds == expected_kinds
    assert texts == expected_texts
    assert kinds == expected_kinds
    assert texts == expected_texts
    for feat in result.features:
        assert isinstance(feat, FeatureSpan)
        assert feat.start >= 0
        assert feat.end > feat.start

def test_analyze_text_empty():
    result = analyze_text('')
    assert result.segments == []
    assert result.features == []
    assert result.text_sha256 == hashlib.sha256(b'').hexdigest()

def test_analyze_text_feature_sorting():
    raw = 'Google announced in 2023'
    result = analyze_text(raw)
    assert result.features[0].text == 'Google'
    assert result.features[0].start == 0
    for f in result.features[1:]:
        assert f.start >= result.features[0].start
