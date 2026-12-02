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