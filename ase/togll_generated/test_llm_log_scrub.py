"""Tiny tests for the log/PII scrub helper."""
from stormcloud.log_scrub import scrub_processor, scrub_text, scrub_url

def test_scrub_url_redacts_secret_query_keeps_host_path() -> None:
    out = scrub_url('https://example.com/article?token=abc123&page=2')
    assert out == 'https://example.com/article?token=%E2%80%A6&page=2'
    assert 'abc123' not in out
    assert out.startswith('https://example.com/article')
    assert 'token=' in out

def test_scrub_url_drops_fragment_and_truncates() -> None:
    out = scrub_url('https://example.com/a#access_token=secret-value', max_len=40)
    assert out == 'https://example.com/a'
    assert len(out) == 21

def test_scrub_text_redacts_embedded_url_and_pairs() -> None:
    out = scrub_text('fetch failed for https://x.test/p?api_key=K refresh_token=R ok')
    assert out == 'fetch failed for https://x.test/p?api_key=… refresh_token=… ok'
    assert 'api_key=K' not in out
    assert 'refresh_token=R' not in out

def test_scrub_processor_redacts_secret_keys() -> None:
    event = scrub_processor(None, 'info', {'error': 'boom', 'refresh_token': 'raw-value'})
    assert event['refresh_token'] == '…'
    assert event['error'] == 'boom'
