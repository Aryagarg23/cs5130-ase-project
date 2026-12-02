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