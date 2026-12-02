import pytest
from stormcloud.tagging_input import prepare_source

@pytest.mark.parametrize(('body', 'metadata'), [('<!DOCTYPE html><script>window.config={}</script>' * 100, {}), ('Navigation careers leadership investors' * 100, {'tmep_metadata': {'extra': {'og:url': 'https://example.com/errors/404'}}}), ('Please enable JS and disable any ad blocker', {'source_status': 'complete', 'source_quality': {'warnings': ['challenge suspected']}}), ('Careers\n\nLeadership\n\nSustainability', {'source_quality': {'warnings': ['boilerplate suspected: chrome/nav share dominates body']}}), ('', {'title': 'Plausible article title'})])
def test_bad_captures_abstain_even_with_plausible_titles(body, metadata):
    cleaned, reason = prepare_source(body, {'title': 'AI transforms retail', **metadata})
    assert cleaned == ""
    assert reason in {
        "Raw page markup or scripts instead of source text",
        "Captured an error page",
        "Blocked or empty capture",
        "Navigation dominates the captured body",
        "No captured article text",
    }

def test_short_posts_and_partial_media_are_still_classifiable():
    body = 'AI can generate personalized television while changing scenes live.'
    assert prepare_source(body, {'source_status': 'partial', 'source_quality': {'warnings': ['figcaption loss suspected']}}) == (body, None)

def test_sampling_input_deduplicates_paragraphs_without_changing_source():
    body = 'Log in\n\nA substantive source paragraph.\n\nA substantive source paragraph.\n\nSign up'
    assert prepare_source(body, {}) == ("A substantive source paragraph.", None)
