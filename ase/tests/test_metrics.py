"""Properties of the metrics. These pin why the numbers in the report are comparable:
APFDc is bounded, rewards moving a failure earlier, and collapses to APFD when costs are
equal -- so a technique's APFDc gain is a real wall-time gain, not a scale artifact."""

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ase.metrics import apfd, apfdc, order_by_score, random_apfdc, time_to_first_failure

suites = st.integers(min_value=2, max_value=40).flatmap(
    lambda n: st.tuples(
        st.just([f"t{i}" for i in range(n)]),
        st.lists(st.floats(min_value=0.001, max_value=50), min_size=n, max_size=n),
        st.sets(st.integers(min_value=0, max_value=n - 1), min_size=1),
    )
)


@given(suites)
@settings(max_examples=300)
def test_apfdc_bounded(s):
    tests, costs, fail_idx = s
    c = dict(zip(tests, costs))
    f = {tests[i] for i in fail_idx}
    assert 0.0 <= apfdc(tests, c, f) <= 1.0


@given(suites)
@settings(max_examples=300)
def test_moving_a_failure_earlier_never_hurts(s):
    tests, costs, fail_idx = s
    c = dict(zip(tests, costs))
    f = {tests[i] for i in fail_idx}
    order = list(tests)
    i = max(j for j, t in enumerate(order) if t in f)
    if i == 0 or order[i - 1] in f:
        return
    swapped = order[:]
    swapped[i - 1], swapped[i] = swapped[i], swapped[i - 1]
    assert apfdc(swapped, c, f) >= apfdc(order, c, f) - 1e-12


@given(suites)
@settings(max_examples=300)
def test_equal_costs_reduce_to_apfd(s):
    tests, _, fail_idx = s
    c = {t: 1.0 for t in tests}
    f = {tests[i] for i in fail_idx}
    assert apfdc(tests, c, f) == pytest.approx(apfd(tests, f))


@given(suites)
@settings(max_examples=200)
def test_failures_first_is_optimal_for_unit_cost(s):
    tests, _, fail_idx = s
    c = {t: 1.0 for t in tests}
    f = {tests[i] for i in fail_idx}
    best = sorted(tests, key=lambda t: t not in f)
    for _ in range(5):
        other = tests[:]
        random.shuffle(other)
        assert apfdc(best, c, f) >= apfdc(other, c, f) - 1e-12


def test_random_baseline_is_near_half_for_one_failure_in_a_large_uniform_suite():
    tests = [f"t{i}" for i in range(500)]
    c = {t: 1.0 for t in tests}
    assert random_apfdc(tests, c, {"t7"}, trials=2000) == pytest.approx(0.5, abs=0.03)


def test_ttff_sums_costs_through_first_failure():
    assert time_to_first_failure(["a", "b", "c"], {"a": 1, "b": 2, "c": 4}, {"c", "b"}) == 3


def test_order_by_score_is_stable_on_ties():
    assert order_by_score(["a", "b", "c", "d"], {"c": 1.0}) == ["c", "a", "b", "d"]


def test_no_failure_is_an_error_not_a_score():
    with pytest.raises(ValueError):
        apfdc(["a"], {"a": 1}, set())
