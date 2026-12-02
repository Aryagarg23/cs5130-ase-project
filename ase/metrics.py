"""Prioritization and selection metrics.

APFDc follows Elbaum, Malishevsky & Rothermel (ICSE 2001), with each
fault-revealing test counted as one fault (the convention used for CI-failure
datasets, including Cheng et al., "Revisiting Test-Case Prioritization on
Long-Running Test Suites", ISSTA 2024).
"""

from __future__ import annotations

import random
from collections.abc import Sequence


def apfdc(order: Sequence[str], costs: dict[str, float], failing: set[str]) -> float:
    """Cost-cognizant APFD in [0, 1]. Higher means failures surface earlier in wall time.

    Zero-cost tests get a floor of 1 ms so a suite of unmeasured tests does not
    divide by zero and every test still occupies some time.
    """
    failing = failing & set(order)
    if not failing:
        raise ValueError("APFDc is undefined with no failing test in the order")
    t = [max(costs.get(x, 0.0), 1e-3) for x in order]
    total = sum(t)
    suffix = [0.0] * (len(t) + 1)
    for i in range(len(t) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + t[i]
    num = 0.0
    for i, test in enumerate(order):
        if test in failing:
            num += suffix[i] - t[i] / 2
    return num / (total * len(failing))


def apfd(order: Sequence[str], failing: set[str]) -> float:
    """Classic APFD (unit costs): 1 - sum(TF_i)/(n*m) + 1/(2n)."""
    failing = failing & set(order)
    if not failing:
        raise ValueError("APFD is undefined with no failing test in the order")
    n, m = len(order), len(failing)
    pos = sum(i + 1 for i, x in enumerate(order) if x in failing)
    return 1 - pos / (n * m) + 1 / (2 * n)


def time_to_first_failure(order: Sequence[str], costs: dict[str, float], failing: set[str]) -> float:
    """Serial seconds until the first failing test finishes."""
    elapsed = 0.0
    for test in order:
        elapsed += costs.get(test, 0.0)
        if test in failing:
            return elapsed
    raise ValueError("no failing test in the order")


def random_apfdc(tests: Sequence[str], costs: dict[str, float], failing: set[str],
                 trials: int = 200, seed: int = 0) -> float:
    rng = random.Random(seed)
    tests = list(tests)
    total = 0.0
    for _ in range(trials):
        rng.shuffle(tests)
        total += apfdc(tests, costs, failing)
    return total / trials


def order_by_score(tests: Sequence[str], score: dict[str, float]) -> list[str]:
    """Descending score; ties keep the original suite order (stable sort)."""
    return sorted(tests, key=lambda t: -score.get(t, 0.0))
