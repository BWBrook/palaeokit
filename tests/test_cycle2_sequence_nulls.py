"""Ordering nulls with ties and the effective support of embedded transition tables."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

import palaeokit as pk


def test_tied_monte_carlo_uses_original_orders_and_the_exact_null_mean():
    x = [1, 1, 1, 2, 3, 4]

    def runs(sequence):
        directions = [b > a for a, b in zip(sequence, sequence[1:])]
        return 1 + sum(a != b for a, b in zip(directions, directions[1:]))

    enumerated = [runs(p) for p in permutations(x)]
    center = Fraction(sum(enumerated), len(enumerated))
    obs = runs(x)
    rng = np.random.default_rng(2)
    draws = (rng.permutation(x) for _ in range(33))
    exceed = sum(abs(runs(row) - center) >= abs(obs - center) for row in draws)
    r = pk.runs_test(x, mode="up_down", seed=2, permutations=33)
    assert not r.exact and r.expected_runs == float(center)
    assert r.variance_runs is r.statistic is r.p_normal is None
    assert r.expected_binary != r.expected_runs
    assert r.p_value == (exceed + 1) / 34


def test_distinct_monotone_monte_carlo_uses_up_down_moments():
    n = 12
    r = pk.runs_test(list(range(n)), mode="up_down", permutations=9, seed=4)
    assert not r.exact and r.runs == 1 and r.expected_binary == 1
    assert r.expected_runs == pytest.approx((2 * n - 1) / 3)
    assert r.variance_runs == pytest.approx((16 * n - 29) / 90)
    assert r.p_normal is not None and r.statistic < 0


def test_nearly_saturated_embedded_chain_preserves_margins_and_support():
    # One transition in each direction between B and C prevents the hub margin from
    # becoming exactly tight. Symmetry under B/C exchange and time reversal fixes the MLE.
    n = 5000
    r = pk.markov_chain(list("abac") * n + list("bca"), mode="embedded")
    expected = np.array([[0, n, n], [n, 0, 1], [n, 1, 0]])
    assert r.df == 1
    np.testing.assert_array_equal(r.feasible_support, expected > 0)
    np.testing.assert_allclose(r.expected, expected, atol=2e-10, rtol=2e-13)
    np.testing.assert_allclose(r.expected.sum(axis=1), r.counts.sum(axis=1), atol=2e-10, rtol=0)
    np.testing.assert_allclose(r.expected.sum(axis=0), r.counts.sum(axis=0), atol=2e-10, rtol=0)
    assert r.statistic == pytest.approx(0., abs=2e-10)
