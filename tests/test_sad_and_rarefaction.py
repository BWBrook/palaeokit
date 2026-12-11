import math

import numpy as np
import pytest
from scipy.special import exp1
from scipy.stats import chi2

import palaeokit as pk


def test_geometric_normalized_and_regression_intercepts():
    counts = [25, 5, 4, 3]
    fit = pk.sad_fit(counts, "geometric")
    slope, intercept = np.polyfit(range(len(counts)), np.log(counts), 1)
    params = fit.parameters
    assert params["regression_log_intercept"] == pytest.approx(intercept)
    assert params["ratio"] == pytest.approx(math.exp(slope))
    fitted = math.exp(params["log_intercept"]) * params["ratio"] ** np.arange(len(counts))
    np.testing.assert_allclose(fitted, fit.table["expected"])
    assert fitted.sum() == pytest.approx(sum(counts))


def test_logseries_identifies_equal_nonsingleton_counts():
    fit = pk.sad_fit([4, 4, 4, 4], "logseries")
    alpha, x = fit.parameters["alpha"], fit.parameters["x"]
    assert alpha * math.log1p(16 / alpha) == pytest.approx(4)
    one = alpha * x
    two_three = alpha * (x**2 / 2 + x**3 / 3)
    np.testing.assert_allclose(fit.table["expected"], [one, two_three, 4 - one - two_three], rtol=1e-13)
    with pytest.raises(pk.PalaeoError, match="unbounded"):
        pk.sad_fit([1, 1], "logseries")
    with pytest.raises(pk.PalaeoError, match="varying"):
        pk.sad_fit([4, 4, 4, 4], "lognormal")


def test_logseries_tail_for_a_census_above_a_trillion():
    count = 2**52 - 1
    fit = pk.sad_fit([count, 3, 1], "logseries")
    observed, expected = fit.table["observed"], fit.table["expected"]
    # Powers of two define exact half-open octaves, even where log2 rounds upward.
    assert len(observed) == 52 and observed[-1] == 1
    assert sum(expected) == pytest.approx(3, abs=2e-13)
    lo = 2**51
    rate = -fit.parameters["log_x"]
    alpha = fit.parameters["alpha"]
    # The integral test brackets sum(exp(-rate*k)/k, k>=lo).
    lower = alpha * exp1(lo * rate)
    upper = lower + alpha * math.exp(-lo * rate) / lo
    assert lower - 2e-14 <= expected[-1] <= upper + 2e-14


def test_broken_stick_tail_conditions_on_observed_taxa():
    # Six specimens and three labelled taxa yield ten positive allocations. Their
    # rank patterns 3:2:1, 4:1:1 and 2:2:2 occur with multiplicities 6, 3 and 1.
    for counts, exact in [([3, 2, 1], 1.0), ([4, 1, 1], 0.4), ([2, 2, 2], 0.1)]:
        fit = pk.sad_fit(counts, "broken_stick")
        assert fit.p_value == exact
        assert fit.pearson_reference_p_value == pytest.approx(chi2.sf(fit.statistic, 2))
    fit = pk.sad_fit([40000, 20000, 20000, 20000], "broken_stick")
    assert fit.p_value is None and fit.pearson_reference_p_value < 1e-10
    assert any(d.code == "broken_stick_reference" and not d.details["exact_available"]
               for d in fit.diagnostics)


@pytest.mark.parametrize("q,expected", [
    (0, [26 / 15, 3]),
    (1, [2 ** (11 / 15), math.exp(-sum(p * math.log(p) for p in [1 / 2, 1 / 3, 1 / 6]))]),
    (2, [30 / 19, 18 / 7]),
])
def test_rarefaction_plots_requested_order(q, expected):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = pk.rarefy([3, 2, 1], sizes=[2, 6], q=q).plot()
    try:
        np.testing.assert_allclose(ax.lines[0].get_ydata(), expected, rtol=1e-13)
        assert len(ax.collections) == (1 if q == 0 else 0)
        label = "richness" if q == 0 else f"q = {q}"
        assert label in ax.get_ylabel()
    finally:
        plt.close(fig)
