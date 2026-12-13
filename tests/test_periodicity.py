"""Exact nulls for three events, recovery on uneven grids and guardrails."""

import math

import numpy as np
import pytest

import palaeokit as pk


@pytest.mark.parametrize(
    "op,options,field,expected",
    [
        ("laplace_trend", {}, "p_simulated", 0.5),
        ("prahl_test", {}, "p_simulated", 1 - 4 * abs(0.25 - (math.exp(-1) - 0.189 / 2))),
        ("event_spectrum", {"periods": [4]}, "p_value", 0.5),
    ],
)
def test_simulation_against_analytic_three_event_null(op, options, field, expected, tmp_path):
    # Given endpoints, the middle event U is uniform on [0,1]. Trend is
    # linear in U-.5, M=|U-.5|, resultant^2=(5+4cos(2πU))/9. Observe U=.25.
    def draw():
        return getattr(pk, op)([4, 1, 0], simulations=2499, seed=72, **options)

    result = draw()
    assert abs(getattr(result, field) - expected) < 0.05  # five binomial SE at p=.5
    assert getattr(result, field) == (result.count_extreme + 1) / 2500
    assert result.to_dict() == draw().to_dict()
    assert pk.replay(pk.save(result, tmp_path / op)).ok


def test_fixed_interval_wrap_keeps_both_ends_and_partial_turn():
    # One full turn plus a quarter. Two unit phasors at each of 0 and pi/2.
    for shift in (0, 2):
        fit = pk.event_spectrum(np.array([0, 1, 4, 5]) + shift, periods=[4])
        assert fit.n == 4
        assert fit.magnitude[0] == pytest.approx(math.sqrt(0.5), rel=1e-14)
        assert fit.phase[0] == pytest.approx(0.5 + shift, rel=1e-14)


def test_uneven_frequency_recovery_and_time_origin():
    t = np.arange(70.0) + np.sin(np.arange(70.0)) * 0.25
    y = 12 + 2 * np.cos(2 * np.pi * t / 7.5 - 0.7)
    result = pk.matching_pursuit(y, t=t)
    assert result.harmonics["frequency"][0] == pytest.approx(1 / 7.5, rel=1e-7)
    assert result.harmonics["phase"][0] == pytest.approx(0.7, abs=5e-7)
    assert result.r_squared > 1 - 1e-12 and "p_value" not in result.fields
    shifted = pk.sinusoidal_regression(y, periods=[7.5], t=t + 1000)
    assert shifted.harmonics["phase"][0] == pytest.approx(0.7, abs=1e-12)
    assert shifted.harmonics["amplitude"][0] == pytest.approx(2, abs=1e-12)


def test_wavelet_supported_and_masked_cells_and_plot(tmp_path):
    t = np.arange(120.0) + 0.21 * np.sin(np.arange(120.0))
    y = 3 + np.cos(t * np.pi / 3)
    r = pk.wwz(y, t=t, frequencies=[1 / 8, 1 / 6, 1 / 5], centers=[0, 52, 120, 900])
    assert np.all(r.valid[:, :3]) and not np.any(r.valid[:, 3])
    assert np.all(np.isinf(r.power[1, :3]))
    assert r.peak_frequency == 1 / 6
    assert pk.replay(pk.save(r, tmp_path / "masked")).ok
    plt = pytest.importorskip("matplotlib.pyplot")
    for view in ("power", "effective_n", "amplitude"):
        fig, ax = r.plot(view=view)
        assert len(ax.collections) == 1
        plt.close(fig)


def test_walsh_recode_pad_parseval_and_spacing():
    x = np.array([0, 1, 2, 0, 2, 3])
    result = pk.walsh_spectrum(x, t=np.arange(6) * 2)
    assert result.sequency[-1] == 0.25
    assert result.power.sum() == ((2 * x - 1) ** 2).sum() / 8
    with pytest.raises(pk.PalaeoError, match="evenly"):
        pk.walsh_spectrum(x, t=[0, 1, 2, 3, 5, 8])


def test_exact_enum_limits_and_missing_positions():
    result = pk.autoassociation(["X", None, "X", "Y", "X", "Y"])
    assert result.lags["comparisons"].tolist() == [3, 3, 2]
    assert result.lags["matches"].tolist() == [0, 3, 0]
    initial = pk.limits()
    try:
        pk.limits(search_nodes=3)
        with pytest.raises(pk.PalaeoError) as err:
            pk.autoassociation([1, 2, 3, 1, 2], no_repeats=True)
        assert err.value.code == "resource_limit"
    finally:
        pk.limits(**initial)


def test_mantel_assemblage_alignment():
    data = pk.measurements([[1, 2], [2, 1]] * 4, positions=np.arange(8) * 0.5)
    assert pk.mantel_correlogram(data).peak_frequency == 1
    with pytest.raises(pk.PalaeoError, match="evenly"):
        pk.mantel_correlogram(pk.measurements([[1, 2], [2, 1]] * 2, positions=[1, 2, 3, 5]))


def test_mantel_lag_indicators_and_constant_pairs(tmp_path):
    x = np.array([[1, 1], [2, 3], [3, 2], [4, 8], [4, 1]])
    row, col = np.triu_indices(len(x), 1)
    distances = np.linalg.norm(x[row] - x[col], axis=1)
    expected = [-np.corrcoef(distances, col - row == k)[0, 1] for k in range(1, len(x))]
    fit = pk.mantel_correlogram(x, metric="euclidean")
    np.testing.assert_allclose(fit.mantel_r, expected, atol=1e-14)
    np.testing.assert_allclose(fit.correlogram["mantel_r"], [np.nan, *expected], atol=1e-14)
    assert pk.replay(pk.save(fit, tmp_path / "mantel")).ok
    equal = pk.mantel_correlogram(np.eye(5))
    assert np.isnan(equal.mantel_r).all() and np.isfinite(equal.periodogram["power"]).all()
    assert "constant_pairs" in {d.code for d in equal.diagnostics}


def test_mantel_r_is_dimensionless_at_extreme_scales():
    x = np.array([[1, 2], [6, 1], [-3, 1], [1, 0], [2, 4]], float)
    reference = pk.mantel_correlogram(x, metric="inner_product").mantel_r
    for scale in (1e-90, 1e90):
        fit = pk.mantel_correlogram(scale * x, metric="inner_product")
        np.testing.assert_allclose(fit.mantel_r, reference, rtol=0, atol=1e-14)
