"""Scientific contracts for interpolation, assemblages and finite sequence operations."""

import itertools
import math

import numpy as np
import pytest

import palaeokit as pk


def test_sinc_impulse_and_nyquist_suppression():
    time = np.arange(129.0)
    centre = 64
    new_t = time[::2]
    impulse = np.zeros(129)
    impulse[centre] = 1
    result = pk.interpolate_series(impulse, new_t, t=time, method="sinc")
    # An impulse at the centre has unit weight before boundary renormalisation.
    weights = [np.sinc(j / 2) * (0.54 + 0.46 * math.cos(math.pi * j / 25)) for j in range(-24, 26)]
    assert result.values[centre // 2] == pytest.approx(1 / math.fsum(weights), abs=1e-13)
    high = pk.interpolate_series((-1.0) ** time, new_t, t=time, method="sinc")
    assert np.max(abs(high.values[13:-13])) < 0.004
    with pytest.raises(pk.PalaeoError, match="evenly spaced"):
        pk.interpolate_series(impulse, new_t, t=np.where(time > 70, time + 0.5, time), method="sinc")


def test_morisita_and_simplex_sampling_conventions():
    with pytest.warns(pk.PalaeoWarning, match="exceeded one"):
        d = pk.distance(pk.counts([[2, 1], [1, 2]]), "morisita")
    (w,) = [w for w in d.warnings if w.code == "morisita_clamped"]
    assert w.details["minimum_raw_distance"] == pytest.approx(-1 / 3)
    assert w.details["pairs"] == 1 and d.values[0, 1] == 0
    counts = pk.counts([[0, 2, 6], [2, 0, 6]])
    r = pk.replace_zeros(counts, delta=0.25)
    np.testing.assert_allclose(r.values.sum(axis=1), counts.values.sum(axis=1))
    np.testing.assert_allclose(r.values[0, 1] / r.values[0, 2], 1 / 3)
    clr = pk.clr(counts, zeros="multiplicative", delta=0.25)
    np.testing.assert_allclose(clr.values, np.log(r.values) - np.log(r.values).mean(axis=1, keepdims=True))
    with pytest.raises(pk.PalaeoError, match="positive"):
        pk.clr(counts, zeros="multiplicative")


def test_rarefied_hill_matches_all_subsets():
    counts = [3, 2, 1]
    population = list(np.repeat(np.arange(3), counts))
    for m in [1, 3, 6]:
        samples = [np.bincount(p, minlength=3) / m for p in itertools.combinations(population, m)]
        expected = {
            1: np.exp(np.mean([-sum(v * math.log(v) for v in p if v) for p in samples])),
            2: 1 / np.mean([p @ p for p in samples]),
        }
        for q, value in expected.items():
            assert float(pk.rarefy(counts, sizes=[m], q=q)) == pytest.approx(value, abs=2e-13)


def test_simplex_large_finite_parts_and_nearly_collinear_mahalanobis():
    r = pk.replace_zeros(pk.measurements([[0.0, 1e308, 1e308]]), delta=8e307)
    np.testing.assert_allclose(r.values / 1e307, [[8, 6, 6]], atol=1e-13)
    x = np.arange(1, 5)
    z = np.array([1, -1, 1, -1])
    distance = pk.distance(pk.measurements(np.column_stack([x, x + 2.0**-26 * z])), "mahalanobis")
    # Invert the well-conditioned covariance of (x,z), an affine equivalent design.
    raw = np.column_stack([x, z])
    delta = raw[:, None, :] - raw
    inverse = 3.0 / 16 * np.array([[4, 2], [2, 5]])
    np.testing.assert_allclose(distance.values**2, np.einsum("ijk,kl,ijl->ij", delta, inverse, delta), atol=4e-7)


def test_spline_cv_is_leave_one_out_and_gcv_uses_effective_df():
    from scipy.interpolate import make_smoothing_spline

    x = np.arange(14.0)
    y = np.sin(x * 0.6) + np.array(
        [0.2, -0.1, 0.3, -0.3, 0.1, -0.1, 0.25, -0.2, 0.3, -0.2, 0.05, -0.2, 0.1, 0.15]
    )
    for method in ("gcv", "cv"):
        fit = pk.smoothing_spline(y, t=x, method=method)
        lam = fit["lambda"]
        independent = make_smoothing_spline(x, y, lam=lam)(x)
        np.testing.assert_allclose(fit.values, independent, atol=3e-10)

        def loss(penalty):
            # The natural cubic's linear endpoint extension is needed for omitted endpoint observations.
            if method == "cv":
                pred = []
                for j in range(len(x)):
                    ok = np.arange(len(x)) != j
                    f = make_smoothing_spline(x[ok], y[ok], lam=penalty)
                    u = np.clip(x[j], x[ok].min(), x[ok].max())
                    pred.append(f(u) + (x[j] - u) * f.derivative()(u))
                return np.mean((y - pred) ** 2)
            smoother = make_smoothing_spline(x, np.eye(len(x)), lam=penalty, axis=0)(x)
            return np.mean((y - smoother @ y) ** 2) / (1 - np.trace(smoother) / len(x)) ** 2

        assert loss(lam) < min(loss(lam / 3), loss(lam * 3))


def test_seeded_diversity_funnel_and_replay(tmp_path):
    x = pk.counts([[6, 3, 0], [1, 2, 5]], taxa=["a", "b", "c"])
    tax = {"a": ["G", "F"], "b": ["G", "F"], "c": ["H", "F"], "d": ["I", "J"]}
    out = pk.taxonomic_distinctness(x, tax, simulations=61, seed=112)
    assert np.all(out.table["delta_plus_lower"] <= out.table["delta_plus_upper"])
    assert pk.replay(pk.save(out, tmp_path / "tax")).ok
    profile = pk.hill(x, q=[0, 1, 2], ci=0.9, n_boot=61, seed=42)
    assert profile.lower.shape == (2, 3)
    assert pk.replay(pk.save(profile, tmp_path / "hill")).ok


def test_smoothing_and_composition_plots():
    import matplotlib.pyplot as plt

    results = [
        pk.interpolate_series([3, 1, 2], [1, 1.5, 2]),
        pk.she(pk.counts([[1, 2], [2, 1]])),
        pk.sad_fit([8, 4, 2, 1]),
        pk.markov_chain(["a", "b", "c", "a"]),
        pk.beta_diversity(pk.occurrences([[1, 0], [0, 1]]), index="wilson_shmida"),
    ]
    for res in results:
        fig, ax = res.plot()
        assert ax.figure is fig
        plt.close(fig)
