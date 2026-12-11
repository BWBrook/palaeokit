import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

import palaeokit as pk


def test_sqs_zero_share_dominant_and_streamed_orders(monkeypatch):
    counts = pk.counts([[20, 5, 5, 5]])
    with pytest.warns(pk.PalaeoWarning, match="quorum_not_reached"):
        result = pk.sqs(counts, [.3, .5], exclude_dominant=True, trials=20000, seed=13)
    assert result.curve["richness"][0] == pytest.approx(2.97, abs=.015)
    assert np.isnan(result.curve["richness"][1])

    n, taxa = 7000, 65
    v = np.arange(1, taxa + 1)
    draw = np.random.default_rng(123)
    order = np.argsort(draw.exponential(size=(n, taxa)) / v, axis=1)
    share_limit = Fraction(2, 5) * int(v.sum())**2 / int(v.sum() - 1)
    richness = np.maximum(1, (np.cumsum(v[order], axis=1) <= math.floor(share_limit)).sum(axis=1))

    draw = np.random.default_rng(123)
    sizes = []
    class ObserveBatches:
        def exponential(self, *, size):
            sizes.append(size)
            return draw.exponential(size=size)
    monkeypatch.setattr(np.random, "default_rng", lambda seed: ObserveBatches())
    fit = pk.sqs(pk.counts([v]), .4, trials=n, seed=123)
    assert len(sizes) > 1 and sum(rows for rows, _ in sizes) == n
    assert max(rows*cols for rows, cols in sizes) < 300000
    assert fit.value == pytest.approx(richness.mean(), rel=1e-14)
    assert fit.sd[0] == pytest.approx(richness.std(ddof=1), rel=1e-14)


def test_glm_predictor_units_and_grouped_binomial_inference():
    x = np.array([0, 0, 1, 1])
    params = dict(y=[1, 1, 9, 9], family="binomial", response="counts", trials=[10]*4)
    fits = [pk.glm(x * scale, **params) for scale in (1, 1e12)]
    for scale, r in zip((1, 1e12), fits):
        assert r.deviance == pytest.approx(0., abs=1e-13)
        np.testing.assert_allclose(r.fitted, [.1, .1, .9, .9], rtol=1e-13)
        np.testing.assert_allclose(r.standard_errors * [1, scale], np.sqrt(np.array([1, 2])/1.8), rtol=1e-13)
        assert r.wald_distribution == "z"
        np.testing.assert_allclose(r.coefficient_p_values, 2*stats.norm.sf(abs(r.wald_statistic)), rtol=1e-13)


def test_binomial_glm_inference_after_shifting_predictor_origin():
    x = np.arange(12.)
    y = [0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1]
    base = pk.glm(x, y, family="binomial")
    shifted = pk.glm(x + 1e8, y, family="binomial")
    design = np.column_stack([np.ones(len(x)), x])
    variance = base.fitted * (1 - base.fitted)
    covariance = np.linalg.inv(design.T @ (variance[:, None] * design))
    transform = np.array([[1., -1e8], [0., 1.]])
    beta = transform @ base.coefficients
    se = np.sqrt(np.diag(transform @ covariance @ transform.T))
    np.testing.assert_allclose(shifted.fitted, base.fitted, rtol=1e-12)
    np.testing.assert_allclose(shifted.coefficients, beta, rtol=1e-12)
    np.testing.assert_allclose(shifted.standard_errors, se, rtol=1e-12)
    np.testing.assert_allclose(shifted.wald_statistic, beta / se, rtol=1e-12)
    np.testing.assert_allclose(shifted.coefficient_p_values, 2 * stats.norm.sf(abs(beta / se)), rtol=1e-12)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_poisson_identity_refuses_zero_mean_before_irls():
    with pytest.raises(pk.PalaeoError) as fault:
        pk.glm([0, 1, 2, 3], [0, 0, 0, 0], family="poisson", link="identity")
    assert fault.value.code == "invalid_link_domain"


def test_glm_separated_poisson_and_gaussian_f():
    with pytest.raises(pk.PalaeoError) as fault:
        pk.glm(range(5), [0, 0, 0, 0, 5], family="poisson")
    assert fault.value.code == "separation"
    x, y = np.arange(6), [5, 4, 7, 7, 10, 9]
    fit = pk.glm(x, y)
    ref = stats.linregress(x, y)
    assert fit.test_distribution == "F" and fit.wald_distribution == "t"
    np.testing.assert_allclose(fit.standard_errors, [ref.intercept_stderr, ref.stderr])
    assert fit.test_statistic == pytest.approx((ref.slope / ref.stderr)**2)
    assert fit.p_value == pytest.approx(ref.pvalue)
    assert fit.G == pytest.approx((fit.null_deviance - fit.deviance)/fit.dispersion)


def test_mixture_minority_sparse_counts_and_small_exponentials():
    with pytest.warns(pk.PalaeoWarning, match="singular_component.*depend directly on min_scale"):
        normal = pk.mixture([1.]*18 + [10., 11.])
    np.testing.assert_allclose(normal.means, [1., 10.5])
    np.testing.assert_allclose(normal.weights, [.9, .1])
    details = normal.warnings[0].details
    assert details["component_indices"] == [0, 1] and details["floor_components"] == [0]
    np.testing.assert_allclose(details["weights"], normal.weights)
    np.testing.assert_allclose(details["effective_counts"], [18., 2.])
    np.testing.assert_allclose(details["scales"], normal.scales)
    assert details["min_scale"] == normal.scales[0] == normal.min_scale
    poisson = pk.mixture([0]*18 + [4, 6], family="poisson")
    assert poisson.means[0] < 1e-8 and 4.9 < poisson.means[1] < 5.1
    x = np.arange(1., 4.) * 1e-15
    fit = pk.mixture(x, components=1, family="exponential")
    assert fit.log_likelihood == pytest.approx(-len(x)*(1+math.log(2e-15)), rel=1e-14)
    assert not poisson.warnings and not fit.warnings


def test_mixture_singleton_cannot_silently_win_aicc():
    y = [8.7, 10.3, 8.3, 8.0, 9.7, 9.1, 10.2, 12.2, 9.2, 9.4, 10.2, 10.5, 9.8, 9.8, 10.7, 10.5]
    one = pk.mixture(y, components=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", pk.PalaeoWarning)
        two = pk.mixture(y, components=2)
    if two.aicc <= one.aicc:
        assert any(isinstance(w.message, pk.PalaeoWarning) and "singular_component" in str(w.message) for w in caught)
        caution, = two.warnings
        assert caution.code == "singular_component"
        assert "log_likelihood, aic and aicc are not comparable across components" in caution.message


@pytest.mark.parametrize("family", ["normal", "lognormal"])
def test_mixture_prefers_converged_start_clear_of_floor(family):
    y = np.random.default_rng(14).normal(size=30)
    fit = pk.mixture(np.exp(y) if family == "lognormal" else y, components=2, family=family)
    assert np.all(fit.scales > fit.min_scale * (1 + 1e-9))
    assert not fit.warnings


@pytest.mark.parametrize("family", ["normal", "lognormal"])
def test_mixture_warns_for_narrow_component_above_floor(family):
    y = np.r_[np.arange(15.), [21., 21.1, 21.2, 21.3]]
    with pytest.warns(pk.PalaeoWarning, match="singular_component"):
        fit = pk.mixture(np.exp(y) if family == "lognormal" else y, family=family)
    assert np.all(len(y) * fit.weights >= 3)
    narrow = np.flatnonzero(fit.scales < .05 * y.std()).tolist()
    assert len(narrow) == 1
    assert fit.warnings[0].details["component_indices"] == narrow
    assert fit.warnings[0].details["floor_components"] == []


@pytest.mark.parametrize("wavelet,period_factor", [
    ("morlet", 4*np.pi/(6+np.sqrt(38))), ("paul", 4*np.pi/9), ("dog", 2*np.pi/np.sqrt(2.5))])
def test_cwt_reconstructs_amplitude_at_selected_period(wavelet, period_factor):
    t = np.arange(512)
    signal = 3.7*np.sin(2*np.pi*t/20)
    scale = 20/period_factor
    fit = pk.time_frequency(signal+6, wavelet=wavelet, scales=[scale], bandpass=scale)
    np.testing.assert_allclose(fit.bandpass[120:-120], signal[120:-120], atol=6e-6*signal.max())


def test_weighted_spline_penalty_is_invariant_to_weight_units():
    x = np.arange(9.)
    y = np.sin(x)
    w = [1, 2, 3]*3
    for method in ("gcv", "cv"):
        a = pk.smoothing_spline(y, t=x, weights=w, penalty=.7, method=method)
        b = pk.smoothing_spline(y, t=x, weights=np.array(w)*19, penalty=.7, method=method)
        np.testing.assert_allclose(a.values, b.values, rtol=1e-12)
        assert a.cv_score == pytest.approx(b.cv_score, rel=1e-12)


def test_ichao1_finite_sample_and_embedded_markov_two_statistics():
    fit = pk.diversity(pk.counts([[1, 1, 1, 2, 3, 3, 4]]), indices=["ichao1"])
    chao1 = 7 + Fraction(14, 15)*Fraction(9, 2)
    correction = Fraction(12, 4*15)*2*(3-Fraction(12, 2*14)*2)
    assert fit.table["ichao1"][0] == pytest.approx(float(chao1 + correction), rel=1e-14)
    chain = pk.markov_chain(list("abc"*4+"a"), mode="embedded")
    assert chain.df == 1
    assert chain.chi_square == pytest.approx(12.)
    assert chain.G == pytest.approx(24*math.log(2))
    assert chain.chi_square_p_value == pytest.approx(stats.chi2.sf(12, 1))
