"""Independent covariance, reversibility and simulation-recovery checks."""

import math
from itertools import combinations

import numpy as np
import pytest
from scipy.linalg import toeplitz

import palaeokit as pk
from palaeokit._arma import _profile, _roots
from palaeokit._changepoints import _log_location_counts, _log_mass, _propose, _statistics


@pytest.mark.parametrize("phi,theta", [(0.65, 0.0), (0.0, -0.4), (0.22, 0.8), (-0.8, 0.3)])
def test_innovations_equal_dense_gaussian_likelihood(phi, theta):
    y = np.array([1.5, 3, 4, -2, 2, 0, 1, 1.5, 8])
    # Stationary covariance derived directly from MA(infinity) weights.
    gamma0 = 1 + (phi + theta) ** 2 / (1 - phi**2)
    gamma1 = phi * gamma0 + theta
    cov = toeplitz([gamma0, *(gamma1 * phi**j for j in range(len(y) - 1))])
    precision = np.linalg.inv(cov)
    mu = (precision @ y).sum() / precision.sum()
    var = (y - mu) @ precision @ (y - mu) / len(y)
    loss = 0.5 * (len(y) * math.log(2 * math.pi * var) + np.linalg.slogdet(cov)[1] + len(y))
    observed, mean, sigma2, r, _ = _profile(y, np.array([phi]), np.array([theta]), True)
    np.testing.assert_allclose([observed, mean, sigma2], [loss, mu, var], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(r, np.linalg.solve(np.linalg.cholesky(cov), y - mu), rtol=1e-12, atol=1e-12)


def test_unstable_roots_and_irregular_spacing_refused():
    for ar, ma in (([1.0], []), ([], [1.2])):
        with pytest.raises(pk.PalaeoError) as exc:
            _roots(np.asarray(ar), np.asarray(ma))
        assert exc.value.code == "unstable_fit"
    with pytest.raises(pk.PalaeoError) as exc:
        pk.arma([0, 1, 2, 3, 4], t=[0, 1, 2, 4, 5])
    assert exc.value.code == "uneven_spacing"


def test_root_cancellation_uses_complex_distance():
    # Equal moduli but opposite signs, then conjugate pairs that coincide.
    assert _roots(np.array([0.5]), np.array([0.5]))[2] == 4
    assert _roots(np.array([0, -0.25]), np.array([0, 0.25]))[2] == 0
    assert _roots(np.array([0.5]), np.array([]))[2] is None
    y = np.random.default_rng(8).normal(size=30)
    fit = pk.arma(y, p=1, q=1)
    assert fit.min_root_distance == pytest.approx(abs(1 / fit.ar[0] + 1 / fit.ma[0]))
    assert fit.min_root_distance < 0.05 and "redundant_factors" in {d.code for d in fit.diagnostics}


def test_pre_event_information_boundary_and_profile_endpoints():
    before = [-1, 1, -1, 1, -1, 1]
    flat = pk.arma_intervention(before + [0] * 3, onset=6, kind="pulse", p=0)
    assert flat.flat_profile and "p_value" not in flat
    pulse = pk.arma_intervention(before + [5] * 4, onset=6, kind="pulse", p=0)
    step = pk.arma_intervention(before + [5] * 4, onset=6, kind="step", p=0)
    assert pulse.delta == 1 and step.delta == 0
    assert flat.noise.mean == pulse.noise.mean == step.noise.mean == 0
    assert flat.noise.sigma2 == pulse.noise.sigma2 == step.noise.sigma2 == 1
    assert flat.operation == flat.record.operation == "arma_intervention"


class _Move:
    def __init__(self, draw, index):
        self.draw, self.index = draw, index

    def random(self):
        return self.draw

    def integers(self, length):
        assert self.index < length
        return self.index


def test_every_small_birth_death_pair_including_endpoints_and_minimum_length():
    n, m, maximum = 10, 2, 3
    locations = _log_location_counts(n, maximum, m)
    for k in range(maximum + 1):
        choices = [
            [0, *c, n] for c in combinations(range(1, n), k) if all(b - a >= m for a, b in zip((0, *c), (*c, n)))
        ]
        assert math.exp(locations[k]) == pytest.approx(len(choices))
        if k == maximum:
            continue
        for bounds in choices:
            eligible = [j for j in range(n) if min(abs(j - v) for v in bounds) >= m]
            for ix, cut in enumerate(eligible):
                kind, i, new, forward = _propose(bounds, maximum, m, _Move(0.01, ix))
                assert kind == "birth" and new[i + 1] == cut
                kind, _, prior, reverse = _propose(new, maximum, m, _Move(0.3, i))
                assert kind == "death" and prior == bounds
                birth_prob = (0.5 if k == 0 else 0.25) / len(eligible)
                death_prob = (0.5 if k + 1 == maximum else 0.25) / (k + 1)
                assert forward == pytest.approx(math.log(death_prob / birth_prob))
                assert forward + reverse == pytest.approx(0, abs=1e-14)
                log_odds = locations[k] - locations[k + 1] + forward
                flux_forward = birth_prob * min(1, math.exp(log_odds)) / len(choices)
                flux_reverse = death_prob * min(1, math.exp(-log_odds)) * math.exp(-locations[k + 1])
                assert flux_forward == pytest.approx(flux_reverse, abs=1e-14)


def test_split_merge_density_and_physical_jacobian():
    # Two-channel change of variables. Different scales prevent a spurious
    # unit Jacobian from satisfying this calculation.
    old = np.array([[0.75, 1.2]])
    new = np.array([[0.3, 0.55], [0.67, 0.44]])
    z = np.array([[1.5, -0.7]])
    # Explicitly compare a full reversible-jump change of variables to the
    # collapsed acceptance used in production, including the auxiliary.
    aux = np.array([[0.2, 3.0]])
    rotation = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    z2 = rotation @ np.vstack((z, aux))
    recovered, u = rotation @ z2
    np.testing.assert_allclose(recovered, z[0], rtol=1e-14)
    np.testing.assert_allclose(aux[0], u, rtol=1e-14)
    left, right = np.diag(new[0]), np.diag(new[1])
    origin = np.diag(1 / old[0])
    transform = np.block([[left @ origin, left], [right @ origin, -right]]) / math.sqrt(2)
    jacobian = np.linalg.slogdet(transform)[1]
    assert np.log(new).sum() - np.log(old).sum() == pytest.approx(jacobian, abs=1e-14)

    def density(v, sd):
        return -np.sum(0.5 * v**2 + np.log(sd) + 0.5 * math.log(2 * math.pi))

    conditional = density(z2, new) - density(z, old) - density(aux, 1)
    f = -0.68 + 0.47 + conditional + jacobian
    r = 0.68 - 0.47 + density(recovered, old) + density(u, 1) - density(z2, new) - jacobian
    assert f == pytest.approx(-0.21, abs=1e-13)
    assert f + r == pytest.approx(0.0, abs=1e-13)


@pytest.mark.parametrize("noise", ["inferred", "fixed"])
def test_changepoint_defaults_shift_scale_and_constant_channels(noise):
    y = np.random.default_rng(31).normal(size=60)
    y[30:] += 10
    kwargs = dict(seed=21)
    if noise == "fixed":
        kwargs.update(noise=noise, steps=1200, burn=200, chains=2, max_changes=3)
    base = pk.changepoints(y, **kwargs)
    assert base.peak_gap == 30 and base.posterior_k[0] < 0.05
    for factor, offset in [(1, 1000), (100, 0)]:
        changed = pk.changepoints(factor * y + offset, **kwargs)
        for field in ("trace", "posterior_k", "change_probability"):
            np.testing.assert_array_equal(base[field], changed[field])
        for field in ("expected", "lower", "upper"):
            np.testing.assert_allclose(factor * base[field] + offset, changed[field], atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(factor**2 * base.noise_variance, changed.noise_variance, rtol=1e-12)
    series = np.column_stack([y, -3 * y + 2, np.full_like(y, 17.1)])
    fit = pk.changepoints(series, **kwargs)
    changed = pk.changepoints(series * [2, 0.1, 4] + [5, 1e3, 0], **kwargs)
    np.testing.assert_array_equal(fit.trace, changed.trace)
    np.testing.assert_allclose(fit.prior.mean, series.mean(axis=0))
    np.testing.assert_allclose(fit.prior.noise_scale, [y.std(), 3 * y.std(), 1])
    assert "constant_channel" in {d.code for d in fit.diagnostics}
    assert np.isfinite(fit.expected).all()
    flat = pk.changepoints(np.full(10, 17.1), **kwargs)
    assert flat.prior.noise_scale.tolist() == [1] and flat.prior.mean.tolist() == [17.1]
    assert np.isfinite(flat.posterior_k).all() and np.isfinite(flat.noise_variance).all()


@pytest.mark.parametrize("noise", ["inferred", "fixed"])
def test_tiny_shared_partition_posterior_by_dense_covariance(noise):
    # Marginalise the means via the covariance of all observations, then
    # enumerate every partition. Use unequal physical scales and centres.
    y = np.array([[9, -3], [10, -1], [9.5, -2], [12, -7], [12, -4], [13, -6]])
    centre, sd = np.array([11, -3]), np.array([0.8, 2.5])
    z = (y - centre) / sd
    n, d = y.shape
    kappa, shape = 0.65, 1.7
    mass, gap = np.zeros(3), np.zeros(n - 1)
    locations = _log_location_counts(n, 2, 1)
    stats = _statistics(z, np.zeros(d), kappa, 32)
    for k in range(3):
        for breaks in combinations(range(1, n), k):
            labels = np.searchsorted(breaks, np.arange(n), side="right")
            cov = np.eye(n) + np.equal.outer(labels, labels) / kappa
            energy = np.sum(z * np.linalg.solve(cov, z), axis=0)
            weight = np.linalg.det(cov) ** (-d / 2) / math.comb(n - 1, k)
            fixed = weight * math.exp(-energy.sum() / 2)
            log_mass = _log_mass(stats([0, *breaks, n]), np.ones(d), kappa, locations)
            assert log_mass == pytest.approx(math.log(fixed), abs=1e-12, rel=0)
            prob = fixed if noise == "fixed" else weight * np.prod((1 + energy / 2) ** (-shape - n / 2))
            mass[k] += prob
            for j in breaks:
                gap[j - 1] += prob
    fit = pk.changepoints(y, noise=noise, prior_mean=centre, noise_scale=sd, mean_precision=kappa, shape=shape,
                         max_changes=2, steps=5500, burn=500, seed=163)
    assert fit.ess > 1000 and fit.rhat < 1.05
    # Five binomial standard errors at p=.5 and an effective sample of 1000.
    for obs, target in [(fit.posterior_k, mass), (fit.change_probability, gap)]:
        np.testing.assert_allclose(obs, target / mass.sum(), atol=2.5 / math.sqrt(1000), rtol=0)


def test_local_energy_keeps_a_small_signal_after_a_large_jump():
    y = np.array([[1e12], [1e12], [-1.0], [1.0]])
    # A tiny but proper precision permits a large first mean. Its prior
    # contribution is one and the last two deviations each contribute one.
    means, _, energy = _statistics(y, np.zeros(1), 1e-24, 8)([0, 2, 4])
    np.testing.assert_allclose(means[:, 0], [1e12, 0.0], atol=0, rtol=1e-15)
    np.testing.assert_allclose(energy, [3.0], atol=0, rtol=1e-15)
    for v in (1e-200, 1e200):
        with pytest.raises(pk.PalaeoError) as exc:
            pk.changepoints([0.0, 1.0, 2.0], noise_scale=v, seed=4)
        assert exc.value.code == "invalid_prior"


def test_gallagher_design_recovery_and_uncertainty():
    # Gallagher et al. (2011) §4.1 design. Original new synthetic observations,
    # no attempt to assign their reported mass at four to a different model.
    rng = np.random.default_rng(662)
    levels = np.array([[0, 1, 1], [3, 1, 4], [3, 6, -1], [0, 2, -1], [-3, 2, 0.5]])
    noise = np.array([0.28, 0.4, 0.53])
    series = np.repeat(levels, [28, 26, 40, 31, 25], axis=0) + noise * rng.normal(size=(150, 3))
    x = pk.measurements(series, positions=np.cumsum(rng.uniform(0.1, 1, 150)))
    fit = pk.changepoints(
        x, max_changes=7, min_length=5, steps=3000, burn=1200, chains=4, seed=86, noise_scale=noise, mean_precision=0.04
    )
    assert fit.posterior_k.argmax() == 4
    assert set(np.argsort(fit.change_probability)[-4:] + 1) == {28, 54, 94, 125}
    assert fit.change_probability.sum() == pytest.approx(fit.mean_k)
    assert fit.lower.shape == fit.expected.shape == fit.upper.shape == series.shape
    assert np.all(fit.upper > fit.lower)
    np.testing.assert_allclose(fit.noise_variance, noise**2, rtol=0.45)
    assert len(fit.trace) == 4 and fit.trace.shape[1] == fit.steps


def test_mcmc_guards_and_plots():
    plt = pytest.importorskip("matplotlib.pyplot")
    old = pk.limits()
    try:
        pk.limits(mcmc_steps=100)
        with pytest.raises(pk.PalaeoError) as exc:
            pk.changepoints([1, 0, 1, 3, 2, 3], seed=6)
        assert exc.value.code == "resource_limit"
    finally:
        pk.limits(**old)
    fit = pk.changepoints([1, 0, 1, 3, 2, 3], seed=6, chains=2, steps=60, burn=20)
    for view in ("signal", "locations", "count"):
        fig, ax = fit.plot(view=view)
        assert ax.get_ylabel()
        plt.close(fig)


def test_gallagher_figure_two_noise_levels_and_change_recovery():
    # Gallagher et al. (2011) Fig 2a–c and §4.1 give channel noise SDs,
    # the number of breaks, the number of observations and irregular
    # spacing. Use fresh draws and explicit means. The article's posterior
    # probabilities depend on its original sample and priors.
    rng = np.random.default_rng(662)
    levels = np.array([[0, 10, 10], [30, 10, 40], [30, 40, -10], [0, 20, -10], [-10, 20, 5]])
    noise = np.array([8.0, 3.0, 5.0])
    lengths = np.array([28, 26, 40, 31, 25])
    series = np.repeat(levels, lengths, axis=0) + noise * rng.normal(size=(150, 3))
    t = np.cumsum(rng.uniform(0.1, 1, 150))
    x = pk.measurements(series, positions=t / t[-1])
    fit = pk.changepoints(
        x,
        max_changes=7,
        min_length=5,
        steps=20000,
        burn=2500,
        chains=4,
        seed=86,
        noise_scale=noise,
        mean_precision=0.04,
    )
    assert fit.posterior_k.argmax() == 4
    assert set(np.argsort(fit.change_probability)[-4:] + 1) == set(np.cumsum(lengths)[:-1])
    # Four normal sampling SE for each mean and each residual variance.
    at_centres = fit.expected[np.cumsum(lengths) - lengths // 2]
    assert np.all(abs(at_centres - levels) < 4 * noise / np.sqrt(lengths[:, None]))
    assert np.all(abs(fit.noise_variance / noise**2 - 1) < 4 * np.sqrt(2 / (150 - 5)))
    assert fit.ess > 100 and fit.rhat < 1.05
    if fit.peak_rhat is None:
        assert fit.peak_ess == 0 and "check_location_mixing" in {d.code for d in fit.diagnostics}
