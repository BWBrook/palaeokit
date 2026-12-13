"""Checks independent of the committed factor and transfer benchmarks."""

import numpy as np
import pytest

import palaeokit as pk
from palaeokit._factors import _orthomax


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_orthomax_stationary_under_every_plane_rotation(gamma):
    x = np.random.default_rng(17).normal(size=(16, 4))
    r, _ = _orthomax(x, gamma)
    np.testing.assert_allclose(r.T @ r, np.eye(4), atol=1e-13)
    rotated = (x / np.linalg.norm(x, axis=1, keepdims=True)) @ r

    def objective(m):
        return (m**4).sum() - gamma * np.sum((m**2).sum(axis=0) ** 2) / len(m)

    for i, j in zip(*np.triu_indices(4, 1)):
        for angle in np.linspace(-np.pi / 4, np.pi / 4, 20):
            test = rotated.copy()
            c, s = np.cos(angle), np.sin(angle)
            test[:, [i, j]] = test[:, [i, j]] @ np.array([[c, s], [-s, c]])
            assert objective(rotated) >= objective(test) - 1e-12


@pytest.mark.parametrize("method", ["ml", "principal_axis"])
def test_factor_rescaling_convergence_and_guard(method):
    rng = np.random.default_rng(27)
    x = rng.normal(size=(150, 8))
    for j in (0, 4):
        x[:, j : j + 4] += rng.normal(size=(150, 1))
    r = pk.factor_analysis(x, factors=2, method=method)
    r2 = pk.factor_analysis(x * np.arange(1.0, 9) + 5, factors=2, method=method)
    np.testing.assert_allclose(r.reproduced, r2.reproduced, atol=1e-7)
    np.testing.assert_allclose(r.common, r.loadings.values @ r.loadings.values.T, atol=1e-12)
    z = (x - r.mean) / r.scale
    np.testing.assert_allclose(z.T @ r.scores.values / (len(x) - 1), r.loadings.values, atol=1e-12)
    with pytest.raises(pk.PalaeoError) as err:
        pk.factor_analysis(x, factors=2, method=method, max_iter=1)
    assert err.value.code == "no_convergence"


@pytest.mark.parametrize("model", ["linear", "quadratic"])
def test_every_fold_is_a_fresh_training_fit_with_its_own_taxon_set(model):
    rng = np.random.default_rng(34)
    counts = rng.poisson(6, size=(18, 5))
    counts[6:, 4] = 0
    env = rng.normal(size=len(counts))
    groups = np.repeat(["first", "second", "third"], 6)

    def run(y):
        return pk.imbrie_kipp(counts, y, factors=2, model=model, validation="kfold", folds=groups)

    fit = run(env)
    assert list(fit.folds["taxa"]) == [4, 5, 5]
    for label in set(groups):
        sel = groups == label
        independent = pk.imbrie_kipp(
            counts[~sel], env[~sel], fossil=counts[sel], factors=2, model=model, validation="none"
        )
        np.testing.assert_allclose(
            fit.training["predicted_cv"][sel], independent.fossil["predicted"], atol=1e-11, rtol=1e-11
        )
        np.testing.assert_array_equal(
            fit.training["predicted_cv"][sel], run(env + 100 * sel).training["predicted_cv"][sel]
        )
    assert fit.rmsep == pytest.approx(np.mean(fit.training["residual_cv"] ** 2) ** 0.5)


def test_alignment_and_withholding():
    x = pk.counts([[1, 2], [2, 1], [5, 1], [8, 1], [5, 7]], taxa=["a", "b"])
    fossil = pk.counts([[1, 2, 1], [0, 0, 3]], taxa=["b", "a", "c"])
    r = pk.imbrie_kipp(x, [2, 1, 3, 5, 8], factors=1, model="linear", fossil=fossil)
    assert r.fossil["predicted"][0] == pytest.approx(r.training["predicted"][1])
    assert np.isnan(r.fossil["predicted"][1])
    np.testing.assert_allclose(r.fossil["unmatched_mass"], [0.25, 1])


def test_pls_reorders_by_id_and_observes_exchangeability(tmp_path):
    rng = np.random.default_rng(617)
    x, y = rng.normal(size=(2, 9, 3))
    labels = list("abcdefghi")
    a = pk.measurements(x, samples=labels, positions=range(9))
    b = pk.measurements(y[::-1], samples=labels[::-1])
    with pytest.raises(pk.PalaeoError) as err:
        pk.two_block_pls(a, b)
    assert err.value.code == "ordered_design"
    fit = pk.two_block_pls(a, b, exchangeable=True, permutations=199, seed=4)
    same = pk.two_block_pls(x, y, permutations=199, seed=4)
    np.testing.assert_array_equal(fit.permuted, same.permuted)
    gram1 = (x - x.mean(axis=0)) @ (x - x.mean(axis=0)).T
    z = y - y.mean(axis=0)
    # Double centring makes independent row permutations equivalent to
    # relabelling the second Gram matrix.
    gram2 = z @ z.T
    assert fit.rv == pytest.approx((gram1 * gram2).sum() / np.linalg.norm(gram1) / np.linalg.norm(gram2))
    assert fit.p_value == (1 + sum(fit.permuted >= fit.rv - 1e-8)) / 200
    assert pk.replay(pk.save(fit, tmp_path / "pls")).ok


def test_gaussian_scale_and_shared_sample_labels():
    x = np.arange(-4, 5)
    y = np.column_stack([3 * np.exp(-(x**2) / 2), 7 * np.exp(-((x - 1) ** 2) / 3)])
    table = pk.abundance(y, basis="quantity", taxa=["A", "B"])
    gradient = dict(reversed(list(zip(table.samples, 20 + 2 * x))))
    fit = pk.species_packing(gradient, table)
    np.testing.assert_allclose(fit.parameters["optimum"], [20, 22], atol=1e-12)
    np.testing.assert_allclose(fit.parameters["tolerance"], [2, np.sqrt(6)], atol=1e-12)
    np.testing.assert_allclose(fit.parameters["amplitude"], [3, 7], atol=1e-12)
