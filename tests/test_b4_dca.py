"""DCA score and eigenvalue comparisons to four-axis vegan measurements."""

import json
from pathlib import Path

import numpy as np
import pytest

import palaeokit as pk
from oracle_runner import run_steps
from palaeokit._dca import _turnover_scores


CASES = json.loads((Path(__file__).resolve().parents[1] / "oracles/ordination/b4-dca.r.json").read_text(encoding="utf-8"))["cases"]
VEGAN_RESIDUAL = 5e-6


def _averaging_operator(data, weights, segments, previous):
    rows, cols = weights
    residual = data / data.sum(axis=1, keepdims=True) - cols
    for score in previous + previous[-2::-1]:
        bins = np.clip(np.floor(segments * (score - score.min()) / np.ptp(score)), 0, segments - 1)
        starts = np.arange(-2, segments)
        windows = (bins >= starts[:, None]) & (bins < starts[:, None] + 3)
        mass = windows * rows
        sums = mass.sum(axis=1, keepdims=True)
        local_means = (mass / np.where(sums > 0, sums, 1)) @ residual
        residual = residual - windows.T @ local_means / 3
    reciprocal = data.T / data.sum(axis=0)[:, None]
    return np.sqrt(cols)[:, None] * (reciprocal @ residual) / np.sqrt(cols)


def _score_projection(direction, profiles, rows, cols, rescale, disconnected):
    species = direction / np.sqrt(cols)
    sites = profiles @ species
    if disconnected:
        species /= np.max(np.abs(species))
    elif rescale:
        species = _turnover_scores(species, profiles)
    else:
        species /= np.sqrt(np.sum((species - sites[:, None]) ** 2 * profiles * rows[:, None]))
    species -= cols @ species
    return np.r_[profiles @ species, species]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_four_axes_against_vegan(case):
    result = run_steps(case)["r"]
    options = case["steps"][-1]["args"]
    data = np.asarray(case["steps"][0]["args"]["x"], dtype=float) * result.taxon_weights
    ref = case["vegan"]
    sites = np.asarray(ref["sites"]) - ref["origin"]
    species = np.asarray(ref["species"]) - ref["origin"]
    target = np.vstack((sites, species))
    actual = np.vstack((result.scores.values, result.species_scores.values))
    aligned = actual * np.sign(np.sum(target * actual, axis=0))
    error = np.abs(aligned - target)
    for block, reference in ((error[:len(sites)], sites), (error[len(sites):], species)):
        assert np.all(block.max(axis=0) < 0.01 * np.ptp(reference, axis=0))
    if case["id"] == "decorana-disconnected-blocks":
        note, = result.diagnostics
        assert note.code == "disconnected_axis_unscaled"
        assert note.details == {"axis": 1, "scaling": "max_abs"}
        assert error.max() < 4e-4
        np.testing.assert_allclose(result.gradient_lengths, np.ptp(sites, axis=0), atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.eigenvalues, ref["eigenvalues"], rtol=0.01)
    np.testing.assert_allclose(result.additive_eigenvalues, ref["additive_eigenvalues"], rtol=0.01)

    rows, cols = data.sum(axis=1) / data.sum(), data.sum(axis=0) / data.sum()
    basis = np.linalg.qr(np.sqrt(cols)[:, None], mode="complete")[0][:, 1:]
    profiles = data / data.sum(axis=1, keepdims=True)
    historical_roots = next(e["value"] for e in case["expect"] if e["path"] == "r.decorana_values")
    previous = []
    for axis in range(4):
        operator = _averaging_operator(data, (rows, cols), options["segments"], previous)
        values, vectors = np.linalg.eigh(basis.T @ operator @ basis)
        gap = values[-1] - values[-2]
        angle = VEGAN_RESIDUAL / (gap - VEGAN_RESIDUAL)
        np.testing.assert_allclose(result.decorana_values[axis], values[-1], atol=2e-13, rtol=0)
        assert abs(historical_roots[axis] - values[-1]) < VEGAN_RESIDUAL * angle + 2e-13

        # The residual/gap bounds the angle of the older iterative solution. Propagate
        # that angular resolution through turnover stretching in every perpendicular direction.
        def project(v):
            return _score_projection(basis @ v, profiles, rows, cols, options["rescale"], values[-1] > 1 - 1e-12)

        leading = vectors[:, -1]
        exact = project(leading)
        perturbations = []
        for direction in vectors[:, :-1].T:
            plus = project(leading + angle * direction)
            minus = project(leading - angle * direction)
            perturbations.append(np.maximum(abs(plus - exact), abs(minus - exact)))
        sensitivity = np.linalg.norm(perturbations, axis=0)
        assert np.all(error[:, axis] <= sensitivity + 1e-8)
        previous.append(sites[:, axis])


def test_wide_table_uses_the_smaller_eigensystem(monkeypatch):
    from palaeokit._errors import LIMITS

    generator = np.random.default_rng(307)
    counts = pk.counts(generator.integers(1, 7, size=(8, 2000)))
    monkeypatch.setitem(LIMITS, "matrix_bytes", 2 * 1024**2)
    fit = pk.dca(counts, dimensions=1, downweight=True, rescale=False)
    assert fit.species_scores.values.shape == (2000, 1)
    with pytest.raises(pk.PalaeoError, match="DCA rectangular"):
        monkeypatch.setitem(LIMITS, "matrix_bytes", 1024)
        pk.dca(counts, dimensions=1)


@pytest.mark.parametrize("dimensions", [1, 2])
def test_tied_root_has_no_identifiable_axis(dimensions):
    with pytest.raises(pk.PalaeoError) as ex:
        pk.dca(pk.counts(np.eye(3, dtype=int)), dimensions=dimensions)
    assert ex.value.code == "nonidentifiable_axes"


@pytest.mark.parametrize("values", [
    [[1, 1, 1]] * 3,
    [[1, 2, 3], [2, 4, 6], [3, 6, 9]],
    [[2e307, 1e307, 1e307]] * 10,
])
def test_constant_profiles_refused_at_any_scale(values):
    with pytest.raises(pk.PalaeoError) as ex:
        pk.dca(pk.abundance(values, basis="quantity"), dimensions=1)
    assert ex.value.code == "no_variation"


def test_extreme_margins_and_zero_residual_axis():
    extreme = [[1e-200, 0], [0, 1e100]]
    fit = pk.dca(pk.abundance(extreme, basis="quantity"), dimensions=1)
    np.testing.assert_allclose(fit.eigenvalues, [1])
    with pytest.raises(pk.PalaeoError) as ex:
        pk.dca(pk.counts([[1, 2, 3], [2, 4, 6], [1, 2, 4]]), dimensions=2)
    assert ex.value.code == "insufficient_rank"
