"""Invariants, refusals and plots for hclust, kmeans and seriate (oracle values live in oracles/ordination/)."""

import itertools
import warnings

import numpy as np
import pytest

import palaeokit as pk
from palaeokit import _cluster

RNG = np.random.default_rng(7)
COUNTS = pk.counts(RNG.poisson(4, size=(9, 6)), samples=[f"s{i}" for i in range(9)])


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_pam_table_intake_and_tied_medoid_memberships():
    table = pk.measurements([[0], [0], [3], [6]], samples=list("abcd"))
    distance = pk.distance(table, "euclidean")
    for k in (1, 2, 4):
        fit = pk.kmedoids(table, k, metric="euclidean")
        direct = pk.kmedoids(distance, k)
        np.testing.assert_array_equal(fit.membership.values, direct.membership.values)
        assert fit.medoids == direct.medoids
        assert fit.mean_dissimilarity == np.mean(fit.membership["distance"])
        assert fit.objective == np.sum(fit.membership["distance"])
        assert fit.membership["cluster"][list(fit.medoid_indices)].tolist() == list(range(1, k + 1))
    assert np.all(fit.silhouette["width"] == 0)
    for x, metric, code in ((table, None, "missing_metric"), (distance, "euclidean", "invalid_option")):
        with pytest.raises(pk.PalaeoError) as caught:
            pk.kmedoids(x, 2, metric=metric)
        assert caught.value.code == code


def test_hclust_cut_extremes_and_leaf_order():
    d = pk.distance(COUNTS, "bray_curtis")
    one, every = pk.hclust(d, "complete", k=1), pk.hclust(d, "complete", k=9)
    assert set(one.membership["cluster"].tolist()) == {1}
    assert every.membership["cluster"].tolist() == list(range(1, 10))
    assert sorted(one.leaf_order) == sorted(d.samples)
    assert np.all(np.diff(one.heights) >= 0)


def test_hclust_bootstrap_is_seeded_and_ward_warns_off_euclidean():
    a = pk.hclust(COUNTS, "average", metric="bray_curtis", bootstrap=15, seed=4)
    b = pk.hclust(COUNTS, "average", metric="bray_curtis", bootstrap=15, seed=4)
    np.testing.assert_array_equal(a.support, b.support)
    assert a.support[-1] == 100 and np.all((a.support >= 0) & (a.support <= 100))
    ward = pk.hclust(COUNTS, "ward", metric="bray_curtis")
    assert any(w.code == "ward_non_euclidean" for w in ward.warnings)
    assert not any(w.code == "ward_non_euclidean" for w in pk.hclust(COUNTS, "ward", metric="hellinger").warnings)


def test_hclust_tied_distances_are_deterministic():
    d = pk.as_distance([[0, 1, 1, 2], [1, 0, 2, 1], [1, 2, 0, 1], [2, 1, 1, 0]])
    first = pk.hclust(d, "average")
    assert first.merge.tolist() == pk.hclust(d, "average").merge.tolist()
    assert any(item.code == "tied_dissimilarities" for item in first.diagnostics)
    path = pk.hclust(pk.as_distance([[abs(i - j) for j in range(4)] for i in range(4)]), "single")
    assert path.cophenetic_correlation is None and any(item.code == "constant_cophenetic" for item in path.diagnostics)


def test_kmeans_invariants():
    x = np.vstack([RNG.normal(0, 0.3, (6, 2)), RNG.normal(3, 0.3, (6, 2)), RNG.normal([0, 3], 0.3, (6, 2))])
    m = pk.measurements(x)
    r = pk.kmeans(m, 3, seed=2)
    assert r.total_within_ss + r.between_ss == pytest.approx(r.total_ss)
    assert r.membership["cluster"][0] == 1 and sorted(r.sizes.tolist()) == [6, 6, 6]
    assert pk.kmeans(m, 3, seed=2).membership["cluster"].tolist() == r.membership["cluster"].tolist()
    single = pk.kmeans(m, 1, seed=1)
    assert single.total_within_ss == pytest.approx(single.total_ss)
    with pytest.raises(pk.PalaeoError) as caught:
        pk.kmeans(m, 2, starts=3, init=x[:2])
    assert caught.value.code == "invalid_option"


def _brute(M):
    n, p = M.shape
    rows = np.array(list(itertools.permutations(range(n))))
    cols = np.array(list(itertools.permutations(range(p))))
    return int(_cluster._gaps(M, cols).min() + _cluster._gaps(M.T, rows).min())


def test_seriation_heuristic_matches_enumeration_on_small_tables(monkeypatch):
    """The local search used beyond 8 items, forced onto small tables, against exhaustive enumeration."""
    monkeypatch.setattr(_cluster, "EXACT_SERIATION_LIMIT", 0)
    rng = np.random.default_rng(11)
    misses, trials = 0, 60
    for _ in range(trials):
        M = (rng.random((rng.integers(3, 7), rng.integers(4, 7))) < rng.uniform(0.3, 0.6)).astype(int)
        r = pk.seriate(pk.occurrences(M))
        assert not r.exact
        misses += r.criterion != _brute(M.astype(bool))
    assert misses <= 3, f"heuristic missed the optimum on {misses} of {trials} tables"


def test_seriation_constrained_keeps_sample_order_and_parts_add_up():
    M = (RNG.random((7, 6)) < 0.5).astype(int)
    o = pk.occurrences(M, samples=[f"z{i}" for i in range(7)])
    r = pk.seriate(o, mode="constrained")
    assert r.row_order == o.samples and r.exact
    assert r.criterion == r.sample_absences + r.taxon_absences
    assert sorted(r.column_order) == sorted(o.taxa)


def test_cluster_plots_draw_with_agg():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tree = pk.hclust(COUNTS, "average", metric="bray_curtis", bootstrap=5, seed=1)
    fig, ax = tree.plot()
    assert ax.has_data()
    fig, ax = pk.seriate(pk.occurrences(COUNTS)).plot()
    assert ax.has_data()
    with pytest.raises(pk.PalaeoError) as caught:
        pk.kmeans(pk.hellinger(COUNTS), 2, seed=1).plot()
    assert caught.value.code == "no_plot"
    plt.close("all")
