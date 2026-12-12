import numpy as np
import pytest

import palaeokit as pk


@pytest.mark.parametrize("dimension,constraints", [(2, 4), (3, 7)])
def test_manova_uses_shape_degrees_of_freedom(dimension, constraints):
    rng = np.random.default_rng(556)
    base = np.vstack([np.zeros(dimension), np.eye(dimension)])
    shape = pk.procrustes(base + rng.normal(0, 0.08, (28, *base.shape)))
    groups = ["A"]*14 + ["B"]*14
    with pytest.raises(pk.PalaeoError) as absent:
        pk.manova(shape, groups)
    assert absent.value.code == "constraints_required"
    with pytest.raises(pk.PalaeoError) as wrong:
        pk.manova(shape, groups, constraints=constraints-1)
    assert wrong.value.code == "invalid_constraints"
    test = pk.manova(shape, groups, constraints=constraints)
    assert test.response_df == base.size - constraints
    assert test.residual_df == 26


def test_hotelling_pairs_align_by_identifier():
    rows = np.array([[0,0],[1,3],[2,1],[5,2],[7,4]], dtype=float)
    diff = np.array([[.3,.7], [1,.3], [.1,-1], [.7,.3], [1,1]])
    classes = list("abcde")
    x = pk.measurements(rows + diff, samples=classes, variables=["u","v"])
    y = pk.measurements(rows[::-1], samples=classes[::-1], variables=["u","v"])
    paired = pk.hotelling(x, y, design="paired", permutations=99)
    direct = pk.hotelling(diff, permutations=99)
    np.testing.assert_allclose(paired.statistic, direct.statistic, rtol=1e-14)
    assert paired.exact and paired.permutations == 32 and paired.permutation_p == direct.permutation_p


def test_crossed_tests_record_seeds_for_monte_carlo_and_replay(tmp_path):
    coord = np.array([0,1,3,5,9,11,12,15])
    d = np.abs(coord[:,None]-coord)
    a,b = [0]*4+[1]*4, [0,0,1,1]*2
    with pk.capture(tmp_path):
        perm = pk.two_way_permanova(d,a,b,strata=[0,1]*4,permutations=13,seed=31)
        ranks = pk.two_way_anosim(d,a,b,permutations=13,seed=129)
    assert perm.record.rng["seed"] == 31 and not perm.exact
    assert ranks.record.rng["seed"] == 129 and not ranks.table["exact"].any()
    assert pk.replay(tmp_path).ok


def test_disconnected_network_and_xy_threshold_agree():
    edges = [[0,1,0], [1,0,0], [0,0,0]]
    raw = pk.network_stats(edges)
    thresholded = pk.network_stats(pk.as_distance([[0,1,3],[1,0,2],[3,2,0]]), threshold=1)
    assert thresholded.components == raw.components == 2
    assert raw.diameter is None and raw.characteristic_path_length is None
    assert raw.edge_count == thresholded.edge_count == 1
    assert [w.code for w in raw.warnings] == ["disconnected_graph"]


def test_multivariate_plot_dispatch():
    plt = pytest.importorskip("matplotlib.pyplot")
    coords = [[i] for i in [0,1,3,5,9,11,12,15]]
    d = np.abs(np.array(coords)-np.array(coords).T)
    a,b = [0]*4+[1]*4, [0,0,1,1]*2
    results = [
        pk.manova(coords,a), pk.hotelling(coords), pk.box_m(coords,a), pk.mv_normality(coords),
        pk.two_way_permanova(d,a,b,permutations=9,seed=77),
        pk.two_way_anosim(d,a,b,permutations=9,seed=77),
        pk.network_stats([[0,1,0],[1,0,1],[0,1,0]])]
    for result in results:
        fig, _ = result.plot()
        plt.close(fig)
