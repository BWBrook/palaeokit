import math
import json
from pathlib import Path

import numpy as np
import pytest

import palaeokit as pk


def test_geodesic_shape_regression_and_within_group_centring():
    m = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / math.sqrt(8)
    u = m * [1, -1]
    angles = np.linspace(-0.2, 0.2, 5)
    shape = np.cos(angles)[:, None, None] * m + np.sin(angles)[:, None, None] * u
    x = np.array([1.0, 2.0, 2.5, 4.0, 7.0])
    fit = pk.shape_regression(shape, x)
    assert fit.r_squared == pytest.approx(0.8985636322131789, abs=1e-12)
    np.testing.assert_allclose(fit.cac, np.sin(angles), atol=1e-14)
    assert fit.rsc_eigenvalues.size == 0
    groups = np.array(["a", "a", "b", "b", "b"])
    fit = pk.shape_regression(shape, x, groups=groups)
    score, covariate = np.sin(angles), x.copy()
    for group in np.unique(groups):
        keep = groups == group
        score[keep] -= score[keep].mean()
        covariate[keep] -= covariate[keep].mean()
    np.testing.assert_allclose(fit.cac, score, atol=1e-14)
    assert fit.r_squared == pytest.approx(np.corrcoef(score, covariate)[0, 1]**2)
    # Within-group centring plus CAC projection bounds rank(W) <= min(n - g - 1, p - 1),
    # so BLAS-dependent ~1e-16 nullspace singular values never leak as phantom RSC axes.
    rng = np.random.default_rng(123)
    lm3d = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float) + rng.normal(0, 0.05, (6, 5, 3))
    fit3d = pk.shape_regression(lm3d, np.arange(6, dtype=float))
    assert len(fit3d.rsc_eigenvalues) == 4 and fit3d.rsc_loadings.shape == (4, 15)
    assert np.all(fit3d.rsc_eigenvalues > 1e-12)
    fit3d_g = pk.shape_regression(lm3d, np.arange(6, dtype=float), groups=["a", "a", "a", "b", "b", "b"])
    assert len(fit3d_g.rsc_eigenvalues) == 3 and fit3d_g.rsc_loadings.shape == (3, 15)


def test_torus_roundoff_and_sample_fitted_bounds():
    xy = [[-1e-17, 0.1], [0.9, 0.1], [0.3, 0.5]]
    r = pk.clark_evans(xy, window=(0, 1, 0, 1), correction="torus")
    assert r.nearest_neighbour_distances[0] == pytest.approx(0.1)
    with pytest.warns(pk.PalaeoWarning, match="torus_bounding_box"):
        estimated = pk.clark_evans(xy, correction="torus")
    assert "torus_bounding_box" in [w.code for w in estimated.warnings]


def test_moran_class_endpoints_and_normal_p_values():
    xy = [[i, 0] for i in range(6)]
    values = [1, 0, 1, 0, 1, 0]
    r = pk.moran_correlogram(xy, values)
    np.testing.assert_array_equal(r.table["pairs"], [5, 4, 3, 2, 1])
    np.testing.assert_array_equal(r.table["moran_i"], [-1, 1, -1, 1, -1])
    for obs, var, p in zip(r.table["moran_i"], r.table["variance"], r.table["p_value"]):
        assert p == pytest.approx(math.erfc(abs(obs + 0.2) / math.sqrt(2 * var)))
    with pytest.warns(pk.PalaeoWarning, match="zero_variance"):
        all_pairs = pk.moran_correlogram(xy, values, bins=1)
    assert all_pairs.table["variance"].item() == 0
    assert np.isnan(all_pairs.table["p_value"].item())


def test_3d_gpa_coordinates_into_manova():
    rng = np.random.default_rng(42)
    tetra = np.vstack([np.zeros(3), np.eye(3)])
    shapes = pk.landmarks(tetra + rng.normal(0, 0.15, (20, 4, 3)))
    gpa = pk.procrustes(shapes)
    groups = ["a"] * 10 + ["b"] * 10
    for matrix in (gpa.tangent, gpa.aligned):
        r = pk.manova(matrix, groups, constraints=7)
        assert r.response_df == 5 and 0 < r.wilks_lambda < 1
        assert r.diagnostics[0].code == "constraints_projection"
    retained_size = gpa.aligned * shapes.centroid_sizes["centroid_size"][:, None, None]
    assert pk.manova(retained_size, groups, constraints=6).response_df == 6
    with pytest.raises(pk.PalaeoError) as err:
        pk.manova(rng.normal(size=(20, 8)), groups, constraints=2)
    assert err.value.code == "rank_mismatch"
    flat = rng.normal(size=(20, 5))
    with pytest.warns(pk.PalaeoWarning, match="constraints_drop_variance"):
        fit = pk.manova(np.column_stack((flat, flat[:, 0])), groups, constraints=3)
    assert fit.diagnostics[0].details["dropped_variance"] > 0.01


def test_inline_tree_and_tps_sources_round_trip(tmp_path):
    text = "(('a''s':1,B:2)clade:3,C:4)root:5;"
    tps = "LM=3\n0 0\n1 0\n0 1\nID=shell\n"
    with pk.capture(tmp_path / "inline"):
        tree = pk.read_newick(text)
        shell = pk.read_tps(tps)
    assert pk.replay(tmp_path / "inline").ok
    assert tree.rooted and shell.specimens == ("shell",)
    assert pk.read_newick(tree.to_newick()).hash == tree.hash
    assert pk.read_newick(text.encode()).record.id == tree.record.id
    assert not pk.read_newick("(A:1,B:2,C:1);").rooted
    assert pk.read_newick("[&R](A:1,B:2,C:1);").rooted
    unrooted = pk.read_newick("[&U]((A:2,B:1):1,C:2);")
    assert not unrooted.rooted and pk.read_newick(unrooted.to_newick()).hash == unrooted.hash
    assert pk.read_tps(tps.encode()).hash == shell.hash


def test_tree_path_matrices_identity_and_degrees():
    tree = pk.read_newick("((A:2,B:1):3,C:4);")
    np.testing.assert_array_equal(tree.vcv(), [[5, 3, 0], [3, 4, 0], [0, 0, 4]])
    np.testing.assert_array_equal(tree.patristic(), [[0, 3, 9], [3, 0, 8], [9, 8, 0]])
    deep = pk.read_newick("[&U]((A:1,B:2):1e20,C:1,D:2);")
    assert deep.patristic()[0, 1] == 3
    with pytest.raises(pk.PalaeoError) as err:
        deep.vcv()
    assert err.value.code == "requires_rooted_tree"
    with pytest.raises(pk.PalaeoError) as err:
        pk.Tree(["A", "B"], [(2, 0, 1), (2, 1, 1)], rooted=False)
    assert err.value.code == "invalid_tree"
    with pytest.raises(pk.PalaeoError) as err:
        pk.read_newick("(A:2,B);").patristic()
    assert err.value.code == "missing_branch_lengths"
    state = tree.to_dict()
    state["diagnostics"] = [{"code": "example", "message": "sampled tree", "details": {}}]
    assert pk.Tree.from_dict(state).hash == tree.hash


def test_ape_tree_path_matrices():
    path = Path(__file__).resolve().parents[1] / "oracles/phylogenetics/b4-read_newick.r.json"
    for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        tree = pk.read_newick(**case["steps"][0]["args"])
        np.testing.assert_allclose(tree.patristic(), case["ape"]["cophenetic"], rtol=1e-13, atol=1e-14,
                                   err_msg=case["id"])
        if "vcv" in case["ape"]:
            np.testing.assert_allclose(tree.vcv(), case["ape"]["vcv"], rtol=1e-13, atol=1e-14,
                                       err_msg=case["id"])


def test_fixed_and_estimated_pgls_lambda():
    tree = pk.read_newick("(((A:1,B:1):2,(C:1,D:1):2):1,((E:1,F:1):2,(G:1,H:1):2):1);")
    x, y = np.arange(8), np.array([0, 1, 3, 2, 0, 1, 4, 3])
    data = pk.measurements({"x": x, "y": y}, samples=tree.tip_labels)
    lam = 0.375
    cov = tree.vcv()
    v = lam * cov + (1 - lam) * np.diag(cov.diagonal())
    design = np.column_stack((np.ones(len(x)), x))
    information = design.T @ np.linalg.solve(v, design)
    beta = np.linalg.solve(information, design.T @ np.linalg.solve(v, y))
    residual = y - design @ beta
    sigma2 = residual @ np.linalg.solve(v, residual) / (len(y) - 2)
    r = pk.pgls(tree, data, lambda_=lam)
    np.testing.assert_allclose([r.intercept, r.slope], beta, atol=1e-12)
    np.testing.assert_allclose([r.se_intercept, r.se_slope], np.sqrt(sigma2 * np.diag(np.linalg.inv(information))))
    ml = pk.pgls(tree, data, lambda_="ml")
    assert 0.79 < ml.lambda_ < 0.81 and ml.lambda_estimates.x == 1
    assert "lambda_boundary" not in [d.code for d in ml.diagnostics]
    for invalid in (-0.1, 1.01, float("nan"), True):
        with pytest.raises(pk.PalaeoError) as err:
            pk.pgls(tree, data, lambda_=invalid)
        assert err.value.code == "invalid_option"


def test_bookstein_nonaffine_square_and_guarded_evaluation():
    source = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    target = source.copy()
    target[:, 0] += [0.5, -0.5, 0.5, -0.5]
    r = pk.tps(source, target, grid_size=2, points=source)
    np.testing.assert_allclose(r.evaluated, target, atol=1e-12)
    assert r.bending_energy == pytest.approx(1 / (2 * math.log(2)), rel=1e-12)
    before = pk.limits()
    try:
        pk.limits(matrix_bytes=4096)
        with pytest.raises(pk.PalaeoError, match="evaluation") as err:
            pk.tps(source, target, grid_size=2, points=np.zeros((100, 2)))
        assert err.value.code == "resource_limit"
    finally:
        pk.limits(**before)


def test_spherical_ties_and_cla_window_estimation():
    axes = pk.spherical_summary([0, 90, 0], [0, 0, 90])
    assert [d.code for d in axes.diagnostics] == ["degenerate_axes"]
    xy = [[0.2, 0.1], [0.8, 0.3], [0.3, 0.7], [0.9, 0.9]]
    fixed = pk.cla(xy, window=(0, 1, 0, 1), simulations=39, seed=7)
    estimated = pk.cla(xy, simulations=39, seed=7)
    assert fixed.window_fixed and not estimated.window_fixed
    assert np.all(fixed.table["low"] <= fixed.table["high"])
    assert 0 < fixed.p_value <= 1
