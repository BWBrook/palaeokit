"""Geometry, labels, phase, file lineage, crossing and scale regressions."""

import numpy as np
import pytest

import palaeokit as pk


def test_tps_opt_in_preserves_110_hash_and_curve_lineage(tmp_path):
    text = "LM=3\n0 0\n2 0\n1 2\nCURVES=1\nPOINTS=3\n0 1\n1 1.5\n2 1\nID=A\nSCALE=2\n"
    original = pk.read_tps(text)
    assert original.values.shape == (1, 3, 2) and "curves" not in original.attrs
    # Measured with the released v1.1.0 code in this checkout's 8ba2fb3 archive.
    assert original.hash == "f4d596ca6f1b9af1ffa912f37486068ad5209bab8e91f8a57ce79a3b6f720981"
    assert pk.read_tps(text, include_curves=False).hash == original.hash
    result = pk.read_tps(text, include_curves=True)
    assert result.values.shape == (1, 6, 2) and result.hash != original.hash
    assert result.attrs["curves"] == ((3, 4, 5),)
    np.testing.assert_array_equal(result.values[:, :3], original.values)
    np.testing.assert_array_equal(result.values[0, 3:], [[0, 2], [2, 3], [4, 2]])
    with pytest.raises(TypeError):
        result.attrs["curves"][0][0] = 0
    second = text.replace("ID=A", "ID=B").replace("1 1.5", "1.2 1.5")
    both = pk.read_tps(text + second, include_curves=True, apply_scale=False)
    slid = pk.slide_semilandmarks(both, both.attrs["curves"])
    assert slid.record.parents["x"].id == both.record.id
    assert pk.replay(slid.save(tmp_path / "curves")).ok


def test_tps_curve_layouts_and_short_chains():
    raw = "LM=3\n0 0\n2 0\n1 2\nCURVES=2\nPOINTS=3\n0 1\n1 1\n2 1\nPOINTS=4\n0 3\n1 3\n2 3\n3 3\nID=A\n"
    assert pk.read_tps(raw, include_curves=True).attrs["curves"] == ((3, 4, 5), (6, 7, 8, 9))
    other = raw.replace("ID=A", "ID=B").replace("POINTS=3", "POINTS=4").replace("POINTS=4\n0 3", "0 3\nPOINTS=3")
    for text in (raw + other, raw.replace("POINTS=3\n0 1", "POINTS=2"),
                 raw.replace("LM=3\n0 0\n2 0\n1 2", "LM3=4\n0 0 0\n2 0 0\n1 2 0\n0 0 1")):
        with pytest.raises(pk.PalaeoError) as exc:
            pk.read_tps(text, include_curves=True)
        assert exc.value.code == "invalid_tps"
    with pytest.raises(pk.PalaeoError) as exc:
        pk.read_tps(raw, include_curves=1)
    assert exc.value.code == "invalid_option"


def test_discrete_disparity_uses_column_equality_and_preserves_parent(tmp_path):
    x = pk.characters([["red", "x"], ["blue", "x"], ["blue", "y"]], list("abc"))
    result = pk.disparity(x, data_type="discrete")
    assert result.record.parents["x"].id == x.record.id
    # Hamming distances 1/2, 1/2 and 1 put the three specimens on a line.
    assert result.table["sum_variance"][0] == pytest.approx(0.25)
    assert result.table["sum_distance"][0] == pytest.approx(2.0)
    assert pk.replay(result.save(tmp_path / "disparity")).ok
    with pytest.raises(pk.PalaeoError) as exc:
        pk.disparity(x)
    assert exc.value.code == "wrong_kind"


@pytest.mark.parametrize("cell,options", [
    ("?", {}), ("-", {}), ("-", {"gap": "extra_state"}), ("{01}", {}), ("(01)", {}),
    (0, {"ordered": [True, False]}), (0, {"weights": [1, 2]}), (0, {"weights": [0, 1]}),
])
def test_disparity_refuses_non_hamming_characters(cell, options):
    x = pk.characters([[cell, 0], [1, 1], [0, 1]], list("abc"), **options)
    with pytest.raises(pk.PalaeoError) as exc:
        pk.disparity(x, data_type="discrete")
    assert exc.value.code == "invalid_characters"


def test_nts_comments_labels_missing_and_replay(tmp_path):
    source = tmp_path / "input.nts"
    source.write_text('"Comment\n1,2E,2L,1,999\nA B\n1.5 . a\n999 3D0 b\n')
    data = pk.read_nts(source)
    assert data.samples == ("a", "b") and data.columns == ("A", "B")
    np.testing.assert_allclose(data.values, [[1.5, np.nan], [np.nan, 3.0]])
    result = pk.save(data, tmp_path / "nts")
    source.unlink()
    assert pk.replay(result).ok


def test_nts_interleaved_names_and_guard():
    data = pk.read_nts("1 1B 6L 0 Dim=2\nx1 y1 x2 y2 x3 y3\na 0 0 1 0 0 1\n")
    assert data.attrs["nts_coordinates"][5] == "y3"
    with pytest.raises(TypeError):
        data.attrs["nts_coordinates"] = []
    with pytest.raises(pk.PalaeoError) as err:
        pk.read_nts("1 100000 100000 0\n1")
    assert err.value.code == "resource_limit"
    with pytest.raises(pk.PalaeoError) as err:
        pk.read_nts("1 1 6 1 999 dim=2\n1 0 1 0 0 999")
    assert err.value.code == "missing_values"


def _contour():
    t = np.arange(67) * 2 * np.pi / 67
    return np.column_stack((1.5 * np.cos(t) + 0.15 * np.cos(2 * t), np.sin(t) + 0.1 * np.sin(3 * t)))


@pytest.mark.parametrize("mode", [2, 3, 4])
def test_circular_phase_is_intrinsic_under_shift_rotation_and_reversal(mode):
    x = _contour()
    other = np.roll(x[::-1], 17, axis=0) @ [[0, -3], [3, 0]] + [2, 9]
    out = pk.hangle([x, other], starting_harmonic=mode, smoothing=2)
    assert out.a[0, mode - 2] > 0 and abs(out.b[0, mode - 2]) < 1e-13
    np.testing.assert_allclose(out.coefficients.values[0], out.coefficients.values[1], atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(out.perimeter[1], 3 * out.perimeter[0])


def test_hangle_rotation_only_and_exact_circular_arcs_at_unequal_spacing():
    t = np.array([0.0, 0.3, 1.0, 2.5, 3.0, 4.5, 5.0])
    circle = np.column_stack((np.cos(t), np.sin(t)))
    r = pk.hangle(circle)
    np.testing.assert_allclose(r.perimeter, [2 * np.pi], atol=1e-12, rtol=1e-12)
    assert r.power.max() < 1e-25
    assert r.coefficients.values.shape == (1, 46)


def test_polar_kernel_search_and_multiple_winding():
    # The centroid of the thin L lies outside its [0,1] x [0,1] kernel.
    elbow = [[0, 0], [5, 0], [5, 1], [1, 1], [1, 5], [0, 5]]
    rad = pk.polar_fourier(elbow)
    assert ((rad.centers > 0) & (rad.centers < 1)).all()
    assert rad.diagnostics[0].code == "kernel_center"
    for contour, center in ((elbow, [2, 2]), ([[1, 0], [0, 1], [-1, 0], [0, -1]] * 2, [0, 0])):
        with pytest.raises(pk.PalaeoError) as err:
            pk.polar_fourier(contour, center=center)
        assert err.value.code == "non_star_shaped"


@pytest.mark.parametrize("method", ["bending", "procrustes"])
def test_midpoint_is_rotation_equivariant_and_anchors_survive(method, tmp_path):
    a = np.array([[0.0, 0], [0.75, 0], [2, 0], [2, 2], [0, 2]])
    x = np.array([a, a, a])
    x[:, 1, 0] = [0.75, 1.25, 1.0]
    expected = x[2]
    for angle in (0, np.pi / 4, np.pi / 2):
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, s], [-s, c]])
        data = pk.landmarks(x @ rotation, landmark_names=list("ABCDE"))
        slid = pk.slide_semilandmarks(data, ["A", "B", "C"], method=method, tolerance=1e-12)
        assert isinstance(slid, pk.Landmarks) and slid.attrs["sliding"]["converged"]
        np.testing.assert_array_equal(slid.values[:, [0, 2, 3, 4]], data.values[:, [0, 2, 3, 4]])
        np.testing.assert_allclose(slid.values @ rotation.T, np.stack([expected] * 3), atol=1e-10, rtol=1e-10)
    assert pk.replay(pk.save(slid, tmp_path / "slid")).ok


@pytest.mark.parametrize("method", ["bending", "procrustes"])
@pytest.mark.parametrize("path", [[1, 2, 3], [0, 1, 2, 3, 4]])
def test_mean_sliding_on_curved_arcs_preserves_pose_and_scale(method, path):
    t = np.linspace(-np.pi / 2, np.pi / 2, 5)
    arcs = []
    for k, shift in enumerate([0, .2, -.15, .1]):
        theta = t + shift * np.cos(t + k / 2) / 2
        arcs.append(np.column_stack((np.sin(theta), (1 + k / 10) * np.cos(theta))))
    x = np.array(arcs)
    slid = pk.slide_semilandmarks(x, path, method=method)
    info = slid.attrs["sliding"]
    assert info["converged"] and info["iterations"] < 100 and not slid.warnings
    assert info["last_step"] < 1e-7 < info["last_common_step"]
    assert sum(info["final_energy"]) < sum(info["initial_energy"])
    assert np.max(np.abs(slid.values - x)) > 0.01
    fixed = sorted(set(range(5)) - set(path[1:-1]))
    np.testing.assert_array_equal(slid.values[:, fixed], x[:, fixed])
    # Put each specimen in its own frame, with independent centroid sizes.
    angles = np.array([0, np.pi / 4, np.pi / 2, -0.3])
    c, s = np.cos(angles), np.sin(angles)
    rot = np.array([[c, s], [-s, c]]).transpose(2, 0, 1)
    scale = np.array([0.15, 0.7, 4, 32])
    offset = np.array([[7, -2], [-5, 1], [1, 0], [0, 8]])[:, None]
    posed = (x @ rot) * scale[:, None, None] + offset
    again = pk.slide_semilandmarks(posed, path, method=method)
    assert again.attrs["sliding"]["converged"] and not again.warnings
    np.testing.assert_array_equal(again.values[:, fixed], posed[:, fixed])
    np.testing.assert_allclose(again.values, (slid.values @ rot) * scale[:, None, None] + offset,
                               rtol=0, atol=1e-10)
    for key, values in [("initial_centroid_sizes", posed), ("final_centroid_sizes", again.values)]:
        sizes = np.linalg.norm(values - values.mean(axis=1, keepdims=True), axis=(1, 2))
        np.testing.assert_allclose(sizes, scale * info[key], rtol=1e-12)
        np.testing.assert_allclose(sizes, again.attrs["sliding"][key], rtol=1e-12)


def test_coupled_bending_recovers_distinct_affine_shapes():
    # The two shears have zero TPS energy. Moving sliders independently
    # would displace the middle one even though it is already correct.
    ref = np.array([[-2, 0], [2, 0], [-2.5, 2.25], [2.5, 2.25], [-1, -1.25], [0, -2], [1, -1.25]])
    shear = .12 * ref[:, ::-1]
    expected = np.stack([ref + shear, ref - shear])
    x = expected.copy()
    x[:, [4, 6]] += np.array([1, -1])[:, None, None] * np.array([[-.14, .14], [-.14, -.14]])
    slid = pk.slide_semilandmarks(x, [0, 4, 5, 6, 1], method="bending")
    assert slid.attrs["sliding"]["converged"]
    np.testing.assert_allclose(slid.values, expected, atol=1e-12, rtol=0)


def test_crossing_another_curve_requires_shorter_step():
    # The full bending step to x=1 crosses the vertical segment at
    # x=.75 and y=11/12. The half step clears its lower endpoint.
    x = np.array([[-2, 0], [0, 1], [2, 0], [0.75, 0.88], [0.75, 0.91], [0.75, 0.96]])
    ref = x.copy()
    ref[1] = [1, 1.6]
    with pytest.warns(pk.PalaeoWarning, match="not_converged"):
        s = pk.slide_semilandmarks([x], [[0, 1, 2], [3, 4, 5]], fixed=[4], reference=ref, max_iter=1)
    assert s.attrs["sliding"]["backtracks"] == 1
    np.testing.assert_allclose(s.values[0, 1], [0.5, 1], atol=1e-11)


@pytest.mark.parametrize("method", ["bending", "procrustes"])
def test_fold_and_neighbour_order_backtracking(method):
    x = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    ref = x.copy()
    ref[1:3] = [[-0.5, 0.3], [-0.1, 0.4]]
    with pytest.warns(pk.PalaeoWarning, match="not_converged"):
        r = pk.slide_semilandmarks([x], [0, 1, 2, 3], reference=ref, method=method, max_iter=3)
    assert r.attrs["sliding"]["backtracks"] > 0 and not r.attrs["sliding"]["converged"]
    assert (np.diff(r.values[0, :4, 0]) > 0).all()


@pytest.mark.parametrize("model", ["logarithmic", "archimedes"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_inward_orientation_and_free_center(model, sign):
    theta = np.linspace(0, 4 * np.pi, 60)
    radius = 1.7 * np.exp(0.13 * theta) if model == "logarithmic" else 1.7 + 0.13 * theta
    z = radius * np.exp(1j * (0.26 + sign * theta))
    points = np.column_stack((z.real + 6, z.imag - 2))
    r = pk.fit_spiral(points[::-1], model=model)
    assert r.direction == "inward" and r.handedness == ("clockwise" if sign < 0 else "counterclockwise")
    np.testing.assert_allclose(r.center, [6, -2], atol=1e-10, rtol=1e-10)
    assert abs(r.a - 1.7) < 1e-11 and abs(r.b - 0.13) < 1e-11
    assert r.converged and r.successful_starts > 0
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = r.plot()
    np.testing.assert_allclose(ax.lines[0].get_xydata()[[0, -1]], points[[0, -1]], atol=1e-11)
    plt.close(fig)
