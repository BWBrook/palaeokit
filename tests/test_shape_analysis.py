from pathlib import Path

import numpy as np
import pytest

import palaeokit as pk


@pytest.mark.filterwarnings("error::scipy.linalg.LinAlgWarning")
def test_tps_energy_and_coordinate_map_at_large_offsets():
    source = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    target = source.copy()
    target[2, 1] += 1
    points = np.vstack([source, [.25, .75]])
    shift = np.array([1e7, -1e7])
    base = pk.tps(source, target, points=points)
    translated = pk.tps(source + shift, target + shift, points=points + shift)
    assert translated.bending_energy == pytest.approx(1 / (8 * np.log(2)), rel=1e-12)
    assert translated.bending_energy == pytest.approx(base.bending_energy, rel=1e-12)
    np.testing.assert_allclose(translated.affine[0], base.affine[0] + shift - shift @ base.affine[1:], atol=4e-9, rtol=0)
    np.testing.assert_allclose(translated.affine[1:], base.affine[1:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(translated.evaluated - shift, base.evaluated, atol=2e-9, rtol=0)
    np.testing.assert_allclose(translated.warped_grid - shift, base.warped_grid, atol=4e-9, rtol=0)
    np.testing.assert_allclose(translated.jacobian, base.jacobian, atol=1e-12, rtol=0)


def test_tps_source_bytes_survive_removing_path(tmp_path):
    path = tmp_path / "shapes.tps"
    fixture = Path(__file__).parent / "fixtures/shape/calibrated.tps"
    path.write_bytes(fixture.read_bytes())
    with pk.capture(tmp_path / "bundle"):
        shell = pk.read_tps(path, kind="outlines")
    path.unlink()
    assert shell.samples == ("shell-A",) and shell.metadata["image"] == ("shell.png",)
    assert pk.replay(tmp_path / "bundle").ok


def test_tps_multiple_outlines_and_open_curves():
    outlines = b"OUTLINES=2\nPOINTS=3\n0 0\n1 0\n1 1\nPOINTS=3\n2 0\n3 0\n3 1\nID=a"
    assert pk.read_tps(outlines, kind="outlines").samples == ("a:1", "a:2")
    with pytest.raises(pk.PalaeoError) as exc:
        pk.read_tps(outlines.replace(b"OUTLINES", b"CURVES"), kind="outlines")
    assert exc.value.code == "invalid_tps"


def test_seeded_spread_and_directional_results_replay(tmp_path):
    with pk.capture(tmp_path):
        risk = pk.disparity([[0,0],[1,0],[0,1],[1,1]], rarefy_to=2, draws=3, bootstrap=7, seed=44)
        angles = pk.circular_summary([350, 5, 20, 25, 12, 18], kde_kappa=2, bins=4, bootstrap=19, seed=42)
        lengths = pk.multivariate_allometry([[1,2],[2,3.9],[3,6.4],[5,9]], bootstrap=11, seed=41)
        cla = pk.cla([[0,0],[2,0],[0,2],[1,1]], bins=4, simulations=7, seed=43)
        quadrats = pk.quadrat_dispersion([3,0,1,2], simulations=11, seed=29)
    assert pk.replay(tmp_path).ok
    assert risk.rarefied is not None and lengths.successful > 0
    np.testing.assert_allclose(angles.kde["density"].sum() * 2, 1, atol=3e-14, rtol=0)
    assert all(0 <= v < 360 for v in angles.bootstrap_ci)
    assert 1/12 <= quadrats.p_mc <= 1 and 0 < cla.p_value <= 1


def test_full_gpa_preserves_3d_chirality_unless_reflection_requested():
    tetra = np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,3]])
    shapes = [tetra, tetra * [-1,1,1]]
    mirrored = pk.procrustes(shapes, reflection=True, scaling="full")
    proper = pk.procrustes(shapes, reflection=False, scaling="full")
    np.testing.assert_allclose(mirrored.distances["procrustes_distance"], 0, atol=2e-15)
    assert np.all(proper.distances["procrustes_distance"] > 0.1)


def test_plot_data_and_dispatch():
    plt = pytest.importorskip("matplotlib.pyplot")
    xy = [[0,0],[2,0],[0,1],[1,1],[1,2]]
    samples = [xy, np.array(xy)*1.2, np.array(xy)*1.6]
    values = [0,1,4,2,3]
    plots = [pk.bookstein(samples), pk.read_tps(Path(__file__).parent/"fixtures/shape/tetrahedron.tps"),
             pk.remove_size([[1,2],[2,3],[4,6]]), pk.multivariate_allometry([[1,2],[2,3],[4,6]]),
             pk.tps(xy, np.array(xy)+1, grid_size=3), pk.shape_regression(samples, [0,1,3], align=False),
             pk.disparity(xy), pk.mardia_watson_wheeler([4,10,30,40,50,60], ["a"]*3+["b"]*3),
             pk.circular_correlation([0,20,30],[30,50,60]), pk.spherical_summary([0,90,28],[0,0,40],grid_size=5),
             pk.quadrat_dispersion([3,0,1]), pk.moran_correlogram(xy, values, bins=[0,1.5,4]),
             pk.cla(xy, simulations=3, seed=10)]
    for result in plots:
        fig, _ = result.plot()
        plt.close(fig)
