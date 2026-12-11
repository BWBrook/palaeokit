import pickle

import numpy as np
import pytest

import palaeokit as pk


TETRAHEDRON = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)


def test_planar_hash_and_interpretation_survive_dimension_extension():
    flat = [[0, 0, 1, 0, 0, 1]]
    shape = pk.landmarks(flat)
    assert shape.dimensions == 2
    assert shape.attrs == {}
    assert shape.hash == "563cc2b874cb02cdd0427f6fd6d535dc4641eeea9c7bca68726e6ad610874758"
    assert pk.landmarks(flat, dimensions=2).hash == shape.hash
    assert pk.landmarks(TETRAHEDRON.reshape(1, 12)).shape == (1, 6, 2)


def test_xyz_tensor_flat_pickle_subset_and_replay(tmp_path):
    tensor = np.stack([TETRAHEDRON, 3 * TETRAHEDRON + [7, -3, 12]])
    ids = dict(specimens=["a", "b"], landmark_names=list("WXYZ"))
    shape = pk.landmarks(tensor, **ids)
    assert shape.hash == pk.landmarks(tensor.reshape(2, 12), dimensions=3, **ids).hash
    assert shape.attrs == {"dimensions": 3} and shape.dimensions == 3
    assert shape.to_table().names == tuple(f"{axis}_{name}" for name in "WXYZ" for axis in "xyz")
    np.testing.assert_array_equal(shape.to_table().values, tensor.reshape(2, 12))
    np.testing.assert_allclose(shape.centroid_sizes["centroid_size"], [1.5, 4.5], rtol=0, atol=1e-14)
    distances = shape.inter_landmark_distances()
    assert list(zip(distances["landmark_a"][:6], distances["landmark_b"][:6])) == [
        ("W", "X"), ("W", "Y"), ("W", "Z"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]
    expected = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    np.testing.assert_allclose(distances["distance"], np.r_[expected, 3 * expected], atol=1e-14, rtol=0)
    duplicate = pickle.loads(pickle.dumps(shape))
    assert duplicate.hash == shape.hash and duplicate.dimensions == 3
    with pytest.raises(ValueError):
        duplicate.values[0, 0, 0] = -10
    subset = shape.select(["b"], reason="check xyz ordering")
    assert subset.dimensions == 3
    np.testing.assert_array_equal(subset.values, tensor[1:])
    with pk.capture(tmp_path):
        result = pk.procrustes(duplicate)
    assert result.coordinates.names == shape.coordinate_names
    assert result.tangent.names == shape.coordinate_names
    np.testing.assert_allclose(result.distances["procrustes_distance"], 0, atol=2e-15, rtol=0)
    assert pk.replay(tmp_path).ok


@pytest.mark.parametrize("coords,dimension", [
    (TETRAHEDRON[None], 2), (TETRAHEDRON[None], 3.0), ([[0] * 11], 3),
    (np.zeros((1, 3, 4)), None), (TETRAHEDRON[None], True),
])
def test_invalid_landmark_dimensions(coords, dimension):
    with pytest.raises(pk.PalaeoError) as exc:
        pk.landmarks(coords, dimensions=dimension)
    assert exc.value.code == "invalid_landmarks"


def test_spatial_landmarks_must_span_three_dimensions_per_specimen():
    tilted_plane = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 2], [1, 1, 3]])
    line = np.outer([0, 1, 2, 3], [1, 2, 3])
    for shape, code in [(tilted_plane, "coplanar_configuration"), (line, "collinear_configuration")]:
        with pytest.raises(pk.PalaeoError) as exc:
            pk.landmarks([TETRAHEDRON, shape], specimens=["volume", "degenerate"])
        assert (exc.value.code, exc.value.details["specimen"]) == (code, "degenerate")
    with pytest.raises(pk.PalaeoError) as exc:
        pk.landmarks(TETRAHEDRON[None, :3])
    assert exc.value.code == "too_few_landmarks"


def test_procrustes_plots_xyz_consensus():
    plt = pytest.importorskip("matplotlib.pyplot")
    result = pk.procrustes([TETRAHEDRON, 2 * TETRAHEDRON + 1])
    figure, ax = result.plot()
    try:
        assert ax.name == "3d" and ax.get_zlabel() == "z" and len(ax.texts) == 4
        figure.canvas.draw()
    finally:
        plt.close(figure)
