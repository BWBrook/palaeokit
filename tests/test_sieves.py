"""Texture boundaries, explicit tails, mixed column input and plotting."""

import numpy as np
import pytest

import palaeokit as pk


def test_all_fifteen_texture_regions():
    examples = [(82, 0.5, "gravel")]
    for g, prefix in ((0, ""), (1, "slightly gravelly ")):
        for f, name in zip((0.02, 0.2, 0.6, 0.96), ("mud", "sandy mud", "muddy sand", "sand")):
            examples.append((g, f, prefix + name))
    for g, names in (
        (10, ("gravelly mud", "gravelly muddy sand", "gravelly sand")),
        (42, ("muddy gravel", "muddy sandy gravel", "sandy gravel")),
    ):
        examples.extend((g, f, name) for f, name in zip((0.2, 0.6, 0.98), names))
    weights = np.array([[g, (100 - g) * f, (100 - g) * (1 - f)] for g, f, _ in examples]).T
    z = pk.grain_size([-2, -1, 4, 5], weights, unit="phi")
    assert z.fractions["texture"].tolist() == [name for _, _, name in examples]
    np.testing.assert_allclose(z.fractions["gravel"], weights[0], atol=1e-13, rtol=1e-13)


def test_pan_convention_interval_mass_and_nonuniform_micrometres():
    # PAST 5.4 p. 300 example. Choose exactly ten phi at the pan.
    sieves = [0, 0.020, 0.063, 0.125, 0.25, 0.5, 1, 2, 4]
    w = [[4.0, 5.2], [7.1, 5.3], [9.3, 7.1], [9.4, 8.0], [11.3, 9.1], [8.1, 4.3], [4.2, 2], [2.1, 1.5], [0, 0]]
    z = pk.grain_size(sieves, w, pan=2**-10, samples=["A", "B"])
    assert z.phi[-1] == 10 and z.fractions.index == ("A", "B")
    np.testing.assert_allclose(z.fractions["gravel"], 100 * np.array(w[-2]) / np.sum(w, axis=0))
    z2 = pk.grain_size(sieves[:-1], w[:-1], pan=2**-10, upper=4)
    z3 = pk.grain_size(z.phi, np.array(w[-2::-1]), unit="phi")
    for other in (z2, z3):
        np.testing.assert_allclose(other.folk_ward_phi.values, z.folk_ward_phi.values, rtol=1e-13)
        np.testing.assert_allclose(other.folk_ward_um["skewness"], -z.folk_ward_phi["skewness"])
        np.testing.assert_allclose(other.percentiles_um["p50"], 1000 * 2 ** (-z.percentiles_phi["p50"]))
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = z.plot(unit="um")
    assert len(ax.lines) == 2 and ax.get_xlim()[0] > ax.get_xlim()[1]
    plt.close(fig)


def test_crossing_cutpoints_zero_bins_and_single_bin_caveat():
    z = pk.grain_size([-2, 6], [7], unit="phi")
    assert z.fractions["gravel"][0] == 12.5 and z.fractions["sand"][0] == 62.5
    assert z.moments_phi["skewness"][0] is None and z.diagnostics[0].code == "single_bin"
    assert pk.grain_size([1, 2, 3, 4], [1, 0, 1], unit="phi").percentiles_phi["p50"][0] == 2
    with pytest.raises(pk.PalaeoError) as err:
        pk.grain_size([0, 0.25, 0.125], [1, 1], pan=0.5)
    assert err.value.code == "invalid_sieves"


def test_explicit_phi_tails_in_either_order():
    full = pk.grain_size([-2, 0, 2, 4, 6], [10, 20, 30, 40], unit="phi")
    for edges, masses in [([None, 0, 2, 4, None], [10, 20, 30, 40]), ([None, 4, 2, 0, None], [40, 30, 20, 10])]:
        with pytest.raises(pk.PalaeoError) as refusal:
            pk.grain_size(edges, masses, unit="phi")
        assert refusal.value.code == "open_sieve_tail"
        fit = pk.grain_size(edges, masses, unit="phi", pan=6, upper=-2)
        np.testing.assert_array_equal(fit.folk_ward_phi.values, full.folk_ward_phi.values)
        np.testing.assert_array_equal(fit.moments_phi.values, full.moments_phi.values)
    assert pk.grain_size([1, None], [1], unit="phi", pan=5).phi.tolist() == [1.0, 5.0]
