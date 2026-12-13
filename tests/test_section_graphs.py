"""Cross-check graph traversal and the geology of the fossil section conversions."""

from itertools import combinations

import pytest

import palaeokit as pk
from palaeokit._associations import _cliques, _cycles


def test_every_four_vertex_coexistence_graph_and_every_three_vertex_scc():
    vertices = range(4)
    edges = list(combinations(vertices, 2))
    arcs = [(i, j) for i in range(3) for j in range(3) if i != j]
    for mask in range(64):
        chosen = {pair for i, pair in enumerate(edges) if mask & 1 << i}
        all_sets = [
            frozenset(v) for n in range(1, 5) for v in combinations(vertices, n) if set(combinations(v, 2)) <= chosen
        ]
        assert set(_cliques(vertices, chosen)) == {a for a in all_sets if not any(a < b for b in all_sets)}
        graph = {i: set() for i in range(3)}
        for k, (i, j) in enumerate(arcs):
            if mask & 1 << k:
                graph[i].add(j)
        actual = _cycles(graph)
        reach = {i: targets | set().union(*(graph[v] for v in targets)) for i, targets in graph.items()}
        mutual = {tuple(j for j in graph if j == i or (j in reach[i] and i in reach[j])) for i in graph}
        assert actual == sorted(group for group in mutual if len(group) > 1)


def test_opposite_sections_support_virtual_overlap_and_preserve_ambiguity():
    s = pk.sections([[1, 0], [0, 1], [0, 1], [1, 0]], ["A", "A", "B", "B"], ["y", "x"], direction="top_down")
    fit = pk.unitary_associations(s)
    assert fit.observed == () and fit.virtual == (("x", "y"),)
    assert fit.uas == (("x", "y"),)
    s = pk.sections([[1, 1, 0], [0, 1, 0], [0, 1, 1]], ["A"] * 3, ["x", "y", "z"], direction="bottom_up")
    fit = pk.unitary_associations(s)
    assert fit.correlation.row("h2") == {"section": "A", "height": 1.0, "first": 1, "last": 2}
    assert fit.reproducibility["A"].tolist() == [2, 2]
    assert fit.residual_horizons == ("h1", "h3")
    old = pk.limits()
    try:
        pk.limits(cliques=1)
        with pytest.raises(pk.PalaeoError) as refusal:
            pk.unitary_associations(s)
        assert refusal.value.code == "resource_limit"
    finally:
        pk.limits(**old)


def test_modern_past_and_companions_replay_without_neighbour_directory(tmp_path):
    s = pk.read_sections(
        ":\t\t\t-\n\t\t\ta\nBlack\tDot\tX-2\t1\nRed\tDot\tY-2\t0\nBlack\tDot\tZ-3\t1", direction="top_down"
    )
    assert s.sections == ("X", "Y", "Z")
    log, dep, dic = [tmp_path / ("rock." + ext) for ext in ("dat", "dep", "dic")]
    for path, data in zip((log, dep, dic), ("well 1-2", "well 0", "FAD a\nLAD a")):
        path.write_text(data)
    options = dict(direction="bottom_up", format="rasc")
    with pytest.raises(pk.PalaeoError) as refusal:
        pk.read_sections(log, **options)
    assert refusal.value.code == "missing_companion"
    out = pk.read_sections(log, dictionary=dic, depths=dep, **options)
    assert out.values == ((0.0, 0.0),) and len(out.record.inputs) == 3
    bundle = out.save(tmp_path / "pack")
    for path in (log, dic, dep):
        path.unlink()
    assert pk.replay(bundle).ok


@pytest.mark.parametrize("view", ["ranges", "correlation"])
def test_associations_plot(view):
    plt = pytest.importorskip("matplotlib.pyplot")
    s = pk.sections([[1, 0], [0, 1]], ["A"] * 2, ["a", "b"], direction="top_down")
    fig, ax = pk.unitary_associations(s).plot(view=view)
    assert ax.get_ylabel() == "Unitary association"
    plt.close(fig)
