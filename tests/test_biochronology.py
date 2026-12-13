"""Composite constraints and placement invariants independent of fit scores."""

from itertools import combinations, permutations, product
import math

import numpy as np
import pytest

import palaeokit as pk
from palaeokit._event_order import _losses, _place


@pytest.mark.parametrize("seed", range(12))
def test_slotting_all_interleavings_and_geological_rules(seed):
    rng = np.random.default_rng(seed)
    m, n = map(int, rng.integers(2, 6, size=2))
    metric = "cityblock" if seed % 2 else "euclidean"
    # Exact integer Manhattan distances deliberately generate ties.
    points = rng.integers(-8, 9, size=(m + n, 2)) if seed % 2 else rng.normal(size=(m + n, 2))
    a, b = points[:m], points[m:]
    data = {f"{label}{j}": row.tolist() for label, seq in zip("AB", (a, b)) for j, row in enumerate(seq, 1)}

    def length(order):
        def dist(x, y):
            return math.dist(x, y) if metric == "euclidean" else sum(abs(u - v) for u, v in zip(x, y))

        return sum(dist(data[x], data[y]) for x, y in zip(order, order[1:]))

    left, right = [f"A{j+1}" for j in range(m)], [f"B{j+1}" for j in range(n)]
    individual = length(left) + length(right)
    paths = []
    for slots in combinations(range(m + n), m):
        aa, bb = iter(left), iter(right)
        order = tuple(next(aa if j in slots else bb) for j in range(m + n))
        paths.append((length(order), order))
    i, j = int(rng.integers(1, m)), int(rng.integers(1, n))
    x, y, u, v = f"A{i}", f"B{j}", f"A{i+1}", f"B{j+1}"
    # Test completed paths by position and substring, independently of
    # the four DP states or their handling of pending neighbours.
    menu = [
        (dict(type="near_neighbors", a=i, b=j), lambda p: abs(p.index(x) - p.index(y)) <= 2),
        (dict(type="adjacent", a=i, b=j), lambda p: abs(p.index(x) - p.index(y)) == 1),
        (dict(type="a_before_b", a=i, b=j), lambda p: p.index(x) < p.index(y)),
        (dict(type="a_after_b", a=i, b=j), lambda p: p.index(x) > p.index(y)),
        (dict(type="a_b_a", a=i, b=j), lambda p: x + y + u in "".join(p)),
        (dict(type="b_a_b", a=i, b=j), lambda p: y + x + v in "".join(p)),
        (dict(type="start_a"), lambda p: p[0] == "A1"),
        (dict(type="start_b"), lambda p: p[0] == "B1"),
        (dict(type="end_a"), lambda p: p[-1] == left[-1]),
        (dict(type="end_b"), lambda p: p[-1] == right[-1]),
        (dict(type="no_b_between_a", a=i), lambda p: x + u in "".join(p)),
        (dict(type="no_a_between_b", b=j), lambda p: y + v in "".join(p)),
    ]
    subsets = [[], *[[rule] for rule in menu], menu[6:8], [menu[0], menu[9], menu[11]]]
    for rules in subsets:
        valid = sorted((cost, p) for cost, p in paths if all(ok(p) for _, ok in rules))
        options = dict(metric=metric, constraints=[rule for rule, _ in rules])
        if not valid or (len(valid) > 1 and valid[0][0] == valid[1][0]):
            with pytest.raises(pk.PalaeoError) as exc:
                pk.sequence_slotting(a, b, **options)
            assert exc.value.code == ("ambiguous_slotting" if valid else "infeasible_constraints")
        else:
            result = pk.sequence_slotting(a, b, **options)
            expected, path = valid[0]
            assert result.order == path
            assert result.cpl == pytest.approx(expected, rel=1e-13)
            assert result.delta == pytest.approx(2 * expected / individual - 1, abs=1e-13, rel=0)


@pytest.mark.parametrize("penalty", ["level", "event", "interval"])
def test_conop_all_local_orders_outward_only(penalty, tmp_path):
    x = pk.sections(
        [[0, 1, 3, 5], [2, 5, 0, 1], [0, 3, None, None]],
        list("ABC"),
        ["a", "b"],
        direction="bottom_up",
        layout="events",
    )
    fit = pk.conop(x, penalty=penalty, seed=8, steps=12, trials=30)
    assert fit.best_penalty == np.nansum(fit.extensions.values)
    assert fit.best_penalty == fit.history["best"][-1] <= fit.current_penalty
    assert np.all(np.diff(fit.history["temperature"]) < 0)
    assert np.all(np.diff(fit.history["best"]) <= 0)
    assert (fit.ranges["first"] < fit.ranges["last"]).all()
    for s in x.sections:
        heights = fit.placements[s]
        assert (np.diff(heights[np.isfinite(heights)]) >= 0).all()
        for name, before, after in zip(fit.order, fit.observed[s], heights):
            if np.isfinite(before):
                assert after <= before if name.startswith("FAD") else after >= before
            else:
                assert np.isnan(after)
    assert pk.replay(fit.save(tmp_path / "conop")).ok


def test_cost_of_every_legal_order_in_a_conflicting_well():
    # Both ranges must be stretched outward if either first crosses
    # a subsequent first or either last crosses a previous last.
    row = [0.0, 3.0, 1.0, 8.0]
    loss = _losses(np.asarray([row]), "interval")
    for order in permutations(range(4)):
        if sorted(order[:2]) != [0, 2]:
            continue
        possible = []
        for target in product(row, repeat=4):
            if list(target) == sorted(target) and all(
                y <= row[j] if j % 2 == 0 else y >= row[j] for j, y in zip(order, target)
            ):
                possible.append(sum(abs(row[j] - y) for j, y in zip(order, target)))
        assert _place(loss, np.array(order)) == min(possible)


def test_appearance_ordination_recovers_chain_and_reports_larger_alternative():
    for n in [4, 17]:
        x = pk.sections(np.eye(n), ["single"] * n, [str(i) for i in range(n)], direction="bottom_up")
        a = pk.appearance_event_ordination(x)
        assert a.exact == (n == 4) and a.converged and a.extra == 0
        assert a.ranges["first"].tolist() == list(range(1, 2 * n, 2))


def test_hay_cycle_and_threshold_disconnect():
    rows = [[0, None, 1, None, 2, None], [2, None, 0, None, 1, None], [1, None, 2, None, 0, None]]
    x = pk.sections(rows, list("123"), list("abc"), direction="top_down", layout="events")
    fit = pk.rasc(x)
    assert len(fit.removed) == 1
    assert fit.permutations
    assert np.all(np.diff(fit.scale) >= 0)
    with pytest.raises(pk.PalaeoError) as exc:
        pk.rasc(x, scaling_threshold=4)
    assert exc.value.code == "disconnected_events"


def test_anchors_extend_ranges_and_flag_extrapolation():
    x = pk.sections([[2, 5, 4, 6], [0, 4, 6, 12]], ["X", "Y"], ["u", "v"], direction="bottom_up", layout="events")
    loc = pk.graphic_correlation(x, "X", "Y", anchors=[[1, 2], [3, 4], [5, 8]])
    # The first segment is y = x + 1. Thus local 0 maps to reference -1.
    assert loc.composite == (-1.0, 5.0, 4.0, 7.0)
    assert loc.events["extrapolated"].tolist() == [True, False, False, True]


def test_geological_constraints_are_composable_and_check_input_labels():
    a, b = pk.measurements([[0], [3], [4]]), pk.measurements([[1], [2], [5]])
    path = pk.sequence_slotting(
        a,
        b,
        constraints=[{"type": "near_neighbors", "a": 1, "b": 2}, {"type": "end_b"}, {"type": "no_a_between_b", "b": 1}],
    )
    assert path.order == ("A1", "B1", "B2", "A2", "A3", "B3")
    assert path.delta == 0.25
    with pytest.raises(pk.PalaeoError) as invalid:
        pk.sequence_slotting(a, b, constraints=[{"type": "a_b_a", "a": 3, "b": 1}])
    assert invalid.value.code == "invalid_constraint"


@pytest.mark.parametrize("view", ["ranges", "correlation"])
def test_composite_plots(view):
    plt = pytest.importorskip("matplotlib.pyplot")
    x = pk.sections([[0, 1]], ["A"], ["a"], direction="top_down", layout="events")
    fig, ax = pk.conop(x, steps=1, trials=1, seed=5).plot(view=view)
    assert ax.lines
    plt.close(fig)


def test_gordon_clark_thompson_s21_p357_and_adjacency_p358():
    # Their five-object path visits the printed prefix cells. Use new
    # coordinates spaced by one along that path so it is uniquely shortest.
    result = pk.sequence_slotting([0, 3], [1, 2, 4])
    a = b = 0
    cells = [(a, b)]
    for item in result.order:
        a += item.startswith("A")
        b += item.startswith("B")
        cells.append((a, b))
    assert cells == [(0, 0), (1, 0), (1, 1), (1, 2), (2, 2), (2, 3)]
    assert result.cpl == 4
    # Section 2.2 reduces an interior adjacency to four precedence
    # relations. Compare them on an example where the constraint binds.
    x, y = [0, 1, 2, 8], [3, 4, 5, 7]
    a = pk.sequence_slotting(x, y, constraints=[{"type": "adjacent", "a": 2, "b": 3}])
    b = pk.sequence_slotting(
        x,
        y,
        constraints=[
            {"type": "a_before_b", "a": 1, "b": 3},
            {"type": "a_before_b", "a": 2, "b": 4},
            {"type": "a_after_b", "a": 2, "b": 2},
            {"type": "a_after_b", "a": 3, "b": 3},
        ],
    )
    assert a.cpl == b.cpl > pk.sequence_slotting(x, y).cpl
    assert a.order == b.order
