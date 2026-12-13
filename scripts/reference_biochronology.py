"""Finite oracles for Clark (1985), Shaw (1964), Alroy (1994), Kemple et al.
(1989) and GSC Open File 922. Enumerate paths and placements, without a DP.
"""

from itertools import combinations, combinations_with_replacement, permutations
import math
from statistics import NormalDist

from _reference3 import batch, case, close, exact, refusal, step


def interleavings(m, n):
    for left in combinations(range(m + n), m):
        a = b = 0
        path = []
        for i in range(m + n):
            if i in left:
                a += 1
                path.append("A" + str(a))
            else:
                b += 1
                path.append("B" + str(b))
        yield path


def slot_cases():
    a, b = [[1, 8], [6, 3], [3, 10]], [[6, 2], [0, 4], [9, 11]]
    points = {k + str(i + 1): v for k, row in zip("AB", [a, b]) for i, v in enumerate(row)}
    cond = [
        ("near_neighbors", lambda p: abs(p.index("A2") - p.index("B2")) <= 2),
        ("adjacent", lambda p: abs(p.index("A2") - p.index("B2")) == 1),
        ("a_before_b", lambda p: p.index("A2") < p.index("B2")),
        ("a_after_b", lambda p: p.index("A2") > p.index("B2")),
        ("a_b_a", lambda p: "A2B2A3" in "".join(p)),
        ("b_a_b", lambda p: "B2A2B3" in "".join(p)),
        ("start_a", lambda p: p[0] == "A1"),
        ("start_b", lambda p: p[0] == "B1"),
        ("end_a", lambda p: p[-1] == "A3"),
        ("end_b", lambda p: p[-1] == "B3"),
        ("no_b_between_a", lambda p: "A2A3" in "".join(p)),
        ("no_a_between_b", lambda p: "B2B3" in "".join(p)),
    ]
    for i, (key, legal) in enumerate(cond, 1):
        args = dict(type=key)
        if i <= 6 or i == 11:
            args["a"] = 2
        if i <= 6 or i == 12:
            args["b"] = 2
        choices = sorted(
            (sum(math.dist(points[u], points[v]) for u, v in zip(p, p[1:])), p) for p in interleavings(3, 3) if legal(p)
        )
        length, path = choices[0]
        assert length < choices[1][0]
        single = sum(math.dist(u, v) for group in [a, b] for u, v in zip(group, group[1:]))
        yield case(
            f"rule-{i}-{key}",
            [step("sequence_slotting", a=a, b=b, constraints=[args])],
            exact("out.order", path),
            close("out.cpl", length),
            close("out.delta", 2 * length / single - 1),
        )
    yield case(
        "linear",
        [step("sequence_slotting", a=[0, 2], b=[1, 3], metric="cityblock")],
        exact("out.order", ["A1", "B1", "A2", "B2"]),
        exact("out.delta", 0.5),
    )


def events(values, taxa):
    return step(
        "sections",
        "x",
        values=values,
        taxa=list(taxa),
        section_ids=list("ABCDEFGH"[: len(values)]),
        direction="bottom_up",
        layout="events",
    )


def event_truth(rows):
    """Search every possible order. At each well enumerate all weakly ascending assignments."""
    required = {(u, v) for u in (0, 2, 4) for v in (1, 3, 5) if any(row[u] <= row[v] for row in rows)}
    best = [math.inf] * 4
    for order in permutations(range(6)):
        if not all(order.index(u) < order.index(v) for u, v in required):
            continue
        extra = sum(order.index(i) < order.index(j) for i in (0, 2, 4) for j in (1, 3, 5)) - len(required)
        best[3] = min(best[3], extra)
        global_cost = [0] * 3
        for row in rows:
            levels = sorted(set(row))
            ranks = {v: sum(u < v for u in row) + 0.5 * row.count(v) for v in levels}
            lowest = [math.inf] * 3
            for assigned in combinations_with_replacement(levels, 6):
                if any((row[i] > u if i % 2 else row[i] < u) for i, u in zip(order, assigned)):
                    continue
                for k, scale in enumerate((levels.index, ranks.get, float)):
                    lowest[k] = min(lowest[k], sum(abs(scale(row[j]) - scale(v)) for j, v in zip(order, assigned)))
            global_cost = [a + b for a, b in zip(global_cost, lowest)]
        best[:3] = map(min, best[:3], global_cost)
    return best


def main():
    good = list(slot_cases())
    rows = [[0, 1, 5, 12, 8, 12], [4, 9, 0, 1, 5, 7], [0, 3, 2, 4, 8, 9]]
    small = events(rows, "uvw")
    truth = event_truth(rows)
    for penalty, value in zip(("level", "event", "interval"), truth):
        good.append(
            case(
                "placement-" + penalty,
                [small, step("conop", x="@x", steps=20, trials=25, seed=181, penalty=penalty)],
                exact("out.best_penalty", value),
            )
        )
    # Three isolated taxon lists force one virtual relationship per unordered pair.
    aeo = step(
        "sections",
        "x",
        values=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        section_ids=list("ABC"),
        taxa=list("xyz"),
        direction="bottom_up",
    )
    good.append(
        case(
            "aeo-independent",
            [aeo, step("appearance_event_ordination", x="@x")],
            exact("out.extra", 3),
            exact("out.optimal_first_orders", 6),
        )
    )
    good.append(case("aeo-overlap", [small, step("appearance_event_ordination", x="@x")], exact("out.extra", truth[3])))
    # 3 wins, one loss gives a direct distance of Phi^-1(3/4).
    wells = events([[0, 1, 4, 5]] * 3 + [[4, 5, 0, 1]], "ab")
    for which in ("fad", "lad"):
        good.append(
            case(
                which,
                [wells, step("rasc", x="@x", events=which)],
                exact("out.order", [which.upper() + " a", which.upper() + " b"]),
                close("out.scale", [0, NormalDist().inv_cdf(0.75)]),
            )
        )
    g = events([[0, 3], [10, 16]], "u")
    rank = step("rasc", "r", x="@x", cutoff=1.5)
    good.append(case("unanimous", [g, rank], exact("r.scale", [0, 1.5]), exact("r.scaling.fallback", [False, True])))
    for method in ("linear", "rma"):
        good.append(
            case(
                "straight-" + method,
                [g, rank, step("casc", fit="@r", method=method)],
                close("out.lines.slope", [2, 4]),
                close("out.lines.intercept", [0, 10]),
            )
        )
    for method in ("anchors", "linear", "rma"):
        opts = dict(anchors=[[0, 10], [3, 16]]) if method == "anchors" else {}
        good.append(
            case(
                "shaw-" + method,
                [g, step("graphic_correlation", x="@x", reference="A", section="B", method=method, **opts)],
                close("out.composite", [0, 3]),
                close("out.events.projected", [0, 3]),
            )
        )
    bad = [
        refusal("tie", [step("sequence_slotting", a=[1, 2], b=[1, 2])], "ambiguous_slotting"),
        refusal(
            "impossible",
            [step("sequence_slotting", a=[1, 3], b=[2, 4], constraints=[dict(type="start_a"), dict(type="start_b")])],
            "infeasible_constraints",
        ),
        refusal("unpaired", [events([[0, None]], "a"), step("conop", x="@x", seed=10)], "incomplete_range"),
        refusal("absent", [events([[None, None]], "a"), step("appearance_event_ordination", x="@x")], "absent_taxon"),
        refusal("sparse", [g, step("rasc", x="@x", well_threshold=3)], "insufficient_events"),
        refusal("need-ranks", [g, step("casc", fit="@x")], "invalid_ranking"),
        refusal(
            "reversal",
            [g, step("graphic_correlation", x="@x", reference="A", section="B", anchors=[[0, 1], [1, 0]])],
            "invalid_anchors",
        ),
    ]
    batch(
        __file__,
        "stratigraphy",
        "biochronology",
        good,
        bad,
        "All order-preserving interleavings, all 720 event permutations and all weakly increasing local "
        "placements. Normal quantile by stdlib NormalDist. Lines through known pairs of exact coordinates.",
    )


if __name__ == "__main__":
    main()
