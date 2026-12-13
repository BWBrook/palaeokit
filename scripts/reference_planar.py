"""Closed-form examples for Haines & Crampton (2000), MacLeod (1999),
Bookstein (1997), Raup (1966) and Rohlf's NTSYSpc 2.2 data format.
"""

from math import cos, exp, pi, sin
from _reference3 import batch, case, close, exact, refusal, step


def nts():
    good = []
    for kind, source, values in [
        ("auto", "1 2E 2L 0\nx y\n1 2 a\n3 4 b", [[1, 2], [3, 4]]),
        ("measurements", "1 2B 2L 0\nx y\na 1 2\nb 3 4", [[1, 2], [3, 4]]),
        ("distance", "2 2L 2 0\na b\n0\n5 0", [[0, 5], [5, 0]]),
        (
            "landmarks",
            "1 2L 6 0 Dim=2\na b\n0 0 1 0 0 1\n1 1 2 1 1 2",
            [[[0, 0], [1, 0], [0, 1]], [[1, 1], [2, 1], [1, 2]]],
        ),
    ]:
        good.append(
            case(
                kind,
                [step("read_nts", source=source, kind=kind)],
                exact("out.samples", ["a", "b"]),
                exact("out.values", values),
            )
        )
    bad = [
        refusal("tree", [step("read_nts", source="5 3 3 0\n1")], "unsupported_nts"),
        refusal("second", [step("read_nts", source="1 1 1 0\n2\n1 1 1 0\n3")], "invalid_nts"),
    ]
    batch(
        __file__,
        "data",
        "nts_matrix",
        good,
        bad,
        "Manual interpretation of B, E and L labels, interleaving and lower triangle.",
    )


def curves():
    text = "LM=3\n0 0\n2 0\n1 2\nCURVES=1\nPOINTS=3\n0 1\n1 1.5\n2 1\nID=A\nSCALE=2\n"
    raw = [[0, 0], [2, 0], [1, 2], [0, 1], [1, 1.5], [2, 1]]
    good = []
    for apply in (False, True):
        values = [[2*x, 2*y] for x, y in raw] if apply else raw
        good.append(case("curve-points-" + str(apply),
                         [step("read_tps", source=text, apply_scale=apply, include_curves=True)],
                         exact("out.values", [values]), exact("out.attrs.curves", [[3, 4, 5]])))
    bad = [refusal("outline-curves", [step("read_tps", source=text, kind="outlines", include_curves=True)],
                   "invalid_option")]
    batch(__file__, "data", "tps_curves", good, bad,
          "Append three raw planar points after landmark 2. The declared scale doubles every coordinate.")


def shape():
    t = [2 * pi * i / 16 for i in range(16)]
    circle = [[2 * cos(v), 2 * sin(v)] for v in t]
    radial = [[(1 + 0.25 * cos(2 * v) + 0.1 * sin(3 * v)) * f(v) for f in (cos, sin)] for v in t]
    square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    rect = [[0, 0], [2, 0], [2, 1], [0, 1]]
    good = [
        case(
            "unit-turn",
            [step("hangle", x=[circle], harmonics=7)],
            close("out.perimeter", [4 * pi]),
            close("out.a", [[0] * 6]),
            close("out.b", [[0] * 6]),
        ),
        case(
            "star",
            [step("polar_fourier", x=[radial], center=[0, 0], harmonics=4, points=16)],
            close("out.mean_radius", [1]),
            close("out.cosine", [[0, 0.25, 0, 0]]),
            close("out.sine", [[0, 0, 0.1, 0]]),
        ),
        case(
            "two-rectangles",
            [step("eigenshapes", x=[square, rect], points=12)],
            close("out.eigenvalues", [pi * pi / 4]),
            close("out.explained", [1]),
            exact("out.rank", 1),
        ),
    ]
    for log in (True, False):
        model = "logarithmic" if log else "archimedes"
        angles = [i * pi / 8 for i in range(39)]
        r = [3 * exp(0.07 * v) if log else 3 + 0.07 * v for v in angles]
        pts = [[5 + a * cos(v), -2 - a * sin(v)] for a, v in zip(r, angles)]
        extra = close("out.whorl_expansion", exp(0.14 * pi)) if log else close("out.radial_increment", 0.14 * pi)
        good.append(
            case(
                model,
                [step("fit_spiral", x=pts, model=model)],
                close("out.a", 3),
                close("out.b", 0.07),
                close("out.center", [5, -2]),
                exact("out.handedness", "clockwise"),
                close("out.rss", 0),
                extra,
            )
        )
    target = [[0, 0], [1, 0], [2, 0], [2, 2], [0, 2]]
    x = [[0, 0], [0.6, 0], *target[2:]]
    for method in ("procrustes", "bending"):
        for closed in (True, False):
            curve = list(range(5)) if closed else [0, 1, 2]
            good.append(
                case(
                    method + "-" + str(closed),
                    [
                        step(
                            "slide_semilandmarks",
                            x=[x],
                            curves=curve,
                            closed=closed,
                            method=method,
                            fixed=[0, 2, 3, 4],
                            reference=target,
                            tolerance=1e-12,
                        )
                    ],
                    exact("out.attrs.sliding.converged", True),
                    close("out.values", [target], 1e-10, "Iterating to 1e-12 in unit centroid coordinates"),
                )
            )
    u = [[0, 0], [4, 0], [4, 4], [3, 4], [3, 1], [1, 1], [1, 4], [0, 4]]
    bad = [
        refusal("invisible", [step("polar_fourier", x=[u])], "non_star_shaped"),
        refusal("no-phase", [step("hangle", x=[circle], starting_harmonic=2)], "undefined_phase"),
        refusal("one", [step("eigenshapes", x=[rect])], "insufficient_specimens"),
        refusal(
            "crossing",
            [step("slide_semilandmarks", x=[[[0, 0], [2, 2], [2, 0], [0, 2]]], curves=[0, 1, 2, 3], reference=square)],
            "curve_crossing",
        ),
        refusal(
            "no-anchor",
            [step("slide_semilandmarks", x=[square, rect], curves=[0, 1, 2, 3], closed=True)],
            "missing_anchor",
        ),
        refusal("angle", [step("fit_spiral", x=[[1, 0], [0, 1], [2, 0]], center=[0, 0])], "invalid_trace"),
    ]
    batch(
        __file__,
        "morphometrics",
        "planar_modes",
        good,
        bad,
        "A circle has exact circular spline arcs. Radial harmonics sampled on vertices are orthogonal. "
        "At 12 samples the two rectangles' incoming tangents differ by pi/2 twice, giving one eigenvalue "
        "of squared profile separation divided by two. Spirals are noiseless. One straight slider has the "
        "unique zero-distance and zero-bending solution given four fixed anchors.",
    )


if __name__ == "__main__":
    nts()
    curves()
    shape()
