"""Finite examples for Foster (1996), Walsh (1923), Lutz (1985), Prahl
(1999), Hammer (2007) and the PAST 5.4 time-series chapter. Standard library only.
"""

import math
from itertools import permutations
from statistics import correlation

from _reference3 import batch, case, close, emit, exact, refusal, step


def walsh(y):
    # Construct the whole Sylvester matrix recursively and sort patterns
    # by directly counting sign flips. Independent of any bit permutation.
    rows = [[1]]
    while len(rows) < len(y):
        rows = [r + [s * v for v in r] for s in (1, -1) for r in rows]
    rows.sort(key=lambda row: sum(v != w for v, w in zip(row, row[1:])))
    return [sum((2 * v - 1) * w for v, w in zip(y, row)) / len(rows) for row in rows]


def main():
    good = []
    for i, x in enumerate(([1, 0, 1, 0, 0], [2, 1, 3, 4, 5, 6, 3, 2, 0], [0, 0, 1, 1, 0, 0, 1, 1])):
        coef = walsh(x)
        power = [coef[0] ** 2] + [sum(v * v for v in coef[j : j + 2]) for j in range(1, len(coef), 2)]
        good.append(
            case(
                "sylvester-" + str(i),
                [step("walsh_spectrum", x=x)],
                exact("out.coefficients", coef),
                exact("out.power", power),
            )
        )
    x = [3, 2, 1, 2] * 4
    good.append(
        case(
            "local-projection",
            [step("wwz", x=x, frequencies=[0.25], centers=[1, 8, 16])],
            close("out.amplitude", [[1] * 3]),
            close("out.intercept", [[2] * 3]),
            close("out.cosine", [[1, 0, 0]]),
            close("out.sine", [[0, 1, 1]]),
        )
    )
    # Sum of a period-four cosine and period-eight sine on two full cycles.
    y = [v + 3 * math.sin(math.pi * i / 4) for i, v in enumerate(x)]
    good += [
        case(
            "sine-and-cosine",
            [step("sinusoidal_regression", x=y, periods=[4, 8])],
            close("out.harmonics.cosine", [1, 0]),
            close("out.harmonics.sine", [0, 3]),
            close("out.intercept", 2),
            close("out.rss", 0),
        ),
        case(
            "orthogonal-dictionary",
            [step("matching_pursuit", x=y, frequencies=[1 / 8, 1 / 4, 3 / 8], terms=2)],
            close("out.harmonics.amplitude", [3, 1]),
            close("out.harmonics.period", [8, 4]),
            close("out.rss_path", [8, 0]),
        ),
        case(
            "event-mean",
            [step("laplace_trend", x=[2, 8, 1, 3], window=[0, 8])],
            close("out.statistic", -math.sqrt(3) / 4),
            close("out.p_value", math.erfc(math.sqrt(3 / 32))),
        ),
        case("exp-deficit", [step("prahl_test", x=[0, 0.5, 1, 3, 4])], close("out.m", 0.25), close("out.mean_wait", 1)),
        case(
            "quarter-turn",
            [step("event_spectrum", x=[1, 5, 9, 13, 17], periods=[2, 4, 8])],
            close("out.magnitude", [1, 1, 0.2]),
            close("out.phase", [1, 1, 1]),
        ),
    ]
    colors = list("ABACAB")
    valid = [s for s in set(permutations(colors)) if all(i != j for i, j in zip(s, s[1:]))]
    fractions = []
    null = []
    tails = []
    for lag in (1, 2, 3):

        def count(row, lag=lag):
            return sum(i == j for i, j in zip(row, row[lag:]))

        fractions.append(count(colors) / (len(colors) - lag))
        tails.append(sum(count(v) >= count(colors) for v in valid) / len(valid))
        null.append(sum(count(v) for v in valid) / len(valid) / (len(colors) - lag))
    good.append(
        case(
            "transition-orders",
            [step("autoassociation", x=colors, no_repeats=True)],
            exact("out.permutations", len(valid)),
            close("out.lags.expected", null),
            close("out.lags.p_value", tails),
        )
    )
    good.append(
        case(
            "matches",
            [step("autoassociation", x=colors)],
            close("out.lags.association", fractions),
            close("out.random_baseline", 4 / 15),
        )
    )
    for metric in ("inner_product", "cosine", "euclidean", "bray_curtis", "distance"):
        x = [[1, 0], [0, 1]] * 4
        if metric == "distance":
            x = [[int(i != j) for i in x] for j in x]
        high, low = (0, -math.sqrt(2)) if metric == "euclidean" else ((0, -1) if metric == "distance" else (1, 0))
        gaps = [j - i for i in range(8) for j in range(i + 1, 8)]
        association = [correlation([g % 2 == 0 for g in gaps], [g == k for g in gaps]) for k in range(1, 8)]
        good.append(
            case(
                "alternating-" + metric,
                [step("mantel_correlogram", x=x, metric=metric)],
                close("out.correlogram.similarity", [high, low] * 4),
                close("out.mantel_r", association),
                close("out.periodogram.power", [0, 0, 0, 4 * (high - low)]),
            )
        )
    bad = [
        refusal("continuous", [step("walsh_spectrum", x=[0, 1, 0.5, 1])], "not_ordinal"),
        refusal("empty-windows", [step("wwz", x=y, frequencies=[1], centers=[1000])], "no_support"),
        refusal("nyquist", [step("sinusoidal_regression", x=y, periods=[2])], "aliased_periods"),
        refusal("aliased", [step("matching_pursuit", x=y, frequencies=[1])], "aliased_periods"),
        refusal("window", [step("laplace_trend", x=[0, 1, 2, 3], window=[1, 2])], "invalid_window"),
        refusal("coincident", [step("prahl_test", x=[5] * 5)], "zero_span"),
        refusal("negative-p", [step("event_spectrum", x=[1, 2, 3, 4], periods=[-1])], "invalid_grid"),
        refusal("repeats", [step("autoassociation", x=[1, 1, 2, 3], no_repeats=True)], "invalid_transition"),
        refusal("empty-vector", [step("mantel_correlogram", x=[[0, 1], [2, 1], [1, 1], [0, 0]])], "empty_sample"),
    ]
    batch(
        __file__,
        "stratigraphy",
        "periodicity",
        good,
        bad,
        "Explicit Hadamard tables sorted by transitions, orthogonal sinusoidal projections, exact centroid and "
        "deficit, unit circle phasors, admissible orders by brute force, alternating spectra from parity.",
    )
    # Foster test data set 1, arbitrary phase and additive constant cancel from local amplitude.
    t = list(range(2446000, 2450001, 10))
    x = [math.cos(2 * math.pi * (v - t[0]) / 300) for v in t]
    emit(
        "stratigraphy",
        "periodicity",
        "published",
        [
            case(
                "foster-test-one",
                [step("wwz", t=t, x=x, c=0.0125, frequencies=[1 / 300], centers=t[::100])],
                close("out.amplitude", [[1] * 5]),
                definition=True,
            )
        ],
        citation="Foster 1996 AJ 112, 1710–11, test data set 1, Fig. 1a. Reconstructed signal at published period, "
        "semi-amplitude and cadence. Phase chosen at first epoch. https://articles.adsabs.harvard.edu/pdf/1996AJ....112.1709F",
    )


if __name__ == "__main__":
    main()
