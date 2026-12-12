"""Finite sequence, linear-filter and endpoint calculations independent of palaeokit."""

import math
from fractions import Fraction
from itertools import permutations
from statistics import mean, pvariance

from reference_cycle2_data import reference, table, write


def main():
    cases, edges = [], []

    def check(name, tag, args, expected, **kwargs):
        cases.append(reference(name, tag, args, expected, **kwargs))

    for mode, values in [("zero", [0, 0, 1, 1]), ("mean", [3, 3, 5, 5])]:
        check(
            "runs_test",
            mode,
            {"x": values, "mode": mode},
            {"runs": 2, "expected_binary": 3, "p_value": 2 / 3, "permutations": 6},
        )
    check(
        "runs_test",
        "up-down-original-orders",
        {"x": [1, 2, 4, 3], "mode": "up_down"},
        {"runs": 2, "permutations": 24, "p_value": 1},
    )
    for tag, values in [
        ("strictly-increasing", [1, 2, 3, 4, 5]),
        ("tied-monotone", [3, 3, 3, 2, 1]),
        ("tied-turns", [1, 3, 3, 3, 2]),
        ("all-flat", [2, 2, 2, 2]),
    ]:
        def turns(seq):
            signs = [right > left for left, right in zip(seq, seq[1:])]
            return 1 + sum(u != v for u, v in zip(signs, signs[1:]))
        # Enumerate labelled positions including all multiplicities, independently
        # of the kernel's unique-multiset generator or its triple-counting formula.
        outcomes = [turns(order) for order in permutations(values)]
        center = Fraction(sum(outcomes), len(outcomes))
        var = pvariance(outcomes, mu=center)
        observed = turns(values)
        p = mean(abs(x - center) >= abs(observed - center) for x in outcomes)
        check(
            "runs_test", tag, {"x": values, "mode": "up_down"},
            {"runs": observed, "expected_runs": float(center), "variance_runs": float(var),
             "statistic": float(observed-center)/math.sqrt(var) if var else None,
             "permutations": len(set(permutations(values))), "p_value": p},
            note="Ratios of counts from enumeration of labelled original observations; tied steps are non-increasing.",
        )
    for mode in ("ordinary", "embedded"):
        check(
            "markov_chain",
            mode,
            {"x": ["a", "a", "b", "a", "b", "b"], "mode": mode},
            {
                "counts": [[1, 2], [1, 1]] if mode == "ordinary" else [[0, 2], [1, 0]],
                "probabilities": [[1 / 3, 2 / 3], [0.5, 0.5]] if mode == "ordinary" else [[0, 1], [1, 0]],
            },
        )
    for tag, states, fitted in [
        ("tight-off-diagonal-margins", "abaca", [[0,1,1],[1,0,0],[1,0,0]]),
        ("complete-cycle", "abcabca", [[0,1,1],[1,0,1],[1,1,0]]),
        ("terminal-state", "abcd", None),
    ]:
        levels = list(dict.fromkeys(states))
        n = len(levels)
        source = [levels.index(c) for c in states[:-1]]
        dest = [levels.index(c) for c in states[1:]]
        def tabulate(targets):
            pairs = list(zip(source, targets))
            return tuple(pairs.count((a,b)) for a in range(n) for b in range(n))
        alternatives = sorted({tabulate(targets) for targets in permutations(dest)
                               if all(a != b for a,b in zip(source,targets))})
        def rows(values):
            return [list(values[i:i+n]) for i in range(0, n*n, n)]
        counts = rows(tabulate(dest))
        feasible = rows([any(column) for column in zip(*alternatives)])
        basis = {}
        for candidate in alternatives[1:]:
            diff = [Fraction(a-b) for a,b in zip(candidate, alternatives[0])]
            for pivot, row in sorted(basis.items()):
                factor = diff[pivot]
                diff = [v-factor*u for v,u in zip(diff,row)]
            if any(diff):
                pivot = next(i for i,v in enumerate(diff) if v)
                basis[pivot] = [v/diff[pivot] for v in diff]
        df = len(basis)
        expected_fields = {"df":df, "counts":counts, "feasible_support":feasible}
        if fitted is not None:
            stat = 2*sum(v*math.log(v/e) for row,expected in zip(counts,fitted)
                         for v,e in zip(row,expected) if v)
            expected_fields.update(expected=fitted,statistic=stat)
            if df == 0:
                expected_fields["p_value"] = None
        check("markov_chain",tag,{"x":list(states),"mode":"embedded"},expected_fields,
              note="Enumerate feasible transition tables by destination-label allocation. "
                   "Effective df equals their affine dimension. The balanced cycle has six equal null cells by symmetry.")
    for m in ("gcv", "cv"):
        check(
            "smoothing_spline",
            "zero-roughness-" + m,
            {"x": [1, 3, 5, 7, 9], "method": m, "penalty": 0.5},
            {"values": [1, 3, 5, 7, 9]},
        )
    check(
        "fir_filter",
        "three-tap-minimax",
        {"x": [0, 0, 0, 1, 0, 0, 0], "cutoff": 0.2, "transition": 0.1, "taps": 3},
        {"coefficients": [0.5 / (1 + math.cos(0.4 * math.pi)), 0.5, 0.5 / (1 + math.cos(0.4 * math.pi))]},
    )
    check(
        "smooth_series",
        "five-point-impulse",
        {"x": [0, 0, 0, 1, 0, 0, 0], "method": "savgol"},
        {"values.3": 17 / 35},
    )
    check(
        "smooth_series",
        "ema-geometric",
        {"x": [8, 0, 0, 0], "method": "ema", "alpha": 0.5},
        {"values": [8, 4, 2, 1]},
    )
    check(
        "smooth_series", "hampel-spike", {"x": [0, 0, 0, 7, 0, 0, 0], "method": "hampel"}, {"values": [0] * 7}
    )
    # Discrete Gaussian weights at offsets -4:4, normalized, with no reflected images at centre.
    check(
        "smooth_series",
        "gaussian-center",
        {"x": [0] * 8 + [1] + [0] * 8, "method": "gaussian"},
        {"values.8": 1 / sum(math.exp(-i * i / 2) for i in range(-4, 5))},
    )
    # Reflected three-sample patches at positions 0,1,2 are (0,0,0), (0,0,1), (0,1,0).
    check(
        "smooth_series",
        "nonlocal-patches",
        {"x": [0, 0, 1, 0, 0], "window": 3, "method": "nonlocal"},
        {"values.0": math.exp(-1 / 3) / (1 + 2 * math.exp(-1 / 3))},
    )
    check(
        "range_ci",
        "asymmetric-local-spacing",
        {"method": "solow", "confidence": 0.8, "occurrences": [0, 2, 5, 6]},
        {"lower": -8, "upper": 10},
    )
    for older in ("larger", "smaller"):
        check(
            "range_through_diversity",
            "standing-" + older,
            {"x": "@x", "older": older, "endpoint_adjusted": True},
            {"table.endpoint_adjusted": [5 / 6, 1, 5 / 6]},
            prepare=table([[1, 1, 0], [1, 0, 0], [1, 0, 1]], "occurrences", positions=[1, 2, 3]),
        )
    for name, args, code in [
        ("runs_test", {"x": [2, 2, 2]}, "one_category"),
        ("markov_chain", {"x": ["a", "a"]}, "insufficient_states"),
        ("smoothing_spline", {"x": [1, 2, 3, 4], "weights": [1, 2, -1, 1]}, "invalid_weights"),
        ("fir_filter", {"x": [1, 2, 3, 4, 5], "cutoff": 0.49, "transition": 0.05, "taps": 3}, "invalid_filter"),
        ("smooth_series", {"x": [1, 2, 3], "window": 4}, "invalid_window"),
        ("range_ci", {"method": "solow", "occurrences": [4, 4]}, "insufficient_horizons"),
    ]:
        edges.append(reference(name, code, args, raises=code))
    write(
        "stratigraphy",
        "cycle2-sequence",
        "exact",
        {
            "generator": "scripts/reference_cycle2_series.py",
            "kind": "closed forms and finite permutations",
            "note": "Independent fixed-count arrangements, Markov transitions, zero spline roughness, 3-tap minimax equioscillation, Savitzky-Golay impulse coefficients and endpoint spacings.",
        },
        cases,
    )
    write("stratigraphy", "cycle2-sequence", "edge", {"kind": "domain refusals"}, edges)


if __name__ == "__main__":
    main()
