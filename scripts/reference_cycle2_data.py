"""Small mathematical fixtures, independent of implementation and statistical software."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write(domain, filename, kind, source, cases):
    out = ROOT / "oracles" / domain / f"{filename}.{kind}.json"
    out.write_text(
        json.dumps({"class": kind, "source": source, "cases": cases}, indent=1, allow_nan=False) + "\n"
    )


def reference(name, case_id, args, expected=None, *, prepare=(), tolerance=1e-12, raises=None, note=None):
    case = {"operation": name, "id": case_id, "steps": [*prepare, {"op": name, "id": "r", "args": args}]}
    if raises:
        case["raises"] = raises
    else:
        case["expect"] = [
            {
                "path": "r." + key,
                "value": value,
                "rtol": tolerance,
                "atol": tolerance,
                "reason": note or "roundoff in evaluating the stated closed form",
            }
            for key, value in expected.items()
        ]
    return case


def table(x, op="measurements", **kwargs):
    return [{"id": "x", "op": op, "args": {"x": x, **kwargs}}]


def main():
    src = {
        "generator": "scripts/reference_cycle2_data.py",
        "kind": "hand solutions",
        "note": "Decimal powers, OLS residual orthogonality, Helmert contrasts, symmetry of log-spaced triples, trend polynomials and explicit two-profile overlaps.",
    }
    tests, edges = [], []

    def check(op, tag, x, args, expected, **kwargs):
        tests.append(reference(op, tag, {"x": "@x", **args}, expected, prepare=table(x), **kwargs))

    check("log10", "decimal-powers", [[0.1, 1, 100]], {}, {"values": [[-1, 0, 2]]})
    check(
        "detrend",
        "three-unequal-residuals",
        [[1], [1], [4]],
        {},
        {"values": [[0.5], [-1], [0.5]], "attrs.slope": [1.5]},
    )
    for method in ("ml", "shapiro_wilk"):
        check(
            "box_cox",
            method + "-geometric-triple",
            [[0.5], [1], [2]],
            {"method": method},
            {"values": [[-math.log(2)], [0], [math.log(2)]], "attrs.powers": [0]},
            tolerance=3e-7,
            note="Symmetric triple has optimal power zero; a bounded numerical optimizer locates the flat maximum to order sqrt(machine epsilon).",
        )
    check(
        "replace_zeros",
        "closure-20",
        [[0, 8, 12], [5, 15, 0]],
        {"delta": 2},
        {"values": [[2, 7.2, 10.8], [4.5, 13.5, 2]]},
    )
    check("alr", "denominator-last", [[4, 2, 1]], {}, {"values": [[math.log(4), math.log(2)]]})
    check(
        "ilr",
        "helmert-balances",
        [[4, 2, 1]],
        {},
        {"values": [[math.log(2) / math.sqrt(2), 3 * math.log(2) / math.sqrt(6)]]},
    )
    logs = [math.log(n) for n in [2, 7.2, 10.8]]
    tests.append(
        reference(
            "clr",
            "multiplicative-clr",
            {"x": "@x", "zeros": "multiplicative", "delta": 2},
            {"values": [[v - sum(logs) / 3 for v in logs]]},
            prepare=table([[0, 8, 12]], "counts"),
        )
    )
    for method, y, want in [
        ("linear", [0, 2, 4, 6], [1, 3, 5]),
        ("cubic", [0, 1, 8, 27], [0.125, 3.375, 15.625]),
        ("sinc", [4] * 4, [4] * 3),
    ]:
        tests.append(
            reference(
                "interpolate_series",
                method,
                {"x": y, "t": [0, 1, 2, 3], "new_t": [0.5, 1.5, 2.5], "method": method},
                {"values": want},
            )
        )
    for method, rows, want in [
        ("simpson", [[1, 2, 0], [0, 1, 0]], 0),
        ("ochiai", [[1, 2, 0], [0, 1, 0]], 1 - 1 / math.sqrt(2)),
        ("morisita", [[2, 1], [1, 2]], 0),
        ("correlation", [[0, 1, 2], [2, 1, 0]], 2),
        ("spearman", [[1, 1, 3], [3, 3, 1]], 2),
        ("horn", [[3, 0], [0, 1]], 1),
        ("similarity_ratio", [[2, 1], [1, 2]], 1 / 3),
        ("mahalanobis", [[0, 0], [1, 0], [0, 1]], 2),
    ]:
        tests.append(
            reference(
                "distance",
                "new-" + method,
                {"x": "@x", "method": method},
                {"values.0.1": want},
                prepare=table(rows, "counts"),
            )
        )
    for op, rows, args, code in [
        ("log10", [[0]], {}, "nonpositive_values"),
        ("detrend", [[1]], {}, "rank_deficient"),
        ("box_cox", [[0], [1], [2]], {}, "nonpositive_values"),
        ("box_cox", [[1], [1], [1]], {}, "unidentifiable_power"),
        ("replace_zeros", [[1, 0]], {"delta": 1}, "invalid_delta"),
        ("alr", [[2]], {}, "insufficient_variables"),
        ("ilr", [[0, 1]], {}, "nonpositive_values"),
        ("distance", [[1, 2], [2, 4]], {"method": "mahalanobis"}, "rank_deficient"),
    ]:
        edges.append(reference(op, op + "-" + code, {"x": "@x", **args}, prepare=table(rows), raises=code))
    edges.append(
        reference(
            "interpolate_series", "outside", {"x": [1, 2], "new_t": [-1], "t": [0, 1]}, raises="extrapolation"
        )
    )
    write("data", "cycle2-transforms", "exact", src, tests)
    write("data", "cycle2-transforms", "edge", {"kind": "domain refusals"}, edges)


if __name__ == "__main__":
    main()
