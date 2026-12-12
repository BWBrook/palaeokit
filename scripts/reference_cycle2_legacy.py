"""Regenerate the Cycle 2 exact oracles for previously uncovered v1.0 branches.

All calibration fits and permutation calculations use rational arithmetic.
"""

import hashlib
import json
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean, pvariance


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = "scripts/reference_cycle2_legacy.py"


def same(path, value):
    return {"path": "r." + path, "value": value, "compare": "exact"}


def close(path, value):
    return {"path": "r." + path, "value": value, "rtol": 1e-11, "atol": 1e-13,
            "reason": "double-precision evaluation of the independent analytical reference"}


def case(name, op, args, expect, training=None):
    steps = [] if training is None else [{"id": "train", "op": "counts", "args": {"x": training}}]
    steps.append({"id": "r", "op": op, "args": args})
    return {"id": name, "steps": steps, "expect": expect}


def save(domain, op, cases, note):
    path = ROOT / "oracles" / domain / f"cycle2-legacy-{op}.exact.json"
    spec = {"operation": op, "class": "exact",
            "source": {"kind": "closed forms and finite enumeration", "generator": GENERATOR, "note": note},
            "cases": cases}
    path.write_text(json.dumps(spec, indent=1, allow_nan=False) + "\n")


def neotoma():
    # The older fixture's NISP source order (20,10,30) cannot carry a monotonic position.
    # Use its two profiles in descending depth order. Hand-transcribed expectations below
    # are independent of the archived datum parser, filtering, sorting and age selection.
    fixture_dir = ROOT / "tests/fixtures/neotoma"
    original = (fixture_dir / "synthetic-download.json").read_bytes()
    assert hashlib.sha256(original).hexdigest() == "01c62bd8d96a02321c56cfcfb5343efd86b53b84dca9931054b87a95beb6c5d1"
    data = json.loads(original)["data"]
    source = {"data": []}
    for record in [data[0], data[2]]:
        site = record["site"]
        unit = site["collectionunit"]
        dataset = unit["dataset"]
        profile = []
        for sample in sorted(dataset["samples"], key=lambda item: -item["depth"]):
            profile.append({field: sample[field] for field in ("sampleid", "depth", "ages", "datum")})
        source["data"].append({"site": {"siteid": site["siteid"], "sitename": site["sitename"],
            "collectionunit": {"collectionunitid": unit["collectionunitid"],
                "dataset": {"datasetid": dataset["datasetid"], "samples": profile}}}})
    fixture = fixture_dir / "cycle2-legacy-monotone.json"
    payload = (json.dumps(source, separators=(",", ":")) + "\n").encode()
    fixture.write_bytes(payload)
    source_ref = {"$file": fixture.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}

    archive = {
        "NISP": (1, 10, [("11", 10, 100, [2, 0]), ("12", 20, 200, [5, 3]), ("13", 30, 300, [0, 0])]),
        "percent": (3, 30, [("31", 5, 50, [1.5, 62.25]), ("32", 15, 80, [12, 0])]),
    }
    options = [("NISP", "depth", "none"), ("NISP", "source", "age"), ("NISP", "source", "depth"),
               ("percent", "depth", "age"), ("percent", "depth", "depth"), ("percent", "depth", "none"),
               ("percent", "source", "age"), ("percent", "source", "depth")]
    cases = []
    for units, order, position in options:
        dataset, chronology, rows = archive[units]
        args = {"source": source_ref, "units": units, "elements": ["pollen"], "ecological_groups": ["TRSH", "UPHE"],
                "absent_taxa": "zero", "datasets": [dataset], "row_order": order, "positions": position}
        if order == "source":
            rows = rows[::-1]
        samples, depths, ages, values = map(list, zip(*rows))
        expect = [same("samples", samples), same("taxa", ["Pinus", "Poaceae"]), same("values", values),
                  same("kind", "counts" if units == "NISP" else "abundance"), same("metadata.depth", depths)]
        if units == "percent":
            expect.extend([same("attrs.basis", "quantity"), same("attrs.source_units", "percent")])
        if position == "none":
            expect.append(same("positions", None))
        else:
            expect.extend([same("positions.name", position), same("positions.values", ages if position == "age" else depths)])
        if position == "age":
            args["chronology"] = chronology
            expect.append(same("positions.unit", "cal BP"))
        cases.append(case(f"{units}-{order}-{position}", "neotoma_extract", args, expect))
    save("data", "neotoma_extract", cases,
         "Hand-tabulated pollen matrices, archived depths and named chronology ages from synthetic-download.json. "
         "The supplied projection stores samples in descending depth order so both row orders are distinguishable.")


def u_score(x, y):
    return sum(Fraction(2 * (a > b) + (a == b), 2) for a in x for b in y)


def mann_whitney():
    cases = []
    for alternative in ("greater", "less", "two_sided"):
        for method in ("auto", "exact", "normal"):
            tied = method == "normal" or (method == "auto" and alternative != "less")
            x, y = ([1, 1, 6], [1, 3, 5, 8]) if tied else ([0, 1, 5], [2, 3, 4, 6])
            correct = method == "normal" and alternative == "less"
            pool = x + y
            observed = u_score(x, y)
            scores = []
            for split in combinations(range(len(pool)), len(x)):
                left = [pool[i] for i in split]
                right = [v for i, v in enumerate(pool) if i not in split]
                scores.append(u_score(left, right))
            expect = [same("statistic", float(observed)), same("method", "normal" if tied else "exact")]
            if not tied:
                lower = mean(v <= observed for v in scores)
                upper = mean(v >= observed for v in scores)
                expect.append(same("z", None))
            else:
                centred = observed - mean(scores)
                continuity = Fraction(-1, 2) if correct else 0
                z = float(centred - continuity) / math.sqrt(pvariance(scores))
                lower = math.erfc(-z / math.sqrt(2)) / 2
                upper = math.erfc(z / math.sqrt(2)) / 2
                expect.append(close("z", z))
            p = {"greater": upper, "less": lower, "two_sided": min(1, 2 * min(upper, lower))}[alternative]
            expect.append(close("p_value", p))
            args = {"x": x, "y": y, "alternative": alternative, "method": method, "correct": correct}
            cases.append(case(f"{alternative}-{method}-correct-{correct}", "mann_whitney", args, expect))
    save("univariate", "mann_whitney", cases,
         "Enumerate all 35 assignments of seven items to groups of three and four. U counts pairwise wins and half "
         "ties. Exact tails are inclusive. For the normal tails use the enumerated population variance, continuity "
         "shift where requested, and erfc. Tied and untied inputs exercise both automatic decisions.")


def watson():
    cases = []
    for unit in ("degrees", "radians"):
        angles = [0, 30, 60, 90, 120, 150] if unit == "degrees" else [
            math.radians(x) for x in [180, 30, 240, 90, 300, 150]]
        args = {"x": angles, "unit": unit, "axial": True, "simulations": 19, "seed": 43}
        cases.append(case(f"one-axial-{unit}", "watson_u2", args, [same("test", "one_sample_von_mises"),
            close("statistic", 1 / 72), close("kappa", 0), same("p_value", 1)]))

    def centred_ecdf_integral(split):
        n = 6
        first = set(split)
        diffs = [Fraction(sum(i in first for i in range(j)) - sum(i not in first for i in range(j)), 3)
                 for j in range(1, n + 1)]
        return Fraction(3 * 3, n * n) * sum((d - mean(diffs)) ** 2 for d in diffs)

    # Modulo 180 the pooled ranks are X,X,X,Y,Y,Y. Without axial folding X's 198 falls between Ys.
    args = {"x": [math.radians(i) for i in [0, 13, 198]], "y": [math.radians(i) for i in [60, 260, 275]],
            "unit": "radians", "axial": True}
    observed = centred_ecdf_integral([0, 1, 2])
    null = [centred_ecdf_integral(split) for split in combinations(range(6), 3)]
    cases.append(case("two-axial-radians", "watson_u2", args, [same("test", "two_sample"), same("exact", True),
                      same("permutations", len(null)), close("statistic", float(observed)),
                      close("p_value", mean(u >= observed for u in null))]))
    save("morphometrics", "watson_u2", cases,
         "Six equally spaced doubled axes fit kappa=0 and attain the lower bound 1/(12n) for Watson's centred "
         "Cramer-von Mises statistic, so every parametric sample equals or exceeds it. Two-sample evidence "
         "integrates squared centred empirical-CDF differences at the six ranks and enumerates all 20 label splits.")


def clark_evans():
    options = [("donnelly", "clustered", "bounding_box"), ("donnelly", "regular", "rectangle"),
               ("donnelly", "regular", "bounding_box"), ("donnelly", "two_sided", "rectangle"),
               ("none", "clustered", "rectangle"), ("none", "clustered", "bounding_box"),
               ("none", "clustered", "convex_hull"), ("none", "regular", "bounding_box"),
               ("none", "regular", "convex_hull")]
    cases = []
    for correction, alternative, window in options:
        area, perimeter = {"rectangle": (30, 22), "bounding_box": (12, 14), "convex_hull": (6, 12)}[window]
        expected = math.sqrt(area / 3) / 2
        if correction == "donnelly":
            expected += (0.0514 + 0.0412 / math.sqrt(3)) * perimeter / 3
        se_mean = math.sqrt(area * (1 / math.pi - 1 / 4)) / 3
        z = (10 / 3 - expected) / se_mean
        lower = math.erfc(-z / math.sqrt(2)) / 2
        upper = math.erfc(z / math.sqrt(2)) / 2
        p = {"clustered": lower, "regular": upper, "two_sided": 2 * min(lower, upper)}[alternative]
        args = {"points": [[0, 0], [3, 0], [0, 4]], "correction": correction, "alternative": alternative,
                "window": {"$tuple": [-1, 4, -1, 5]} if window == "rectangle" else window}
        expect = [close("nearest_neighbour_distances", [3, 3, 4]), close("area", area), close("perimeter", perimeter),
                  close("expected_distance", expected), close("statistic", (10 / 3) / expected),
                  close("standard_error", se_mean / expected), close("z", z), close("p_value", p)]
        cases.append(case(f"{correction}-{alternative}-{window}", "clark_evans", args, expect))
    save("morphometrics", "clark_evans", cases,
         "A 3-4-5 right triangle gives nearest distances 3, 3 and 4. Its hull, bounding box and declared rectangle "
         "have (area, perimeter) of (6,12), (12,14) and (30,22). Evaluate the Clark-Evans Poisson mean and "
         "standard error, with Donnelly's stated rectangular correction where requested. Normal tails use erfc.")


def wa_reference(rows, environment, train, tolerance, regression):
    """Solve weighted means, unbiased weighted variances and deshrinking as exact fractions."""
    if len({environment[i] for i in train}) < 2:
        return None
    pairs = list(combinations(train, 2))
    env = [Fraction(v) for v in environment]
    profiles = [[Fraction(v, sum(row)) for v in row] for row in rows]
    optima, inverse_variances = [], []
    for column in zip(*profiles):
        weight = sum(column[i] for i in train)
        optimum = sum(column[i] * env[i] for i in train) / weight
        optima.append(optimum)
        weights = [column[i] * column[j] for i, j in pairs]
        squared_diffs = [(env[i] - env[j]) ** 2 for i, j in pairs]
        var = sum(w * d for w, d in zip(weights, squared_diffs)) / (2 * sum(weights))
        assert var > Fraction(1, 10000)
        inverse_variances.append(1 / var)
    raw = []
    for row in profiles:
        weights = [w * iv for w, iv in zip(row, inverse_variances)] if tolerance else row
        raw.append(sum(w * optimum for w, optimum in zip(weights, optima)) / sum(weights))
    delta = [(env[i] - env[j], raw[i] - raw[j]) for i, j in pairs]
    cross = sum(dy * dx for dy, dx in delta)
    slope = (sum(dy**2 for dy, dx in delta) / cross if regression == "classical"
             else cross / sum(dx**2 for dy, dx in delta))
    mean_env, mean_raw = mean(env[i] for i in train), mean(raw[i] for i in train)
    predicted = [mean_env + slope * (v - mean_raw) for v in raw]
    return predicted, optima, [math.sqrt(1 / v) for v in inverse_variances]


def calibration():
    rows = [[8, 1, 1], [6, 3, 1], [3, 5, 2], [2, 2, 6], [1, 4, 5]]
    env = [0, 2, 5, 9, 12]
    n = len(rows)
    seed, n_boot = 104, 24
    loo = [[j for j in range(n) if j != i] for i in range(n)]
    options = [("classical", "loo", True), ("classical", "bootstrap", False),
               ("classical", "bootstrap", True), ("inverse", "bootstrap", True)]
    cases = []
    for deshrink, validation, tolerance in options:
        args = {"training": "@train", "environment": env, "validation": validation, "tolerance": tolerance,
                "deshrink": deshrink}
        splits = loo
        if validation == "bootstrap":
            args.update(n_boot=n_boot, seed=seed)
            splits = []
        fitted, optima, tolerances = wa_reference(rows, env, range(n), tolerance, deshrink)
        holdouts = [[] for _ in rows]
        for train in splits:
            fit = wa_reference(rows, env, train, tolerance, deshrink)
            for i in set(range(n)) - set(train):
                if fit is not None:
                    holdouts[i].append(fit[0][i])
        expect = [close("optima.optimum", list(map(float, optima))), close("training.fitted", list(map(float, fitted)))]
        if validation == "loo":
            rmsep = math.sqrt(mean(mean((env[i] - p)**2 for p in estimates) for i, estimates in enumerate(holdouts)))
            expect.extend([close("training.predicted_cv", [float(mean(h)) for h in holdouts]), close("rmsep", rmsep),
                           same("n_predicted", n), same("n_withheld", 0)])
        if tolerance:
            expect.append(close("optima.tolerance", tolerances))
        cases.append(case(f"{deshrink}-{validation}-tolerance-{tolerance}", "wa", args, expect, rows))
    save("calibration", "wa", cases,
         "Evaluate WA predictions as fractions. Compute taxon variances from pairwise squared environmental "
         "differences and deshrinking by pairwise OLS identities, reversing the regression for classical "
         "deshrinking. Leave-one-out predictions use every eligible fold. Bootstrap cases check the full-data fit. "
         "RMSEP is the square root of the mean site MSE across eligible held-out predictions.")

    rows = [[5, 2, 1], [1, 6, 2], [2, 1, 7]]
    env = [1, 4, 9]
    cases = []
    for validation in ("loo", "bootstrap"):
        args = {"training": "@train", "environment": env, "components": 2, "validation": validation}
        expect = [close("training.fitted", env), close("training.predicted_cv", [None] * 3),
                  same("component_performance.n_predicted.1", 0), same("component_performance.n_withheld.1", 3),
                  close("rmsep", None)]
        if validation == "bootstrap":
            args.update(n_boot=24, seed=104)
            draws = []
        else:
            draws = [[0, 1], [1, 2], [0, 2]]
        site_squared_errors = [[] for _ in rows]
        for train in draws:
            fit = wa_reference(rows, env, train, False, "inverse")
            for i in set(range(3)) - set(train):
                if fit is not None:
                    site_squared_errors[i].append((env[i] - fit[0][i])**2)
        if validation == "loo":
            expect.append(close("component_performance.rmsep", [math.sqrt(mean(map(mean, site_squared_errors))), None]))
        cases.append(case(f"{validation}-saturated-2-of-3", "wapls", args, expect, rows))
    save("calibration", "wapls", cases,
         "The three non-collinear training profiles span two independent centred dimensions and interpolate "
         "the gradient. Every fold withholding a site has at most two distinct profiles and hence at most one "
         "centred component. The eligible first-component refits reduce exactly to WA with inverse deshrinking. "
         "The second component has no held-out prediction under either validation scheme.")


if __name__ == "__main__":
    neotoma()
    mann_whitney()
    watson()
    clark_evans()
    calibration()
