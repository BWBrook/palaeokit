"""The two-species CA inertia and Hill frequency weights in rational arithmetic."""

import json
from fractions import Fraction
from pathlib import Path


def reference():
    table = [[2, 0]] * 5 + [[1, 2]]
    frequencies = [Fraction(sum(x)**2, sum(t*t for t in x)) for x in zip(*table)]
    weights = [min(Fraction(1), 5 * x / max(frequencies)) for x in frequencies]
    data = [[v*w for v, w in zip(row, weights)] for row in table]
    columns = list(map(sum, zip(*data)))
    rows = [sum(row) for row in data]
    inertia = sum(v*v / (rows[i]*columns[j]) for i, row in enumerate(data) for j, v in enumerate(row)) - 1
    cases = []
    for rescale in (False, True):
        steps = [{"id": "x", "op": "counts", "args": {"x": table}},
                 {"id": "d", "op": "dca", "args": {"x": "@x", "dimensions": 1,
                                                    "downweight": True, "rescale": rescale}}]
        values = {"taxon_weights": list(map(float, weights)), "eigenvalues": [float(inertia)],
                  "additive_eigenvalues": [float(inertia)], "decorana_values": [float(inertia)]}
        expect = [{"path": "d." + key, "value": value, "rtol": 1e-12, "atol": 1e-14,
                   "reason": "rational two-taxon inertia and effective occurrence frequencies"}
                  for key, value in values.items()]
        cases.append({"id": f"two-taxa-downweighted-rescale-{rescale}", "steps": steps, "expect": expect})
    return {"operation": "dca", "class": "exact", "source": {
        "generator": "scripts/reference_dca_exact.py",
        "derivation": "Effective frequencies are squared column sums divided by sums of squares. Downweight taxa "
                      "below one fifth of the largest frequency. With two taxa the centred space is one-dimensional. "
                      "Before or after any nonlinear stretching the only axis explains the full chi-square inertia."},
            "cases": cases}


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[1] / "oracles/ordination/dca.downweight.exact.json"
    dest.write_text(json.dumps(reference(), indent=1) + "\n")
