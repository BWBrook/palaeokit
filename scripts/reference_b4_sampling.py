"""Enumerated SQS stopping distributions and the interior Hann finite Fourier transform."""

import cmath
from fractions import Fraction
from itertools import permutations, product
import json
import math
from pathlib import Path


def sqs_case(approximation, exclude, ignore):
    row = [8, 3, 3, 1]
    counts = [k for k in row if not ignore or k > 1]
    n = sum(counts)
    dominant = max(counts) if exclude else 0
    f1 = counts.count(1)
    shares = [Fraction(k * (n - dominant - f1), n * (n - dominant)) for k in counts]
    if exclude:
        shares[counts.index(dominant)] = 0
    mean = variance_term = Fraction(0)
    for order in permutations(range(len(counts))):
        probability, coverage, richness, remaining = Fraction(1), Fraction(0), 0, n
        for i in order:
            probability *= Fraction(counts[i], remaining)
            remaining -= counts[i]
            coverage += shares[i]
            if coverage <= Fraction(1, 5):
                richness += 1
        richness = max(1, richness) if approximation == "under" else richness + 1
        mean += probability * richness
        variance_term += probability * richness ** 2
    trials = 16000
    return {
        "id": f"b4-sqs-{approximation}-dominant-{exclude}-singletons-{ignore}",
        "operation": "sqs",
        "steps": [{"id": "c", "op": "counts", "args": {"x": [row]}},
                  {"id": "r", "op": "sqs", "args": {"x": "@c", "quorum": .2, "approximation": approximation,
                   "exclude_dominant": exclude, "ignore_singletons": ignore, "trials": trials, "seed": 2026}}],
        "expect": [{"path": "r.value", "value": float(mean), "rtol": 0,
                    "atol": 6 * math.sqrt(float(variance_term - mean**2) / trials),
                    "reason": "Six Monte Carlo standard errors about the exact specimen-weighted permutation mean."}],
    }


def hann_case(direction):
    data = [1, -2, 1, 0, 0, 0, 0, 0]
    n = len(data)
    weights = [1 - math.cos(2 * math.pi * (i + 1) / (n + 1)) for i in range(n)]
    norm = math.sqrt(n / sum(w * w for w in weights))
    tapered = [x * w * norm for x, w in zip(data, weights)]
    expected = []
    for k in range(1, n // 2):
        fourier = sum(x * cmath.exp(-2j * math.pi * k * i / n) for i, x in enumerate(tapered))
        expected.append({"path": f"r.raw_power.{k}", "value": 2 * abs(fourier)**2 / n, "rtol": 2e-13,
                         "atol": 1e-15, "reason": "The input has zero intercept and slope. Direct finite Fourier sum."})
    return {"id": f"b4-interior-hann-{direction}", "operation": "redfit",
            "steps": [{"id": "r", "op": "redfit", "args": {"x": data, "window": "hann", "time_type": direction,
                                                             "rho": 0.0}}], "expect": expected}


if __name__ == "__main__":
    source = {"generator": "scripts/reference_b4_sampling.py", "kind": "Finite enumeration and direct finite transform"}
    by_domain = {
        "diversity": [sqs_case(*args) for args in product(("under", "over"), (False, True), (False, True))],
        "stratigraphy": [hann_case(direction) for direction in ("time", "age")],
    }
    for domain, cases in by_domain.items():
        target = Path(__file__).resolve().parents[1] / "oracles" / domain / "b4-sampling.exact.json"
        target.write_text(json.dumps({"class": "exact", "source": source, "cases": cases}, indent=1) + "\n")
