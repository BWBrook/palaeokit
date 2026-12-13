"""One generic runner for every declarative oracle case in oracles/.

A case is data: named inputs, a chain of palaeokit calls, and expected values with a tolerance and
the reason for it. See oracles/README.md for the format.
"""

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np

import palaeokit as pk

ROOT = Path(__file__).resolve().parents[1]
ORACLES = ROOT / "oracles"


class MissingData(Exception):
    pass


def all_cases():
    for path in sorted(ORACLES.rglob("*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        for case in spec.get("cases", []):
            yield path.relative_to(ORACLES).as_posix(), spec, case


def _resolve(value, env):
    if isinstance(value, str) and value.startswith("@"):
        return fetch(env, value[1:])
    if isinstance(value, dict):
        if set(value) <= {"$file", "sha256"} and "$file" in value:
            path = ROOT / value["$file"]
            if not path.is_file():
                raise MissingData(value["$file"])
            data = path.read_bytes()
            if "sha256" in value and hashlib.sha256(data).hexdigest() != value["sha256"]:
                raise AssertionError(f"{value['$file']} does not match its recorded SHA-256")
            return data
        if set(value) == {"$array"}:
            return np.asarray(value["$array"], dtype=float)
        if set(value) == {"$tuple"}:
            return tuple(_resolve(item, env) for item in value["$tuple"])
        return {key: _resolve(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item, env) for item in value]
    return value


def fetch(env, path):
    """Follow a dotted path through results, tables, mappings and sequences: `r.table.shannon`, `d.values`, `r.zones.0.label`."""
    head, *rest = path.split(".")
    value = env[head]
    for token in rest:
        if isinstance(value, (dict, pk.Result)) and token in value:
            value = value[token]
        elif isinstance(value, pk.Table) and token in value.columns:
            value = value[token]
        elif token.lstrip("-").isdigit() and not isinstance(value, (dict, pk.Result)):
            value = value[int(token)]
        elif token == "patristic()" and isinstance(value, pk.Tree):
            value = value.patristic()
        elif hasattr(value, token):
            value = getattr(value, token)
        else:
            raise KeyError(f"{path}: no {token!r}")
    return value


def run_steps(case):
    env = {}
    for step in case["steps"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            env[step.get("id", "out")] = getattr(pk, step["op"])(**_resolve(step.get("args", {}), env))
    return env


def _numeric(value):
    if isinstance(value, pk.Table):
        value = value.values
    if hasattr(value, "values") and isinstance(getattr(value, "values"), np.ndarray):
        value = value.values
    return np.asarray(value, dtype=float)


def check(expectation, env):
    actual = fetch(env, expectation["path"])
    if "row" in expectation:
        actual = actual.row(expectation["row"])[expectation["column"]]
    mode = expectation.get("compare", "close")
    expected = expectation.get("value")
    where = expectation["path"]
    if mode == "exact":
        got = actual.tolist() if isinstance(actual, (np.ndarray, np.generic)) else list(actual) if isinstance(actual, tuple) else actual
        got = json.loads(json.dumps(got, default=lambda v: v.as_dict() if hasattr(v, "as_dict") else list(v)))
        assert got == expected, f"{where}: {got!r} != {expected!r}"
        return
    if mode == "codes":
        assert sorted(item.code for item in actual) == sorted(expected), f"{where}: {[item.code for item in actual]}"
        return
    if mode == "contains_code":
        assert expected in [item.code for item in actual], f"{where}: {[item.code for item in actual]}"
        return
    rtol, atol = expectation["rtol"], expectation.get("atol", 0.0)
    got, want = _numeric(actual), np.asarray(expected, dtype=float)
    if "reference_multiplier" in expectation:
        want = want * expectation["reference_multiplier"]
    if mode == "abs":
        got, want = np.abs(got), np.abs(want)
    elif mode == "column_sign":
        assert got.shape == want.shape, f"{where}: shape {got.shape} != {want.shape}"
        signs = np.sign((got * want).sum(axis=0))
        got = got * np.where(signs == 0, 1, signs)
    elif mode == "gram":
        got, want = got @ got.T, want @ want.T
    elif mode == "sorted":
        got, want = np.sort(got.ravel()), np.sort(want.ravel())
    elif mode == "less":
        assert np.all(got < want), f"{where}: {got} is not below {want}"
        return
    elif mode != "close":
        raise AssertionError(f"Unknown compare mode {mode!r}")
    assert got.shape == want.shape, f"{where}: shape {got.shape} != {want.shape}"
    scale = float(np.max(np.abs(want))) if expectation.get("scale") == "max" and want.size else None
    bound = atol + rtol * (scale if scale is not None else np.abs(want))
    worst = np.abs(got - want) - bound
    same_missing = np.array_equal(np.isnan(got), np.isnan(want))
    assert same_missing and np.all(worst[~np.isnan(want)] <= 0), (
        f"{where}: max |difference| {float(np.nanmax(np.abs(got - want))):.3e} exceeds rtol={rtol}, atol={atol}")


def run_case(case):
    if "raises" in case:
        try:
            run_steps(case)
        except pk.PalaeoError as exc:
            assert exc.code == case["raises"], f"expected refusal {case['raises']!r}, got {exc.code!r}: {exc}"
            return
        raise AssertionError(f"expected refusal {case['raises']!r}, but the call succeeded")
    env = run_steps(case)
    assert case.get("expect"), "a case must expect something"
    for expectation in case["expect"]:
        check(expectation, env)
