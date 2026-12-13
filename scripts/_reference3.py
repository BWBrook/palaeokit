"""Small deterministic JSON writers for Cycle 3 hand derivations and finite enumerations.

The numerical sources are specified by each generator. No runtime library
or external computation is used by this writer.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step(op, id="out", **args):
    return {"op": op, "id": id, "args": args}


def exact(path, value):
    return dict(path=path, compare="exact", value=value)


def close(path, value, tol=1e-12, reason="round-off in double precision", **kwargs):
    return dict(path=path, value=value, atol=tol, rtol=tol, reason=reason, **kwargs)


def case(name, steps, *checks, definition=False):
    data = dict(id=name, operation=steps[-1]["op"], steps=steps, expect=checks)
    if definition:
        data["evidence"] = "shared-definition"
    return data


def refusal(name, steps, code):
    return dict(id=name, operation=steps[-1]["op"], steps=steps, raises=code)


def emit(domain, stem, category, cases, **source):
    spec = {"class": category, "source": source, "cases": cases}
    path = ROOT / "oracles" / domain / f"{stem}.{category}.json"
    path.write_text(json.dumps(spec, indent=1, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def batch(script, domain, stem, good, bad, derivation):
    emit(domain, stem, "exact", good, generator="scripts/" + Path(script).name, derivation=derivation)
    emit(domain, stem, "edge", bad, generator="scripts/" + Path(script).name, kind="adversarial inputs")
