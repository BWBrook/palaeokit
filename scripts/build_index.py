"""Derive the public operation index from checked oracle inputs and their source classes."""

import inspect
import itertools
import json
import re
import sys
import typing
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "src/palaeokit/_index.py"
ORACLES = ROOT / "oracles"
INDEPENDENT = ("r", "past", "exact", "published")
REFERENCE_CLASSES = (*INDEPENDENT, "definition")
DOMAINS = ("data", "diversity", "ordination", "multivariate", "univariate", "stratigraphy", "morphometrics", "calibration", "phylogenetics")
# Existing public choices required by the v1.0 API and the enumerated v1.1 extensions.
COMPATIBILITY_COUNTS = {"read_table": 16, "distance": 24, "mann_whitney": 18, "clark_evans": 21}


def oracle_files():
    return [(path, json.loads(path.read_text(encoding="utf-8"))) for path in sorted(ORACLES.rglob("*.json"))]


def literal_values(annotation):
    if annotation is bool:
        return (True, False)
    if typing.get_origin(annotation) is typing.Literal:
        return typing.get_args(annotation)
    return tuple(v for part in typing.get_args(annotation) for v in literal_values(part))


def independent_source(spec, generators):
    kind, source = spec["class"], spec["source"]
    generator = source.get("generator")
    if kind == "exact" and (source.get("R") or str(generator).lower().endswith(".r")
                            or ".r " in (source.get("kind", "").lower() + " ")
                            or source.get("kind") in {"metamorphic", "invariance"}):
        raise ValueError("Exact evidence requires an independent mathematical truth, not an R export or an invariance")
    if generator and kind in INDEPENDENT:
        if generators.setdefault(generator, kind) != kind:
            raise ValueError(f"{generator} is claimed for multiple independent oracle classes")
    return kind


def scopes(info, arguments, variants):
    from palaeokit._registry import effective_variant, option_key
    parameters = inspect.signature(info.kernel).parameters
    axes = []
    for name in info.variants:
        value = arguments.get(name, parameters[name].default)
        options = variants.get(name, [value])
        axes.append([option_key(effective_variant(info.name, name, v, arguments))
                     for v in options if v is not inspect.Parameter.empty])
    return itertools.product(*axes)


def case_scopes(info, case, step):
    args = step.get("args", {})
    variants = {}
    if info.name == "wapls":
        from palaeokit._registry import component_regime
        training = next(s["args"]["x"] for s in case["steps"] if "@" + s["id"] == args["training"])
        count = args["components"]
        # rioja profiles give independent values for each fitted lower component as well.
        profile = any(e["path"].startswith(step["id"] + ".component_performance.")
                      and isinstance(e.get("value"), list) and len(e["value"]) == count for e in case["expect"])
        variants["components"] = [component_regime(c, len(training)) for c in (range(1, count + 1) if profile else [count])]
    return scopes(info, args, variants)


def build():
    sys.path.insert(0, str(ROOT / "src"))
    from palaeokit._registry import effective_variant, load_all, option_key
    registry = load_all()
    proof = defaultdict(lambda: defaultdict(set))
    edge, opened, unknown, generators = set(), set(), set(), {}
    for path, spec in oracle_files():
        kind = independent_source(spec, generators)
        cases = spec.get("cases", ())
        for case in [*cases, *([None] if spec.get("pytest") else [])]:
            names = case.get("operation", spec.get("operation")) if case else spec["operation"]
            for name in names if isinstance(names, list) else [names]:
                if name not in registry:
                    unknown.add(str(name))
                    continue
                if spec.get("open_discrepancy"):
                    opened.add(name)
                if kind == "edge":
                    edge.add(name)
                evidence = "definition" if case and case.get("evidence") == "shared-definition" else kind
                if evidence not in REFERENCE_CLASSES or (case and (case.get("raises") or case.get("evidence") == "invariant")):
                    continue
                if case is None:
                    keys = scopes(registry[name], {}, spec.get("variants", {}))
                else:
                    checked = {item["path"].split(".")[0] for item in case.get("expect", ())}
                    keys = (key for step in case["steps"] if step["op"] == name and step.get("id", "out") in checked
                            for key in case_scopes(registry[name], case, step))
                for key in keys:
                    proof[name][key].add(evidence)
    rows, gaps = {}, {}
    order = sorted(registry.values(), key=lambda i: (DOMAINS.index(i.domain), i.module, i.kernel.__code__.co_firstlineno))
    for info in order:
        name, parameters = info.name, inspect.signature(info.kernel).parameters
        cases = proof[name]
        base = {k: p.default for k, p in parameters.items()}
        defaults = tuple(None if parameters[v].default is inspect.Parameter.empty
                         else option_key(effective_variant(name, v, base[v], base))
                         for v in info.variants)
        matches = [k for k in cases if all(d is None or d == v for d, v in zip(defaults, k))]
        for i, axis in enumerate(info.variants):
            expected = literal_values(parameters[axis].annotation)
            if name == "wapls" and axis == "components":
                expected = ("one", "intermediate", "saturated")
            missing = sorted({option_key(v) for v in expected} - {k[i] for k in cases})
            if missing:
                gaps.setdefault(name, {})[axis] = missing
        tested = name in edge and name not in opened
        verified = [k for k in cases if len(cases[k].intersection(INDEPENDENT)) >= 2 and tested]
        maturity = "verified" if matches and all(k in verified for k in matches) else "cross-checked"
        if not matches or name in gaps:
            maturity = "experimental"
        common = set.intersection(*(cases[k] for k in matches)) if matches else set()
        row = {"module": info.module, "domain": info.domain, "summary": info.summary, "keywords": list(info.keywords),
               "maturity": maturity, "evidence": [c for c in REFERENCE_CLASSES if c in common] + (["edge"] if name in edge else []),
               "stochastic": info.stochastic, "plot": info.plot is not None}
        if info.name_terms is not None:
            if not set(info.name_terms).issubset(name.split("_")):
                raise ValueError(f"Search terms must be parts of {name}")
            row["name_terms"] = info.name_terms
        if info.variants:
            row["parameters"] = info.variants
            row["variants"] = {k: tuple(c for c in REFERENCE_CLASSES if c in cases[k]) for k in sorted(cases)}
            row["edge_checked"] = tested
        rows[name] = row
    lines = ['"""GENERATED by scripts/build_index.py from the registry and oracles/. Do not edit."""', "", "INDEX = {"]
    return "\n".join([*lines, *(f"    {name!r}: {row!r}," for name, row in rows.items()), "}", ""]), rows, gaps, sorted(unknown)


def main():
    text, rows, gaps, unknown = build()
    from palaeokit._registry import load_all, option_key
    registry = load_all()
    plan = (ROOT / "docs/cycle-1-plan.md").read_text(encoding="utf-8")
    inventory = re.search(r"```inventory\n(.*?)```", plan, re.S).group(1)
    original = {op for line in inventory.strip().splitlines() for op in line.split(":",1)[1].split()}
    counts = Counter(row["maturity"] for row in rows.values())
    uncovered, original_over_cap, new_over_cap = {}, {}, {}
    for name, row in rows.items():
        if "variants" not in row:
            continue
        params = row["parameters"]
        signature = inspect.signature(registry[name].kernel).parameters
        axes = [{k[i] for k in row["variants"]} | {option_key(v) for v in literal_values(signature[p].annotation)}
                for i, p in enumerate(params)]
        reachable = 0
        for combo in itertools.product(*axes):
            selection = dict(zip(params, combo))
            if any(all(selection[k] == option_key(v) for k, v in rule.items())
                   for rule in registry[name].unreachable):
                continue
            reachable += 1
            if combo not in row["variants"]:
                uncovered.setdefault(name, []).append(combo)
        if reachable > 15:
            (original_over_cap if name in original else new_over_cap)[name] = reachable
    uncovered_valid = sum(map(len,uncovered.values()))
    over_cap = {**original_over_cap, **new_over_cap}
    unexpected_over_cap = {name: count for name, count in over_cap.items()
                           if count > COMPATIBILITY_COUNTS.get(name, 15)}
    print(json.dumps({"operations": len(rows), "maturity": counts, "uncovered_variants": gaps,
                      "uncovered_valid_tuples": uncovered_valid, "missing_tuples": {k:sorted(v) for k,v in uncovered.items()},
                      "existing_operations_over_15": original_over_cap, "new_operations_over_15": new_over_cap,
                      "amended_variant_cap_passed": not unexpected_over_cap, "unexpected_over_cap": unexpected_over_cap,
                      "unknown": unknown}, indent=1))
    if "--check" in sys.argv:
        if INDEX_PATH.read_text(encoding="utf-8") != text:
            print("Stale index: run scripts/build_index.py")
            return 1
    else:
        INDEX_PATH.write_text(text, encoding="utf-8", newline="\n")
    return int(bool(unknown or gaps or counts["experimental"] or uncovered_valid or unexpected_over_cap))


if __name__ == "__main__":
    raise SystemExit(main())
