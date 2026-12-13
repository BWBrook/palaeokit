"""Contracts every registered operation must meet: inventory, generated index, typing, documentation, evidence."""

import importlib.util
import inspect
import json
import re
import typing
from pathlib import Path

import pytest

import palaeokit as pk
from palaeokit._registry import load_all

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = load_all()


def _builder():
    spec = importlib.util.spec_from_file_location("build_index", ROOT / "scripts/build_index.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def planned_inventory(cycle=3):
    block = re.search(r"```inventory\n(.*?)```", (ROOT / f"docs/cycle-{cycle}-plan.md").read_text(encoding="utf-8"), re.S).group(1)
    return {line.split(":")[0]: line.split(":")[1].split() for line in block.strip().splitlines()}


def test_generated_index_is_current():
    text, _, _, unknown = _builder().build()
    assert not unknown, f"oracle files name unregistered operations: {unknown}"
    assert (ROOT / "src/palaeokit/_index.py").read_text(encoding="utf-8") == text, "run: uv run python scripts/build_index.py"


@pytest.mark.parametrize("defect", ["missing_tuple", "unapproved_cap"])
def test_index_check_rejects_an_uncovered_tuple_or_new_cap_breach(defect, tmp_path, monkeypatch, capsys):
    builder = _builder()
    text, rows, gaps, unknown = builder.build()
    path = tmp_path / "index.py"
    path.write_text(text, encoding="utf-8", newline="\n")
    monkeypatch.setattr(builder, "INDEX_PATH", path)
    monkeypatch.setattr(builder.sys, "argv", ["build_index.py", "--check"])
    if defect == "missing_tuple":
        rows["dca"]["variants"].pop(("True", "True"))
    else:
        row = rows["redfit"]
        axis = row["parameters"].index("window")
        for name in ("extra_taper_a", "extra_taper_b"):
            for original in list(row["variants"]):
                key = list(original)
                key[axis] = name
                row["variants"][tuple(key)] = ("r",)
    monkeypatch.setattr(builder, "build", lambda: (text, rows, gaps, unknown))
    assert builder.main() == 1
    report = json.loads(capsys.readouterr().out)
    if defect == "missing_tuple":
        assert report["missing_tuples"] == {"dca": [["True", "True"]]}
        assert report["unexpected_over_cap"] == {}
    else:
        assert report["unexpected_over_cap"] == {"redfit": 16}
        assert report["missing_tuples"] == {}


def test_catalog_matches_the_committed_plan_inventory():
    planned = planned_inventory()
    previous = planned_inventory(2)
    assert set(planned) == set(previous)
    for domain, names in previous.items():
        assert set(names) <= set(planned[domain])
    catalog = pk.catalog()
    actual = {}
    for name, domain in zip(catalog.index, catalog["domain"]):
        actual.setdefault(domain, []).append(name)
    assert {domain: sorted(names) for domain, names in actual.items()} == {d: sorted(n) for d, n in planned.items()}


def test_no_experimental_operation_is_exported():
    catalog = pk.catalog()
    experimental = [name for name, tier in zip(catalog.index, catalog["maturity"]) if tier == "experimental"]
    assert not experimental, experimental


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_operation_contract(name):
    info = REGISTRY[name]
    signature = inspect.signature(info.kernel)
    assert all(p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) for p in signature.parameters.values()), "no *args/**kwargs"
    doc = inspect.getdoc(info.kernel) or ""
    assert len(doc) > 80 and ">>>" in doc, "docstring with a runnable example required"
    hints = typing.get_type_hints(info.kernel)
    for parameter in info.variants:
        assert parameter in signature.parameters and parameter in hints, f"variant {parameter} must be an annotated parameter"
    for parameter, item in signature.parameters.items():
        if isinstance(item.default, (str, bool, int, float)) and item.default is not None:
            assert parameter in hints, f"option {parameter} needs a type annotation (MCP schemas are generated from it)"
    assert info.summary and len(info.summary) <= 120
    assert pk.describe(name).maturity == pk.catalog().row(name)["maturity"]


def test_bespoke_evidence_points_at_real_tests():
    for path, spec in _builder().oracle_files():
        for node in spec.get("pytest", []):
            file, _, function = node.partition("::")
            assert (ROOT / file).is_file(), f"{path}: {file} does not exist"
            assert re.search(rf"^def {re.escape(function.split('[')[0])}\(", (ROOT / file).read_text(encoding="utf-8"), re.M), f"{path}: {node}"


def test_independent_classes_require_independent_sources():
    builder = _builder()
    generators = {}
    builder.independent_source({"class": "r", "source": {"generator": "origin.py"}}, generators)
    for source in ({"generator": "origin.py"}, {"generator": "analysis.R"}, {"kind": "metamorphic"}):
        with pytest.raises(ValueError):
            builder.independent_source({"class": "exact", "source": source}, generators)


def test_shared_definitions_cannot_promote_single_source_options():
    from palaeokit._registry import maturity_of

    for name, args in [
        ("cla", {}),
        ("spherical_summary", {"format": "trend_plunge", "projection": "schmidt"}),
        ("survival", {"method": "breslow"}),
        ("survival", {"method": "tarone_ware"}),
        ("disparity", {"data_type": "discrete"}),
        ("time_frequency", {"method": "stft", "wavelet": "morlet"}),
    ]:
        assert maturity_of(name, args) == "cross-checked"
    assert maturity_of("survival", {"method": "logrank"}) == "verified"


def test_result_tiers_follow_the_selected_option(monkeypatch):
    import json
    from oracle_runner import run_steps

    counts = pk.counts([[2, 3, 1], [1, 0, 4], [3, 5, 2]])
    assert pk.distance(counts, "bray_curtis").maturity == pk.distance(counts, "jaccard").maturity == "verified"
    assert pk.distance(counts, "raup_crick").record.maturity == "cross-checked"
    assert pk.pca(pk.hellinger(counts), matrix="covariance", constant="drop").record.maturity == "cross-checked"
    from palaeokit import _registry
    with monkeypatch.context() as patch:
        patch.setattr(_registry, "REGISTRY", {})

        @_registry.operation(domain="univariate", summary="Synthetic operation without oracle evidence")
        def unindexed():
            return pk.Result("unindexed", {"value": 0})

        with pytest.warns(pk.MaturityWarning, match="combination"):
            untested = unindexed()
    assert untested.record.maturity == "experimental"
    assert pk.mann_whitney([1, 2], [3, 4], alternative="greater", method="normal", correct=False).maturity != "experimental"
    assert pk.catalog().row("distance")["maturity"] == "cross-checked"  # metric is required
    assert pk.catalog().row("ripley_k")["maturity"] == pk.catalog().row("procrustes")["maturity"] == "cross-checked"
    for file, case_id, expected in (
        ("morphometrics/spatial.r.json", "spatstat-kest-none", "verified"),
        ("morphometrics/spatial.r.json", "spatstat-kest-isotropic", "cross-checked"),
        ("calibration/wapls.r.json", "rioja-wapls-3-loo", "cross-checked"),
        ("calibration/wapls.exact.json", "wapls-one-component-equals-wa-inverse", "verified"),
    ):
        cases = json.loads((ROOT / "oracles" / file).read_text(encoding="utf-8"))["cases"]
        case = next(c for c in cases if c["id"] == case_id)
        assert run_steps(case)["r"].record.maturity == expected
    for name in ("richness", "shannon", "simpson", "pcoa", "rarefy", "count_homogeneity", "permanova",
                 "rma", "rma_paired", "coniss"):
        assert pk.catalog().row(name)["maturity"] == "verified", name
