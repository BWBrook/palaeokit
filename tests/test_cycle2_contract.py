"""Cycle 2 contracts for cross-version scientific replay and analysis discovery."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

import palaeokit as pk


BUNDLES = Path(__file__).parent / "fixtures" / "v1.0.0-bundles"


@pytest.mark.parametrize("name", ["seeded-lineage", "landmarks-2d", "maturity-upgrade", "stochastic-mc"])
def test_replay_released_v1_bundle(name):
    import scipy

    bundle = BUNDLES / name
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["package"] == "palaeokit 1.0.0"
    rtol = 1e-8 if scipy.__version__ != manifest["environment"].get("scipy") else 1e-9
    result = pk.replay(bundle, rtol=rtol)
    assert result.ok, result.differences
    assert set(result.step_ids) == set(manifest["steps"])
    assert all(old != new for old, new in result.step_ids.items())
    assert all(item["problem"] == "added" for item in result.added)


def test_replay_distinguishes_added_and_changed_science(tmp_path):
    archived = tmp_path / "old"
    shutil.copytree(BUNDLES / "maturity-upgrade", archived, copy_function=shutil.copyfile)
    path = archived / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    name = f"results/{manifest['outputs'][0]}.json"
    saved = archived / name
    body = json.loads(saved.read_text(encoding="utf-8"))
    del body["z"]
    body["statistic"] += 1
    saved.write_text(json.dumps(body), encoding="utf-8")
    manifest["files"][name] = {"sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
                               "bytes": saved.stat().st_size}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    report = pk.replay(archived)
    assert not report.ok
    assert any(item["field"] == "statistic" for item in report.differences)
    assert any(item["field"] == "z" for item in report.added)


def test_historical_permutation_metadata_must_match_the_recorded_environment(tmp_path, monkeypatch):
    import numpy as np

    archived = tmp_path / "old"
    shutil.copytree(BUNDLES / "seeded-lineage", archived, copy_function=shutil.copyfile)
    path = archived / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.setattr(np, "__version__", "2.5.99")
    report = pk.replay(archived)
    assert report.ok, report.differences
    assert report.environment_changes["numpy"] == {"recorded": manifest["environment"]["numpy"], "current": "2.5.99"}

    name = f"results/{manifest['outputs'][-1]}.json"
    saved = archived / name
    body = json.loads(saved.read_text(encoding="utf-8"))
    body["permutation"]["numpy_version"] = "inconsistent with manifest"
    saved.write_text(json.dumps(body), encoding="utf-8")
    manifest["files"][name] = {"sha256": hashlib.sha256(saved.read_bytes()).hexdigest(), "bytes": saved.stat().st_size}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    report = pk.replay(archived)
    assert not report.ok
    assert any(item["field"] == "permutation.numpy_version" for item in report.differences)


@pytest.mark.parametrize(("question", "operation"), [
    ("related species regression", "pgls"),
    ("red noise spectrum", "redfit"),
    ("thin plate spline", "tps"),
    ("detrended correspondence", "dca"),
])
def test_find_new_analyses(question, operation):
    assert operation in pk.find(question, limit=3).index


def test_r_oracle_sources_match_the_project_lock():
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "references/r/renv.lock").read_text(encoding="utf-8"))
    for path in (root / "oracles").rglob("*.r.json"):
        source = json.loads(path.read_text(encoding="utf-8"))["source"]
        if path.name == "community-base-r.r.json":
            assert source["packages"] == {"stats": "4.6.1"} and "4.6.1" in source["R"]
            continue
        if "cycle2" in path.name or path.name.startswith("spectral-"):
            assert lock["R"]["Version"] in source["R"] and source["packages"], path
        for name, version in source.get("packages", {}).items():
            assert lock["Packages"][name]["Version"].replace("-", ".") == version, (path, name)
