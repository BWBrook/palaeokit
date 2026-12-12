"""Every recipe runs, stays within 40 lines, and reproduces its recorded key numbers."""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RECIPES = sorted([*ROOT.glob("recipes/past/case*.py"), *ROOT.glob("recipes/analyses/[a-z]*.py")])
EXPECTED = {}
for folder in ("past", "analyses"):
    if (ROOT / "recipes" / folder / "expected.json").is_file():
        EXPECTED.update({f"{folder}/{name}": entry for name, entry in
                         json.loads((ROOT / "recipes" / folder / "expected.json").read_text()).items()})
sys.path.insert(0, str(ROOT / "recipes/past"))   # both folders hold the same small _data helper


def test_recipe_inventory():
    cases = sorted(int(path.name[4:6]) for path in ROOT.glob("recipes/past/case*.py"))
    assert cases == [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13], "12 legacy cases: all but 6 (cladistics) and 14 (unitary associations)"
    analyses = sorted(path.stem for path in ROOT.glob("recipes/analyses/[a-z]*.py"))
    assert (ROOT / "recipes/past/_data.py").read_text() == (ROOT / "recipes/analyses/_data.py").read_text()
    assert analyses == ["coed_duon_llanvirn", "dielasma", "fossil_limpets", "lake_selina", "lake_selina_zonation",
                        "pollen_media", "tas_surface"]


@pytest.mark.parametrize("path", RECIPES, ids=[path.relative_to(ROOT / "recipes").as_posix() for path in RECIPES])
def test_recipe(path):
    from _data import MissingDataset
    lines = path.read_text().splitlines()
    assert len(lines) <= 40, f"{path.name} has {len(lines)} lines"
    assert "palaeokit" in path.read_text() and "import scipy" not in path.read_text()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    try:
        from palaeokit._errors import MaturityWarning, PalaeoWarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PalaeoWarning)
            warnings.simplefilter("error", MaturityWarning)
            spec.loader.exec_module(module)
            got = module.main()
    except MissingDataset as exc:
        pytest.skip(f"dataset not fetched: {exc}")
    assert isinstance(got, dict) and got
    key = path.relative_to(ROOT / "recipes").as_posix()
    assert key in EXPECTED, f"no recorded expectation for {key}"
    for item in EXPECTED[key]["checks"]:
        value = got[item["key"]]
        if "equals" in item:
            assert value == item["equals"], f"{key}:{item['key']} = {value!r}"
        else:
            assert np.allclose(np.asarray(value, float), np.asarray(item["value"], float), rtol=item.get("rtol", 0), atol=item.get("atol", 0)), (
                f"{key}:{item['key']} = {value!r}, expected {item['value']!r} ({item['source']})")
