"""R packages named by oracle files are pinned in references/r/renv.lock at the version that produced the numbers."""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = {"base", "compiler", "datasets", "graphics", "grDevices", "grid", "methods", "parallel", "splines", "stats", "stats4",
        "tcltk", "tools", "utils"}


def test_every_r_package_behind_an_oracle_is_locked_at_the_version_used():
    lock = json.loads((ROOT / "references/r/renv.lock").read_text(encoding="utf-8"))["Packages"]
    used = {}
    for path in sorted((ROOT / "oracles").rglob("*.json")):
        source = json.loads(path.read_text(encoding="utf-8")).get("source", {})
        for package, version in (source.get("packages") or {}).items():
            if package not in BASE:
                used.setdefault((package, str(version).replace("-", ".")), path.relative_to(ROOT).as_posix())
    problems = [f"{package} {version} ({path}): lock has {lock.get(package, {}).get('Version')}"
                for (package, version), path in sorted(used.items())
                if lock.get(package, {}).get("Version", "").replace("-", ".") != version]
    assert not problems, problems


def test_no_test_or_oracle_runs_r():
    """R generates oracle JSON offline; nothing collected by pytest may start it."""
    offenders = [path.name for path in (ROOT / "tests").glob("*.py") if path.name != Path(__file__).name
                 and any(token in path.read_text(encoding="utf-8") for token in ("Rscript", "rpy2", "subprocess.run([\"R\""))]
    assert not offenders, offenders


def test_exact_generators_use_only_deterministic_standard_library_math():
    checked = set()
    def audit(path):
        if path in checked:
            return
        checked.add(path)
        assert path.is_file(), path
        syntax = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(syntax):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module]
            else:
                continue
            for name in names:
                module = name.split(".")[0]
                helper = path.with_name(module + ".py")
                if helper.is_file():
                    audit(helper)
                else:
                    assert module in sys.stdlib_module_names - {"random", "secrets", "subprocess"}, (path, name)
    for path in (ROOT / "oracles").rglob("*.json"):
        spec = json.loads(path.read_text(encoding="utf-8"))
        generator = spec["source"].get("generator")
        if spec["class"] == "exact" and generator:
            assert generator.endswith(".py"), path
            audit(ROOT / generator)
