"""Build and inspect both archives, then test the minimal and extras wheels in fresh offline venvs.

    uv run python scripts/check_wheel.py [output.json]

The uv cache must already contain the build backend and dependencies for the running Python.
"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("matplotlib", "pandas", "pydantic", "mcp")
OFFLINE_GUARD = """import socket, sys
def offline(event, args):
    if (event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr")
            or event in ("socket.connect", "socket.sendto") and args[0].family in (socket.AF_INET, socket.AF_INET6)):
        raise RuntimeError("Internet access is disabled during wheel validation")
sys.addaudithook(offline)
"""
CORE = """
import json, sys, warnings
warnings.simplefilter("ignore")
import palaeokit as pk
assert not any(m in sys.modules for m in ("numpy", "scipy")), "import palaeokit must stay lazy"
import numpy as np
rng = np.random.default_rng(1)
x = rng.poisson(rng.gamma(0.6, 8.0, size=30), size=(24, 30)); x[:, 0] += 1
c = pk.counts(x, positions=np.arange(24.0))
groups = ["a"] * 12 + ["b"] * 12
d = pk.distance(pk.relative(c), "bray_curtis")
ran = {
  "diversity": float(pk.shannon(c).values.mean()), "rarefy": pk.rarefy(c).operation,
  "pcoa": pk.pcoa(d, dimensions=2).operation, "pca": pk.pca(pk.hellinger(c), matrix="covariance").operation,
  "hclust": pk.hclust(d, method="average").operation, "nmds": pk.nmds(d, seed=1).operation,
  "permanova": pk.permanova(d, groups, permutations=199, exchangeable=True, seed=1).operation,
  "coniss": pk.coniss(c, transform="hellinger").operation,
  "rma": pk.rma(x[:, 0] + 1.0, x[:, 1] + 2.0).operation,
  "t_test": pk.t_test(x[:12, 0], x[12:, 0]).operation,
  "rayleigh": pk.rayleigh([10, 20, 35, 50, 300, 340]).operation,
  "catalog": len(pk.catalog()),
}
try:
    pk.pcoa(d).plot()
    plot = "drew a plot without matplotlib"
except pk.PalaeoError as exc:
    plot = exc.code
print(json.dumps({"ran": ran, "plot_refusal": plot, "version": pk.__version__, "file": pk.__file__,
                  "forbidden_imported": sorted(m for m in %r if m in sys.modules)}))
""" % (FORBIDDEN,)


def sh(*args, cwd, env=None, check=True):
    environment = dict(os.environ, UV_OFFLINE="true")
    for key in ("PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        environment.pop(key, None)
    environment.update(env or {})
    result = subprocess.run(args, cwd=cwd, env=environment, capture_output=True, text=True)
    if check and result.returncode:
        raise SystemExit(f"{args[0]} failed ({result.returncode})\n{result.stdout}\n{result.stderr}")
    return result


def archives(wheel, sdist, version):
    package = ROOT / "src" / "palaeokit"
    source_files = {p.relative_to(package.parent).as_posix() for p in package.rglob("*.py")} | {"palaeokit/guide.md"}
    info = f"palaeokit-{version}.dist-info"
    metadata_files = {f"{info}/{name}" for name in ("METADATA", "WHEEL", "RECORD", "entry_points.txt", "licenses/LICENSE")}
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        wheel_ok = (len(names) == len(set(names)) and set(names) == source_files | metadata_files
                    and not any(stat.S_ISLNK(member.external_attr >> 16) for member in z.infolist()))
    prefix = f"palaeokit-{version}/"
    docs = {"docs/conventions.md", "docs/adding-operations.md", "docs/cycle-2-plan.md", "docs/cycle-3-plan.md", "CITATION.cff"}
    files = {prefix + s for s in docs | {"PKG-INFO", ".gitignore", "pyproject.toml", "README.md", "LICENSE", "LICENSE-CONTENT", "THIRD_PARTY.md"}}
    files.update(prefix + "src/" + s for s in source_files)
    with tarfile.open(sdist, "r:gz") as t:
        members = t.getmembers()
        paths = [m.name for m in members if m.isfile()]
        allowed_dirs = {str(parent) for name in files for parent in Path(name).parents}
        sdist_ok = (len(paths) == len(set(paths)) and set(paths) == files
                    and all(m.isfile() or (m.isdir() and m.name in allowed_dirs) for m in members))
    def digest(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    return {"wheel": wheel.name, "wheel_bytes": wheel.stat().st_size, "wheel_sha256": digest(wheel),
            "wheel_members_match": wheel_ok, "sdist": sdist.name, "sdist_bytes": sdist.stat().st_size,
            "sdist_sha256": digest(sdist), "sdist_members_match": sdist_ok}


def extras_suite():
    import palaeokit
    import pytest

    if shutil.which("Rscript") is not None:
        raise RuntimeError("The installed-wheel test environment must exclude Rscript")

    package = Path(palaeokit.__file__).resolve().parent
    code = pytest.main(["-c", str(ROOT / "pyproject.toml"), "-q", str(ROOT / "tests"), str(package)])
    origins = {name: sys.modules[name].__file__ for name in ("matplotlib", "mcp", "palaeokit")}
    if not all(Path(p).resolve().is_relative_to(Path(sys.prefix).resolve()) for p in origins.values()):
        raise RuntimeError(f"Unexpected wheel import locations: {origins}")
    loaded = [m for name, m in sys.modules.items() if name.startswith("palaeokit.") and getattr(m, "__file__", None)]
    if any(not Path(m.__file__).resolve().is_relative_to(package) for m in loaded):
        raise RuntimeError("The extras suite imported palaeokit source from outside the installed wheel")
    versions = {name: metadata.version(name) for name in ("numpy", "scipy", "mcp", "matplotlib")}
    print(json.dumps({"origins": origins, **versions}))
    return code


def main():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    sh("uv", "build", cwd=ROOT)
    dist = ROOT / "dist"
    wheel = dist / f"palaeokit-{version}-py3-none-any.whl"
    report = {"artifacts": archives(wheel, dist / f"palaeokit-{version}.tar.gz", version)}
    with tempfile.TemporaryDirectory(prefix="palaeokit-wheel-") as temp:
        scratch = Path(temp).resolve()
        if scratch.is_relative_to(ROOT):
            raise SystemExit("Set TMPDIR to a directory outside the checkout for wheel isolation")

        def install(name, *requirements):
            venv = scratch / name
            sh("uv", "venv", "--python", sys.executable, venv, cwd=scratch)
            python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            sh("uv", "pip", "install", "--python", python, *requirements, cwd=scratch)
            return python

        python = install("minimal", wheel)
        timer = ("import time,sys,json; t=time.perf_counter(); import palaeokit; ms=(time.perf_counter()-t)*1000; "
                 "print(json.dumps([ms,sorted(set(sys.modules)&{'numpy','scipy','matplotlib','mcp'})]))")
        imports = [json.loads(sh(python, "-I", "-c", timer, cwd=scratch).stdout) for _ in range(5)]
        timings = [ms for ms, loaded in imports]
        report["cold_import_ms"] = {"first": timings[0], "max_of_five_fresh_interpreters": max(timings)}
        report["eager_imports"] = sorted({name for _, loaded in imports for name in loaded})
        metadata_check = ("import importlib.metadata as m, json; "
                          "print(json.dumps(sorted(d.metadata['Name'].lower() for d in m.distributions())))")
        installed = json.loads(sh(python, "-I", "-c", metadata_check, cwd=scratch).stdout)
        report["minimal_environment"] = installed
        core = json.loads(sh(python, "-I", "-c", CORE, cwd=scratch).stdout)
        report["minimal_core"] = core
        full = install("extras", f"{wheel}[plot,mcp]", "pytest>=8")
        purelib = sh(full, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))", cwd=scratch).stdout.strip()
        (Path(purelib) / "sitecustomize.py").write_text(OFFLINE_GUARD)
        start = time.perf_counter()
        suite = sh(full, "-I", Path(__file__).resolve(), "--extras-suite", cwd=scratch, check=False,
                   env={"PATH": str(full.parent), "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(scratch / "matplotlib")})
        lines = suite.stdout.strip().splitlines()
        if suite.returncode:
            print(suite.stdout, suite.stderr, file=sys.stderr)
        report["extras_suite"] = {"returncode": suite.returncode, "wall_s": round(time.perf_counter() - start, 2),
                                 "summary": lines[-2] if len(lines) >= 2 else "",
                                 "installed_modules": json.loads(lines[-1]) if lines and suite.returncode == 0 else {}}
        a = report["artifacts"]
        report["gate_passed"] = (a["wheel_members_match"] and a["sdist_members_match"]
                                 and a["wheel_bytes"] < 625_000 and a["sdist_bytes"] < 750_000
                                 and installed == ["numpy", "palaeokit", "scipy"] and max(timings) < 300 and not report["eager_imports"]
                                 and core["version"] == version and Path(core["file"]).resolve().is_relative_to(scratch / "minimal")
                                 and not core["forbidden_imported"] and core["plot_refusal"] == "matplotlib_missing"
                                 and suite.returncode == 0 and report["extras_suite"]["wall_s"] < 120)
    text = json.dumps(report, indent=1)
    print(text)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text + "\n")
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(extras_suite() if sys.argv[1:] == ["--extras-suite"] else main())
