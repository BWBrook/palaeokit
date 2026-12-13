"""Opt-in durable provenance: bundles derived from automatic records, offline inspection and replay.

Nothing here is needed for ordinary use. `save(result, directory)` or `with capture(directory):`
writes the records behind one or many results, the leaf inputs they consumed and the values they
produced, with a SHA-256 manifest. `inspect_bundle` checks integrity without running anything;
`replay` reruns every step from the stored inputs and compares the numbers.
"""

import base64
import contextlib
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import scipy

from ._errors import PalaeoError
from ._pipeline import read_confined
from ._registry import _SINKS, FileBytes, _is_frame, _ordered_payload, describe_argument, get
from ._result import VERSION, Provenanced, Result, Table, decode_floats, plain, record_digest

FORMAT = "palaeokit-bundle/1"


def _encode(payload):
    """A JSON-ready, type-tagged copy of a leaf input."""
    from ._data import Container, Positions
    from ._tree import Tree
    from ._specialist_data import Characters, Sections
    if isinstance(payload, (Characters, Sections)):
        return {"type": payload.kind, "state": payload.to_dict()}
    if isinstance(payload, Tree):
        return {"type": "tree", "state": payload.to_dict()}
    if isinstance(payload, (bytes, bytearray)):
        return {"type": "bytes", "name": getattr(payload, "name", None), "base64": base64.b64encode(bytes(payload)).decode()}
    if isinstance(payload, np.ndarray):
        if payload.dtype == object:
            return {"type": "array", "dtype": payload.dtype.str, "shape": list(payload.shape),
                    "data": _ordered_payload(payload)}
        return {"type": "array", "dtype": payload.dtype.str, "shape": list(payload.shape),
                "data": payload.tolist() if payload.dtype.kind != "f" else [float.hex(v) for v in payload.ravel().tolist()]}
    if isinstance(payload, Container):
        return {"type": "container", "state": payload.to_dict()}
    if isinstance(payload, Positions):
        return {"type": "positions", "state": payload.to_dict()}
    if isinstance(payload, Table):
        return {"type": "table", "state": payload.to_dict()}
    if getattr(payload, "ndim", None) == 1 and callable(getattr(payload, "to_frame", None)):
        payload = payload.to_frame()
    if _is_frame(payload):
        from ._registry import frame_index
        return {"type": "frame", "columns": [str(c) for c in payload.columns], "index": frame_index(payload),
                "values": _encode(np.asarray(payload.to_numpy()))}
    return {"type": "json", "value": _ordered_payload(payload)}


class _Frame:
    """A minimal stand-in for a DataFrame argument when a bundle is replayed without pandas."""

    def __init__(self, columns, index, values):
        self.columns, self._values = list(columns), values
        if index is not None:
            self.index = list(index)

    def to_numpy(self):
        return self._values

    def __getitem__(self, key):
        if isinstance(key, list):
            return _Frame(key, getattr(self, "index", None), self._values[:, [self.columns.index(name) for name in key]])
        return self._values[:, self.columns.index(key)].tolist()


def _decode_payload(value):
    if isinstance(value, list):
        return [_decode_payload(item) for item in value]
    if isinstance(value, dict):
        if set(value) == {"$mapping"}:
            return {key: _decode_payload(item) for key, item in value["$mapping"]}
        if set(value) not in ({"$float"}, {"$integer"}, {"$fraction"}):
            return {key: _decode_payload(item) for key, item in value.items()}
    return decode_floats(value)


def _decode(item):
    from ._data import KINDS, Positions, _rebuild
    kind = item["type"]
    if kind in ("characters", "sections"):
        from ._specialist_data import Characters, Sections
        return (Characters if kind == "characters" else Sections).from_dict(item["state"])
    if kind == "tree":
        from ._tree import Tree
        return Tree.from_dict(item["state"])
    if kind == "bytes":
        data = FileBytes(base64.b64decode(item["base64"], validate=True))
        data.name = item["name"]
        return data
    if kind == "array":
        dtype = np.dtype(item["dtype"])
        flat = [float.fromhex(v) for v in item["data"]] if dtype.kind == "f" else _decode_payload(item["data"])
        return np.asarray(flat, dtype=dtype).reshape(item["shape"])
    if kind == "container":
        state = item["state"]
        if state["kind"] in KINDS:
            return _rebuild(KINDS[state["kind"]], state)
        from ._morphometrics import Landmarks, Outlines, _rebuild_shape
        return _rebuild_shape({"landmarks": Landmarks, "outlines": Outlines}[state["kind"]], state)
    if kind == "table":
        state = item["state"]
        return Table(state["columns"], state["index"], state["index_name"])
    if kind == "positions":
        return Positions(**item["state"])
    if kind == "frame":
        return _Frame(item["columns"], item["index"], _decode(item["values"]))
    if kind == "json":
        return _decode_payload(item["value"])
    raise ValueError(f"Unknown snapshot type {kind!r}")


def _value_dict(value):
    return plain(value.to_dict() if isinstance(value, Provenanced) else value)


def _write(path, data):
    with path.open("xb") as handle:
        handle.write(data)
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _dump(value):
    return (json.dumps(value, allow_nan=False, indent=1) + "\n").encode()


def save(values, directory):
    """Write one result (or several) as a self-contained, replayable bundle.

    The bundle holds every record in the lineage, the leaf inputs by SHA-256, each recorded value and
    a manifest of file hashes. Returns the bundle path.

    >>> import palaeokit as pk, tempfile
    >>> r = pk.shannon(pk.counts([[10, 5, 1]]))
    >>> pk.replay(pk.save(r, tempfile.mkdtemp() + "/bundle")).ok
    True
    """
    items = [values] if isinstance(values, Provenanced) else list(values)
    if not items or any(not isinstance(item, Provenanced) or item.record is None for item in items):
        raise PalaeoError("nothing_to_save", "save() takes palaeokit results or containers that carry a record")
    root = Path(directory).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise PalaeoError("bundle_exists", f"{root} is not empty", hint="Choose a new directory; bundles are never overwritten.")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".palaeokit-", dir=root) as staging:
        bundle = Path(staging)
        if any(p != bundle for p in root.iterdir()):
            raise PalaeoError("bundle_exists", f"{root} is in use")
        _write_bundle(items, bundle)
        with ExitStack() as rollback:
            for name in ("inputs", "results", "records.json", "manifest.json"):
                published = (bundle / name).rename(root / name)
                rollback.callback(published.rename, bundle / name)
            rollback.pop_all()
    return str(directory)


def _write_bundle(items, root):
    (root / "inputs").mkdir()
    (root / "results").mkdir()
    records, outputs = {}, {}
    for item in items:
        for record in item.record.lineage():
            if not _digest(record.id) or record_digest(record.to_dict()) != record.id:
                raise PalaeoError("invalid_record", "Cannot save a record with inconsistent identity")
            records.setdefault(record.id, record)
        outputs[item.record.id] = item
    files = {}
    for record in records.values():
        for name, digest in record.inputs.items():
            payload = record.payloads[name]
            if not _digest(digest) or describe_argument(payload)[1] != digest:
                raise PalaeoError("input_changed", f"Input {name!r} of {record.operation} was modified after the call",
                                  hint="Save before mutating arrays, or rerun the analysis.")
            relative = f"inputs/{digest}.json"
            if relative not in files:
                files[relative] = _write(root / relative, _dump(_encode(payload)))
    for record_id, item in outputs.items():
        files[f"results/{record_id}.json"] = _write(root / f"results/{record_id}.json", _dump(_value_dict(item)))
    files["records.json"] = _write(root / "records.json", _dump([record.to_dict() for record in records.values()]))
    manifest = {"format": FORMAT, "package": f"palaeokit {VERSION}", "steps": list(records), "outputs": list(outputs),
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                "platform": platform.platform(), "executable": os.path.basename(sys.executable)},
                "files": files}
    _write(root / "manifest.json", _dump(manifest))


@contextlib.contextmanager
def capture(directory):
    """Record every palaeokit result created inside the block and write them as one bundle on exit.

    >>> import palaeokit as pk, tempfile
    >>> with pk.capture(tempfile.mkdtemp() + "/run") as run:
    ...     d = pk.distance(pk.counts([[4, 1, 0], [1, 4, 2], [0, 2, 6]]), "bray_curtis")
    ...     tree = pk.hclust(d, method="average")
    >>> pk.inspect_bundle(run.path).n_steps
    3
    """
    sink = []
    session = _Capture(directory, sink)
    token = _SINKS.set((*_SINKS.get(), sink))
    try:
        yield session
    finally:
        _SINKS.reset(token)
    if sink:
        save(sink, directory)
        session.written = True


class _Capture:
    def __init__(self, directory, sink):
        self.path, self._sink, self.written = str(directory), sink, False

    @property
    def results(self):
        return tuple(self._sink)


_DIGEST = re.compile(r"[0-9a-f]{64}")
_MEMBER = re.compile(r"(?:inputs|results)/[0-9a-f]{64}\.json|records\.json")


def _digest(value):
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _load(directory):
    root = Path(directory).resolve()
    try:
        manifest = json.loads(read_confined("manifest.json", root))
        if manifest["format"] != FORMAT:
            raise ValueError("unsupported bundle format")
        files, steps, outputs = manifest["files"], manifest["steps"], manifest["outputs"]
        if (not isinstance(files, dict) or not isinstance(steps, list) or not isinstance(outputs, list)
                or not isinstance(manifest["environment"], dict) or not isinstance(manifest["package"], str)):
            raise ValueError("invalid manifest fields")
    except (KeyError, TypeError, ValueError, PalaeoError) as exc:
        raise PalaeoError("invalid_bundle", "Cannot read a valid palaeokit manifest in the bundle directory") from exc
    problems, content, records = [], {}, []

    def problem(name, reason):
        problems.append({"file": name, "problem": reason})

    if (not outputs or not all(_digest(i) for i in steps + outputs)
            or len(set(steps)) != len(steps) or len(set(outputs)) != len(outputs) or not set(outputs) <= set(steps)):
        problem("manifest.json", "invalid step or output IDs")
    else:
        required = {"records.json", *(f"results/{i}.json" for i in outputs)}
        for name in sorted(required - files.keys()):
            problem(name, "required member missing from manifest")
        if {name for name in files if name.startswith("results/")} != required - {"records.json"}:
            problem("manifest.json", "declared outputs differ from result members")
    for name, entry in files.items():
        if (not _MEMBER.fullmatch(name) or not isinstance(entry, dict) or not _digest(entry.get("sha256"))
                or type(entry.get("bytes")) is not int or entry["bytes"] < 0):
            problem(name, "invalid member or checksum")
    if not problems:
        for name, entry in files.items():
            path = root / name
            if path.is_symlink() or path.parent.is_symlink():
                problem(name, "symbolic link")
                continue
            try:
                data = read_confined(name, root)
            except PalaeoError:
                problem(name, "missing or outside bundle")
                continue
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                problem(name, "sha256 mismatch")
            elif len(data) != entry["bytes"]:
                problem(name, "byte count mismatch")
            else:
                try:
                    content[name] = json.loads(data)
                except (UnicodeError, ValueError):
                    problem(name, "invalid JSON")
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_symlink() or p.is_file()}
    for name in sorted(present - files.keys() - {"manifest.json"}):
        problem(name, "not in manifest")
    if not problems:
        try:
            records = content["records.json"]
            if [r["id"] for r in records] != steps:
                raise ValueError("record IDs differ from manifest step order")
            seen, used_parents, snapshots = set(), set(), set()
            for r in records:
                if not isinstance(r["args"], dict) or not isinstance(r["operation"], str):
                    raise ValueError("invalid record arguments or operation")
                if r["package"] != manifest["package"]:
                    raise ValueError("record package differs from manifest")
                info = get(r["operation"])
                inputs, parents = {}, {}
                for name, value in r["args"].items():
                    if isinstance(value, dict) and set(value) == {"$input"}:
                        key = value["$input"]
                        if not _digest(key) or f"inputs/{key}.json" not in files:
                            raise ValueError("invalid or undeclared input snapshot")
                        inputs[name] = key
                        snapshots.add(f"inputs/{key}.json")
                    elif isinstance(value, dict) and set(value) == {"$parent"}:
                        if not _digest(value["$parent"]) or value["$parent"] not in seen:
                            raise ValueError("unknown parent record")
                        parents[name] = value["$parent"]
                    elif name in info.files and isinstance(value, str):
                        raise ValueError("file-reading steps require embedded data")
                if inputs != r["inputs"] or parents != r["parents"]:
                    raise ValueError("record input or parent declarations differ")
                if (not isinstance(r["maturity"], str) or
                        (r["rng"] is not None and (not isinstance(r["rng"], dict)
                         or not {"seed", "seed_drawn", "numpy", "bit_generator"} <= r["rng"].keys()))):
                    raise ValueError("invalid record metadata")
                if record_digest(r) != r["id"]:
                    raise ValueError("record identity differs from its content")
                seen.add(r["id"])
                used_parents.update(parents.values())
            if seen - used_parents - set(outputs):
                raise ValueError("a terminal record is missing its declared output")
            if snapshots != {name for name in files if name.startswith("inputs/")}:
                raise ValueError("snapshot members differ from record references")
        except (KeyError, TypeError, ValueError, PalaeoError) as exc:
            problem("records.json", str(exc))
            records = []
    return root, manifest, problems, records, content


def inspect_bundle(directory: str):
    """Check a bundle offline: manifest hashes, steps and recorded environment. Nothing is rerun.

    Returns a Result with `intact`, `problems`, a `steps` table (operation, maturity, seed) and the
    recorded environment.
    """
    root, manifest, problems, records, _ = _load(directory)
    steps = Table({"operation": [r["operation"] for r in records], "maturity": [r["maturity"] for r in records],
                   "seed": [None if r["rng"] is None else r["rng"]["seed"] for r in records],
                   "saved_output": [r["id"] in manifest["outputs"] for r in records]},
                  index=[r["id"][:12] for r in records], index_name="record")
    return Result("inspect_bundle", {"intact": not problems, "n_steps": len(records), "steps": steps,
                                     "problems": tuple(problems), "package": manifest["package"],
                                     "environment": manifest["environment"], "path": str(root)},
                  headline=("intact", "n_steps", "steps"))


def _compare(expected, actual, path, rtol, atol, out):
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(actual.keys() - expected.keys()):
            out.append((path + [key], "unexpected", math.inf))
        for key in expected:
            if key not in actual:
                out.append((path + [key], "missing", math.inf))
            else:
                _compare(expected[key], actual[key], path + [key], rtol, atol, out)
        return
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            out.append((path, "length", math.inf))
            return
        if expected and all(isinstance(v, float) or v is None for v in expected + actual) \
                and any(v is not None for v in expected):
            a = np.asarray([np.nan if v is None else v for v in expected], float)
            b = np.asarray([np.nan if v is None else v for v in actual], float)
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                out.append((path, "missing values moved", math.inf))
                return
            if not np.array_equal(a[np.isinf(a) | np.isinf(b)], b[np.isinf(a) | np.isinf(b)]):
                out.append((path, "infinite values changed", math.inf))
                return
            present = ~np.isnan(a) & ~np.isinf(a)
            excess = np.abs(a[present] - b[present]) - atol - rtol * np.abs(a[present])
            if excess.size and float(excess.max()) > 0:
                out.append((path, "values", float(np.max(np.abs(a[present] - b[present])))))
            return
        for i, (left, right) in enumerate(zip(expected, actual)):
            _compare(left, right, path + [str(i)], rtol, atol, out)
        return
    if isinstance(expected, float) and isinstance(actual, float):
        if not abs(expected - actual) <= atol + rtol * abs(expected):
            out.append((path, "value", abs(expected - actual)))
        return
    if expected != actual or type(expected) is not type(actual):
        out.append((path, "changed", math.inf))


def _compare_replayed_record(record, current, mapped, found):
    args = dict(record["args"])
    parents = {name: mapped[parent] for name, parent in record["parents"].items()}
    for name, parent in parents.items():
        args[name] = {"$parent": parent}
    for key, expected in (("operation", record["operation"]), ("args", args), ("parents", parents),
                          ("inputs", record["inputs"]), ("rng", record["rng"])):
        _compare(expected, current[key], ["record", key], 0, 0, found)
    previous = record["conventions"]
    current_conventions = current["conventions"]
    if any(item not in current_conventions for item in previous):
        found.append((["record", "conventions"], "missing convention", math.inf))


def _align_sign_arbitrary_axes(operation, expected, actual):
    """Align sign-arbitrary PCoA eigenvector columns while keeping positive_gram and eigenvalues untouched."""
    if operation != "pcoa":
        return actual
    exp_scores, act_scores = expected.get("scores"), actual.get("scores")
    if not (isinstance(exp_scores, dict) and isinstance(act_scores, dict)):
        return actual
    exp_cols, act_cols = exp_scores.get("columns"), act_scores.get("columns")
    if not (isinstance(exp_cols, dict) and isinstance(act_cols, dict)):
        return actual
    aligned = dict(act_cols)
    changed = False
    for name, act_col in act_cols.items():
        exp_col = exp_cols.get(name)
        if not (isinstance(exp_col, list) and isinstance(act_col, list) and len(exp_col) == len(act_col) and exp_col):
            continue
        if all(isinstance(v, (int, float)) for v in exp_col + act_col):
            a = np.asarray(exp_col, float)
            b = np.asarray(act_col, float)
            if float(np.max(np.abs(a + b))) < float(np.max(np.abs(a - b))):
                aligned[name] = [-v for v in act_col]
                changed = True
    if not changed:
        return actual
    return {**actual, "scores": {**act_scores, "columns": aligned}}


def _historical_runtime_fields(expected, actual, archived, runtime):
    """Compare named software labels to their own environments, preserving every scientific field."""
    actual = actual.copy()
    for group in ("permutation", "randomization", "bootstrap"):
        before, after = expected.get(group), actual.get(group)
        if not isinstance(before, dict) or not isinstance(after, dict):
            continue
        for library, current in runtime.items():
            key = library + "_version"
            if key in before and before[key] == archived.get(library) and after.get(key) == current:
                actual[group] = {**actual[group], key: before[key]}
    return actual


def replay(directory: str, rtol: float = 1e-9, atol: float = 1e-12):
    """Rerun every step of a bundle from its stored inputs and compare with the stored results.

    Integers, strings and structure must match exactly; floats within `rtol` and `atol`. Returns a
    Result with `ok`, a `steps` table and any `differences`. Cross-version replay also reports
    `step_ids`, additive fields in `added` and recorded versus current library versions in
    `environment_changes`. Integrity problems are refused first.
    """
    _, manifest, problems, records, content = _load(directory)
    if problems:
        raise PalaeoError("bundle_corrupt", "Bundle files do not match the manifest; refusing to replay", problems=problems)
    cross_version = manifest["package"] != f"palaeokit {VERSION}"
    if cross_version:
        import scipy
        runtime = {"numpy": np.__version__, "scipy": scipy.__version__}
        archived = manifest["environment"]
        env_changes = {key: {"recorded": archived[key], "current": value} for key, value in runtime.items()
                       if key in archived and archived[key] != value}
    produced, mapped, rows, differences, additions = {}, {}, [], [], []
    for record in records:
        info = get(record["operation"])
        arguments = {}
        for name, value in record["args"].items():
            if isinstance(value, dict) and set(value) == {"$parent"}:
                arguments[name] = produced[value["$parent"]]
            elif isinstance(value, dict) and set(value) == {"$input"}:
                key = value["$input"]
                try:
                    arguments[name] = _decode(content[f"inputs/{key}.json"])
                    if describe_argument(arguments[name])[1] != key:
                        raise ValueError("input content digest changed")
                except (KeyError, TypeError, ValueError, PalaeoError) as exc:
                    raise PalaeoError("bundle_corrupt", "Invalid embedded input snapshot", input=key) from exc
            else:
                arguments[name] = decode_floats(value)
            if name in info.files and isinstance(arguments[name], (str, os.PathLike)):
                raise PalaeoError("bundle_corrupt", "Replay requires embedded data for file arguments")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = info.function(**arguments)
        produced[record["id"]] = out
        status, found = "rerun", []
        current = out.record.to_dict()
        if current["rng"] is not None and record["rng"] is not None:
            current["rng"]["seed_drawn"] = record["rng"]["seed_drawn"]
            if not cross_version or (record["rng"]["numpy"] == archived.get("numpy")
                                     and current["rng"]["numpy"] == runtime["numpy"]):
                current["rng"]["numpy"] = record["rng"]["numpy"]
        if cross_version:
            _compare_replayed_record(record, current, mapped, found)
        elif out.record.id != record["id"]:
            found.append((["record"], "record id changed", math.inf))
        mapped[record["id"]] = out.record.id
        if record["id"] in manifest["outputs"]:
            actual = _value_dict(out)
            expected = content[f"results/{record['id']}.json"]
            if "record" in actual:
                actual["record"] = current
            if cross_version and "record" in expected and "record" in actual:
                if expected["record"] != record:
                    found.append((["record"], "stored output record differs from lineage", math.inf))
                expected = {k: v for k, v in expected.items() if k != "record"}
                actual = {k: v for k, v in actual.items() if k != "record"}
            if cross_version:
                actual = _historical_runtime_fields(expected, actual, archived, runtime)
            actual = _align_sign_arbitrary_axes(record["operation"], expected, actual)
            _compare(expected, actual, [], rtol, atol, found)
            status = "matched"
        if cross_version:
            additions.extend({"record": record["id"], "operation": record["operation"],
                              "field": ".".join(path), "problem": "added"}
                             for path, problem, _ in found if problem == "unexpected")
            found = [item for item in found if item[1] != "unexpected"]
        if found:
            status = "differs"
        rows.append((record["id"][:12], record["operation"], status, max((d[2] for d in found), default=0.0)))
        differences += [{"record": record["id"][:12], "operation": record["operation"], "field": ".".join(path),
                         "problem": problem, "max_abs_difference": delta} for path, problem, delta in found]
    steps = Table({"operation": [row[1] for row in rows], "status": [row[2] for row in rows],
                   "max_abs_difference": [row[3] for row in rows]}, index=[row[0] for row in rows], index_name="record")
    return Result("replay", {"ok": not differences, "n_steps": len(rows), "steps": steps, "differences": tuple(differences),
                             **({"added": tuple(additions), "step_ids": mapped, "environment_changes": env_changes}
                                if cross_version else {}),
                             "tolerance": {"rtol": rtol, "atol": atol}, "recorded_environment": manifest["environment"]},
                  headline=("ok", "steps"))
