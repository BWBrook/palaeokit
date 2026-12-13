"""The operation registry: one decorator gives every function provenance, discovery and a maturity tier."""

import functools
import hashlib
import importlib
import inspect
import json
import os
import pkgutil
import secrets
import typing
import warnings
from contextvars import ContextVar
from fractions import Fraction
from dataclasses import dataclass

import numpy as np

from ._errors import MaturityWarning, PalaeoError, PalaeoWarning
from ._result import Provenanced, Record, Result, Table, reject_masked

REGISTRY = {}
_SINKS = ContextVar("palaeokit_capture", default=())
_NO_CALL = object()
_USED_SEED = ContextVar("palaeokit_used_seed", default=_NO_CALL)
INLINE_LIMIT = 16


class FileBytes(bytes):
    """Bytes read from a file argument, remembering the name they came from."""

    name = None


@dataclass
class Operation:
    name: str
    function: object
    kernel: object
    domain: str
    summary: str
    keywords: tuple
    conventions: tuple
    variants: tuple
    plot: str | None
    stochastic: bool
    files: tuple
    module: str
    unreachable: tuple = ()
    text: object = None
    name_terms: tuple | None = None


def _hash_array(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(f"{array.dtype.str}|{array.shape}|".encode())
    digest.update(array.tobytes() if array.dtype != object else
                  json.dumps(_ordered_payload(array), allow_nan=False).encode())
    return digest.hexdigest()


def _is_frame(value):
    return hasattr(value, "columns") and hasattr(value, "to_numpy")


def frame_index(value):
    idx = getattr(value, "index", None)
    if idx is None or (type(idx).__name__ == "RangeIndex" and getattr(idx, "name", None) is None
                       and getattr(idx, "start", 0) == 0 and getattr(idx, "step", 1) == 1):
        return None
    return [str(item) for item in idx]


def describe_argument(value):
    """How one argument enters a record: ('inline', json) | ('parent', record) | ('input', sha, payload)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return "inline", value
    if isinstance(value, np.generic):
        return "inline", value.item()
    if isinstance(value, Provenanced) and value.record is not None:
        return "parent", value.record
    from ._data import Positions
    if isinstance(value, Positions):
        return "input", hashlib.sha256(json.dumps(value.to_dict()).encode()).hexdigest(), value
    if isinstance(value, (bytes, bytearray)):
        return "input", hashlib.sha256(value).hexdigest(), value
    if isinstance(value, os.PathLike):
        return "inline", os.fspath(value)
    if getattr(value, "ndim", None) == 1 and callable(getattr(value, "to_frame", None)):
        value = value.to_frame()
    if _is_frame(value):
        payload = {"columns": [str(name) for name in value.columns], "values": np.asarray(value.to_numpy()),
                   "index": frame_index(value)}
        try:
            digest = hashlib.sha256((json.dumps([payload["columns"], payload["index"]]) + _hash_array(payload["values"])).encode())
        except (TypeError, ValueError) as exc:
            raise PalaeoError("invalid_argument", "DataFrame columns must contain plain serialisable values",
                              hint="Convert datetime or nullable-NA metadata columns to strings before passing the DataFrame.") from exc
        return "input", digest.hexdigest(), value
    if isinstance(value, Table):
        text = json.dumps(value.to_dict(), default=str)
        return "input", hashlib.sha256(text.encode()).hexdigest(), value
    if isinstance(value, np.ndarray):
        if value.ndim <= 1 and value.size <= INLINE_LIMIT and value.dtype.kind in "biuf":
            return "inline", value.tolist()
        return "input", _hash_array(value), value
    if isinstance(value, (dict, list, tuple, range, Fraction)):
        if isinstance(value, (list, tuple, range)) and len(value) <= INLINE_LIMIT:
            items = [v.item() if isinstance(v, np.generic) else v for v in value]
            if all(v is None or isinstance(v, (bool, int, float, str)) for v in items):
                return "inline", items
        try:
            text = json.dumps(_ordered_payload(value), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise PalaeoError("invalid_argument", "Nested arguments must contain plain data or arrays") from exc
        return "input", hashlib.sha256(text.encode()).hexdigest(), value
    if isinstance(value, Provenanced):
        return "input", value.hash, value
    raise PalaeoError("invalid_argument", f"Arguments of type {type(value).__name__} cannot be recorded",
                      hint="Pass numbers, strings, sequences, arrays, tables or palaeokit containers.")


def option_key(value):
    return str(value) if value is None or isinstance(value, (str, bool, int, np.integer)) else "<specified>"


def component_regime(count, n):
    return "one" if count == 1 else "saturated" if count == n - 1 else "intermediate"


def effective_variant(name, parameter, value, arguments):
    if name == "pgls" and parameter == "lambda_" and value in (0, 1):
        return int(value)
    if name == "glm" and parameter == "link" and value is None:
        from ._models import _LINKS
        return _LINKS[arguments.get("family", "normal")][0]
    if name == "turnover" and parameter == "correction" and value is None and arguments.get("method") == "three_timer":
        return "adjacent"
    return value


def maturity_of(name, arguments=None, result=None):
    from ._index import INDEX
    entry = INDEX.get(name, {})
    if arguments is None or "variants" not in entry:
        return entry.get("maturity", "experimental")
    selected = dict(arguments)
    if name == "wapls":
        selected["components"] = component_regime(arguments["components"], len(result.training))
    key = tuple(option_key(effective_variant(name, p, selected[p], selected)) for p in entry["parameters"])
    classes = entry["variants"].get(key, ())
    if len(set(classes) - {"definition"}) >= 2 and entry["edge_checked"]:
        return "verified"
    return "cross-checked" if classes else "experimental"


def _record(info, arguments, rng, result):
    args, inputs, parents, payloads = {}, {}, {}, {}
    for name, value in arguments.items():
        described = describe_argument(value)
        if described[0] == "inline":
            args[name] = described[1]
        elif described[0] == "parent":
            args[name] = {"$parent": described[1].id}
            parents[name] = described[1]
        else:
            args[name] = {"$input": described[1]}
            inputs[name] = described[1]
            payloads[name] = described[2]
    return Record.build(info.name, maturity_of(info.name, arguments, result), args, info.conventions, inputs, rng, parents, payloads)


def draw_seed():
    return secrets.randbits(63)


def used_seed(seed):
    """Resolve one PCG64 seed at the point where the current call actually samples."""
    resolved = _USED_SEED.get()
    if resolved is _NO_CALL:
        return draw_seed() if seed is None else int(seed)
    if resolved is None:
        resolved = draw_seed() if seed is None else int(seed)
        _USED_SEED.set(resolved)
    return resolved


def _ordered_payload(value):
    """Preserve mapping order and nonfinite input tokens through hashing and replay."""
    from ._result import encode_floats
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        entries = {str(key): _ordered_payload(item) for key, item in value.items()}
        if len(entries) == 1 and next(iter(entries)) in {"$float", "$fraction", "$integer", "$mapping"}:
            return {"$mapping": list(entries.items())}
        return entries
    if isinstance(value, (list, tuple, range)):
        return [_ordered_payload(item) for item in value]
    return encode_floats(value)


def operation(*, domain, summary, keywords=(), conventions=(), variants=(), plot=None, files=(),
              unreachable=(), text=None, name_terms=None):
    """Register a function as a palaeokit operation.

    The wrapper resolves arguments, reads file arguments to bytes, records the seed used on stochastic
    paths, attaches the automatic record to the returned value and
    re-raises its warnings through the warnings module. A text predicate identifies inline file
    contents. Each unreachable mapping identifies a partial variant assignment refused by the kernel.
    """

    def decorate(function):
        signature = inspect.signature(function)
        stochastic = "seed" in signature.parameters
        info = Operation(function.__name__, None, function, domain, summary, tuple(keywords), tuple(conventions),
                         tuple(variants), plot, stochastic, tuple(files), function.__module__.rsplit(".", 1)[-1],
                         tuple(unreachable), text, name_terms)

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            try:
                bound = signature.bind(*args, **kwargs)
            except TypeError as exc:
                missing = [name for name, item in signature.parameters.items()
                           if item.default is inspect.Parameter.empty and name not in kwargs
                           and list(signature.parameters).index(name) >= len(args)]
                if missing:
                    notes = []
                    for name in missing:
                        choices = typing.get_args(signature.parameters[name].annotation)
                        notes.append(f"{name}=" + (" (one of " + ", ".join(map(repr, choices)) + ")"
                                                   if choices and all(isinstance(c, str) for c in choices) else ""))
                    raise PalaeoError("missing_argument", f"{info.name} needs {' and '.join(notes)}",
                                      hint=("A required option has no neutral default. " if any("(" in note for note in notes) else "")
                                      + f"See palaeokit.describe('{info.name}').",
                                      missing=missing) from exc
                raise PalaeoError("invalid_call", f"{info.name}{signature}: {exc}",
                                  hint=f"See palaeokit.describe('{info.name}').") from exc
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            for value in arguments.values():
                reject_masked(value)
            for name in info.files:
                value = arguments[name]
                if isinstance(value, str) and info.text is not None and info.text(value):
                    arguments[name] = FileBytes(value.encode("utf-8"))
                elif isinstance(value, (str, os.PathLike)):
                    try:
                        with open(value, "rb") as handle:
                            data = FileBytes(handle.read())
                    except OSError as exc:
                        raise PalaeoError("unreadable_file", f"Cannot read {os.fspath(value)!r}: {exc.strerror}") from exc
                    data.name = os.path.basename(os.fspath(value))
                    arguments[name] = data
            rng = None
            if stochastic:
                seed = arguments["seed"]
                if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0):
                    raise PalaeoError("invalid_seed", "seed must be a non-negative integer or None")
                token = _USED_SEED.set(None)
                try:
                    out = function(**arguments)
                    arguments["seed"] = used = _USED_SEED.get()
                finally:
                    _USED_SEED.reset(token)
                if used is not None:
                    rng = {"seed": used, "seed_drawn": seed is None, "bit_generator": "PCG64", "numpy": np.__version__}
            else:
                out = function(**arguments)
            out = out._with_record(_record(info, arguments, rng, out))
            maturity = out.record.maturity
            if maturity == "experimental":
                warnings.warn(MaturityWarning(f"palaeokit.{info.name} has no independent oracle for this option combination"),
                              stacklevel=2)
            inherited = [item for value in arguments.values() if isinstance(value, Provenanced) for item in value.warnings]
            for item in out.warnings:
                if item not in inherited:
                    warnings.warn(PalaeoWarning(f"{info.name} [{item.code}]: {item.message}"), stacklevel=2)
            for sink in _SINKS.get():
                sink.append(out)
            return out

        info.function = wrapper
        wrapper.operation = info
        REGISTRY[info.name] = info
        return wrapper

    return decorate


def load_all():
    """Import every implementation module so the registry is complete."""
    package = importlib.import_module("palaeokit")
    for module in pkgutil.iter_modules(package.__path__):
        if module.name.startswith("_") and module.name not in {"_index", "__main__"}:
            importlib.import_module(f"palaeokit.{module.name}")
    return REGISTRY


def get(name):
    from ._index import INDEX
    if name not in REGISTRY and name in INDEX:
        importlib.import_module(f"palaeokit.{INDEX[name]['module']}")
    if name not in REGISTRY:
        import difflib
        close = difflib.get_close_matches(str(name), list(INDEX), n=5, cutoff=0.6) or list(find(str(name), limit=5).index)
        raise PalaeoError("unknown_operation", f"palaeokit has no operation {name!r}",
                          hint=f"Closest: {', '.join(close)}." if close else "See palaeokit.catalog().")
    return REGISTRY[name]


def catalog(domain: str | None = None):
    """List every operation with its domain, maturity tier and one-line summary.

    >>> import palaeokit as pk
    >>> "permanova" in pk.catalog().index
    True
    """
    from ._index import INDEX
    names = [name for name, entry in INDEX.items() if domain in (None, entry["domain"])]
    if domain is not None and not names:
        raise PalaeoError("unknown_domain", f"No domain {domain!r}",
                          hint=f"Domains: {', '.join(sorted({entry['domain'] for entry in INDEX.values()}))}.")
    return Table({"domain": [INDEX[name]["domain"] for name in names],
                  "maturity": [INDEX[name]["maturity"] for name in names],
                  "summary": [INDEX[name]["summary"] for name in names]}, index=names, index_name="name")


def find(query: str, limit: int = 8):
    """Rank operations against a free-text question such as "compare groups" or "zonation".

    >>> import palaeokit as pk
    >>> pk.find("constrained cluster stratigraphic zones").index[0]
    'coniss'
    """
    from ._index import INDEX
    def tokens(text):
        return "".join(ch if ch.isalnum() else " " for ch in text.lower()).split()

    words = [word for word in tokens(query) if len(word) > 1]
    phrase = " " + " ".join(words) + " "
    scored = []
    for name, entry in INDEX.items():
        vocabulary = tokens(f"{name} {entry['summary']} {' '.join(entry['keywords'])} {entry['domain']}")
        # Generic words in compound names can opt out of the name bonus.
        terms = entry.get("name_terms", name.split("_"))
        score = sum(3 * (word == name or word in terms) + (word in vocabulary) +
                    0.5 * any(token.startswith(word[:5]) for token in vocabulary) for word in words)
        for keyword in entry["keywords"]:
            parts = tokens(keyword)
            if len(parts) > 1 and " " + " ".join(parts) + " " in phrase:
                score += 3
        if score > 0:
            scored.append((-score, name))
    names = [name for _, name in sorted(scored)[:limit]]
    return Table({"domain": [INDEX[name]["domain"] for name in names],
                  "maturity": [INDEX[name]["maturity"] for name in names],
                  "summary": [INDEX[name]["summary"] for name in names]}, index=names, index_name="name")


def describe(name: str):
    """Signature, documentation, conventions, maturity and oracle evidence of one operation.

    >>> import palaeokit as pk
    >>> pk.describe("shannon").maturity
    'verified'
    """
    from ._index import INDEX
    info = get(name)
    entry = INDEX.get(name, {})
    return Result("describe", {
        "name": name, "signature": f"{name}{inspect.signature(info.kernel)}", "domain": info.domain,
        "maturity": entry.get("maturity", "experimental"), "evidence": tuple(entry.get("evidence", ())),
        "variants": [{"options": dict(zip(entry["parameters"], key)), "evidence": values,
                      "maturity": "verified" if len(set(values) - {"definition"}) >= 2 and entry["edge_checked"] else "cross-checked"}
                     for key, values in entry.get("variants", {}).items()],
        "conventions": info.conventions, "stochastic": info.stochastic, "has_plot": info.plot is not None,
        "doc": inspect.getdoc(info.kernel) or info.summary}, headline=("signature", "maturity"))


def plot_result(result, ax=None, **options):
    name = result.operation
    info = None if name is None else get(name)
    target = None if info is None else info.plot
    if target is None:
        raise PalaeoError("no_plot", f"{name or type(result).__name__} has no standard plot",
                          hint="Its arrays and tables are plain NumPy; plot them directly.")
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise PalaeoError("matplotlib_missing", "Plotting needs matplotlib",
                          hint="Install it with: pip install 'palaeokit[plot]'.") from exc
    module, function = target.split(":")
    return getattr(importlib.import_module(f"palaeokit.plots.{module}"), function)(result, ax=ax, **options)
