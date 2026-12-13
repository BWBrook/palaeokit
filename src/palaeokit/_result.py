"""Immutable labelled results, small tables and automatic provenance records."""

import hashlib
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from ._errors import Diagnostic, PalaeoError

VERSION = "1.2.0"


class FrozenDict(dict):
    """A read-only dict whose keys are also attributes."""

    def _refuse(self, *args, **kwargs):
        raise TypeError("palaeokit results are immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _refuse

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __reduce__(self):
        return (FrozenDict, (dict(self),))


def reject_masked(value):
    """A mask needs an explicit scientific decision even if its backing numbers look plausible."""
    if isinstance(value, np.ma.MaskedArray) and np.ma.is_masked(value):
        raise PalaeoError("masked_values", "Masked cells require an explicit missing-value or absence policy",
                          hint="Use None for missing measurements. Enter zero only for an observed absence.")
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        items = value.flat
    elif isinstance(value, (list, tuple, dict)):
        items = value.values() if isinstance(value, dict) else value
    else:
        return
    for item in items:
        if isinstance(item, (np.ndarray, list, tuple, dict)):
            reject_masked(item)


def freeze(value):
    """Deep-freeze plain data: arrays become read-only, lists tuples, dicts FrozenDicts."""
    if isinstance(value, np.ndarray):
        if not value.dtype.hasobject:
            base = value
            while isinstance(base, np.ndarray):
                base = base.base
            if not isinstance(base, bytes):
                return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
            return value
        if value.flags.writeable:
            value = value.copy()
            value.setflags(write=False)
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, FrozenDict):
        return value
    if isinstance(value, dict):
        return FrozenDict((key, freeze(item)) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def plain(value):
    """JSON-ready copy of a frozen value."""
    if isinstance(value, int) and value.bit_length() > 2048:
        # Hex avoids the interpreter's decimal conversion limit (at least
        # 640 digits) without changing it for any other user of the process.
        return {"$integer": hex(value)}
    if isinstance(value, Fraction):
        return {"$fraction": [plain(value.numerator), plain(value.denominator)]}
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "iubUS" or (value.dtype.kind == "f" and np.isfinite(value).all()):
            return value.tolist()
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, Diagnostic):
        return plain(value.as_dict())
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def encode_floats(value):
    """Tag non-finite floats and exceptionally large integers for JSON round trips."""
    if isinstance(value, (int, Fraction)):
        return plain(value)
    if isinstance(value, float) and not math.isfinite(value):
        return {"$float": "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"}
    if isinstance(value, dict):
        return {key: encode_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_floats(item) for item in value]
    return value


def decode_floats(value):
    if isinstance(value, dict):
        if set(value) == {"$integer"}:
            return int(value["$integer"], 16)
        if set(value) == {"$fraction"}:
            return Fraction(*decode_floats(value["$fraction"]))
        if set(value) == {"$float"}:
            return float(value["$float"])
        return {key: decode_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_floats(item) for item in value]
    return value


class Table:
    """A small immutable table: named columns of equal length and a row index.

    Columns are read-only NumPy arrays. `table["name"]` returns a column, `table.row(label)` a dict,
    `table.values` the numeric block, and `table.to_frame()` a pandas DataFrame when pandas is installed.
    """

    __slots__ = ("index", "columns", "index_name")

    def __init__(self, columns, index=None, index_name="id"):
        material = {}
        for name, column in dict(columns).items():
            reject_masked(column)
            array = np.asarray(column)
            if (isinstance(column, (list, tuple)) and array.dtype.kind in "iuf" and
                    any(isinstance(cell, (bool, np.bool_)) for cell in column)):
                array = np.asarray(column, dtype=object)
            if array.dtype.kind in "US":
                array = array.astype(object)
            material[str(name)] = freeze(array)
        lengths = {len(column) for column in material.values()}
        if len(lengths) > 1:
            raise ValueError("Table columns must have equal lengths")
        n = lengths.pop() if lengths else (0 if index is None else len(index))
        labels = tuple(str(i + 1) for i in range(n)) if index is None else tuple(index)
        if len(labels) != n:
            raise ValueError("Table index length must match its columns")
        object.__setattr__(self, "index", labels)
        object.__setattr__(self, "columns", FrozenDict(material))
        object.__setattr__(self, "index_name", index_name)

    def __setattr__(self, name, value):
        raise TypeError("palaeokit tables are immutable")

    def __reduce__(self):
        return (Table, (dict(self.columns), self.index, self.index_name))

    def __getitem__(self, name):
        return self.columns[name]

    def __len__(self):
        return len(self.index)

    def __iter__(self):
        return iter(self.columns)

    @property
    def names(self):
        return tuple(self.columns)

    @property
    def values(self):
        """Numeric columns stacked as a float array (rows by columns)."""
        numeric = [column for column in self.columns.values() if column.dtype.kind in "fiub"]
        return np.column_stack(numeric).astype(float) if numeric else np.empty((len(self), 0))

    def _row_at(self, position):
        out = {}
        for name, column in self.columns.items():
            value = column[position]
            out[name] = value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value
        return out

    def row(self, label):
        return self._row_at(self.index.index(label))

    def rows(self):
        return [{self.index_name: label, **self._row_at(i)} for i, label in enumerate(self.index)]

    def to_dict(self):
        return {"index_name": self.index_name, "index": plain(self.index),
                "columns": {name: plain(column) for name, column in self.columns.items()}}

    def to_frame(self):
        try:
            import pandas
        except ImportError as exc:
            raise PalaeoError("pandas_missing", "to_frame() needs pandas, which palaeokit does not require",
                              hint="Use .columns, .values or .to_dict(), or install pandas.") from exc
        frame = pandas.DataFrame({name: np.asarray(column) for name, column in self.columns.items()},
                                 index=pandas.Index(self.index, name=self.index_name))
        return frame

    def to_text(self, max_rows=12):
        names = [self.index_name, *self.columns]
        shown = range(len(self)) if len(self) <= max_rows else [*range(max_rows // 2), None,
                                                                 *range(len(self) - max_rows // 2, len(self))]
        lines = [names]
        for i in shown:
            lines.append(["..."] * len(names) if i is None else
                         [str(self.index[i]), *(_cell(column[i]) for column in self.columns.values())])
        widths = [max(len(line[j]) for line in lines) for j in range(len(names))]
        return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in lines)

    def __repr__(self):
        return f"Table({len(self)} rows x {len(self.columns)} columns)\n{self.to_text()}"


def _cell(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    if isinstance(value, int) and value.bit_length() > 2048:
        return f"<{value.bit_length()}-bit integer>"
    if isinstance(value, Fraction):
        return f"{_cell(value.numerator)}/{_cell(value.denominator)}"
    try:
        return str(value)
    except ValueError:
        # A tuple of replicate scores can also hit the decimal digit limit.
        if isinstance(value, (tuple, dict)):
            return str(plain(value))
        raise


def record_digest(data):
    fields = ("operation", "package", "maturity", "args", "conventions", "inputs", "rng", "parents")
    identity = {name: data[name] for name in fields}
    if identity["rng"] is not None:
        identity["rng"] = {name: data["rng"][name] for name in ("seed", "bit_generator")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _unfreeze(value):
    if isinstance(value, dict):
        return {key: _unfreeze(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unfreeze(item) for item in value]
    return value


@dataclass(frozen=True, eq=False)
class Record:
    """What produced a value: operation, resolved arguments, conventions, input hashes, RNG and lineage."""

    operation: str
    package: str
    maturity: str
    args: dict
    conventions: tuple
    inputs: dict
    rng: dict | None
    parents: dict
    id: str = ""
    payloads: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, operation, maturity, args, conventions, inputs, rng, parents, payloads):
        body = {"operation": operation, "package": f"palaeokit {VERSION}", "maturity": maturity, "args": encode_floats(args),
                "conventions": list(conventions), "inputs": inputs,
                "rng": rng,
                "parents": {name: parent.id for name, parent in parents.items()}}
        digest = record_digest(body)
        return cls(operation, body["package"], maturity, freeze(args), tuple(conventions), freeze(inputs),
                   freeze(rng), dict(parents), digest, payloads)

    def to_dict(self):
        return {"id": self.id, "operation": self.operation, "package": self.package, "maturity": self.maturity,
                "args": encode_floats(_unfreeze(self.args)), "conventions": list(self.conventions), "inputs": plain(self.inputs),
                "rng": plain(self.rng), "parents": {name: parent.id for name, parent in self.parents.items()}}

    def lineage(self):
        """Every record this one depends on, parents first, ending with this record."""
        ordered, seen = [], set()

        def visit(record):
            if record.id in seen:
                return
            seen.add(record.id)
            for parent in record.parents.values():
                visit(parent)
            ordered.append(record)

        visit(self)
        return ordered

    def __repr__(self):
        steps = " -> ".join(record.operation for record in self.lineage())
        seed = "" if self.rng is None else f", seed={self.rng['seed']}"
        return f"Record({steps}; {self.maturity}{seed}; id={self.id[:12]})"


class Provenanced:
    """Shared behaviour of results and data containers: record, warnings, diagnostics, maturity."""

    __slots__ = ()

    @property
    def maturity(self):
        return None if self.record is None else self.record.maturity

    def _with(self, **changes):
        clone = object.__new__(type(self))
        for cls in type(self).__mro__:
            for name in getattr(cls, "__slots__", ()):
                object.__setattr__(clone, name, changes[name] if name in changes else getattr(self, name))
        return clone

    def _with_record(self, record):
        return self._with(record=record)

    def save(self, directory):
        """Write this value, its lineage and its leaf inputs as a replayable bundle."""
        from ._provenance import save
        return save(self, directory)

    def plot(self, ax=None, **options):
        """Draw the standard figure for this value with matplotlib; returns (fig, ax)."""
        from ._registry import plot_result
        return plot_result(self, ax=ax, **options)


class Result(Provenanced):
    """The immutable outcome of an analysis.

    Fields are attributes (`result.p_value`) and items (`result["p_value"]`); `keys()` lists them.
    `summary()` is a readable digest, `to_dict()` is JSON-ready, `warnings` and `diagnostics` are
    tuples of coded cautions, `record` is the automatic provenance, and `plot()` draws the standard
    figure when the operation has one.
    """

    __slots__ = ("operation", "fields", "warnings", "diagnostics", "record", "headline")

    def __init__(self, operation, fields, warnings=(), diagnostics=(), headline=()):
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "fields", freeze(dict(fields)))
        object.__setattr__(self, "warnings", tuple(Diagnostic.of(item) for item in warnings))
        object.__setattr__(self, "diagnostics", tuple(Diagnostic.of(item) for item in diagnostics))
        object.__setattr__(self, "record", None)
        object.__setattr__(self, "headline", tuple(headline))

    def __setattr__(self, name, value):
        raise TypeError("palaeokit results are immutable")

    @property
    def maturity(self):
        if "maturity" in self.fields:
            return self.fields["maturity"]
        return None if self.record is None else self.record.maturity

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return object.__getattribute__(self, "fields")[name]
        except KeyError:
            raise AttributeError(f"{self.operation} result has no field {name!r}; fields are "
                                 f"{', '.join(self.fields)}") from None

    def __getitem__(self, name):
        return self.fields[name]

    def __contains__(self, name):
        return name in self.fields

    def keys(self):
        return tuple(self.fields)

    def __float__(self):
        if "value" in self.fields and isinstance(self.fields["value"], (int, float)):
            return float(self.fields["value"])
        raise TypeError(f"{self.operation} result is not a single number; use one of its fields: {', '.join(self.fields)}")

    def to_dict(self):
        return {"operation": self.operation, **{name: plain(value) for name, value in self.fields.items()},
                "warnings": [item.as_dict() for item in self.warnings],
                "diagnostics": [item.as_dict() for item in self.diagnostics],
                "record": None if self.record is None else self.record.to_dict()}

    def summary(self):
        """A short text digest: headline numbers, table previews, warnings and provenance."""
        lines = [f"{self.operation}" + ("" if self.record is None else f"  [{self.record.maturity}]")]
        order = [*self.headline, *(name for name in self.fields if name not in self.headline)]
        for name in order:
            value = self.fields[name]
            if isinstance(value, Table):
                lines.append(f"  {name}: table {len(value)} x {len(value.columns)}")
                if name in self.headline or len(value) <= 12:
                    lines.extend("    " + line for line in value.to_text().splitlines())
            elif isinstance(value, np.ndarray):
                lines.append(f"  {name}: array{value.shape}" if value.size > 8 else f"  {name}: {np.array2string(value, precision=6)}")
            elif isinstance(value, (tuple, dict)) and len(_cell(value)) > 100:
                lines.append(f"  {name}: {type(value).__name__.replace('FrozenDict', 'mapping')} of {len(value)}")
            else:
                lines.append(f"  {name}: {_cell(value)}")
        for item in self.warnings:
            lines.append(f"  warning [{item.code}]: {item.message}")
        for item in self.diagnostics:
            lines.append(f"  note [{item.code}]: {item.message}")
        if self.record is not None:
            lines.append(f"  {self.record!r}")
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()
