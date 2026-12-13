"""Immutable matrices for systematics and multi-section biostratigraphy.

State distinctions follow the NEXUS standard (Maddison, Swofford & Maddison,
1997). Section and event conventions follow the PAST 5.4 manual, pp. 14–16,
282, 287 and 289, with explicit nulls for unobserved endpoints.
"""

from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from numbers import Integral, Real
import re

import numpy as np

from ._data import labels
from ._errors import PalaeoError, guard_bytes, option
from ._result import Provenanced, decode_floats, plain, reject_masked


def _restore(cls, state, record):
    return cls.from_dict(state)._with_record(record)


def _canonical(state):
    return json.dumps(state, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))


class _Matrix(Provenanced):
    __slots__ = ("values", "taxa", "_digest", "record")
    warnings = diagnostics = ()

    def _init(self, **fields):
        if hasattr(self, "_digest"):
            raise TypeError("palaeokit matrices are immutable")
        for key, value in fields.items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, "record", None)
        digest = hashlib.sha256(_canonical(self.to_dict()).encode()).hexdigest()
        object.__setattr__(self, "_digest", digest)

    def __setattr__(self, name, value):
        raise TypeError("palaeokit matrices are immutable")

    def __delattr__(self, name):
        raise TypeError("palaeokit matrices are immutable")

    def __len__(self):
        return len(self.values)

    @property
    def shape(self):
        return len(self.values), len(self.values[0])

    @property
    def hash(self):
        return self._digest

    @property
    def operation(self):
        return None if self.record is None else self.record.operation

    def to_dict(self):
        fields = ("values", "taxa", *self.__slots__)
        return {"kind": self.kind, **{name: plain(getattr(self, name)) for name in fields}}

    @classmethod
    def from_dict(cls, state):
        try:
            if isinstance(state, dict) and state.get("kind") == cls.kind:
                out = cls(**{k: decode_floats(v) if k == "weights" else v for k, v in state.items() if k != "kind"})
                if _canonical(out.to_dict()) == _canonical(state):
                    return out
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            raise PalaeoError("invalid_snapshot", f"Malformed {cls.kind} state") from exc
        raise PalaeoError("invalid_snapshot", f"Expected canonical {cls.kind} state")

    def __reduce__(self):
        return _restore, (type(self), self.to_dict(), self.record)


def _items(values, role):
    if isinstance(values, (str, bytes, dict, set, frozenset)):
        raise PalaeoError("invalid_matrix", f"Supply an ordered sequence for {role}")
    try:
        return tuple(values)
    except TypeError as exc:
        raise PalaeoError("invalid_matrix", f"Supply an ordered sequence for {role}") from exc


def _rows(values):
    reject_masked(values)
    matrix = _items(values, "rows")
    if not matrix:
        raise PalaeoError("empty_matrix", "Supply at least one row")
    first = _items(matrix[0], "columns")
    width = len(first)
    guard_bytes(len(matrix) * width * 48, "specialist matrix")
    rows = (first, *(_items(row, "columns") for row in matrix[1:]))
    if not width or any(len(row) != width for row in rows):
        raise PalaeoError("invalid_matrix", "Every row must have the same positive width")
    return rows


def _labels(ids, role, n):
    names = tuple(labels(_items(ids, role), role))
    if len(names) != n:
        raise PalaeoError("length_mismatch", f"Expected {n} {role} labels")
    return names


def _number(value, role):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise PalaeoError("invalid_value", f"{role} must be finite numbers")
    try:
        if math.isfinite(value):
            return float(value) or 0.0
    except OverflowError:
        pass
    raise PalaeoError("invalid_value", f"{role} must be finite numbers")


def _weight(value):
    """Keep integer identity even beyond the range of consecutive floats."""
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else value
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        # Once spacing exceeds one the original integer is unknowable.
        bits = min(53, np.finfo(type(value)).nmant + 1)
        if abs(value) < 2**bits and float(value) == value:
            return int(value) if float(value).is_integer() else float(value)
    raise PalaeoError("invalid_weights", "Use finite weights. Supply large whole numbers as integers.")


def _symbol(value):
    if isinstance(value, Integral) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9]+", value):
        raise PalaeoError("invalid_state", "Use alphanumeric symbols or nonnegative integers")
    return value


def state_set(cell):
    """The members of a canonical cell, empty for gaps and unknowns."""
    if cell in ("?", "-"):
        return ()
    return tuple(cell[1:-1].split(",")) if cell[0] in "{(" else (cell,)


def _cell(value):
    if isinstance(value, str):
        if value in ("?", "-"):
            return value
        if value and value[0] in "{(" and value[-1] == ("}" if value[0] == "{" else ")"):
            body = value[1:-1].strip()
            parts = re.split(r"[\s,]+", body) if re.search(r"[\s,]", body) else list(body)
            members = sorted({_symbol(item) for item in parts})
            if len(members) < 2:
                raise PalaeoError("invalid_state", "State sets need at least two different states")
            return value[0] + ",".join(members) + value[-1]
    return _symbol(value)


class Characters(_Matrix):
    """Discrete tip observations, with explicit per-column alphabets in transition order."""

    __slots__ = ("names", "alphabets", "ordered", "weights", "outgroup", "gap")
    kind = "characters"

    def __init__(
        self, values, taxa, *, names=None, alphabets=None, ordered=False, weights=None, outgroup=None, gap="missing"
    ):
        rows = _rows(values)
        taxa = _labels(taxa, "taxon", len(rows))
        p = len(rows[0])
        names = tuple(str(i + 1) for i in range(p)) if names is None else _labels(names, "character", p)
        if outgroup is not None and (not isinstance(outgroup, str) or outgroup not in taxa):
            raise PalaeoError("unknown_outgroup", "The outgroup must name a taxon in the matrix")
        option(gap, ("missing", "extra_state"), "gap")
        flags = (ordered,) * p if type(ordered) is bool else _items(ordered, "ordered")
        if len(flags) != p or any(type(value) not in (bool, np.bool_) for value in flags):
            raise PalaeoError("invalid_ordering", "Supply one Boolean or a Boolean per character")
        weights = (1,) * p if weights is None else tuple(_weight(w) for w in _items(weights, "weights"))
        if len(weights) != p or min(weights) < 0 or not any(weights):
            raise PalaeoError("invalid_weights", "Use nonnegative character weights with positive total")
        cells = tuple(tuple(map(_cell, row)) for row in rows)
        if alphabets is not None:
            alphabets = _items(alphabets, "alphabets")
            if len(alphabets) != p:
                raise PalaeoError("length_mismatch", "Supply one alphabet per character")
        symbols = []
        for j, column in enumerate(zip(*cells)):
            seen = set().union(*(state_set(cell) for cell in column))
            if alphabets is None:
                if seen and all(v.isdigit() and (len(v) == 1 or v[0] != "0") for v in seen):
                    if any(len(v) > 3 for v in seen):
                        raise PalaeoError("invalid_state", "Specify the alphabet for state codes above 255")
                    highest = max(map(int, seen))
                    if highest > 255:
                        raise PalaeoError("invalid_state", "Specify the alphabet for state codes above 255")
                    alphabet = tuple(map(str, range(highest + 1)))
                else:
                    alphabet = tuple(sorted(seen)) or ("0",)
            else:
                supplied = alphabets[j]
                alphabet = tuple(map(_symbol, supplied if isinstance(supplied, str) else _items(supplied, "symbols")))
            if not alphabet or len(set(alphabet)) != len(alphabet) or seen.difference(alphabet):
                raise PalaeoError(
                    "invalid_alphabet", "Each alphabet must contain every observed state once", character=names[j]
                )
            symbols.append(alphabet)
        self._init(
            values=cells,
            taxa=taxa,
            names=names,
            alphabets=tuple(symbols),
            ordered=tuple(map(bool, flags)),
            weights=weights,
            outgroup=outgroup,
            gap=gap,
        )

    def summary(self):
        return f"Characters: {len(self)} taxa, {len(self.names)} characters, {sum(self.ordered)} ordered"


class Sections(_Matrix):
    """Contiguous sections of incidence rows or one row of paired FAD/LAD heights per section.

    Levels always increase upwards. Direction gives the order of rows within a
    section. Supplied event pairs are in first, last order in either layout.
    """

    __slots__ = ("section_ids", "direction", "horizons", "levels", "layout", "inferred")
    kind = "sections"

    def __init__(
        self, values, section_ids, taxa, *, direction, layout="occurrences", horizons=None, levels=None, inferred=False
    ):
        option(direction, ("bottom_up", "top_down"), "direction")
        option(layout, ("occurrences", "events"), "layout")
        if type(inferred) is not bool:
            raise PalaeoError("invalid_option", "inferred must be Boolean")
        rows = _rows(values)
        sections = _items(section_ids, "section_ids")
        if any(not isinstance(v, str) or not v.strip() for v in sections) or len(sections) != len(rows):
            raise PalaeoError("invalid_section", "Each row needs a nonblank section identifier")
        blocks = [s for i, s in enumerate(sections) if not i or sections[i - 1] != s]
        if len(blocks) != len(set(blocks)):
            raise PalaeoError("invalid_section", "Rows of each section must be contiguous")
        taxa = tuple(labels(_items(taxa, "taxa"), "taxon"))
        width = len(taxa) * (2 if layout == "events" else 1)
        if width != len(rows[0]):
            raise PalaeoError("length_mismatch", f"Expected {width} columns for {layout}")
        if layout == "events":
            if len(blocks) != len(rows) or horizons is not None or levels is not None:
                raise PalaeoError("invalid_events", "Supply one event row per section without horizon metadata")
            rows = tuple(tuple(None if v is None else _number(v, "events") for v in row) for row in rows)
            for row in rows:
                for a, b in zip(row[::2], row[1::2]):
                    if a is not None and b is not None and b < a:
                        raise PalaeoError("reversed_range", "FAD must not be higher than LAD")
        else:
            if any(not isinstance(v, (Real, np.bool_)) or v not in (0, 1) for row in rows for v in row):
                raise PalaeoError("invalid_occurrence", "Enter 0 or 1 at every observed horizon")
            rows = tuple(tuple(map(int, row)) for row in rows)
            horizons = (
                tuple(f"h{i + 1}" for i in range(len(rows)))
                if horizons is None
                else _labels(horizons, "horizon", len(rows))
            )
            if levels is None:
                sizes = Counter(sections)
                levels = tuple(
                    float(i)
                    for s in blocks
                    for i in (range(sizes[s]) if direction == "bottom_up" else reversed(range(sizes[s])))
                )
            else:
                levels = tuple(_number(v, "levels") for v in _items(levels, "levels"))
                if len(levels) != len(rows):
                    raise PalaeoError("length_mismatch", "Supply one height per horizon")
                for i in range(1, len(rows)):
                    if sections[i - 1] == sections[i] and (
                        levels[i - 1] == levels[i] or (levels[i - 1] < levels[i]) != (direction == "bottom_up")
                    ):
                        raise PalaeoError("order_mismatch", "Heights must increase upwards within each section")
        self._init(
            values=rows,
            taxa=taxa,
            section_ids=sections,
            direction=direction,
            horizons=horizons,
            levels=levels,
            layout=layout,
            inferred=inferred,
        )

    @property
    def sections(self):
        return tuple(dict.fromkeys(self.section_ids))

    def blocks(self):
        """Yield (section ID, indices) bottom to top without resorting sections."""
        start = 0
        for name, count in Counter(self.section_ids).items():
            indices = range(start, start + count)
            yield name, tuple(indices if self.direction == "bottom_up" else reversed(indices))
            start += count

    def summary(self):
        return f"Sections: {len(self.sections)} sections, {len(self)} {self.layout} rows, {len(self.taxa)} taxa"
