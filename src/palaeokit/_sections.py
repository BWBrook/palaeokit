"""Fossil section and range data, following Hammer, PAST 5.4 manual pp. 14–16, 282.

Text subsets documented in docs/conventions.md. See also GSC Open File 922
(list of coded sequences) and Sadler's CONOP9 Quick Reference Guide (2003),
SCT, EVT and DAT tables. Read only explicitly supplied files.
"""

from itertools import groupby
import math
import re
import shlex
from typing import Literal

from ._errors import PalaeoError, guard_bytes, option
from ._registry import operation
from ._specialist_data import Sections


Direction = Literal["bottom_up", "top_down"]


@operation(
    domain="stratigraphy",
    summary="Declare multiple fossil sections with labelled ranges or sample incidence",
    keywords=("encode stratigraphic horizons", "FAD LAD", "section ids"),
    conventions=("levels increase upwards", "absent event is null"),
    variants=("direction", "layout"),
)
def sections(
    values: object,
    section_ids: object,
    taxa: object,
    *,
    direction: Direction,
    layout: Literal["occurrences", "events"] = "occurrences",
    horizons: object = None,
    levels: object = None,
):
    """Record contiguous blocks of horizons or one row of paired events per section.

    Specify physical row order. Heights run from low (old) to high (young).
    Event columns alternate FAD, LAD per taxon, using None for unknown values.

    >>> import palaeokit as pk
    >>> pk.sections([[1], [0]], ["A", "A"], ["x"], direction="top_down").levels
    (1.0, 0.0)
    """
    return Sections(values, section_ids, taxa, direction=direction, layout=layout, horizons=horizons, levels=levels)


def require_sections(x, layout=None):
    if not isinstance(x, Sections) or layout and x.layout != layout:
        raise PalaeoError(
            "invalid_sections",
            f"Supply Sections with {layout or 'fossil'} data",
            hint="Use sections(), read_sections() or convert_sections().",
        )


def _events(x):
    vals, names = [], []
    for s, indices in x.blocks():
        names.append(s)
        row = []
        for j in range(len(x.taxa)):
            seen = [x.levels[i] for i in indices if x.values[i][j]]
            row.extend((seen[0], seen[-1]) if seen else (None, None))
        vals.append(row)
    return Sections(vals, names, x.taxa, direction=x.direction, layout="events", inferred=x.inferred)


@operation(
    domain="stratigraphy",
    summary="Convert samples to events or reconstruct horizons from ranges",
    keywords=("UA to RASC CONOP", "range through", "section conversion"),
    conventions=("paired FAD LAD retain ties and physical elevations", "reconstruction at distinct endpoints"),
)
def convert_sections(x: Sections):
    """Convert in either direction between section incidences and paired endpoints.

    Reconstruction fills every range at all observed endpoint heights. It
    cannot recover within-range absences, barren beds or original horizon IDs.

    >>> import palaeokit as pk
    >>> s = pk.sections([[1], [1]], ["A", "A"], ["x"], direction="top_down")
    >>> pk.convert_sections(s).values
    ((0.0, 1.0),)
    """
    require_sections(x)
    if x.layout == "occurrences":
        return _events(x)
    vals, names, heights, ids = [], [], [], []
    for s, row in zip(x.sections, x.values):
        pairs = list(zip(row[::2], row[1::2]))
        if any((a is None) != (b is None) for a, b in pairs):
            raise PalaeoError(
                "incomplete_range", "Reconstruction requires both endpoints of observed ranges", section=s
            )
        levels = sorted({v for v in row if v is not None}, reverse=x.direction == "top_down")
        if not levels:
            raise PalaeoError("empty_section", "A section without endpoints has no recoverable horizons", section=s)
        guard_bytes(64 * (len(vals) + len(levels)) * len(pairs), "reconstructed section table")
        for h in levels:
            ids.append(f"{s}@{h!r}")
            heights.append(h)
            names.append(s)
            vals.append([int(a is not None and a <= h <= b) for a, b in pairs])
    return Sections(vals, names, x.taxa, direction=x.direction, levels=heights, horizons=ids, inferred=True)


@operation(
    domain="stratigraphy",
    summary="Exclude contaminated beds by horizon identifier with a recorded reason",
    keywords=("drop reworked horizons", "sample exclusion"),
    conventions=("preserve section order and original elevation",),
)
def exclude_horizons(x: Sections, horizons: object, *, reason: str):
    """Drop explicitly named samples and retain their parent and reason for replay.

    Use for independently justified exclusions. An empty section disappears.

    >>> import palaeokit as pk
    >>> s = pk.sections([[1], [1]], ["A", "A"], ["x"], direction="top_down")
    >>> pk.exclude_horizons(s, ["h2"], reason="slumped bed").horizons
    ('h1',)
    """
    require_sections(x, "occurrences")
    if not isinstance(reason, str) or not reason.strip():
        raise PalaeoError("missing_reason", "State the reason for excluding horizons")
    if isinstance(horizons, str):
        horizons = [horizons]
    if (
        not isinstance(horizons, (list, tuple))
        or not horizons
        or any(not isinstance(h, str) or h not in x.horizons for h in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise PalaeoError("unknown_horizon", "Name distinct horizons present in the input")
    discard = set(horizons)
    keep = [i for i, h in enumerate(x.horizons) if h not in discard]
    if not keep:
        raise PalaeoError("empty_matrix", "Keep at least one horizon")
    vals, names, ids, levels = ([v[i] for i in keep] for v in (x.values, x.section_ids, x.horizons, x.levels))
    return Sections(vals, names, x.taxa, direction=x.direction, horizons=ids, levels=levels, inferred=x.inferred)


def _lines(data):
    if not isinstance(data, (bytes, bytearray)):
        raise PalaeoError("missing_companion", "Supply the required file explicitly as a path or bytes")
    lines = [
        line for line in data.decode("utf-8-sig").splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError("Empty section file")
    return lines


def _past(data, direction):
    lines = _lines(data)
    if lines[0].startswith(":"):
        taxa = lines[1].split("\t")[3:]
        records = []
        for line in lines[2:]:
            colour, _, name, *cells = line.split("\t")
            records.append((colour, name, cells))
    else:
        marker, *taxa = lines[0].split()
        if marker != ".":
            raise ValueError("Expected a PAST header starting with . or :")
        records = []
        for line in lines[1:]:
            name, *cells = line.split()
            colour = re.match(r"^_(\d+)_", name)
            if colour is None:
                raise ValueError("Legacy rows need a colour prefix such as _0_")
            records.append((colour[1], name, cells))
    samples, ids, names, suggested = [], [], [], []
    for _, block in groupby(records, key=lambda row: row[0]):
        start = len(ids)
        for _, name, cells in block:
            ids.append(name)
            samples.append(list(map(int, cells)))
        prefixes = {re.sub(r"^_\d+_", "", h).rsplit("-", 1)[0] for h in ids[start:]}
        suggested.append(next(iter(prefixes)) if len(prefixes) == 1 else None)
        names.extend([len(suggested) - 1] * (len(ids) - start))
    if None in suggested or len(set(suggested)) != len(suggested):
        suggested = [str(i + 1) for i in range(len(suggested))]
    return Sections(samples, [suggested[j] for j in names], taxa, direction=direction, horizons=ids)


def _tokens(blob):
    for line in _lines(blob):
        yield shlex.split(line.replace("\t", " "))


def _dictionary(data, style="plain"):
    lookup = {}
    for i, fields in enumerate(_tokens(data), 1):
        if style == "SCT":
            key, _, _, label, include = fields
            if include != "1":
                raise ValueError("Only included CONOP sections are supported")
        elif style == "EVT":
            key, _, label = fields
        elif fields[0].isdigit() and len(fields) > 1:
            key, label = fields[0], " ".join(fields[1:])
        else:
            key, label = str(i), " ".join(fields)
        if key in lookup or not label:
            raise ValueError("Blank or duplicate dictionary key")
        lookup[key] = label
    return lookup


def _paired(values, wells, taxa, direction):
    guard_bytes(len(wells) * len(taxa) * 128, "paired events")
    matrix = [[values.get((s, t, k)) for t in taxa for k in (1, 2)] for s in wells]
    return Sections(matrix, list(wells.values()), list(taxa.values()), layout="events", direction=direction)


def _insert(values, key, value):
    if key in values:
        raise ValueError("Duplicate event in a section")
    values[key] = float(value) if value not in ("?", ".") else None


def _biograph(data, dictionary, direction):
    stream = iter(_tokens(data))
    mode, *rest = next(stream)
    taxa = {} if dictionary is None else _dictionary(dictionary)
    wells, values, samples, ids, names = {}, {}, [], [], []
    if rest or mode.upper() not in ("SAMPLES", "DATUM"):
        raise ValueError("Supply a BioGraph SAMPLES or DATUM header")
    for s, *row in stream:
        wells[s] = s
        if mode.upper() == "DATUM":
            t, first, last = row
            _insert(values, (s, t, 1), first)
            _insert(values, (s, t, 2), last)
            codes = [t]
        else:
            name, *codes = row
            ids.append(f"{s}/{name}")
            names.append(s)
            samples.append(set(codes))
        for code in codes:
            if dictionary is not None and code not in taxa:
                raise ValueError("Unknown taxon in BioGraph record")
            taxa.setdefault(code, code)
    if not ids:
        return _paired(values, wells, taxa, direction)
    guard_bytes(len(ids) * len(taxa) * 64, "BioGraph incidences")
    rows = [[int(t in sample) for t in taxa] for sample in samples]
    return Sections(rows, names, list(taxa.values()), horizons=ids, direction=direction)


def _conop(data, events, sites, direction):
    taxa = _dictionary(events, "EVT")
    wells = _dictionary(sites, "SCT")
    values, levels = {}, {}
    for row in _tokens(data):
        if len(row) not in (6, 7, 8):
            raise ValueError("Supply 6–8 columns in the CONOP log")
        t, k, s, height, level, move, *weights = row
        if t not in taxa or s not in wells or k not in ("1", "2") or move != k:
            raise ValueError("Expected known FAD/LAD codes with standard extension directions")
        if any(float(w) != 1 for w in weights):
            raise ValueError("Non-unit CONOP extension weights cannot be preserved")
        pair = int(level), float(height)
        if pair[0] < 1 or not math.isfinite(pair[1]):
            raise ValueError("Invalid section level")
        by_level = levels.setdefault(s, {})
        if by_level.setdefault(pair[0], pair[1]) != pair[1]:
            raise ValueError("Inconsistent heights for one section level")
        _insert(values, (s, t, int(k)), height)
    for group in levels.values():
        heights = [group[i] for i in sorted(group)]
        if any(a >= b for a, b in zip(heights, heights[1:])):
            raise ValueError("CONOP levels must increase upwards")
    return _paired(values, wells, taxa, direction)


def _rasc(data, dictionary, depths, direction):
    events = _dictionary(dictionary)
    mapping, taxa, values, wells, heights = {}, {}, {}, {}, {}
    for code, name in events.items():
        tag = re.match(r"^(FAD|LAD)\s+(.+)$", name, re.I)
        t, k = (tag[2], 1 if tag[1].upper() == "FAD" else 2) if tag else (name, 1)
        taxa[t] = t
        mapping[code] = t, k
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Ambiguous dictionary names")
    for s, *row in _tokens(depths):
        if s in heights:
            raise ValueError("Duplicate well in DEP")
        heights[s] = list(map(float, row))
    for s, *groups in _tokens(data):
        if s in wells or not groups or s not in heights or len(groups) != len(heights[s]):
            raise ValueError("DAT and DEP require matching named wells and levels")
        wells[s] = s
        z = heights[s]
        if any((a >= b if direction == "bottom_up" else a <= b) for a, b in zip(z, z[1:])):
            raise ValueError("DEP must supply heights increasing upwards in declared order")
        for group, h in zip(groups, z):
            for code in group.split("-"):
                if code not in events:
                    raise ValueError("Unknown RASC dictionary code")
                t, k = mapping[code]
                _insert(values, (s, t, k), h)
    if set(heights) != set(wells):
        raise ValueError("Unexpected well in DEP")
    return _paired(values, wells, taxa, direction)


@operation(
    domain="stratigraphy",
    summary="Read PAST sections or import BioGraph, RASC or CONOP fossil data",
    keywords=("read BioGraph files", "import section data from CONOP", "grouped dat", "DCT DEP DIC EVT SCT"),
    conventions=("contiguous colour runs", "explicit companions", "elevations increase upwards"),
    variants=("format", "direction"),
    files=("source", "dictionary", "depths", "events", "sites"),
    text=lambda s: "\n" in s or "\r" in s,
)
def read_sections(
    source: object,
    *,
    direction: Direction,
    format: Literal["past", "biograph", "rasc", "conop"] = "past",
    dictionary: object = None,
    depths: object = None,
    events: object = None,
    sites: object = None,
):
    r"""Read a documented text subset, with explicit paths, bytes or multiline text.

    BioGraph accepts an optional DCT dictionary. RASC requires DIC dictionary
    and DEP depths. CONOP requires EVT events and SCT sites. See conventions
    for the supported record layouts. Never discovers neighbouring files.

    >>> import palaeokit as pk
    >>> pk.read_sections(". A B\n_0_X-1 0 1\n_1_Y-1 1 1", direction="top_down").sections
    ('X', 'Y')
    """
    option(format, ("past", "biograph", "rasc", "conop"), "format")
    option(direction, ("top_down", "bottom_up"), "direction")
    present = {
        k for k, v in dict(dictionary=dictionary, depths=depths, events=events, sites=sites).items() if v is not None
    }
    allowed = {
        "past": set(),
        "biograph": {"dictionary"},
        "rasc": {"dictionary", "depths"},
        "conop": {"events", "sites"},
    }[format]
    if present - allowed:
        raise PalaeoError("unexpected_companion", "Unused companion file", files=sorted(present - allowed))
    try:
        if format == "past":
            return _past(source, direction)
        if format == "rasc":
            return _rasc(source, dictionary, depths, direction)
        if format == "conop":
            return _conop(source, events, sites, direction)
        return _biograph(source, dictionary, direction)
    except (ValueError, IndexError, OverflowError) as exc:
        raise PalaeoError("invalid_section_file", f"Invalid {format} input. {exc}") from exc
