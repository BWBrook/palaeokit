"""Rohlf's line-oriented TPS digitising format."""

import math
from typing import Literal

import numpy as np

from ._errors import PalaeoError, option
from ._morphometrics import landmarks, outlines
from ._registry import operation
from ._result import freeze


def _records(data):
    try:
        lines = [(i, s.strip()) for i, s in enumerate(bytes(data).decode("utf-8-sig").splitlines(), 1)
                 if s.strip() and not s.lstrip().startswith(("#", "'"))]
    except (TypeError, ValueError, UnicodeError) as exc:
        raise PalaeoError("invalid_tps", "Supply a UTF-8 TPS file or its bytes") from exc
    records, record, i = [], {}, 0
    while i < len(lines):
        line, text = lines[i]
        i += 1
        key, sep, value = text.partition("=")
        key, value = key.strip().upper(), value.strip()
        if not sep:
            raise PalaeoError("invalid_tps", "Expected a TPS key=value declaration", line=line)
        if key in ("LM", "LM3") or key == "OUTLINES" and ("OUTLINES" in record or "ID" in record and "LM" not in record):
            if record:
                records.append(record)
                record = {}
        if key in ("LM", "LM3", "POINTS", "OUTLINE"):
            dimension = 3 if key == "LM3" else 2
            try:
                count = int(value)
                if count < 0 or i + count > len(lines):
                    raise ValueError
                coords = np.array([line_text.split() for _, line_text in lines[i:i + count]],
                                  dtype=float).reshape(count, dimension)
                if not np.isfinite(coords).all():
                    raise ValueError
            except ValueError as exc:
                raise PalaeoError("invalid_tps", "Coordinate count or dimension disagrees with its TPS declaration",
                                  line=line, key=key) from exc
            i += count
            if key in ("LM", "LM3"):
                record["LM"] = coords
            else:
                if record.get("section") == "CURVES" and key != "OUTLINE":
                    record.setdefault("curve_points", []).append(coords)
                    continue
                record.setdefault("POINTS", []).append(coords)
        elif key in ("OUTLINES", "CURVES"):
            try:
                count = int(value)
                if count < 0:
                    raise ValueError
            except ValueError as exc:
                raise PalaeoError("invalid_tps", f"{key} must declare a nonnegative integer", line=line) from exc
            record[key] = count
            record["section"] = key
        elif key == "SCALE":
            try:
                scale = float(value)
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError
            except ValueError as exc:
                raise PalaeoError("invalid_tps", "SCALE must be finite and positive", line=line) from exc
            record[key] = scale
        else:
            record[key] = value
    if record:
        records.append(record)
    if not records:
        raise PalaeoError("invalid_tps", "The TPS file contains no specimens")
    for record in records:
        for header, field in (("CURVES", "curve_points"), ("OUTLINES", "POINTS")):
            if header in record and record[header] != len(record.get(field, [])):
                raise PalaeoError("invalid_tps", f"The number of POINTS blocks disagrees with {header}")
    return records


@operation(domain="data", summary="Read Rohlf TPS digitising files as labelled Cartesian landmarks or closed outlines",
           keywords=("tps file", "landmarks", "Rohlf", "outline", "LM3", "digitising"),
           conventions=("SCALE multiplies raw coordinates unless apply_scale=False; IDs default to IMAGE then file order",
                        "multiple outlines in one specimen receive numbered suffixes"),
           variants=("kind", "apply_scale", "include_curves"),
           unreachable=({"kind": "outlines", "include_curves": True},),
           files=("source",), text=lambda s: "\n" in s or "\r" in s,
           plot="morphometrics:shape_container")
def read_tps(source, *, kind: Literal["landmarks", "outlines"] = "landmarks", apply_scale: bool = True,
             include_curves: bool = False):
    """Read TPS text, a file path or bytes containing LM/LM3 or OUTLINES with POINTS blocks.

    The shape container retains specimen labels, source image names and scale factors. Landmark
    specimens must agree in number and dimension. Each explicit outline forms a separate closed contour.
    For planar landmarks, include_curves=True appends the CURVES points in file order. Pass the
    resulting attrs["curves"] directly to slide_semilandmarks. The default ignores curve points.

    >>> import palaeokit as pk
    >>> data = b"LM=3" + bytes([10]) + bytes([10]).join([b"0 0", b"1 0", b"0 1", b"ID=shell"])
    >>> pk.read_tps(data).specimens
    ('shell',)
    """
    option(kind, ("landmarks", "outlines"), "kind")
    if not isinstance(apply_scale, bool):
        raise PalaeoError("invalid_option", "apply_scale must be True or False")
    if type(include_curves) is not bool or (include_curves and kind != "landmarks"):
        raise PalaeoError("invalid_option", "Use Boolean include_curves only for landmarks")
    specimens, arrays, images, scales, sources = [], [], [], [], []
    layout = None
    for i, block in enumerate(_records(source)):
        name = block.get("ID") or block.get("IMAGE") or str(i + 1)
        parts = [block["LM"]] if kind == "landmarks" and "LM" in block else block.get("POINTS", []) if kind == "outlines" else []
        if include_curves:
            curves = block.get("curve_points", [])
            counts = tuple(map(len, curves))
            if layout is not None and counts != layout:
                raise PalaeoError("invalid_tps", "Curve counts and lengths must agree across specimens")
            layout = counts
            if curves:
                if min(counts) < 3 or (parts and parts[0].shape[1] != 2):
                    raise PalaeoError("invalid_tps", "Each curve needs three or more points in a planar configuration")
                parts = [np.vstack([*parts, *curves])]
        if not parts or any(len(part) < 3 for part in parts):
            raise PalaeoError("invalid_tps", f"Specimen {name!r} has no complete {kind} configuration")
        for j, coords in enumerate(parts):
            scale = block.get("SCALE", 1.0)
            arrays.append(coords * scale if apply_scale else coords)
            specimens.append(name if len(parts) == 1 else f"{name}:{j + 1}")
            sources.append(name)
            images.append(block.get("IMAGE", ""))
            scales.append(scale)
    metadata = {"specimen_id": sources, "image": images, "scale": scales}
    if kind == "outlines":
        return outlines.operation.kernel(arrays, specimens=specimens, metadata=metadata)
    if any(part.shape != arrays[0].shape for part in arrays):
        raise PalaeoError("invalid_tps", "Landmark counts and dimensions must agree across specimens")
    result = landmarks.operation.kernel(np.stack(arrays), specimens=specimens, metadata=metadata)
    if layout:
        start = len(result.columns) - sum(layout)
        indices = []
        for count in layout:
            indices.append(list(range(start, start + count)))
            start += count
        result = result._with(attrs=freeze({**result.attrs, "curves": indices}), _digest=None)
    return result
