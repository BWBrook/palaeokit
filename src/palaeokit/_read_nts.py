"""Rohlf, NTSYSpc 2.2 Getting Started Guide pp. 23–26, single matrix
files (PAST 5.4 p. 15). Dim=2/3 is the morphometric convention for
interleaved coordinate columns.
"""

import math
import re
from typing import Literal

import numpy as np

from ._data import Container, as_distance, labels, measurements
from ._errors import PalaeoError, guard_bytes, option
from ._morphometrics import landmarks
from ._registry import operation
from ._result import freeze


def _count(token, suffix):
    match = re.fullmatch(r"([1-9]\d{0,11})([" + suffix + r"]?)", token.upper())
    if not match:
        raise PalaeoError("invalid_nts", "Bad dimension or label suffix in NTS parameter line")
    return int(match[1]), match[2]


def _real(token):
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
        if not math.isfinite(value):
            raise ValueError
        return value
    except ValueError as exc:
        raise PalaeoError("invalid_nts", "Expected a finite numeric NTS entry") from exc


def _read(source):
    if not isinstance(source, (bytes, bytearray)):
        raise PalaeoError("invalid_nts", "Pass a UTF-8 NTS file, text or bytes")
    try:
        lines = bytes(source).decode("utf-8-sig").splitlines()
    except UnicodeError as exc:
        raise PalaeoError("invalid_nts", "The NTS matrix must be UTF-8") from exc
    records = [
        line.replace(",", " ").split()
        for line in lines
        if line.strip() and not line.lstrip().startswith(('"', "'", "#"))
    ]
    if not records or len(records[0]) < 4:
        raise PalaeoError("invalid_nts", "Expected a matrix parameter line")
    code, rows, cols, missing, *extra = records[0]
    if code not in ("1", "2"):
        raise PalaeoError("unsupported_nts", "Only rectangular and symmetric dissimilarity matrices are supported")
    lower = code == "2"
    n, rs = _count(rows, "LBE")
    p, cs = _count(cols, "L")
    if lower and (n != p or rs in ("B", "E")):
        raise PalaeoError("invalid_nts", "Type 2 needs equal dimensions with list labels only")
    if missing not in ("0", "1") or (missing == "1" and not extra):
        raise PalaeoError("invalid_nts", "Use missing flag 0 or 1 followed by its numeric code")
    sentinel = _real(extra.pop(0)) if missing == "1" else None
    dimension = None
    if extra:
        match = re.fullmatch(r"DIM=([23])", "".join(extra).upper())
        if not match or lower:
            raise PalaeoError("unsupported_nts", "Only Dim=2 or Dim=3 for rectangular coordinates is supported")
        dimension = int(match[1])
    guard_bytes(96 * n * p + 96 * (n + p), "NTS matrix")
    words = [token for row in records[1:] for token in row]
    count = n * (n + 1) // 2 if lower else n * p
    count += (n if rs or cs else 0) if lower else n * bool(rs) + p * bool(cs)
    if len(words) != count:
        raise PalaeoError("invalid_nts", "Expected exactly one complete NTS matrix", expected=count, actual=len(words))
    words = iter(words)
    ids = [next(words) for _ in range(n)] if rs == "L" or lower and cs else []
    names = [next(words) for _ in range(p)] if cs and not lower else None
    matrix = np.empty((n, p))
    for i in range(n):
        if rs == "B":
            ids.append(next(words))
        for j in range(i + 1 if lower else p):
            token = next(words)
            v = sentinel if token == "." and sentinel is not None else _real(token)
            matrix[i, j] = np.nan if v == sentinel else v
            if lower:
                matrix[j, i] = matrix[i, j]
        if rs == "E":
            ids.append(next(words))
    return lower, matrix, ids or None, names, dimension


@operation(
    domain="data",
    summary="Read NTSYS measurements, landmarks or a single symmetric distance matrix",
    name_terms=("nts",),
    keywords=("read NTSYS measurements", "import nts distance matrix", "Rohlf", "NTS coordinates"),
    conventions=("single type 1 or 2 matrix", "lower triangle including diagonal", "Dim=2/3 interleaved"),
    variants=("kind",),
    files=("source",),
    text=lambda s: "\n" in s or "\r" in s,
)
def read_nts(
    source: object,
    *,
    kind: Literal["auto", "measurements", "landmarks", "distance"] = "auto",
    dimensions: int | None = None,
) -> Container:
    r"""Read one NTS matrix from a path, bytes or multiline text.

    Auto recognises type 2 dissimilarities and type 1 with Dim=2/3 as
    landmarks, otherwise measurements. Explicit dimensions can describe
    a flat coordinate matrix. Missing values are allowed for measurements
    with a declared missing token only. Multiple matrices are refused.

    >>> import palaeokit as pk
    >>> pk.read_nts("1 2B 2L 0\nx y\na 1 2\nb 3 4").samples
    ('a', 'b')
    """
    option(kind, ("auto", "measurements", "landmarks", "distance"), "kind")
    lower, matrix, ids, names, d = _read(source)
    if dimensions is not None:
        if type(dimensions) is not int or dimensions not in (2, 3) or (d is not None and d != dimensions):
            raise PalaeoError("invalid_landmarks", "Supply 2 or 3 dimensions consistent with the header")
        d = dimensions
    if kind == "auto":
        kind = "distance" if lower else "landmarks" if d else "measurements"
    if lower and kind != "distance" or d and kind != "landmarks":
        raise PalaeoError("wrong_kind", "The NTS declaration disagrees with the requested matrix kind")
    if kind == "measurements":
        return measurements.operation.kernel(matrix, samples=ids, variables=names, missing="nan")
    if np.isnan(matrix).any():
        raise PalaeoError("missing_values", "NTS distances and landmarks require complete observations")
    if kind == "distance":
        if names and ids and names != ids:
            raise PalaeoError("matrix_alignment", "Distance row and column labels must coincide in order")
        return as_distance.operation.kernel(matrix, samples=ids or names)
    result = landmarks.operation.kernel(matrix, specimens=ids, dimensions=d or 2)
    if names:
        result = result._with(attrs=freeze({**result.attrs, "nts_coordinates": labels(names, "coordinate")}))
    return result
