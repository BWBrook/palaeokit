"""Geometric morphometrics: landmark and outline containers, Procrustes superimposition, elliptic Fourier analysis.

`landmarks` holds specimens x landmarks x 2 or 3 coordinates; `outlines` holds closed 2-D outlines, each an
m x 2 array (outlines may have different numbers of points). Both are immutable, validated at intake,
hashable and recorded like the core containers.
"""

import math
from typing import Literal

import numpy as np

from ._data import Container, Measurements, is_frame, labels, metadata_columns
from ._errors import Diagnostic, PalaeoError, guard_bytes, option
from ._ordination import axis_table
from ._registry import operation
from ._result import FrozenDict, Result, Table, freeze, reject_masked

LAYOUTS = ("specimens_by_coordinates", "points_by_specimens")
NORMALISATIONS = ("none", "size", "kuhl_giardina")


# ---------------------------------------------------------------------------------------------------------------------
# Containers

def _rebuild_shape(cls, state):
    values = np.asarray(state["values"], dtype=np.float64)
    if cls is Landmarks:
        values = values.reshape(len(state["samples"]), len(state["columns"]), state["attrs"].get("dimensions", 2))
    else:
        values = values.reshape(-1, 2)
    return cls(values, state["samples"], state["columns"], None, state["metadata"], state["attrs"], state["warnings"])


class _ShapeContainer(Container):
    """Shared behaviour of coordinate containers; refuses the table operations that assume samples x columns."""

    __slots__ = ()

    def __reduce__(self):
        return (_rebuild_shape, (type(self), self.to_dict()))

    def __post_init__(self, values, missing):
        if self.positions is not None:
            self._refuse("Positions")
        coords = _numeric_array(values, "Coordinates")
        warnings = list(self.warnings)
        for item in self._validate_geometry(coords):
            diagnostic = Diagnostic.of(item)
            if diagnostic not in warnings:
                warnings.append(diagnostic)
        object.__setattr__(self, "warnings", tuple(warnings))
        return coords

    def _refuse(self, what):
        raise PalaeoError("wrong_kind", f"{what} does not apply to {self.kind} data",
                          hint="Select or exclude specimens instead, or convert with to_table().")

    def column(self, name):
        self._refuse("column()")

    def map_taxa(self, mapping, *, reason):
        self._refuse("map_taxa")

    def exclude_taxa(self, taxa, *, reason):
        self._refuse("exclude_taxa")

    def join_metadata(self, metadata, *, id_column="sample_id"):
        meta = metadata_columns(metadata, self.samples, id_column)
        merged = FrozenDict({**(self.metadata or {}), **(meta or {})})
        return self._with(metadata=merged, record=None, _digest=None)

    def set_positions(self, positions, *, name="position", unit=None):
        self._refuse("set_positions")

    @property
    def specimens(self):
        return self.samples


class Landmarks(_ShapeContainer):
    """Specimens by named landmarks by Cartesian coordinates (x, y or x, y, z)."""

    __slots__ = ()
    kind = "landmarks"
    column_role = "landmark"

    def _validate_geometry(self, coords):
        if (coords.ndim != 3 or coords.shape[:2] != (len(self.samples), len(self.columns))
                or coords.shape[2] not in (2, 3)):
            raise PalaeoError("invalid_landmarks", "Expected two or three coordinates per specimen and landmark")
        d = coords.shape[2]
        if "dimensions" in self.attrs and (type(self.attrs["dimensions"]) is not int or self.attrs["dimensions"] != d):
            raise PalaeoError("invalid_landmarks", "Landmark dimensions must agree with the coordinate tensor")
        if d == 3 and "dimensions" not in self.attrs:
            object.__setattr__(self, "attrs", FrozenDict({**self.attrs, "dimensions": d}))
        if len(self.columns) <= d:
            raise PalaeoError("too_few_landmarks", f"A {d}-D shape needs at least {d + 1} landmarks")
        warnings = []
        centred = coords - coords.mean(axis=1, keepdims=True)
        for i in range(len(self.samples)):
            singular = np.linalg.svd(centred[i], compute_uv=False)
            if singular[0] <= 1e-12 * max(1.0, float(np.abs(coords[i]).max())):
                raise PalaeoError("degenerate_configuration", "All landmarks of a specimen coincide (zero centroid size)",
                                  specimen=self.samples[i])
            if d == 3 and singular[2] <= 1e-10 * singular[0]:
                code = "collinear_configuration" if singular[1] <= 1e-10 * singular[0] else "coplanar_configuration"
                raise PalaeoError(code, "A 3-D configuration must span three dimensions", specimen=self.samples[i])
            if singular[1] <= 1e-10 * singular[0]:
                warnings.append({"code": "collinear_configuration",
                                 "message": f"Specimen {self.samples[i]!r} has collinear landmarks; its shape is degenerate (a line)",
                                 "details": {"specimen": self.samples[i]}})
        return warnings

    @property
    def dimensions(self):
        """Number of coordinate axes. Historical planar containers omit this attribute on disk."""
        return self.attrs.get("dimensions", 2)

    @property
    def coordinate_names(self):
        return tuple(f"{axis}_{name}" for name in self.columns for axis in ("x", "y", "z")[:self.dimensions])

    @property
    def coordinates(self):
        return self.values

    @property
    def centroid_sizes(self):
        """Per-specimen square root of the sum of squared distances from its centroid."""
        centred = self.values - self.values.mean(axis=1, keepdims=True)
        return Table({"centroid_size": np.linalg.norm(centred, axis=(1, 2))}, index=self.samples, index_name="specimen")

    def inter_landmark_distances(self):
        """Euclidean distances for all unordered pairs, with specimen and both landmark labels."""
        n, k, d = self.values.shape
        pairs = k * (k - 1) // 2
        guard_bytes(n * pairs * 8 * (2 * d + 8), "inter-landmark distance table")
        left, right = np.triu_indices(k, 1)
        names = np.asarray(self.columns, dtype=object)
        distance = np.linalg.norm(self.values[:, left] - self.values[:, right], axis=2)
        return Table({"specimen": np.repeat(np.asarray(self.samples, dtype=object), pairs),
                      "landmark_a": np.tile(names[left], n), "landmark_b": np.tile(names[right], n),
                      "distance": distance.ravel()})

    def to_table(self):
        """One row per specimen, with adjacent x/y or x/y/z coordinates for each landmark."""
        flat = self.values.reshape(len(self.samples), -1)
        return Table({name: flat[:, j] for j, name in enumerate(self.coordinate_names)}, index=self.samples, index_name="specimen")

    def summary(self):
        lines = [f"landmarks: {len(self.samples)} specimens x {len(self.columns)} landmarks ({self.dimensions}-D)"
                 + ("" if self.record is None else f"  [{self.record.operation}]")]
        if self.metadata is not None:
            lines.append(f"  metadata: {', '.join(self.metadata)}")
        for item in self.warnings:
            lines.append(f"  warning [{item.code}]: {item.message}")
        return "\n".join(lines)

    def _subset(self, rows=None, cols=None, **changes):
        rows = list(range(len(self.samples)) if rows is None else rows)
        cols = list(range(len(self.columns)) if cols is None else cols)
        values = self.values[np.ix_(rows, cols)] if rows else self.values[:0]
        fields = {"values": freeze(np.ascontiguousarray(values)), "samples": tuple(self.samples[i] for i in rows),
                  "columns": tuple(self.columns[j] for j in cols), "positions": None,
                  "metadata": None if self.metadata is None else
                  FrozenDict((key, tuple(column[i] for i in rows)) for key, column in self.metadata.items()),
                  "record": None, "_digest": None, **changes}
        return self._with(**fields)


class Outlines(_ShapeContainer):
    """Closed 2-D outlines. `values` stacks all points (x, y); `lengths` gives the points per outline."""

    __slots__ = ()
    kind = "outlines"
    column_role = "coordinate"

    def _validate_geometry(self, coords):
        lengths = self.attrs.get("lengths", ())
        if (not isinstance(lengths, tuple) or len(lengths) != len(self.samples)
                or any(type(n) is not int or n < 3 for n in lengths)
                or coords.shape != (sum(lengths), 2) or self.columns != ("x", "y")):
            raise PalaeoError("invalid_outline", "Outline lengths and x/y columns must describe every coordinate")
        for name, part in zip(self.samples, np.split(coords, np.cumsum(lengths)[:-1])):
            _, closing, repeats = _clean_outline(part, name)
            if closing or repeats:
                raise PalaeoError("invalid_outline", "Use outlines() to remove duplicate vertices", specimen=name)
        return []

    @property
    def lengths(self):
        return tuple(self.attrs["lengths"])

    @property
    def coordinates(self):
        """One m x 2 read-only array per outline."""
        ends = np.cumsum(self.lengths)
        return tuple(self.values[end - m:end] for end, m in zip(ends, self.lengths))

    @property
    def shape(self):
        return (len(self.samples), max(self.lengths), 2)

    def to_table(self):
        """Specimens by x1 y1 x2 y2 ...; shorter outlines are padded with NaN."""
        width = max(self.lengths)
        flat = np.full((len(self.samples), 2 * width), np.nan)
        for i, outline in enumerate(self.coordinates):
            flat[i, :2 * len(outline)] = outline.ravel()
        names = [f"{axis}{j + 1}" for j in range(width) for axis in ("x", "y")]
        return Table({name: flat[:, j] for j, name in enumerate(names)}, index=self.samples, index_name="specimen")

    def summary(self):
        lengths = self.lengths
        lines = [f"outlines: {len(self.samples)} closed outlines, {min(lengths)}-{max(lengths)} points each"
                 + ("" if self.record is None else f"  [{self.record.operation}]")]
        for item in self.warnings:
            lines.append(f"  warning [{item.code}]: {item.message}")
        return "\n".join(lines)

    def _subset(self, rows=None, cols=None, **changes):
        if cols is not None:
            self._refuse("Column selection")
        rows = list(range(len(self.samples)) if rows is None else rows)
        parts = self.coordinates
        values = np.concatenate([parts[i] for i in rows]) if rows else np.empty((0, 2))
        attrs = FrozenDict({**changes.pop("attrs", self.attrs), "lengths": tuple(self.lengths[i] for i in rows)})
        fields = {"values": freeze(np.ascontiguousarray(values)), "samples": tuple(self.samples[i] for i in rows),
                  "positions": None, "attrs": attrs,
                  "metadata": None if self.metadata is None else
                  FrozenDict((key, tuple(column[i] for i in rows)) for key, column in self.metadata.items()),
                  "record": None, "_digest": None, **changes}
        return self._with(**fields)


# ---------------------------------------------------------------------------------------------------------------------
# Intake

def _numeric_array(x, what):
    reject_masked(x)
    try:
        array = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PalaeoError("invalid_numeric", f"{what} must be finite real numbers") from exc
    if not np.isfinite(array).all():
        raise PalaeoError("invalid_numeric", f"{what} must be finite real numbers (NaN and Inf are refused)",
                          hint="Remove or re-digitise specimens with missing coordinates.")
    return array


def _past_text(data):
    """(float block with NaN for '.', row labels, column labels) from classic PAST .dat bytes; repeated labels allowed."""
    from ._io import parse_rows
    try:
        text = bytes(data).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PalaeoError("invalid_encoding", "A PAST file must be UTF-8 text") from exc
    rows = parse_rows(text)
    header = rows[0][1:]
    block = np.full((len(rows) - 1, len(header)), np.nan)
    for i, row in enumerate(rows[1:]):
        cells = row[1:]
        if len(cells) > len(header):
            raise PalaeoError("row_width", "A row has more cells than the header", row=row[0])
        for j, cell in enumerate(cells):
            if cell.strip() in (".", ""):
                continue
            try:
                value = float(cell)
            except ValueError as exc:
                raise PalaeoError("invalid_numeric", "Coordinates must be numbers or '.' for missing",
                                  row=row[0], column=header[j]) from exc
            if not math.isfinite(value):
                raise PalaeoError("invalid_numeric", "Coordinates must be finite", row=row[0], column=header[j])
            block[i, j] = value
    return block, [row[0] for row in rows[1:]], header


def _table_parts(x):
    """(2-D float block that may hold NaN for declared missing cells, row labels or None, column labels or None)."""
    if isinstance(x, (bytes, bytearray)):
        return _past_text(x)
    if isinstance(x, Measurements):
        return np.asarray(x.values, dtype=float), list(x.samples), list(x.columns)
    if isinstance(x, Container):
        raise PalaeoError("wrong_kind", f"Coordinates must be a table of measurements or an array; got {x.kind} data",
                          kind=x.kind)
    if is_frame(x):
        rows = None if type(x.index).__name__ == "RangeIndex" else [str(item) for item in x.index]
        return _numeric_array(x.to_numpy(), "Coordinates"), rows, [str(name) for name in x.columns]
    return None, None, None


@operation(domain="morphometrics", summary="Declare 2-D or 3-D landmark configurations from tensors or flat specimen rows",
           keywords=("landmarks", "geometric morphometrics", "configuration", "shape", "coordinates", "digitised",
                     "procrustes", "tps"))
def landmarks(x, specimens=None, landmark_names=None, *, metadata=None, dimensions: int | None = None):
    """Declare 2-D or 3-D landmark coordinates.

    Tensors carry their dimension in their last axis. Flat specimen rows contain x1 y1 x2 y2 ...
    by default. Supply `dimensions=3` for x1 y1 z1 x2 y2 z2 ... rows. Arrays, DataFrames and
    measurements tables are accepted. A planar specimen needs three finite landmarks and positive
    centroid size. A spatial specimen needs four or more landmarks spanning three dimensions.

    >>> import palaeokit as pk
    >>> lm = pk.landmarks([[0, 0, 1, 0, 0, 1], [0, 0, 2, 0, 0, 2.1]])
    >>> lm.values.shape, lm.specimens
    ((2, 3, 2), ('1', '2'))
    """
    if dimensions is not None and (type(dimensions) is not int or dimensions not in (2, 3)):
        raise PalaeoError("invalid_landmarks", "dimensions must be 2 or 3")
    if isinstance(x, Landmarks):
        if dimensions is not None and dimensions != x.dimensions:
            raise PalaeoError("invalid_landmarks", "dimensions disagrees with the landmark container")
        return x._with(record=None)
    block, rows, _ = _table_parts(x)
    if block is not None:
        if np.isnan(block).any():
            raise PalaeoError("invalid_numeric", "Landmark coordinates must be finite real numbers (missing cells are refused)",
                              hint="Remove specimens with missing landmarks; palaeokit does not impute them.")
        array = block
    else:
        array = _numeric_array(x, "Landmark coordinates")
    if array.ndim == 3:
        if array.shape[2] not in (2, 3) or dimensions is not None and dimensions != array.shape[2]:
            raise PalaeoError("invalid_landmarks", "A landmark tensor needs two or three coordinates matching dimensions",
                              shape=list(array.shape))
        coords = array
    elif array.ndim == 2:
        d = 2 if dimensions is None else dimensions
        if array.shape[1] % d:
            raise PalaeoError("invalid_landmarks", f"Flat rows must contain a multiple of {d} coordinates",
                              columns=int(array.shape[1]))
        coords = array.reshape(array.shape[0], array.shape[1] // d, d)
    else:
        raise PalaeoError("invalid_landmarks", "Pass an (n, k, d) tensor or a specimens x (d*k) table", shape=list(array.shape))
    n, k = coords.shape[:2]
    if n < 1:
        raise PalaeoError("insufficient_specimens", "At least one specimen is required")
    ids = labels(specimens if specimens is not None else rows if rows is not None else [str(i + 1) for i in range(n)], "specimen")
    names = labels(landmark_names if landmark_names is not None else [f"L{j + 1}" for j in range(k)], "landmark")
    if len(ids) != n or len(names) != k:
        raise PalaeoError("matrix_alignment", "One label per specimen and per landmark is required",
                          specimens=n, landmarks=k, specimen_labels=len(ids), landmark_labels=len(names))
    return Landmarks(coords, ids, names, None, metadata_columns(metadata, ids))


def _clean_outline(points, specimen):
    """Drop a closing duplicate and consecutive repeated points; return (points, closing_removed, repeats_removed)."""
    closing = len(points) > 1 and np.array_equal(points[0], points[-1])
    if closing:
        points = points[:-1]
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.any(np.diff(points, axis=0) != 0, axis=1)
    repeats = int((~keep).sum())
    points = points[keep]
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]
        repeats += 1
    if len(points) < 3:
        raise PalaeoError("too_few_points", "Each outline needs at least three distinct points", specimen=specimen,
                          points=len(points))
    centred = points - points.mean(axis=0)
    if np.linalg.svd(centred, compute_uv=False)[1] <= 1e-12 * max(1.0, float(np.abs(points).max())):
        raise PalaeoError("degenerate_outline", "The outline's points are collinear; it encloses no area", specimen=specimen)
    return points, closing, repeats


@operation(domain="morphometrics", summary="Declare closed 2-D outlines (each an m x 2 coordinate array; PAST row layouts accepted)",
           keywords=("outline", "contour", "closed curve", "shape", "elliptic fourier", "coordinates"),
           variants=("layout",), files=("x",))
def outlines(x, specimens=None, *, layout: Literal["specimens_by_coordinates", "points_by_specimens"] = "specimens_by_coordinates",
             metadata=None):
    """Declare closed 2-D outlines, traced in order around each shape.

    Accepts a sequence of m x 2 arrays (outlines may differ in length), an (n, m, 2) array, or a 2-D
    table in one of PAST's layouts: `layout="specimens_by_coordinates"` (PAST 5.4: one specimen per row,
    x1 y1 x2 y2 ...) or `"points_by_specimens"` (the 2001 case-study layout: one point per row, an x and
    a y column per specimen). The table may also be a path to (or the bytes of) a classic PAST .dat
    file, whose repeated coordinate labels ("x y x y") are accepted here; specimen labels then come from
    the row labels or, for points_by_specimens, from the x-column labels. Missing cells ('.' in a file,
    declared missing in a `measurements` table) may only end an outline, as trailing empty pairs. A repeated closing point is removed, and repeated consecutive
    points are removed with a warning. Each outline needs at least three distinct, non-collinear points.

    >>> import palaeokit as pk
    >>> o = pk.outlines([[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]])
    >>> o.lengths
    (4,)
    """
    option(layout, LAYOUTS, "layout")
    if isinstance(x, Outlines):
        return x._with(record=None)
    block, rows, cols = _table_parts(x)
    parts, ids_default = None, None
    if block is None:
        items = list(x) if isinstance(x, (list, tuple)) else None
        if items and all(np.ndim(item) == 2 for item in items):
            parts = [_numeric_array(item, "Outline coordinates") for item in items]
            if any(part.shape[1] != 2 for part in parts):
                raise PalaeoError("invalid_outline", "Each outline must be an m x 2 array of (x, y) points")
        else:
            block = _numeric_array(x, "Outline coordinates")
            if block.ndim == 3:
                if block.shape[2] != 2:
                    raise PalaeoError("invalid_outline", "Outlines must be two-dimensional (x, y)", shape=list(block.shape))
                parts, block = list(block), None
    if parts is None:
        if block.ndim != 2:
            raise PalaeoError("invalid_outline", "Pass a list of m x 2 arrays or a 2-D table", shape=list(np.shape(block)))
        if layout == "points_by_specimens":
            block = block.T
            ids_default = None if cols is None else [cols[2 * i] for i in range(block.shape[0] // 2)]
            if block.shape[0] % 2:
                raise PalaeoError("invalid_outline", "points_by_specimens needs an x and a y column per specimen",
                                  columns=int(block.shape[0]))
            block = np.stack([block[0::2], block[1::2]], axis=2)
        else:
            ids_default = rows
            if block.shape[1] % 2:
                raise PalaeoError("invalid_outline", "specimens_by_coordinates needs x1 y1 x2 y2 ... columns",
                                  columns=int(block.shape[1]))
            block = block.reshape(block.shape[0], -1, 2)
        parts = []
        for i, outline in enumerate(block):
            missing = np.isnan(outline)
            complete = ~missing.any(axis=1)
            count = int(complete.sum())
            if missing.any() and (not complete[:count].all() or missing[count:].sum() != 2 * (len(outline) - count)):
                raise PalaeoError("invalid_numeric", "Missing coordinates may only end an outline (trailing empty pairs)",
                                  specimen=i + 1)
            parts.append(outline[:count])
    n = len(parts)
    if n < 1:
        raise PalaeoError("insufficient_specimens", "At least one outline is required")
    ids = labels(specimens if specimens is not None else ids_default if ids_default is not None
                 else [str(i + 1) for i in range(n)], "specimen")
    if len(ids) != n:
        raise PalaeoError("matrix_alignment", "One label per outline is required", outlines=n, labels=len(ids))
    cleaned, closing, repeats = [], [], {}
    for name, outline in zip(ids, parts):
        points, closed, repeated = _clean_outline(np.asarray(outline, dtype=float), name)
        cleaned.append(points)
        if closed:
            closing.append(name)
        if repeated:
            repeats[name] = repeated
    warnings = []
    if repeats:
        warnings.append({"code": "repeated_points_removed",
                         "message": "Repeated consecutive points were removed from some outlines",
                         "details": {"removed": repeats}})
    attrs = {"lengths": tuple(len(points) for points in cleaned), "closing_point_removed": tuple(closing)}
    return Outlines(np.concatenate(cleaned), ids, ("x", "y"), None, metadata_columns(metadata, ids), attrs, warnings)


def _as_landmarks(x, op):
    if isinstance(x, Landmarks):
        return x
    if isinstance(x, Container) and not isinstance(x, Measurements):
        raise PalaeoError("wrong_kind", f"{op} needs landmark coordinates; got {x.kind} data",
                          hint="Declare them with landmarks(x).", kind=x.kind)
    return landmarks.operation.kernel(x)


def _as_outlines(x, op):
    if isinstance(x, Outlines):
        return x
    if isinstance(x, Container) and not isinstance(x, Measurements):
        raise PalaeoError("wrong_kind", f"{op} needs closed outlines; got {x.kind} data",
                          hint="Declare them with outlines(x, layout=...).", kind=x.kind)
    return outlines.operation.kernel(x)


# ---------------------------------------------------------------------------------------------------------------------
# Procrustes

def rotate_onto(z, target, reflection):
    """z @ R for the orthogonal R minimising ||z R - target|| (a proper rotation unless reflection is allowed)."""
    u, _, vt = np.linalg.svd(z.T @ target)
    if not reflection and np.linalg.det(u @ vt) < 0:
        u[:, -1] = -u[:, -1]
    return z @ (u @ vt)


@operation(domain="morphometrics", summary="Generalised Procrustes analysis of 2-D or 3-D landmarks with tangent-space PCA",
           keywords=("procrustes", "gpa", "superimposition", "geometric morphometrics", "landmarks", "consensus",
                     "centroid size", "shape", "tangent", "pca", "relative warps"),
           conventions=("partial generalised Procrustes superimposition: centre, scale each specimen to unit centroid size, "
                        "rotate to the consensus, re-estimate the consensus as the mean rescaled to unit size, iterate until "
                        "the consensus changes by less than `tolerance` (an iterative fit as the PAST manual describes, after Rohlf & Slice 1990)",
                        "reflection=False allows proper rotations only (as R shapes::procGPA); PAST allows mirroring as an option",
                        "procrustes_distance = ||Z_i - M|| between unit-size aligned specimen and unit-size consensus (partial "
                        "Procrustes distance); rho = 2 asin(distance/2) is the Riemannian shape distance",
                        "tangent coordinates X(I - m m') projected at the consensus m (PAST manual); PCA of the centred tangent "
                        "coordinates with N - 1 divisor, eigenvector signs fixed so the largest loading is positive",
                        "overall orientation follows the first specimen; compare aligned sets by distances or Gram matrices"),
           variants=("reflection", "scaling"), plot="morphometrics:procrustes_plot")
def procrustes(x, *, reflection: bool = False, tolerance: float = 1e-10, max_iterations: int = 1000,
               scaling: Literal["partial", "full"] = "partial"):
    """Generalised Procrustes analysis (GPA) of 2-D or 3-D landmark configurations, with tangent-space PCA.

    Removes location, size (each specimen scaled to unit centroid size) and orientation, then summarises
    shape variation by principal components of the tangent-space coordinates. Accepts a `landmarks`
    container or anything `landmarks()` accepts. Needs at least two specimens. Full GPA additionally
    fits the least-squares dilation of each unit specimen onto the unit consensus. Its residual
    distance is sin(rho), while the tangent PCA uses unit preshapes for both scaling conventions.

    Fields: `aligned` (n x k x d Procrustes coordinates, unit centroid size), `coordinates` (the same as
    a specimens by coordinates table), `consensus` (k x d, unit size), `centroid_sizes`, `distances`
    (procrustes_distance and rho to the consensus), `tangent` (table), `scores` (PC axes), `eigenvalues`,
    `explained` (proportion of tangent-space variance), `loadings`, `iterations`, `converged`.

    >>> import palaeokit as pk
    >>> square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    >>> lm = pk.landmarks([square, [[0, 0], [2, 0], [2, 2], [0, 2]], [[0, 0], [1, 0], [1.2, 1], [0, 1]]])
    >>> r = pk.procrustes(lm)
    >>> round(float(r.distances["procrustes_distance"][0]), 6) == round(float(r.distances["procrustes_distance"][1]), 6)
    True
    """
    option(scaling, ("partial", "full"), "scaling")
    if not isinstance(reflection, bool):
        raise PalaeoError("invalid_option", "reflection must be True or False")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 < tolerance < 1:
        raise PalaeoError("invalid_option", "tolerance must be a number between 0 and 1")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise PalaeoError("invalid_option", "max_iterations must be a positive integer")
    table = _as_landmarks(x, "procrustes")
    coords = np.asarray(table.values, dtype=float)
    n, k = coords.shape[:2]
    if n < 2:
        raise PalaeoError("insufficient_specimens", "Procrustes analysis needs at least two specimens", specimens=n)
    centred = coords - coords.mean(axis=1, keepdims=True)
    sizes = np.sqrt((centred**2).sum(axis=(1, 2)))
    unit = centred / sizes[:, None, None]
    consensus = unit[0].copy()
    converged, iterations = False, 0
    for iterations in range(1, max_iterations + 1):
        aligned = np.stack([rotate_onto(z, consensus, reflection) for z in unit])
        if scaling == "full":
            aligned *= np.maximum(0, np.sum(aligned * consensus, axis=(1, 2)))[:, None, None]
        mean = aligned.mean(axis=0)
        norm = float(np.sqrt((mean**2).sum()))
        if norm <= 1e-12:
            raise PalaeoError("degenerate_consensus", "The aligned configurations cancel out; no consensus shape exists")
        updated = mean / norm
        change = float(np.sqrt(((updated - consensus) ** 2).sum()))
        consensus = updated
        if change < tolerance:
            converged = True
            break
    aligned = np.stack([rotate_onto(z, consensus, reflection) for z in unit])
    distance = np.sqrt(((aligned - consensus) ** 2).sum(axis=(1, 2)))
    rho = 2 * np.arcsin(np.clip(distance / 2, 0, 1))
    flat = aligned.reshape(n, -1)
    m = consensus.reshape(-1)
    tangent = flat - np.outer(flat @ m, m)
    fitted_scales = np.ones(n)
    if scaling == "full":
        fitted_scales = np.maximum(0, flat @ m)
        aligned = aligned * fitted_scales[:, None, None]
        distance = np.linalg.norm(aligned - consensus, axis=(1, 2))
        flat = aligned.reshape(n, -1)
    centred_tangent = tangent - tangent.mean(axis=0)
    _, singular, vt = np.linalg.svd(centred_tangent, full_matrices=False)
    eigenvalues = singular**2 / (n - 1)
    keep = eigenvalues > max(1e-12 * float(eigenvalues.max(initial=0.0)), 1e-30)
    loadings = vt[keep].T
    signs = np.sign(loadings[np.argmax(np.abs(loadings), axis=0), np.arange(loadings.shape[1])])
    loadings = loadings * np.where(signs == 0, 1, signs)
    scores = centred_tangent @ loadings
    total = float(eigenvalues[keep].sum())
    coordinate_names = table.coordinate_names
    warnings = list(table.warnings)
    if not converged:
        warnings.append({"code": "not_converged",
                         "message": f"The consensus had not converged after {max_iterations} iterations",
                         "details": {"last_change": change, "tolerance": tolerance}})
    if float(rho.max()) > 0.5:
        warnings.append({"code": "large_shape_variation",
                         "message": "Some specimens lie far from the consensus (rho > 0.5); the tangent-space approximation "
                                    "is poor", "details": {"max_rho": float(rho.max())}})
    diagnostics = [{"code": "axis_orientation",
                    "message": "The overall orientation of the aligned set follows the first specimen and is arbitrary; "
                               "distances, Gram matrices and PCA eigenvalues are orientation-free"}]
    if total <= 0:
        diagnostics.append({"code": "no_shape_variation", "message": "All specimens have the same shape"})
    return Result("procrustes", {
        "aligned": aligned, "consensus": consensus, "landmarks": table.columns, "specimens": table.samples,
        "scaling": scaling, "scale_factors": fitted_scales,
        "coordinates": Table({name: flat[:, j] for j, name in enumerate(coordinate_names)}, index=table.samples,
                             index_name="specimen"),
        "centroid_sizes": Table({"centroid_size": sizes}, index=table.samples, index_name="specimen"),
        "distances": Table({"procrustes_distance": distance, "rho": rho}, index=table.samples, index_name="specimen"),
        "tangent": Table({name: tangent[:, j] for j, name in enumerate(coordinate_names)}, index=table.samples,
                         index_name="specimen"),
        "scores": axis_table(scores, table.samples, "PC", "specimen"), "eigenvalues": eigenvalues[keep],
        "explained": eigenvalues[keep] / total if total > 0 else eigenvalues[keep], "loadings": loadings,
        "reflection": reflection, "tolerance": float(tolerance), "iterations": iterations, "converged": converged,
        "metadata": table.metadata},
        warnings=warnings, diagnostics=diagnostics, headline=("explained", "converged", "iterations"))


# ---------------------------------------------------------------------------------------------------------------------
# Elliptic Fourier analysis

def efa_raw(points, harmonics):
    """Kuhl & Giardina (1982) coefficients (H x 4: a, b, c, d), the arc-length centre (A0, C0), perimeter and t."""
    following = np.roll(points, -1, axis=0)
    dxy = following - points
    dt = np.hypot(dxy[:, 0], dxy[:, 1])
    t = np.concatenate([[0.0], np.cumsum(dt)])
    perimeter = float(t[-1])
    n = np.arange(1, harmonics + 1)[:, None]
    phase = 2 * np.pi * n * t[None, :] / perimeter
    dcos, dsin = np.diff(np.cos(phase), axis=1), np.diff(np.sin(phase), axis=1)
    factor = perimeter / (2 * n[:, 0] ** 2 * np.pi**2)
    slope = dxy / dt[:, None]
    coefficients = np.column_stack([factor * (dcos @ slope[:, 0]), factor * (dsin @ slope[:, 0]),
                                    factor * (dcos @ slope[:, 1]), factor * (dsin @ slope[:, 1])])
    centre = ((points + following) / 2 * dt[:, None]).sum(axis=0) / perimeter
    return coefficients, centre, perimeter, t[:-1]


def efa_normalise(coefficients, size):
    """Kuhl & Giardina normalisation in the anticlockwise frame, with a resolved first major axis."""
    a1, b1, c1, d1 = coefficients[0] / size
    theta = 0.5 * math.atan2(2 * (a1 * b1 + c1 * d1), a1**2 - b1**2 + c1**2 - d1**2)
    out = np.empty_like(coefficients)
    for i, (a, b, c, d) in enumerate(coefficients):
        cos, sin = math.cos((i + 1) * theta), math.sin((i + 1) * theta)
        out[i] = (a * cos + b * sin, -a * sin + b * cos, c * cos + d * sin, -c * sin + d * cos)
    psi = math.atan2(out[0, 2], out[0, 0])
    cos, sin = math.cos(psi), math.sin(psi)
    a, b, c, d = out.T.copy()
    out = np.column_stack([cos * a + sin * c, cos * b + sin * d, -sin * a + cos * c, -sin * b + cos * d]) / size
    return out, psi, theta


def efa_curve(coefficients, centre, s):
    """x(s), y(s) of the Fourier series at fractions s of the perimeter (0 <= s < 1)."""
    n = np.arange(1, len(coefficients) + 1)[:, None]
    cos, sin = np.cos(2 * np.pi * n * s[None, :]), np.sin(2 * np.pi * n * s[None, :])
    a, b, c, d = coefficients.T
    return np.column_stack([centre[0] + a @ cos + b @ sin, centre[1] + c @ cos + d @ sin])


@operation(domain="morphometrics", summary="Elliptic Fourier analysis of closed outlines (Kuhl & Giardina 1982) with a named normalisation",
           keywords=("elliptic fourier", "efa", "outline", "contour", "harmonics", "fourier", "shape", "kuhl giardina",
                     "reconstruction"),
           conventions=("coefficients a_n, b_n (x) and c_n, d_n (y) of Kuhl & Giardina (1982) for the closed polygon "
                        "parametrised by arc length, t = 0 at the first listed point (Momocs starts at the last point)",
                        "centre (A0, C0) = arc-length mean of the outline (Momocs's ao/co are a cruder vertex average)",
                        "normalise='kuhl_giardina': trace anticlockwise, keep chirality, move the starting point to the first-harmonic major axis, theta = "
                        "atan2(2(a1 b1 + c1 d1), a1^2 - b1^2 + c1^2 - d1^2)/2, rotated by psi = atan2(c1*, a1*) and divided "
                        "by the semi-major axis E (as Momocs efourier_norm); 'size' divides raw coefficients by E only",
                        "harmonic power = (a^2 + b^2 + c^2 + d^2)/2 per harmonic, in the reported (normalised) frame",
                        "harmonics may not exceed half the number of outline points (Nyquist limit; PAST advice)"),
           variants=("normalise",), plot="morphometrics:efa_plot")
def efa(x, harmonics: int = 10, *, normalise: Literal["none", "size", "kuhl_giardina"], points: int = 128):
    """Elliptic Fourier analysis of closed 2-D outlines.

    Fits each outline (traced as a closed polygon, parametrised by arc length from its first point) by a
    sum of `harmonics` ellipses. `normalise` names what is removed from the coefficients:
    `"kuhl_giardina"` removes size, rotation and starting point (normalised a1 = 1, b1 = c1 = 0, and |d1|
    is the first ellipse's minor/major axis ratio). It first makes the traversal anticlockwise by
    reversing the parameter of clockwise outlines, preserving their chirality. `"size"` divides
    by the first ellipse's semi-major axis only; `"none"` reports raw coefficients. There is no neutral
    default. `"size"` suits outlines digitised in a common orientation from a homologous starting
    point. `"kuhl_giardina"` fixes the start at an end of the first ellipse's major axis, and which end
    is arbitrary: choosing the other end flips the sign of every even harmonic, so a set of similar
    outlines can split into two artificial groups in a later PCA. With more than one outline it
    therefore warns (`orientation_ambiguity`). A circular first ellipse has no identified major
    axis; use size-only or raw coefficients. A vanishing first harmonic supports raw coefficients.

    Fields: `coefficients` (specimens by a1 b1 c1 d1 a2 ...), arrays `a`, `b`, `c`, `d` (specimens x
    harmonics), `centre`, `perimeter`, `normalisation` (size E, rotation psi, starting phase theta),
    `harmonic_power`, `cumulative_power`, `reconstruction` (one `points` x 2 array per outline, in the
    original frame), `reconstruction_error` at the original points, and `outlines` (the inputs).

    >>> import palaeokit as pk
    >>> import numpy as np
    >>> t = np.arange(16) / 16 * 2 * np.pi
    >>> r = pk.efa(pk.outlines([np.column_stack([np.cos(t), np.sin(t)])]), harmonics=4, normalise="none")
    >>> round(float(r.a[0, 0]), 6), round(float(r.d[0, 0]), 6), round(float(abs(r.a[0, 1])), 12)
    (0.987215, 0.987215, 0.0)
    """
    option(normalise, NORMALISATIONS, "normalise")
    if isinstance(harmonics, bool) or not isinstance(harmonics, int) or harmonics < 1:
        raise PalaeoError("invalid_option", "harmonics must be a positive integer")
    if isinstance(points, bool) or not isinstance(points, int) or points < 8:
        raise PalaeoError("invalid_option", "points must be an integer of at least 8")
    table = _as_outlines(x, "efa")
    shapes = table.coordinates
    shortest = min(len(shape) for shape in shapes)
    if harmonics > shortest // 2:
        raise PalaeoError("too_many_harmonics", f"{harmonics} harmonics exceed half the points of the shortest outline "
                          f"({shortest} points)", hint=f"Use at most {shortest // 2} harmonics, or digitise more points.",
                          harmonics=harmonics, shortest_outline=shortest)
    n = len(shapes)
    coefficients = np.empty((n, harmonics, 4))
    centres, perimeters, normal = np.empty((n, 2)), np.empty(n), np.empty((n, 3))
    reconstructions, errors = [], np.empty((n, 2))
    reversed_trace = np.zeros(n, dtype=bool)
    s = np.arange(points) / points
    for i, shape in enumerate(shapes):
        raw, centre, perimeter, t = efa_raw(np.asarray(shape, dtype=float), harmonics)
        size, minor = np.linalg.svd(raw[0].reshape(2, 2), compute_uv=False)
        if normalise != "none" and size <= 64 * np.finfo(float).eps * perimeter:
            raise PalaeoError("zero_first_harmonic", "The first-harmonic ellipse has no resolvable size",
                              hint="Use normalise='none' or inspect the outline for repeated traversal.",
                              specimen=table.samples[i])
        psi = theta = 0.0
        if normalise == "kuhl_giardina":
            if size - minor <= math.sqrt(np.finfo(float).eps) * size:
                raise PalaeoError("unidentified_phase", "The near-circular first ellipse has no identifiable major axis",
                                  hint="Use normalise='size' or 'none'.", specimen=table.samples[i])
            xy = (shape - shape[0]) / perimeter
            area2 = xy[:, 0] @ np.roll(xy[:, 1], -1) - xy[:, 1] @ np.roll(xy[:, 0], -1)
            if abs(area2) <= 64 * np.finfo(float).eps:
                raise PalaeoError("undefined_tracing_direction", "The outline has negligible signed area",
                                  hint="Check for a self-crossing outline or use normalise='none'.", specimen=table.samples[i])
            reversed_trace[i] = area2 < 0
            directed = raw * (1, -1, 1, -1) if reversed_trace[i] else raw
            coefficients[i], psi, theta = efa_normalise(directed, size)
        else:
            coefficients[i] = raw / size if normalise == "size" else raw
        centres[i], perimeters[i], normal[i] = centre, perimeter, (size, psi, theta)
        reconstructions.append(efa_curve(raw, centre, s))
        fitted = efa_curve(raw, centre, t / perimeter)
        gap = np.hypot(*(fitted - shape).T)
        errors[i] = (float(np.sqrt(np.mean(gap**2))), float(gap.max()))
    power = (coefficients**2).sum(axis=2) / 2
    names = [f"{letter}{h + 1}" for h in range(harmonics) for letter in "abcd"]
    flat = coefficients.reshape(n, -1)
    total_power = power.sum(axis=1, keepdims=True)
    cumulative = np.divide(np.cumsum(power, axis=1), total_power, out=np.full_like(power, np.nan), where=total_power > 0)
    return Result("efa", {
        "harmonics": harmonics, "normalise": normalise, "specimens": table.samples,
        "coefficients": Table({name: flat[:, j] for j, name in enumerate(names)}, index=table.samples, index_name="specimen"),
        "a": coefficients[:, :, 0], "b": coefficients[:, :, 1], "c": coefficients[:, :, 2], "d": coefficients[:, :, 3],
        "centre": Table({"x": centres[:, 0], "y": centres[:, 1]}, index=table.samples, index_name="specimen"),
        "perimeter": perimeters,
        "normalisation": Table({"size": normal[:, 0], "rotation": normal[:, 1], "start_phase": normal[:, 2],
                                "tracing_reversed": reversed_trace},
                               index=table.samples, index_name="specimen"),
        "harmonic_power": power, "cumulative_power": cumulative,
        "reconstruction": tuple(reconstructions),
        "reconstruction_error": Table({"rms": errors[:, 0], "max": errors[:, 1]}, index=table.samples, index_name="specimen"),
        "outlines": tuple(np.asarray(shape) for shape in shapes), "metadata": table.metadata},
        warnings=list(table.warnings) + ([{
            "code": "orientation_ambiguity",
            "message": "Kuhl-Giardina normalisation starts each outline at one end of its first ellipse's major axis, and "
                       "which end is arbitrary: the other choice flips the sign of every even harmonic. Outlines can "
                       "therefore differ by that flip alone; check coefficient signs before ordination, or use "
                       "normalise='size' for outlines digitised in a common orientation",
            "details": {}}] if normalise == "kuhl_giardina" and len(shapes) > 1 else []),
        diagnostics=[{"code": "starting_point_ambiguity",
                      "message": "Normalisation fixes the start at an end of the first ellipse's major axis; outlines whose "
                                 "first ellipse is nearly circular may flip between ends"}] if normalise == "kuhl_giardina" else [],
        headline=("harmonics", "normalise", "coefficients"))

