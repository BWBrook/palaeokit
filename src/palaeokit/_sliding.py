"""Sliding semilandmarks on planar curves.

Bookstein (1989, 1997), Rohlf & Slice (1990) and Gunz & Mitteroecker
(2013, doi:10.4404/hystrix-24.1-6292). Tangent-restricted quadratic
minimisation with proper rotations and geometric backtracking.
"""

from typing import Literal

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.special import xlogy

from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._morphometrics import Landmarks, _as_landmarks, _numeric_array
from ._outline_modes import _noncrossing
from ._registry import operation


def _chains(labels, curves, fixed, closed):
    def index(v):
        if isinstance(v, str) and v in labels:
            return labels.index(v)
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool) and 0 <= v < len(labels):
            return int(v)
        raise PalaeoError("invalid_landmark", "Use landmark names or zero-based indices")

    if type(closed) is not bool:
        raise PalaeoError("invalid_curve", "closed must be Boolean")
    try:
        rows = list(curves)
        if rows and not isinstance(rows[0], (list, tuple, np.ndarray)):
            rows = [rows]
        chains = [[index(v) for v in row] for row in rows]
        anchors = set() if fixed is None else {index(v) for v in fixed}
    except TypeError as exc:
        raise PalaeoError("invalid_curve", "Supply lists of ordered curve vertices and fixed anchors") from exc
    if not chains or not all(len(row) >= 3 and len(set(row)) == len(row) for row in chains):
        raise PalaeoError(
            "invalid_curve", "Use at least three distinct vertices per curve, without repeating endpoints"
        )
    edges, triplets = [], []
    if not closed:
        for row in chains:
            anchors.update((row[0], row[-1]))
    seen = set()
    for row in chains:
        if closed and not anchors.intersection(row):
            raise PalaeoError("missing_anchor", "Name at least one fixed homologous anchor on each closed curve")
        for i, current in enumerate(row):
            if current in seen and current not in anchors:
                raise PalaeoError("shared_slider", "Only fixed landmarks can be shared by several curves")
            seen.add(current)
            if current not in anchors:
                triplets.append((row[i - 1], current, row[(i + 1) % len(row)]))
            if i or closed:
                edges.append((row[i - 1], current))
    if not triplets or len(set(tuple(sorted(pair)) for pair in edges)) != len(edges):
        raise PalaeoError("invalid_curve", "Use unique edges and at least one sliding vertex")
    return chains, np.array(edges), np.array(triplets).T


def _unit(shape):
    local = shape - shape.mean(axis=0)
    size = np.linalg.norm(local)
    if size <= 1e-14 or np.linalg.matrix_rank(local) < 2 or np.min(pdist(local)) <= 1e-11 * size:
        raise PalaeoError("degenerate_configuration", "Landmarks must be distinct and span two dimensions")
    return local / size, size


def _rotation(x, target):
    u, _, vt = np.linalg.svd(x.T @ target)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return u @ vt


def _mean(shapes, base):
    for _ in range(100):
        fitted = np.array([z @ _rotation(z, base) for z in shapes])
        updated, _ = _unit(fitted.mean(axis=0))
        if np.linalg.norm(updated - base) < 1e-11:
            return updated
        base = updated
    raise PalaeoError("no_convergence", "The sliding reference GPA failed to converge")


def _bending(reference):
    n = len(reference)
    d2 = squareform(pdist(reference, "sqeuclidean"))
    kernel = xlogy(d2, d2)
    affine = np.column_stack((np.ones(n), reference))
    system = np.block([[kernel, affine], [affine.T, np.zeros((3, 3))]])
    if np.linalg.cond(system) > 1e13:
        raise PalaeoError("singular_tps", "The reference TPS system is numerically singular")
    inv = np.linalg.solve(system, np.eye(n + 3))[:n, :n]
    return (inv + inv.T) / 2


def _proposal(z, target, triplets, bending):
    before, ids, after = triplets
    chord = z[after] - z[before]
    unit = chord / np.linalg.norm(chord, axis=1)[:, None]
    residual = z - target
    if bending is None:
        step = -np.sum(residual[ids] * unit, axis=1)
    else:
        # T has one column per slider, supported on its own x,y pair.
        # T' (B ⊗ I) T = B[sliders,sliders] ⊙ gram(unit tangents).
        reduced = bending[np.ix_(ids, ids)] * (unit @ unit.T)
        rhs = -np.sum((bending @ residual)[ids] * unit, axis=1)
        step, _, rank, _ = np.linalg.lstsq(reduced, rhs, rcond=1e-11)
        if rank == 0 or np.linalg.norm(reduced) < 1e-12:
            raise PalaeoError("singular_tps", "The sliders have no identifiable bending constraint")
    return step, unit


def _allowed(z, candidate, triplets, edges):
    # Enforce local order in the old chord frame even when both neighbours
    # move. An initially obtuse projection can move toward the interval.
    before, ids, after = triplets
    chord = z[after] - z[before]

    def offsets(row):
        return np.array(
            [np.sum((row[ids] - row[before]) * chord, axis=1), np.sum((row[after] - row[ids]) * chord, axis=1)]
        )

    if np.any(offsets(candidate) < np.minimum(1e-12, offsets(z)) - 1e-14):
        return False
    i, j = edges.T
    if np.any(np.sum((z[i] - z[j]) * (candidate[i] - candidate[j]), axis=1) <= 0):
        return False
    if np.min(pdist(candidate)) < 1e-10 or not _noncrossing(candidate, edges):
        return False
    return True


def _distance(x, target, metric):
    residual = x - target
    if metric is None:
        return float(np.sum(residual**2))
    return max(0.0, float(np.sum((metric @ residual) * residual)))


def _reference(reference, data):
    if reference is None:
        if len(data) < 2:
            raise PalaeoError("insufficient_specimens", "The mean reference requires at least two specimens")
        return None
    if isinstance(reference, Landmarks):
        if len(reference) != 1 or reference.columns != data.columns:
            raise PalaeoError("matrix_alignment", "Supply one reference with the same named landmarks in order")
        reference = reference.values[0]
    target = _numeric_array(reference, "Reference")
    if target.shape != data.values.shape[1:]:
        raise PalaeoError("matrix_alignment", "Reference must have the same landmark dimensions")
    return _unit(target)[0]


@operation(
    domain="morphometrics",
    summary="Slide semilandmarks along planar curves by bending energy or Procrustes distance",
    keywords=("slide semilandmarks", "minimise bending on curves", "sliding landmarks", "Bookstein"),
    conventions=(
        "zero-based indices or names",
        "proper rotations",
        "updated neighbour chords",
        "mean reference removes common tangential displacements",
        "fixed open endpoints",
        "backtrack folds and intersections",
        "original coordinate frame",
    ),
    variants=("method", "closed"),
)
def slide_semilandmarks(
    x: object,
    curves: object,
    *,
    method: Literal["bending", "procrustes"] = "bending",
    closed: bool = False,
    fixed: object = None,
    reference: object = None,
    max_iter: int = 100,
    tolerance: float = 1e-7,
) -> Landmarks:
    """Slide 2D coordinates along local tangents, returning new Landmarks.

    Curves are ordered lists of landmark names or zero-based indices.
    Endpoints of open curves and off-curve points stay fixed. A closed
    chain needs at least one fixed anchor. The default reference is the
    iterated GPA mean. With this reference, displacements are relative
    to the sample mean shift of each slider in centroid-size units.
    Inspect attrs['sliding'] for convergence, sizes, backtracking and
    residuals. Redigitise unresolved crossings.

    >>> import palaeokit as pk
    >>> x = pk.landmarks([[0,0, 1,0, 2,0, 1,2], [0,0, 1.2,0, 2,0, 1,2]])
    >>> pk.slide_semilandmarks(x, [0,1,2]).values.shape
    (2, 4, 2)
    """
    option(method, ("bending", "procrustes"), "method")
    if type(max_iter) is not int or max_iter < 1 or type(tolerance) not in (float, int) or not 0 < tolerance < 1:
        raise PalaeoError("invalid_option", "Use a positive max_iter and a tolerance between zero and one")
    data = _as_landmarks(x, "slide_semilandmarks")
    if data.dimensions != 2:
        raise PalaeoError("requires_2d", "Surface and spatial semilandmarks are outside this planar method")
    chains, edges, triplets = _chains(data.columns, curves, fixed, closed)
    k, n = len(data.columns), len(data)
    guard_bytes(192 * k * k + 256 * n * k, "planar sliding")
    guard_work(
        max_iter * (n * (len(edges) ** 2 + k * k) + (k**3 + n * len(triplets[1]) ** 3 if method == "bending" else 0)),
        "work_units",
        "sliding iterations",
    )
    target = _reference(reference, data)
    points = data.values.copy()
    if any(not _noncrossing(z, edges) for z in points):
        raise PalaeoError("curve_crossing", "Initial curves cross, touch or fold")
    if target is not None and not _noncrossing(target, edges):
        raise PalaeoError("curve_crossing", "The reference has intersecting or folded curves")
    converged = False
    initial = None
    backtracks = 0
    blocked = set()
    for iteration in range(1, max_iter + 1):
        shapes, sizes = zip(*(_unit(z) for z in points))
        if iteration == 1:
            initial_sizes = sizes
        if reference is None:
            target = _mean(shapes, shapes[0] if target is None else target)
        metric = _bending(target) if method == "bending" else None
        changes, distances, proposals = [], [], []
        blocked.clear()
        for shape in shapes:
            r = _rotation(shape, target)
            z = shape @ r
            distances.append(_distance(z, target, metric))
            shifts, tangents = _proposal(z, target, triplets, metric)
            proposals.append((z, r, shifts, tangents))
        # The mean supplies no external along-curve origin. Remove the
        # common displacement for each slider in oriented, unit-size
        # chord coordinates. Subtracting Cartesian vectors instead would
        # move points off tangent when the specimens differ in curvature.
        common = np.mean([p[2] for p in proposals], axis=0) if reference is None else 0.0
        for i, (z, r, shifts, tangents) in enumerate(proposals):
            step = np.zeros_like(z)
            step[triplets[1]] = (shifts - common)[:, None] * tangents
            magnitude = float(np.max(np.abs(shifts - common)))
            fraction = 1.0
            while not _allowed(z, z + fraction * step, triplets, edges):
                fraction *= 0.5
                backtracks += 1
                if fraction < 2**-30 or magnitude * fraction < tolerance * 0.01:
                    fraction = 0.0
                    break
            if magnitude > tolerance and magnitude * fraction <= tolerance:
                blocked.add(data.samples[i])
            points[i] += (fraction * sizes[i] * step) @ r.T
            changes.append(magnitude * fraction)
        if initial is None:
            initial = distances
        if max(changes) <= tolerance:
            converged = not blocked
            break
    shapes, final_sizes = zip(*(_unit(z) for z in points))
    if reference is None:
        target = _mean(shapes, target)
    metric = _bending(target) if method == "bending" else None
    final = [_distance(z @ _rotation(z, target), target, metric) for z in shapes]
    warnings = list(data.warnings)
    if not converged:
        warnings.append(
            Diagnostic("not_converged", "Sliding reached a geometry or iteration limit. Inspect the configuration")
        )
    attrs = {
        **data.attrs,
        "sliding": dict(
            iterations=iteration,
            converged=converged,
            method=method,
            closed=closed,
            curves=chains,
            reference="mean" if reference is None else "fixed",
            fixed=sorted(set(range(k)) - set(map(int, triplets[1]))),
            backtracks=backtracks,
            blocked=sorted(blocked),
            last_step=max(changes),
            last_common_step=float(np.max(np.abs(common))),
            initial_centroid_sizes=initial_sizes,
            final_centroid_sizes=final_sizes,
            initial_energy=initial,
            final_energy=final,
        ),
    }
    return Landmarks(points, data.samples, data.columns, None, data.metadata, attrs, warnings)
