"""Spatial point patterns: Clark-Evans nearest-neighbour ratio and Ripley's K/L with named edge corrections.

Points are an n x 2 table of x, y coordinates (an array, a list of pairs, or a two-variable
`measurements` table). The study area is explicit: an `(xmin, xmax, ymin, ymax)` rectangle, the
points' bounding box, or (for Clark-Evans) their convex hull. Every statistic depends on the area, and
both data-derived windows underestimate the true study area, which biases tests toward regularity.
"""

import math
from typing import Literal

import numpy as np

from ._data import Container, Measurements, square_guard
from ._errors import LIMITS, PalaeoError, option
from ._registry import operation, used_seed
from ._result import Result, Table

AREA_NOTE = ("A data-derived window (bounding box or convex hull) is smaller than the true study area, which inflates "
             "the apparent regularity; pass the known rectangle when there is one")


def _points(points, op):
    if isinstance(points, Measurements):
        values = np.asarray(points.values, dtype=float)
    elif isinstance(points, Container):
        raise PalaeoError("wrong_kind", f"{op} needs x, y coordinates; got {points.kind} data", kind=points.kind)
    else:
        try:
            values = np.asarray(points.to_numpy() if hasattr(points, "to_numpy") else points, dtype=float)
        except (TypeError, ValueError) as exc:
            raise PalaeoError("invalid_numeric", "Point coordinates must be finite real numbers") from exc
    if values.ndim != 2 or values.shape[1] != 2:
        raise PalaeoError("invalid_points", "Points must be an n x 2 table of x, y coordinates", shape=list(values.shape))
    if not np.isfinite(values).all():
        raise PalaeoError("invalid_numeric", "Point coordinates must be finite real numbers (NaN and Inf are refused)")
    if len(values) < 3:
        raise PalaeoError("insufficient_points", f"{op} needs at least three points", n=len(values))
    return values


def _window(points, window, allowed):
    """{'type', 'area', 'perimeter', 'bounds' (rectangles) or 'vertices' (hull)} for a declared or derived window."""
    if isinstance(window, str):
        option(window, allowed, "window")
        if window == "bounding_box":
            bounds = (float(points[:, 0].min()), float(points[:, 0].max()), float(points[:, 1].min()), float(points[:, 1].max()))
            kind = "bounding_box"
        else:
            from scipy.spatial import ConvexHull, QhullError
            try:
                hull = ConvexHull(points)
            except QhullError as exc:
                raise PalaeoError("degenerate_window", "The points are collinear or coincident, so their convex hull has no area") from exc
            return {"type": "convex_hull", "area": float(hull.volume), "perimeter": float(hull.area),
                    "vertices": points[hull.vertices]}
    else:
        try:
            bounds = tuple(float(value) for value in window)
        except (TypeError, ValueError) as exc:
            raise PalaeoError("invalid_window", "window must be 'bounding_box', 'convex_hull' or (xmin, xmax, ymin, ymax)") from exc
        if len(bounds) != 4 or not all(math.isfinite(value) for value in bounds):
            raise PalaeoError("invalid_window", "A rectangular window is (xmin, xmax, ymin, ymax) with finite values")
        kind = "rectangle"
        tolerance = 1e-12 * max(1.0, max(abs(value) for value in bounds))
        if ((points[:, 0] < bounds[0] - tolerance).any() or (points[:, 0] > bounds[1] + tolerance).any()
                or (points[:, 1] < bounds[2] - tolerance).any() or (points[:, 1] > bounds[3] + tolerance).any()):
            raise PalaeoError("points_outside_window", "Every point must lie inside the declared window", window=list(bounds))
    width, height = bounds[1] - bounds[0], bounds[3] - bounds[2]
    if not (width > 0 and height > 0):
        raise PalaeoError("degenerate_window", "The window has zero width or height (collinear or coincident points?)",
                          window=list(bounds))
    return {"type": kind, "area": width * height, "perimeter": 2 * (width + height), "bounds": bounds}


def _window_fields(window):
    out = {"window": window["type"], "area": window["area"], "perimeter": window["perimeter"]}
    if "bounds" in window:
        out["bounds"] = list(window["bounds"])
    else:
        out["hull_vertices"] = window["vertices"]
    return out


def _coincident(points):
    from scipy.spatial import cKDTree
    pairs = cKDTree(points).query_pairs(0.0)
    return len(pairs)


@operation(domain="morphometrics", summary="Clark-Evans nearest-neighbour ratio R with a z-test against complete spatial randomness",
           keywords=("clark evans", "nearest neighbour", "point pattern", "spatial", "clustering", "regular",
                     "overdispersion", "poisson", "csr", "spacing"),
           conventions=("R = mean nearest-neighbour distance / expected distance; expected = 1/(2 sqrt(n/A)) (Clark & Evans 1954)",
                        "correction='donnelly': expected = 1/(2 sqrt(n/A)) + (0.0514 + 0.0412/sqrt(n)) P/n (Donnelly 1978), "
                        "rectangular windows only",
                        "SE(R) = 0.26136 sqrt(A)/n / expected, the naive SE scaled by the (corrected) expectation, as "
                        "spatstat clarkevans.test; Donnelly's own variance formula is not used",
                        "z = (R - 1)/SE(R); p from the standard normal, two-sided by default",
                        "window: an explicit (xmin, xmax, ymin, ymax) rectangle, the bounding box or the convex hull"),
           variants=("correction", "alternative", "window"),
           unreachable=({"window": "convex_hull", "correction": "donnelly"},
                        {"window": "convex_hull", "correction": "torus"}))
def clark_evans(points, *, window: Literal["bounding_box", "convex_hull"] | tuple = "bounding_box",
                correction: Literal["none", "donnelly", "torus"] = "none",
                alternative: Literal["two_sided", "clustered", "regular"] = "two_sided"):
    """Clark-Evans aggregation index R for a mapped point pattern, with a normal z-test of complete spatial randomness.

    R < 1 indicates clustering, R near 1 randomness, R > 1 regular spacing (overdispersion, as in
    laterally inhibited structures). The area comes from `window`: a known `(xmin, xmax, ymin, ymax)`
    rectangle, `"bounding_box"` or `"convex_hull"` of the points. Without an edge correction, points near
    the boundary have inflated nearest-neighbour distances, biasing R upward; `correction="donnelly"`
    adjusts the expectation for rectangular windows. `correction="torus"` measures distances with
    wrap-around in both coordinates of a rectangular window. Needs at least three points.

    Fields: `statistic` (R), `mean_distance`, `expected_distance`, `standard_error`, `z`, `p_value`,
    `nearest_neighbour_distances`, `area`, `perimeter`, `n`.

    >>> import palaeokit as pk
    >>> grid = [[x, y] for x in range(5) for y in range(5)]
    >>> r = pk.clark_evans(grid, window=(-0.5, 4.5, -0.5, 4.5))
    >>> round(r.statistic, 6)
    2.0
    """
    option(correction, ("none", "donnelly", "torus"), "correction")
    option(alternative, ("two_sided", "clustered", "regular"), "alternative")
    xy = _points(points, "clark_evans")
    area = _window(xy, window, ("bounding_box", "convex_hull"))
    if correction == "donnelly" and area["type"] == "convex_hull":
        raise PalaeoError("donnelly_needs_rectangle", "Donnelly's correction is defined for rectangular windows only",
                          hint="Use window='bounding_box' or an explicit rectangle, or correction='none'.")
    if correction == "torus" and area["type"] == "convex_hull":
        raise PalaeoError("torus_needs_rectangle", "Toroidal distances require a rectangular window")
    from scipy.spatial import cKDTree
    from scipy.stats import norm
    n = len(xy)
    if correction == "torus":
        xmin, xmax, ymin, ymax = area["bounds"]
        sides = np.array([xmax - xmin, ymax - ymin])
        wrapped = np.mod(xy - [xmin, ymin], sides)
        wrapped[wrapped >= sides] = 0.0
        distances = cKDTree(wrapped, boxsize=sides).query(wrapped, k=2)[0][:, 1]
    else:
        distances = cKDTree(xy).query(xy, k=2)[0][:, 1]
    observed = float(distances.mean())
    intensity = n / area["area"]
    poisson = 1 / (2 * math.sqrt(intensity))
    expected = poisson + (0.0514 + 0.0412 / math.sqrt(n)) * area["perimeter"] / n if correction == "donnelly" else poisson
    se_mean = math.sqrt((4 - math.pi) * area["area"] / (4 * math.pi)) / n
    statistic = observed / expected
    se = se_mean / expected
    z = (statistic - 1) / se
    p = 2 * float(norm.sf(abs(z))) if alternative == "two_sided" else float(norm.cdf(z)) if alternative == "clustered" \
        else float(norm.sf(z))
    warnings, diagnostics = [], []
    coincident = _coincident(xy)
    if coincident:
        warnings.append({"code": "coincident_points",
                         "message": f"{coincident} pairs of points coincide; their zero nearest-neighbour distances pull R "
                                    "toward clustering", "details": {"pairs": coincident}})
    if area["type"] != "rectangle":
        diagnostics.append({"code": "derived_window", "message": AREA_NOTE})
    if correction == "torus" and area["type"] == "bounding_box":
        warnings.append({"code": "torus_bounding_box",
                         "message": "The fitted bounding box identifies opposite sample extrema on the torus; supply the surveyed rectangle when available"})
    if correction == "none":
        diagnostics.append({"code": "no_edge_correction",
                            "message": "No edge correction: boundary points have inflated nearest-neighbour distances, which "
                                       "biases R upward, most for small n"})
    if n < 30:
        diagnostics.append({"code": "small_sample", "message": "The normal approximation is rough for fewer than 30 points",
                            "details": {"n": n}})
    return Result("clark_evans", {
        "n": n, "statistic": statistic, "mean_distance": observed, "expected_distance": expected, "standard_error": se,
        "z": z, "p_value": p, "alternative": alternative, "correction": correction, **_window_fields(area),
        "nearest_neighbour_distances": distances, "points": xy},
        warnings=warnings, diagnostics=diagnostics, headline=("statistic", "z", "p_value", "n"))


def isotropic_weights(xy, distances, bounds):
    """Ripley's (1977) isotropic edge weights for a rectangle: 1 / fraction of each circle's circumference inside."""
    xmin, xmax, ymin, ymax = bounds
    edges = np.column_stack([xy[:, 0] - xmin, xy[:, 1] - ymin, xmax - xy[:, 0], ymax - xy[:, 1]])
    r = distances
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where(edges[:, :, None] < r[:, None, :],
                         np.arccos(np.clip(edges[:, :, None] / np.where(r[:, None, :] > 0, r[:, None, :], 1.0), -1, 1)), 0.0)
    outside = 2 * alpha.sum(axis=1)
    for first, second in ((0, 1), (1, 2), (2, 3), (3, 0)):
        outside -= np.maximum(0.0, alpha[:, first] + alpha[:, second] - np.pi / 2)
    inside = 1 - outside / (2 * np.pi)
    if np.any(inside <= 64 * np.finfo(float).eps):
        raise PalaeoError("unsupported_radius", "The circle inside the window has negligible visible circumference",
                          hint="Use a smaller maximum radius for isotropic correction.")
    return 1 / inside


def k_function(xy, radii, bounds, area, correction):
    """K(r) on the radius grid for points in a rectangle (NaN where the border estimator has no eligible points)."""
    n = len(xy)
    distances = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    off = ~np.eye(n, dtype=bool)
    if correction == "border":
        border = np.minimum.reduce([xy[:, 0] - bounds[0], bounds[1] - xy[:, 0], xy[:, 1] - bounds[2], bounds[3] - xy[:, 1]])
        out = np.full(len(radii), np.nan)
        within = np.where(off, distances, np.inf)
        for k, r in enumerate(radii):
            eligible = border >= r
            count = int(eligible.sum())
            if count:
                out[k] = area * float((within[eligible] <= r).sum()) / (n * count)
        return out
    pair = distances[off]
    if correction == "isotropic":
        weights = isotropic_weights(xy, np.where(distances <= radii[-1], distances, 0.0), bounds)[off]
    else:
        weights = np.ones_like(pair)
    order = np.argsort(pair, kind="stable")
    cumulative = np.concatenate([[0.0], np.cumsum(weights[order])])
    index = np.searchsorted(pair[order], radii, side="right")
    return area * cumulative[index] / (n * (n - 1))


@operation(domain="morphometrics", summary="Ripley's K and L functions of a point pattern in a rectangle, with a seeded CSR envelope",
           keywords=("ripley", "K function", "L function", "point pattern", "spatial", "second-order", "clustering",
                     "inhibition", "csr", "envelope", "edge correction"),
           conventions=("K(r) = A / (n (n - 1)) * sum_{i != j} w_ij 1(d_ij <= r) for 'none' (w = 1) and 'isotropic' (Ripley 1977 "
                        "circumference weights), as spatstat Kest; PAST normalises by n^2 instead of n(n - 1)",
                        "correction='border' is the reduced-sample estimator K(r) = A sum_{i: b_i >= r} #{j != i: d_ij <= r} / "
                        "(n #{i: b_i >= r}), b_i = distance to the boundary, as spatstat Kest 'border'",
                        "L(r) = sqrt(K(r)/pi); under complete spatial randomness K = pi r^2 and L(r) - r = 0",
                        "envelope: pointwise minimum and maximum of L(r) - r over `simulations` binomial CSR patterns of n "
                        "points in the same window, with the same correction",
                        "window: an explicit (xmin, xmax, ymin, ymax) rectangle or the bounding box; default radii run to "
                        "min(shorter side / 4, sqrt(1000 / (pi * intensity))), spatstat's rmax.rule for K"),
           variants=("correction",), plot="morphometrics:point_pattern")
def ripley_k(points, radii=None, *, window: Literal["bounding_box"] | tuple = "bounding_box",
             correction: Literal["none", "border", "isotropic"] = "isotropic", simulations: int = 99,
             slope_range: tuple | None = None, seed: int | None = None):
    """Ripley's K function and its L transform, with a pointwise simulation envelope under complete spatial randomness.

    K(r) is the expected number of further points within distance r of a typical point, divided by the
    intensity; L(r) - r is above zero for clustering and below zero for inhibition (regular spacing) at
    scale r. The window is a rectangle (explicit or the bounding box). `correction` names the edge
    correction: `"isotropic"` (Ripley's circumference weights), `"border"` (reduced sample) or `"none"`
    (biased downward at large r). `radii` defaults to 64 values from 0 to spatstat's rule, the smaller of a
    quarter of the shorter side and sqrt(1000 / (pi * intensity)). Isotropic radii must be below
    half the window diagonal, where a circle at the window centre loses all visible circumference.
    `simulations` CSR patterns (0 to skip) give a pointwise envelope of L(r) - r; with 99 simulations a
    curve outside it at a fixed, pre-chosen r has two-sided pointwise significance 0.02, but scanning all
    r inflates the error rate.

    Fields: `r`, `K`, `L`, `L_minus_r`, `theoretical_K` (pi r^2), `envelope_low`, `envelope_high` (or None),
    `table`, `area`, `n`, `points`, `bounds`.

    >>> import palaeokit as pk
    >>> grid = [[x, y] for x in range(5) for y in range(5)]
    >>> r = pk.ripley_k(grid, [0, 0.5, 1.0], window=(-0.5, 4.5, -0.5, 4.5), correction="none", simulations=0)
    >>> [round(v, 4) for v in r.K.tolist()]
    [0.0, 0.0, 3.3333]
    """
    option(correction, ("none", "border", "isotropic"), "correction")
    if isinstance(simulations, bool) or not isinstance(simulations, (int, np.integer)) or simulations < 0:
        raise PalaeoError("invalid_option", "simulations must be a non-negative integer (0 skips the envelope)")
    if simulations > LIMITS["permutations"]:
        raise PalaeoError("resource_limit", f"simulations={simulations} exceeds the limit of {LIMITS['permutations']}")
    xy = _points(points, "ripley_k")
    area = _window(xy, window, ("bounding_box",))
    bounds = area["bounds"]
    n = len(xy)
    square_guard(n, 4, "pairwise distances")
    if radii is None:
        rmax = min(min(bounds[1] - bounds[0], bounds[3] - bounds[2]) / 4, math.sqrt(1000 / (math.pi * n / area["area"])))
        radii = np.linspace(0, rmax, 64)
    else:
        try:
            radii = np.asarray(radii, dtype=float).ravel()
        except (TypeError, ValueError) as exc:
            raise PalaeoError("invalid_radii", "radii must be finite, non-negative and increasing") from exc
        if not len(radii) or not np.isfinite(radii).all() or (radii < 0).any() or (np.diff(radii) <= 0).any():
            raise PalaeoError("invalid_radii", "radii must be finite, non-negative and strictly increasing")
    if correction == "isotropic" and radii[-1] >= math.hypot(bounds[1] - bounds[0], bounds[3] - bounds[2]) / 2:
        raise PalaeoError("unsupported_radius", "Isotropic K requires radii below half the window diagonal",
                          hint="Reduce the largest requested radius.")
    k = k_function(xy, radii, bounds, area["area"], correction)
    include = (radii > 0) & (k > 0) & np.isfinite(k)
    if slope_range is not None:
        interval = np.asarray(slope_range, dtype=float)
        if interval.shape != (2,) or not np.all(np.isfinite(interval)) or not 0 < interval[0] < interval[1]:
            raise PalaeoError("invalid_radii", "slope_range must contain two increasing, positive radii")
        include &= (radii >= interval[0]) & (radii <= interval[1])
    fractal_dimension = None
    if include.sum() >= 2:
        fractal_dimension = float(np.polyfit(np.log(radii[include]), np.log(k[include]), 1)[0])
    elif slope_range is not None:
        raise PalaeoError("insufficient_radii", "The slope interval needs at least two distinct radii with positive finite K")
    big = np.sqrt(np.maximum(k, 0) / np.pi)
    low = high = None
    if simulations:
        rng = np.random.default_rng(used_seed(seed))
        curves = np.empty((int(simulations), len(radii)))
        for s in range(int(simulations)):
            sim = np.column_stack([rng.uniform(bounds[0], bounds[1], n), rng.uniform(bounds[2], bounds[3], n)])
            curves[s] = np.sqrt(np.maximum(k_function(sim, radii, bounds, area["area"], correction), 0) / np.pi) - radii
        with np.errstate(all="ignore"):
            low, high = np.nanmin(curves, axis=0), np.nanmax(curves, axis=0)
    warnings, diagnostics = [], []
    if np.isnan(k).any():
        warnings.append({"code": "border_undefined",
                         "message": "No point lies at least r from the boundary for the largest radii; K is NaN there",
                         "details": {"first_undefined_r": float(radii[np.isnan(k)][0])}})
    shortest = min(bounds[1] - bounds[0], bounds[3] - bounds[2])
    if radii.max() > shortest / 2:
        warnings.append({"code": "large_radius",
                         "message": "Radii beyond half the shorter side of the window rest on few pairs and strong edge "
                                    "corrections", "details": {"max_r": float(radii.max()), "short_side": shortest}})
    coincident = _coincident(xy)
    if coincident:
        warnings.append({"code": "coincident_points", "message": f"{coincident} pairs of points coincide",
                         "details": {"pairs": coincident}})
    if area["type"] == "bounding_box":
        diagnostics.append({"code": "derived_window", "message": AREA_NOTE})
    table = Table({"r": radii, "K": k, "L": big, "L_minus_r": big - radii, "theoretical_K": np.pi * radii**2,
                   **({} if low is None else {"envelope_low": low, "envelope_high": high})})
    return Result("ripley_k", {
        "n": n, "correction": correction, "r": radii, "K": k, "L": big, "L_minus_r": big - radii,
        "fractal_dimension": fractal_dimension, "slope_radii": radii[include],
        "theoretical_K": np.pi * radii**2, "envelope_low": low, "envelope_high": high,
        "simulations": int(simulations), "table": table, **_window_fields(area), "points": xy},
        warnings=warnings, diagnostics=diagnostics, headline=("n", "correction", "table"))
