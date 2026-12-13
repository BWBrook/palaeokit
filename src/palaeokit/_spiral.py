"""Planar spirals, after Raup (1966), Hammer & Harper (2024) ch. 6
and the linearised regression and nonlinear centre fit of PAST 5.4 p. 191.
"""

import math
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from ._data import Container, Measurements, vector
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._morphometrics import Landmarks, _numeric_array
from ._registry import operation
from ._result import Result


def _profile(points, center, log):
    offset = points - center
    radius = np.linalg.norm(offset, axis=1)
    if radius.min() < 1e-11:
        return None
    theta = np.unwrap(np.arctan2(offset[:, 1], offset[:, 0]))
    theta -= theta[0]
    angle = theta - theta.mean()
    if angle @ angle < 1e-12:
        return None
    target = np.log(radius) if log else radius
    slope = (angle @ (target - target.mean())) / (angle @ angle)
    prediction = target.mean() + slope * angle
    if log and prediction.max() > 200:
        return None
    predicted = np.exp(prediction) if log else prediction
    return radius - predicted, theta, predicted, slope


def _starting_centers(points):
    """Use bounding box, centroid, and algebraic circles on the trace and its ends."""
    starts = [(points.max(axis=0) + points.min(axis=0)) / 2, points.mean(axis=0)]
    k = max(4, len(points) // 3)
    for row in (points, points[:k], points[-k:]):
        rhs = np.sum(row**2, axis=1)
        coef, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * row, np.ones(len(row)))), rhs, rcond=None)
        if rank == 3:
            starts.append(coef[:2])
    return starts


def _valid(out):
    if out is None:
        return False
    delta = np.diff(out[1])
    return np.all(out[2] > 0) and np.all(abs(delta) < np.pi - 1e-8) and (np.all(delta > 0) or np.all(delta < 0))


def _estimate(x, log, max_iter):
    def residual(c):
        result = _profile(x, c, log)
        return np.full(len(x), 1e4) if result is None else result[0]

    results = []
    for start in _starting_centers(x):
        fit = least_squares(
            residual,
            np.clip(start, -2.9, 2.9),
            bounds=(-3.0, 3.0),
            max_nfev=max_iter,
            gtol=1e-13,
            xtol=1e-13,
            ftol=1e-13,
        )
        if fit.success and not fit.active_mask.any() and _valid(_profile(x, fit.x, log)):
            results.append(fit)
    if not results:
        raise PalaeoError(
            "no_spiral",
            "No converged centre permits sequential positive radii and consistent angular order",
            hint="Check point order, increase sampling or specify a measured centre",
        )
    best = min(results, key=lambda fit: fit.cost)
    if np.linalg.cond(best.jac) > 1e10:
        raise PalaeoError("rank_deficient", "The centre is poorly determined from this arc")
    return best.x, len(results), best.nfev


@operation(
    domain="morphometrics",
    summary="Logarithmic spiral fit with Raup whorl expansion, or Archimedean growth",
    name_terms=("spiral",),
    keywords=("logarithmic spiral fit", "Raup whorl expansion", "Archimedes", "shell growth", "spiral center"),
    conventions=(
        "profile centre by radial RSS",
        "linear fit to log radius or radius",
        "positive angle from inner to outer",
        "W=exp(2πb) for logarithmic growth",
    ),
    variants=("model",),
    plot="morphometrics:spiral",
)
def fit_spiral(
    x: object,
    *,
    model: Literal["logarithmic", "archimedes"] = "logarithmic",
    center: object = None,
    max_iter: int = 400,
) -> Result:
    """Fit ordered planar points measured inwards or outwards around a centre.

    Consecutive bearings must differ by less than half a turn. Supply a
    known centre or use the nonlinear multistart estimate. Angle zero is
    the inner endpoint. A short observed arc gives weak centre information.

    >>> import palaeokit as pk
    >>> r = pk.fit_spiral([[1,0],[0,2],[-3,0],[0,-4],[5,0]], model="archimedes", center=[0,0])
    >>> round(r.radial_increment, 6)
    4.0
    """
    option(model, ("logarithmic", "archimedes"), "model")
    if isinstance(x, Landmarks) and len(x.samples) == 1:
        points = x.values[0]
    elif isinstance(x, Measurements):
        points = _numeric_array(x.values, "Coordinates")
    elif isinstance(x, Container):
        raise PalaeoError("wrong_kind", "Use a planar trace or a single landmark configuration")
    else:
        points = _numeric_array(x, "Coordinates")
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < (3 if center is not None else 5):
        raise PalaeoError("invalid_trace", "Use at least five ordered x,y pairs or three with a known centre")
    if type(max_iter) is not int or max_iter < 1:
        raise PalaeoError("invalid_option", "Use a positive optimisation budget")
    guard_bytes(512 * len(points), "spiral fit")
    guard_work(len(points) * (1 if center is not None else 5 * max_iter), "work_units", "spiral optimisation")
    origin = points.mean(axis=0)
    span = np.ptp(points, axis=0).max()
    if span == 0 or np.linalg.matrix_rank(points - origin) < 2:
        raise PalaeoError("invalid_trace", "A spiral must span two dimensions")
    unit = (points - origin) / span
    log = model == "logarithmic"
    it = successes = 0
    if center is None:
        c, successes, it = _estimate(unit, log, max_iter)
        center = origin + c * span
    else:
        center = vector(center, "center")
        if len(center) != 2:
            raise PalaeoError("invalid_center", "Supply an x,y pair")
        c = (center - origin) / span
    result = _profile(unit, c, log)
    if not _valid(result):
        raise PalaeoError("invalid_trace", "The spiral must have positive radii and consistent angular order")
    errors, theta, fitted, slope = result
    inward = slope * theta[-1] < 0
    start = -1 if inward else 0
    sign = 1 if slope >= 0 else -1
    angles = sign * (theta - theta[start])
    turns = np.ptp(theta) / (2 * np.pi)
    phase = math.atan2(*(points[start] - center)[::-1])
    b = float(abs(slope) if log else abs(slope) * span)
    fitted, errors = fitted * span, errors * span
    radial = fitted + errors
    rss = float(np.sum(errors**2))
    total = float(np.sum((radial - radial.mean()) ** 2))
    if total <= 1e-25 * np.sum(radial**2):
        raise PalaeoError("constant_radius", "A circle has no resolvable expansion direction")
    if log and b > 700 / (2 * np.pi):
        raise PalaeoError("unstable_fit", "The expansion per turn exceeds the numerical range")
    notes = []
    if turns < 1:
        notes.append(Diagnostic("short_arc", "Less than a full turn. Treat expansion as extrapolation"))
    growth = {"whorl_expansion": math.exp(2 * np.pi * b)} if log else {"radial_increment": 2 * np.pi * b}
    return Result(
        "fit_spiral",
        dict(
            model=model,
            center=center,
            center_estimated=bool(successes),
            successful_starts=successes,
            evaluations=it,
            converged=True,
            a=float(fitted[start]),
            b=b,
            turns=turns,
            points=points,
            angles=angles,
            start_angle=phase,
            handedness="counterclockwise" if sign == 1 else "clockwise",
            direction="inward" if inward else "outward",
            radii=radial,
            fitted=fitted,
            residuals=errors,
            rss=rss,
            r_squared=1 - rss / total,
            **growth,
        ),
        diagnostics=notes,
        headline=("model", "a", "b", *growth),
    )
