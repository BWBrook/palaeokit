"""Column transforms, log-ratio coordinates and interpolation on a measured time axis."""

from typing import Literal

import numpy as np

from ._data import Abundance, Counts, Measurements, Transformed, vector
from ._errors import PalaeoError, option
from ._registry import operation
from ._result import Result
from ._timeseries import even_step, series
from ._transforms import _out, _source


TABLES = (Measurements, Counts, Abundance, Transformed)


def _numeric(x, op):
    table, values = _source(x, op, TABLES)
    if not np.isfinite(values).all():
        raise PalaeoError("missing_values", f"{op} needs a complete numeric table")
    return table, values


def _positive(x, name):
    table, values = _numeric(x, name)
    if np.any(values <= 0):
        raise PalaeoError("nonpositive_values", f"{name} requires strictly positive components")
    return table, values


def _replace(values, delta):
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not np.isfinite(delta) or delta <= 0:
        raise PalaeoError("invalid_delta", "Supply a finite positive replacement in the units of the input")
    if (values < 0).any():
        raise PalaeoError("negative_values", "A composition cannot contain negative parts")
    zero = values == 0
    active = zero.any(axis=1)
    if not np.any(active):
        return values.copy()
    rows = values[active]
    scale = np.maximum(rows.max(axis=1, keepdims=True), delta)
    total = (rows / scale).sum(axis=1, keepdims=True)
    removed = zero[active].sum(axis=1, keepdims=True) * (delta / scale)
    if np.any(removed >= total):
        raise PalaeoError("invalid_delta", "Replacement must leave positive mass in every composition")
    result = values.copy()
    result[active] = np.where(zero[active], delta, rows * ((total - removed) / total))
    if np.any(result == 0):
        raise PalaeoError("numeric_range", "A positive replaced component is below floating-point range")
    return result


@operation(
    domain="data",
    summary="Base-10 logarithm of positive measurements or abundances",
    keywords=("logarithm", "transform", "log scale"),
    conventions=("base 10, positive values only",),
)
def log10(x):
    """Return base-10 logarithms, retaining the labels and positions of the input table.

    >>> import palaeokit as pk
    >>> pk.log10(pk.measurements([[1,100]])).values.tolist()
    [[0.0, 2.0]]
    """
    table, values = _positive(x, "log10")
    return _out(table, np.log10(values), "log10")


@operation(
    conventions=("Fit an independent slope and intercept per column by least squares against positions or row order.",),
    domain="data",
    summary="Remove a least-squares linear trend from each column",
    keywords=("detrend", "remove trend", "linear regression", "time series"),
)
def detrend(x, *, t=None):
    """Subtract the fitted intercept and slope on explicit t, table positions, or sample index.

    >>> import palaeokit as pk
    >>> pk.detrend(pk.measurements([[2],[4],[6]])).values.tolist()
    [[0.0], [0.0], [0.0]]
    """
    table, values = _numeric(x, "detrend")
    if t is not None and table.positions is not None:
        raise PalaeoError("invalid_call", "Choose either table positions or an explicit t")
    if t is None:
        t = np.arange(len(values)) if table.positions is None else table.positions.values
    time = vector(t, "t")
    if len(time) != len(values):
        raise PalaeoError("pair_alignment", "t needs one value per row")
    if len(time) < 2 or np.ptp(time) == 0:
        raise PalaeoError("rank_deficient", "Fitting a slope needs two distinct positions")
    centered = time - np.mean(time)
    slope = centered @ (values - values.mean(axis=0)) / (centered @ centered)
    intercept = values.mean(axis=0) - time.mean() * slope
    return _out(
        table,
        values - (values.mean(axis=0) + np.outer(centered, slope)),
        "detrend",
        slope=slope.tolist(),
        intercept=intercept.tolist(),
    )


@operation(
    domain="data",
    summary="Box–Cox powers fitted by profile likelihood or Shapiro–Wilk normality",
    keywords=("power transformation", "box cox", "normality"),
    variants=("method",),
    conventions=("per-column lambda in [-4,4], shift explicitly in input units",),
)
def box_cox(x, *, method: Literal["ml", "shapiro_wilk"] = "ml", power: float | None = None, shift: float = 0.0):
    """Return transformed columns and their powers in attrs. A supplied power bypasses estimation.

    >>> import palaeokit as pk
    >>> pk.box_cox(pk.measurements([[1],[2]]),power=1).values.tolist()
    [[0.0], [1.0]]
    """
    from scipy.optimize import minimize_scalar
    from scipy.special import boxcox
    from scipy.stats import boxcox_llf, shapiro

    option(method, ("ml", "shapiro_wilk"), "method")
    table, values = _numeric(x, "box_cox")
    if not isinstance(shift, (int, float)) or not np.isfinite(shift):
        raise PalaeoError("invalid_shift", "shift must be finite")
    values += shift
    if (values <= 0).any():
        raise PalaeoError("nonpositive_values", "Box–Cox needs positive values after the declared shift")
    if power is not None and (not isinstance(power, (int, float)) or not np.isfinite(power)):
        raise PalaeoError("invalid_power", "The Box–Cox power must be finite")
    powers = []
    for column in values.T:
        if power is not None:
            powers.append(float(power))
            continue
        if len(column) < 3 or np.ptp(column) == 0:
            raise PalaeoError(
                "unidentifiable_power", "Fitting lambda requires at least three nonconstant measurements"
            )

        def loss(lam):
            return -float(boxcox_llf(lam, column) if method == "ml" else shapiro(boxcox(column, lam)).statistic)

        fit = minimize_scalar(loss, method="bounded", bounds=(-4, 4), options={"xatol": 1e-10})
        powers.append(min((-4.0, fit.x, 4.0), key=loss))
    transformed = boxcox(values, np.asarray(powers))
    if not np.isfinite(transformed).all():
        raise PalaeoError("numeric_range", "Box–Cox transformation exceeds floating-point range")
    return _out(table, transformed, "box_cox", powers=powers, shift=shift, method=method)


@operation(
    domain="data",
    summary="Multiplicative zero replacement preserving each original composition total",
    keywords=("martin fernandez", "simplex", "zero replacement", "compositional"),
    conventions=("each zero receives delta and the positive mass is multiplied by 1-z*delta/total",),
)
def replace_zeros(x, *, delta: float):
    """Replace rounded zeros with delta, preserving closure and every positive-part ratio.

    >>> import palaeokit as pk
    >>> pk.replace_zeros(pk.counts([[0,2,2]]),delta=1).values.tolist()
    [[1.0, 1.5, 1.5]]
    """
    table, values = _numeric(x, "replace_zeros")
    return _out(table, _replace(values, delta), "replace_zeros", delta=delta)


@operation(
    domain="data",
    summary="Additive log-ratio coordinates relative to a named reference component",
    keywords=("aitchison", "alr", "composition", "log ratio"),
    conventions=("D-1 natural-log contrasts relative to the last or named part",),
)
def alr(x, *, reference: str | None = None):
    """Return one coordinate per non-reference part, preserving sample labels and metadata.

    >>> import palaeokit as pk
    >>> pk.alr(pk.counts([[4,2,1]])).shape
    (1, 2)
    """
    table, values = _positive(x, "alr")
    if values.shape[1] < 2:
        raise PalaeoError("insufficient_variables", "A log ratio needs at least two parts")
    reference = table.columns[-1] if reference is None else reference
    if reference not in table.columns:
        raise PalaeoError("unknown_column", "The ALR reference must name a component", column=reference)
    idx = table.columns.index(reference)
    keep = [j for j in range(values.shape[1]) if j != idx]
    logs = np.log(values)
    return _out(table._subset(cols=keep), logs[:, keep] - logs[:, [idx]], "alr", reference=reference)


@operation(
    domain="data",
    summary="Isometric log-ratio coordinates in the sequential Helmert basis",
    keywords=("ilr", "aitchison", "compositional balances", "orthonormal log ratio"),
    conventions=("balance j contrasts the first j parts against part j+1, positive leading entries",),
)
def ilr(x):
    """Return the D-1 orthonormal balances of each D-part composition in input column order.

    >>> import palaeokit as pk
    >>> pk.ilr(pk.counts([[2,2,2]])).values.tolist()
    [[0.0, 0.0]]
    """
    table, values = _positive(x, "ilr")
    if values.shape[1] < 2:
        raise PalaeoError("insufficient_variables", "An isometric log ratio needs at least two parts")
    logs = np.log(values)
    j = np.arange(1, values.shape[1])
    balances = (np.cumsum(logs[:, :-1], axis=1) - j * logs[:, 1:]) / np.sqrt(j * (j + 1))
    subset = table._subset(cols=range(len(j)))._with(columns=tuple(f"ilr{i}" for i in j))
    return _out(subset, balances, "ilr", parts=list(table.columns))


@operation(
    conventions=("Interpolate inside the observed interval. The 50-point Hamming sinc uses the lower Nyquist limit and renormalises edge weights.",),
    domain="data",
    summary="Interpolate a measured series with linear, cubic or antialiasing sinc weights",
    keywords=("resample", "regular grid", "time series", "Hamming"),
    variants=("method",),
    plot="data:series_line",
)
def interpolate_series(x, new_t, *, t=None, data=None, method: Literal["linear", "cubic", "sinc"] = "linear"):
    """Evaluate a series inside its observed interval. Sinc uses a 50-point Hamming window on even grids.

    >>> import palaeokit as pk
    >>> pk.interpolate_series([2,6],[1.5],t=[1,2]).values.tolist()
    [4.0]
    """
    from scipy.interpolate import CubicSpline

    option(method, ("linear", "cubic", "sinc"), "method")
    time, y, info = series(x, data, t, "interpolate_series", minimum=4 if method == "cubic" else 2)
    target = vector(new_t, "new_t")
    if time[0] > time[-1]:
        time, y = time[::-1], y[::-1]
    if not len(target) or target.min() < time[0] or target.max() > time[-1]:
        raise PalaeoError("extrapolation", "Every target position must lie in the observed interval")
    if method == "linear":
        result = np.interp(target, time, y)
    elif method == "cubic":
        result = CubicSpline(time, y)(target)
    else:
        dx = even_step(time, "sinc interpolation")
        if len(target) < 2 or np.any(np.diff(target) <= 0):
            raise PalaeoError(
                "invalid_grid", "Sinc needs an increasing regular target grid with at least two points"
            )
        cutoff = min(1.0, dx / even_step(target, "sinc interpolation"))
        result = np.empty(len(target))
        for i, u in enumerate((target - time[0]) / dx):
            center = int(np.floor(u))
            idx = np.arange(max(0, center - 24), min(len(y), center + 26))
            lag = idx - u
            weights = np.sinc(cutoff * lag) * (0.54 + 0.46 * np.cos(np.pi * lag / 25))
            result[i] = np.dot(weights, y[idx]) / weights.sum()
    return Result(
        "interpolate_series",
        {"positions": target, "values": result, "method": method, "unit": info["unit"]},
        diagnostics=info["notes"],
        warnings=info["warnings"],
        headline=("method",),
    )
