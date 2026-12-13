"""Foster (1996, AJ 112, 1709) local projections, Walsh (1923) functions
and sinusoidal fits after Mallat & Zhang (1993) and Hammer (PAST 5.4,
pp. 181, 220, 224). Frequencies here are cycles per position unit.
"""

import math
from numbers import Real

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import f

from ._data import vector
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work
from ._registry import operation
from ._result import Result, Table
from ._timeseries import _require_variation, even_step, series


def _grid(values, name, *, positive=True, ordered=True):
    values = vector(values, name)
    if (
        not len(values)
        or (positive and values.min() <= 0)
        or (np.any(np.diff(values) <= 0) if ordered else len(set(values)) < len(values))
    ):
        raise PalaeoError(
            "invalid_grid",
            f"Supply distinct {'positive ' if positive else ''}{name}" + (" in increasing order" if ordered else ""),
        )
    return values


def _default(t, size):
    span = float(np.ptp(t))
    # This upper limit is a reference frequency for irregular observations.
    return np.linspace(1 / span, (len(t) - 1) / (2 * span), size)


def _project(theta, y, c):
    """Batch of weighted three-term fits, eliminating the intercept first."""
    with np.errstate(over="ignore", under="ignore"):
        w = np.exp(-c * theta**2)
    total = w.sum(axis=1, keepdims=True)
    w /= np.where(total > 0, total, 1.0)

    def dot(a, b):
        return (w * a * b).sum(axis=1)

    def center(a):
        m = (w * a).sum(axis=1)
        return a - m[:, None], m

    n = 1 / np.maximum((w * w).sum(axis=1), 1e-300)
    n[total[:, 0] == 0] = 0.0
    x, mx = center(y)
    u, mu = center(np.cos(theta))
    v, mv = center(np.sin(theta))
    uu, vv, uv, ux, vx = dot(u, u), dot(v, v), dot(u, v), dot(u, x), dot(v, x)
    det = uu * vv - uv**2
    ok = (det > 1e-12 * (uu + vv) ** 2) & (n > 3.0) & (dot(x, x) > 0)
    det[~ok] = np.nan
    a, b = (vv * ux - uv * vx) / det, (uu * vx - uv * ux) / det
    fit = a[:, None] * u + b[:, None] * v
    residual = x - fit
    signal, noise = dot(fit, fit), dot(residual, residual)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (n - 3) * signal / (2 * noise)
    z[ok & (noise <= 1e-26 * signal)] = np.inf
    return z, np.hypot(a, b), n, mx - mu * a - mv * b, a, b


@operation(
    domain="stratigraphy",
    summary="Foster weighted wavelet Z transform of unevenly sampled observations",
    keywords=("wavelet on irregular sampling", "weighted wavelet Z transform", "WWZ", "time frequency", "scalogram",
              "weighted wavelet", "uneven", "time series"),
    conventions=("frequencies in cycles per unit", "Gaussian weights", "PAST decay c=1/72", "frequency by centre"),
    plot="stratigraphy:wwz_map",
)
def wwz(
    x: object,
    *,
    t: object = None,
    data: object = None,
    frequencies: object = None,
    centers: object = None,
    c: float = 1 / 72,
) -> Result:
    """Locate transient periodicity on a regular or irregular axis.

    Supply increasing frequencies and window centers. The default grids span
    one cycle to the mean-spacing Nyquist and the observed interval. Inspect
    effective_n before interpreting peaks. Sparse or singular cells are
    masked, a perfect local fit has infinite Z. There is no significance test.

    >>> import palaeokit as pk
    >>> pk.wwz([2,1,3,2,5,3], t=[0,1,2,4,5,7], frequencies=[.2], centers=[3]).power.shape
    (1, 1)
    """
    t, y, info = series(x, data, t, "wwz", minimum=4)
    _require_variation(y, "wwz")
    if isinstance(c, bool) or not isinstance(c, Real) or not math.isfinite(c) or c <= 0:
        raise PalaeoError("invalid_decay", "The wavelet decay c must be positive and finite")
    grid = _default(t, 64) if frequencies is None else _grid(frequencies, "frequencies")
    tau = np.linspace(t.min(), t.max(), 64) if centers is None else _grid(centers, "centers", positive=False)
    count = len(grid) * len(tau)
    guard_work(count * len(t), "work_units", "WWZ grid")
    tile = min(count, max(1, 131072 // len(t)))
    guard_bytes(112 * count + 160 * tile * len(t), "WWZ maps and projection tile")
    out = np.empty((6, count))
    for start in range(0, count, tile):
        stop = min(start + tile, count)
        i, j = np.divmod(np.arange(start, stop), len(tau))
        theta = (2 * np.pi * grid[i, None]) * (t - tau[j, None])
        out[:, start:stop] = _project(theta, y, c)
    z, amp, n, mean, a, b = out.reshape(6, len(grid), len(tau))
    missing = int(np.isnan(z).sum())
    if missing == count:
        raise PalaeoError(
            "no_support", "No window has a full-rank fit, variation and more than three effective observations"
        )
    if missing:
        info["notes"].append(Diagnostic("unsupported_windows", "Undefined local fits are masked", {"cells": missing}))
    if np.isinf(z).any():
        info["notes"].append(Diagnostic("exact_sinusoid", "Zero numerical residual variance gives infinite WWZ"))
    i, j = np.unravel_index(np.nanargmax(z), z.shape)
    return Result(
        "wwz",
        dict(
            power=z,
            amplitude=amp,
            effective_n=n,
            intercept=mean,
            cosine=a,
            sine=b,
            c=c,
            centers=tau,
            frequencies=grid,
            peak_frequency=grid[i],
            peak_center=tau[j],
            peak_z=z[i, j],
            valid=~np.isnan(z),
            unit=info["unit"],
        ),
        warnings=info["warnings"],
        diagnostics=info["notes"],
        headline=("peak_frequency", "peak_center", "peak_z"),
    )


@operation(
    domain="stratigraphy",
    summary="Walsh sequency power for evenly spaced binary or ordinal observations",
    keywords=("square wave spectrum", "Walsh sequency power", "Hadamard", "sal", "cal"),
    conventions=("recode 2x−1 before zero padding", "dyadic mean coefficients", "pair by cyclic sign changes"),
)
def walsh_spectrum(x: object, *, t: object = None, data: object = None) -> Result:
    """Pair Walsh coefficients of integer data by cycles per unit.

    Coefficients are indexed by the number of interior sign changes. DC
    and the alternating sequence each have one coefficient. Summed power
    equals the mean square of the recoded, padded data.

    >>> import palaeokit as pk
    >>> pk.walsh_spectrum([0,1,0,1]).power.tolist()
    [0.0, 0.0, 1.0]
    """
    t, y, info = series(x, data, t, "walsh_spectrum", minimum=2)
    dt = abs(even_step(t, "walsh_spectrum"))
    if np.any(y != np.floor(y)):
        raise PalaeoError("not_ordinal", "Walsh input must contain integer codes")
    k = (len(y) - 1).bit_length()
    n = 1 << k
    guard_bytes(144 * n, "Walsh transform")
    w = np.zeros(n)
    w[: len(y)] = 2 * y - 1
    order = np.arange(n)
    gray = order ^ (order >> 1)
    rows = np.zeros_like(order)
    for i in range(k):
        block = w.reshape(-1, 2, 1 << i)
        a, b = block[:, 0].copy(), block[:, 1]
        block[:, 0], block[:, 1] = a + b, a - b
        rows = (rows << 1) | ((gray >> i) & 1)
    coeff = w[rows] / n
    cal = np.r_[coeff[::2], 0.0]
    sal = np.r_[0.0, coeff[1::2]]
    power = cal**2 + sal**2
    freq = np.arange(len(power)) / (n * dt)
    return Result(
        "walsh_spectrum",
        dict(
            n=len(y),
            padded_length=n,
            coefficients=coeff,
            cal=cal,
            sal=sal,
            power=power,
            sequency=freq,
            dc=coeff[0],
            peak_sequency=freq[1 + np.argmax(power[1:])],
        ),
        diagnostics=info["notes"],
        warnings=info["warnings"],
        headline=("padded_length", "peak_sequency"),
    )


def _solve(t, y, freq):
    theta = (2 * np.pi * t[:, None]) * freq
    design = np.column_stack((np.ones(len(t)), np.cos(theta), np.sin(theta)))
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-12)
    if rank != design.shape[1]:
        return None
    fit = design @ coef
    return coef, fit, float(np.sum((y - fit) ** 2))


def _harmonic_result(op, t, y, info, freq, intercept, a, b, fit, path=None):
    n, k = len(y), len(freq)
    rss = float((y - fit) @ (y - fit))
    total = float(np.sum((y - y.mean()) ** 2))
    fixed = path is None
    parameters = 1 + (2 if fixed else 3) * k
    fields = dict(
        n=n,
        intercept=intercept,
        fitted=fit,
        residuals=y - fit,
        rss=rss,
        r_squared=1 - rss / total,
        origin=t[0],
        harmonics=Table(
            dict(frequency=freq, period=1 / freq, cosine=a, sine=b, amplitude=np.hypot(a, b), phase=np.arctan2(b, a))
        ),
    )
    if rss <= total * 1e-26:
        info["notes"].append(Diagnostic("perfect_fit", "AIC is undefined at zero residual variance"))
        fields["aic"] = None
    else:
        fields["aic"] = n * (1 + math.log(2 * math.pi * rss / n)) + 2 * (parameters + 1)
    if fixed:
        df = n - parameters
        ratio = (max(0.0, total - rss) * df / (2 * k * rss)) if rss else math.inf
        fields.update(statistic=ratio, df_model=2 * k, df_residual=df, p_value=float(f.sf(ratio, 2 * k, df)))
    else:
        fields.update(rss_path=path, terms=k)
        info["notes"].append(
            Diagnostic("frequency_selection", "No fixed-design F test after searching the frequencies")
        )
    return Result(op, fields, diagnostics=info["notes"], warnings=info["warnings"], headline=("r_squared", "rss"))


@operation(
    domain="stratigraphy",
    summary="Fit sinusoids and phases for fixed periods by simultaneous least squares",
    name_terms=("sinusoidal",),
    keywords=("regress on fixed periods", "fit sinusoids and phases", "harmonic regression"),
    conventions=("SVD with intercept", "A cos(2π f (t−first) − phase)", "Gaussian AIC with fixed periods"),
)
def sinusoidal_regression(x: object, periods: object, *, t: object = None, data: object = None) -> Result:
    """Fit fixed periods simultaneously, returning amplitudes and phases in radians.

    The joint F test assumes independent Gaussian errors and periods chosen
    in advance. Ordered positions may be uneven. Phase refers to the first
    observation so that shifting the time origin preserves the coefficients.

    >>> import palaeokit as pk
    >>> round(pk.sinusoidal_regression([3,2,1,2]*3, [4]).r_squared, 5)
    1.0
    """
    t, y, info = series(x, data, t, "sinusoidal_regression", minimum=4)
    _require_variation(y, "sinusoidal_regression")
    freq = 1 / _grid(periods, "periods", ordered=False)
    k = len(freq)
    if 2 * k + 1 >= len(t):
        raise PalaeoError("insufficient_samples", "Leave positive residual degrees of freedom")
    guard_bytes(96 * len(t) * k, "sinusoidal regression")
    guard_work(len(t) * (2 * k + 1) ** 2, "work_units", "harmonic SVD")
    out = _solve(t - t[0], y, freq)
    if out is None:
        raise PalaeoError("aliased_periods", "The harmonic design has dependent columns")
    coef, fit, _ = out
    return _harmonic_result("sinusoidal_regression", t, y, info, freq, coef[0], coef[1 : k + 1], coef[k + 1 :], fit)


@operation(
    domain="stratigraphy",
    summary="Search residual frequencies sequentially for matching pursuit harmonics",
    keywords=("matching pursuit harmonics", "search residual frequencies", "decompose periodicity"),
    conventions=("greedy residual least squares", "grid and optional bounded refinement", "no post-selection p"),
)
def matching_pursuit(
    x: object, *, terms: int = 1, frequencies: object = None, t: object = None, data: object = None
) -> Result:
    """Subtract one fitted sinusoid at a time, retaining the RSS path.

    Supply a fixed dictionary of increasing frequencies or let each step
    refine the best point of a dense grid between one cycle per record
    and the mean-spacing Nyquist. This greedy search may revisit terms.

    >>> import palaeokit as pk
    >>> r = pk.matching_pursuit([2,0,-2,0]*4, frequencies=[.125,.25,.35])
    >>> r.harmonics["period"].tolist()
    [4.0]
    """
    t, y, info = series(x, data, t, "matching_pursuit", minimum=5)
    _require_variation(y, "matching_pursuit")
    if type(terms) is not int or terms < 1 or 3 * terms + 1 >= len(y):
        raise PalaeoError("invalid_terms", "Use positive integer terms with more observations than fitted parameters")
    count = max(64, 5 * len(t))
    guard_bytes(240 * len(t), "pursuit workspace")
    grid = _default(t, count) if frequencies is None else _grid(frequencies, "frequencies")
    guard_work(terms * len(t) * (len(grid) + 80), "work_units", "residual frequency search")
    dt = t - t[0]
    fit = np.zeros(len(t))
    history, chosen, coef = [], [], []
    total = float(np.sum((y - y.mean()) ** 2))
    for _ in range(terms):
        residual = y - fit

        def evaluate(frequency, residual=residual):
            out = _solve(dt, residual, frequency)
            return np.inf if out is None else out[-1]

        costs = np.array([evaluate(v) for v in grid])
        i = int(costs.argmin())
        if not np.isfinite(costs[i]):
            raise PalaeoError("aliased_periods", "No trial frequency has a full-rank harmonic design")
        freq = grid[i]
        if frequencies is None:
            bounds = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
            local = minimize_scalar(evaluate, bounds=bounds, method="bounded", options={"xatol": 1e-13 / np.ptp(dt)})
            if local.success and local.fun < costs[i]:
                freq = local.x
        beta, add, rss = _solve(dt, residual, freq)
        if rss >= total * (1 - 1e-14) and not history:
            raise PalaeoError("no_support", "No trial frequency explains variation")
        if history and rss >= history[-1] * (1 - 1e-14):
            break
        chosen.append(freq)
        coef.append(beta)
        fit += add
        history.append(rss)
        if rss < total * 1e-26:
            break
    intercept, a, b = np.array(coef).T
    return _harmonic_result("matching_pursuit", t, y, info, np.array(chosen), intercept.sum(), a, b, fit, history)
