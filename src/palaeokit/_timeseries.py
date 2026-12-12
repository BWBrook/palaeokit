"""Time series along a stratigraphic or temporal axis: periodogram, correlograms, trend test and smoothers.

Every function takes a series as a one-column Measurements table with positions, a column name with
`data=`, or plain values with optional `t=` positions.
"""

import math
from numbers import Real
from typing import Literal

import numpy as np

from ._data import Measurements, Positions, pick_columns, square_guard, vector
from ._errors import PalaeoError, option
from ._registry import operation
from ._result import Result, Table

SPACING_TOLERANCE = 1e-9
DEGENERATE = 1e-12
NO_VARIATION = 1e-12


def series(x, data, t, op, minimum=3):
    """(t, y, info) of one series; info carries the position name and unit and any notes."""
    notes, picked = [], []
    if data is not None:
        if not isinstance(data, Measurements):
            raise PalaeoError("wrong_kind", f"{op} data= must be a Measurements table",
                              hint="Declare it with measurements(x, positions=...).")
        if not isinstance(x, str):
            raise PalaeoError("invalid_call", f"With data=, name the variable as a string; variables are {list(data.columns)}")
        (index,), picked = pick_columns(data, (x,), ("x",))
        table, column = data, data.values[:, index]
    elif isinstance(x, Measurements):
        if x.shape[1] != 1:
            raise PalaeoError("invalid_vector", f"{op} needs one variable; this table has {x.shape[1]}",
                              hint=f"Pass data=table and the variable name, one of {list(x.columns)}.")
        table, column = x, x.values[:, 0]
    elif hasattr(x, "kind") and hasattr(x, "values"):
        raise PalaeoError("wrong_kind", f"{op} takes continuous measurements; got {x.kind} data",
                          hint="Compute a per-sample quantity first (for example a diversity index) and pass its values.")
    else:
        table, column = None, None
    if table is not None:
        if np.isnan(column).any():
            raise PalaeoError("missing_values", f"{op} needs a complete series; the variable has declared missing values",
                              hint="Drop those samples explicitly with exclude(..., reason=...) or interpolate them yourself.")
        if t is not None:
            raise PalaeoError("invalid_call", "The table carries the positions; do not pass t= as well")
        y = np.asarray(column, dtype=float)
        if table.positions is None:
            positions, name, unit = np.arange(1.0, len(y) + 1), "index", None
            notes.append({"code": "unit_spacing_assumed", "message": "No positions attached: samples are taken as evenly "
                          "spaced at 1, 2, ..., n", "details": {}})
        else:
            positions, name, unit = np.asarray(table.positions.values, dtype=float), table.positions.name, table.positions.unit
        warnings = list(table.warnings) + picked
    else:
        warnings = []
        y = vector(x, "x")
        if t is None:
            positions, name, unit = np.arange(1.0, len(y) + 1), "index", None
            notes.append({"code": "unit_spacing_assumed", "message": "No t= given: samples are taken as evenly spaced at "
                          "1, 2, ..., n", "details": {}})
        else:
            positions = np.asarray(Positions(vector(t, "t"), "t").values, dtype=float)
            name, unit = "t", None
            if len(positions) != len(y):
                raise PalaeoError("pair_alignment", "x and t must have equal lengths", x=len(y), t=len(positions))
    if len(y) < minimum:
        raise PalaeoError("insufficient_samples", f"{op} needs at least {minimum} observations", n=len(y))
    return positions, y, {"name": name, "unit": unit, "notes": notes, "warnings": warnings}


def even_step(t, op):
    """The common spacing of evenly spaced positions, or a refusal."""
    steps = np.diff(t)
    step = float(steps.mean())
    if np.max(np.abs(steps - step)) > SPACING_TOLERANCE * abs(step):
        raise PalaeoError("uneven_spacing", f"{op} assumes evenly spaced samples; these positions are unevenly spaced",
                          hint="Use lomb_scargle for an unevenly sampled series, or interpolate to an even grid explicitly first.",
                          min_step=float(steps.min()), max_step=float(steps.max()))
    return step


def _unit_text(unit):
    return "unit" if unit is None else str(unit)


def _require_variation(y, op):
    if np.ptp(y) == 0:
        raise PalaeoError("constant_series", f"{op} is undefined for a constant series", hint="The series has no variation.")


def _confidence(value, name="confidence"):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < 1:
        raise PalaeoError("invalid_confidence", f"{name} must be a number strictly between 0 and 1", value=value)
    return float(value)


# ---------------------------------------------------------------------------------------------------------------------
# Lomb-Scargle periodogram

def _baluev_fap(z, fmax, t):
    """False-alarm probability of a peak of standard-normalised power z (Baluev 2008, as lomb::pbaluev)."""
    from scipy.special import gammaln
    n = len(t)
    dt = np.var(t)
    nh, nk = n - 1, n - 3
    fsingle = (1 - z) ** (0.5 * nk)
    teff = math.sqrt(4 * math.pi * dt)
    w = fmax * teff
    gamma = math.sqrt(2 / nh) * math.exp(gammaln(nh / 2) - gammaln((nh - 1) / 2))
    tau = gamma * w * (1 - z) ** (0.5 * (nk - 1)) * math.sqrt(0.5 * nh * z)
    return -math.expm1(-tau) + fsingle * math.exp(-tau)


def _quotient(numerator, denominator, n):
    """numerator / denominator, with 0 where the sinusoid term vanishes at every sample (e.g. sine at the Nyquist frequency)."""
    vanishing = denominator <= DEGENERATE * n
    return np.where(vanishing, 0.0, numerator / np.where(vanishing, 1.0, denominator))


def frequency_grid(t, oversampling, min_frequency, max_frequency):
    """lomb::lsp's grid: from 1/span in steps of 1/(span * oversampling) up to the average Nyquist frequency."""
    n, span = len(t), float(t.max() - t.min())
    step = 1 / (span * oversampling)
    start = 1 / span
    stop = math.floor(0.5 * n * oversampling) * step if max_frequency is None else float(max_frequency)
    if stop < start:
        raise PalaeoError("empty_frequency_grid", "The frequency range is empty", lowest=start, highest=stop)
    count = int((stop - start) / step + 1e-10)
    grid = np.minimum(start + np.arange(count + 1) * step, stop)
    if min_frequency is not None:
        grid = grid[grid >= min_frequency]
    if not len(grid):
        raise PalaeoError("empty_frequency_grid", "No grid frequency lies in the requested range", lowest=start, highest=stop)
    return grid


@operation(domain="stratigraphy", summary="Lomb-Scargle periodogram of an unevenly sampled series, with peak false-alarm probability",
           keywords=("lomb", "scargle", "periodogram", "spectral", "spectrum", "frequency", "period", "cycles", "cyclicity",
                     "orbital", "milankovitch", "uneven", "power", "time series"),
           conventions=("power of Scargle (1982) with tan(2 w tau) = sum sin(2 w t) / sum cos(2 w t), equal to the least-squares "
                        "fit of y on cos(w t) and sin(w t); frequency in cycles per position unit",
                        "a sine or cosine term that vanishes at every sample (sum of squares <= 1e-12 n) contributes zero",
                        "grid as lomb::lsp: from 1/span in steps of 1/(span * oversampling) to floor(n * oversampling / 2) steps",
                        "standard normalisation divides by sum((y - mean)^2), so power is in [0, 1]; press divides by "
                        "2 var(y) (Press et al. 1992)",
                        "false-alarm probability of the highest peak: standard, Baluev (2008) as lomb::pbaluev; press, "
                        "1 - (1 - exp(-z))^M with M = 2 n_frequencies / oversampling",
                        "significance_level is the power whose false-alarm probability equals alpha"),
           variants=("detrend", "normalisation"), plot="stratigraphy:periodogram")
def lomb_scargle(x, *, data=None, t=None, detrend: Literal["none", "mean", "linear"],
                 normalisation: Literal["standard", "press"], oversampling: int = 1, min_frequency: float | None = None,
                 max_frequency: float | None = None, alpha: float = 0.01):
    """Lomb-Scargle periodogram for a series sampled at uneven positions.

    `x` is a one-column Measurements table with positions, a column name with `data=`, or values with
    `t=` positions (strictly monotonic). `detrend` is applied first: "mean" subtracts the mean (as
    lomb::lsp and PAST do), "linear" the least-squares line, "none" nothing (only for a series already
    centred). `normalisation` "standard" gives power in [0, 1] (fraction of variance explained by a
    sinusoid); "press" is Press et al.'s normalisation by 2 var(y). Frequencies are in cycles per
    position unit and periods in position units.

    The grid follows lomb::lsp: from 1/span in steps of 1/(span * oversampling) to about the average
    Nyquist frequency, limited by `min_frequency` and `max_frequency`. `p_value` is the false-alarm
    probability that white noise would produce a peak this high anywhere on the grid (Baluev 2008 for
    standard, the effective-frequency formula of Press et al. for press); `significance_level` is the
    power at which that probability equals `alpha`. Autocorrelated (red-noise) series inflate these
    probabilities; a red-noise test (REDFIT) is not provided.

    >>> import numpy as np, palaeokit as pk
    >>> t = np.arange(41.0)
    >>> r = pk.lomb_scargle(np.sin(2 * np.pi * t / 8), t=t, detrend="mean", normalisation="standard")
    >>> round(r.peak_period, 6)
    8.0
    """
    option(detrend, ("none", "mean", "linear"), "detrend")
    option(normalisation, ("standard", "press"), "normalisation")
    if isinstance(oversampling, bool) or not isinstance(oversampling, (int, np.integer)) or oversampling < 1:
        raise PalaeoError("invalid_option", "oversampling must be a positive integer", oversampling=oversampling)
    alpha = _confidence(alpha, "alpha")
    positions, y, info = series(x, data, t, "lomb_scargle", minimum=4)
    order = np.argsort(positions, kind="stable")
    tt, yy = positions[order], y[order]
    if detrend == "mean":
        yy = yy - yy.mean()
    elif detrend == "linear":
        design = np.column_stack([np.ones_like(tt), tt - tt.mean()])
        coefficients = np.linalg.lstsq(design, yy, rcond=None)[0]
        yy = yy - design @ coefficients
    if np.max(np.abs(yy - (yy.mean() if detrend == "none" else 0.0))) <= NO_VARIATION * max(float(np.max(np.abs(y))), np.finfo(float).tiny):
        raise PalaeoError("constant_series", "lomb_scargle is undefined for a series with no variation after detrending",
                          hint="After the requested detrending the residuals are at rounding level (at most 1e-12 of max |y|).")
    freq = frequency_grid(tt, int(oversampling), min_frequency, max_frequency)
    square_guard(int(np.sqrt(len(freq) * len(tt))) + 1, 4, "Lomb-Scargle trigonometric matrices")
    w = 2 * np.pi * freq[:, None]
    tau = np.arctan2(np.sin(2 * w * tt).sum(axis=1), np.cos(2 * w * tt).sum(axis=1))[:, None] / (2 * w)
    arg = w * (tt - tau)
    cs, sn = np.cos(arg), np.sin(arg)
    raw = _quotient((cs @ yy) ** 2, (cs * cs).sum(axis=1), len(tt)) + _quotient((sn @ yy) ** 2, (sn * sn).sum(axis=1), len(tt))
    power = raw / (yy @ yy) if normalisation == "standard" else raw / (2 * np.var(yy, ddof=1))
    peak = int(np.argmax(power))
    z = float(power[peak])
    n_freq = len(freq)
    if normalisation == "press":
        effective = 2 * n_freq / oversampling
        p_value = float(-math.expm1(effective * math.log1p(-math.exp(-z)))) if z > 0 else 1.0
        level = float(-math.log(-math.expm1(math.log1p(-alpha) / effective)))
        definition = "1 - (1 - exp(-z))^M, M = 2 n_frequencies / oversampling (Press et al. 1992)"
    else:
        from scipy.optimize import brentq
        effective = None
        fmax = float(freq.max())
        p_value = float(min(1.0, _baluev_fap(min(z, 1.0), fmax, tt)))
        level = (float(brentq(lambda v: _baluev_fap(v, fmax, tt) - alpha, 0, 1, xtol=1e-15, rtol=8.9e-16))
                 if _baluev_fap(1.0, fmax, tt) <= alpha else None)
        definition = "Baluev (2008) false-alarm probability of the highest peak, as lomb::pbaluev"
    unit = _unit_text(info["unit"])
    fields = {"frequency": freq, "period": 1 / freq, "power": power, "peak_frequency": float(freq[peak]),
              "peak_period": float(1 / freq[peak]), "peak_power": z, "p_value": p_value, "significance_level": level,
              "alpha": alpha, "p_value_definition": definition, "normalisation": normalisation, "detrend": detrend,
              "frequency_unit": f"cycles per {unit}", "period_unit": unit, "position_name": info["name"], "n": len(y),
              "oversampling": int(oversampling), "n_frequencies": n_freq, "effective_frequencies": effective,
              "spectrum": Table({"frequency": freq, "period": 1 / freq, "power": power},
                                index=[str(i + 1) for i in range(n_freq)], index_name="frequency_index")}
    diagnostics = [{"code": "white_noise_null", "message": "False-alarm probabilities assume independent Gaussian noise; "
                    "red (autocorrelated) noise makes low-frequency peaks look more significant", "details": {}}]
    if level is None:
        diagnostics.append({"code": "threshold_unavailable",
                            "message": "The Baluev false-alarm approximation does not bracket alpha on [0, 1]",
                            "details": {"n": len(tt), "alpha": alpha}})
    if oversampling == 1:
        diagnostics.append({"code": "coarse_frequency_grid",
                            "message": "oversampling=1 samples the periodogram at its natural resolution (1/time span); a peak "
                                       "between grid frequencies is underestimated or missed. Use oversampling=4 or more "
                                       "to locate peaks", "details": {}})
    return Result("lomb_scargle", fields, warnings=info["warnings"], diagnostics=diagnostics + info["notes"],
                  headline=("peak_period", "peak_power", "p_value"))


# ---------------------------------------------------------------------------------------------------------------------
# Correlograms

def _default_lag(n, series_count):
    return max(1, min(n - 1, math.floor(10 * (math.log10(n) - math.log10(series_count)))))


def _lag(max_lag, n, series_count):
    if max_lag is None:
        return _default_lag(n, series_count)
    if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or not 1 <= max_lag <= n - 1:
        raise PalaeoError("invalid_lag", f"max_lag must be an integer from 1 to n - 1 = {n - 1}", max_lag=max_lag)
    return int(max_lag)


@operation(domain="stratigraphy", summary="Autocorrelation function of an evenly spaced series, with the white-noise band",
           keywords=("acf", "autocorrelation", "correlogram", "serial", "correlation", "lag", "time series", "periodicity"),
           conventions=("r_k = sum (x_t - mean)(x_{t+k} - mean) / sum (x_t - mean)^2 (biased estimator, as stats::acf)",
                        "white-noise band = +/- qnorm((1 + confidence)/2) / sqrt(n), as stats::acf",
                        "default max_lag = floor(10 log10(n)), capped at n - 1, as stats::acf"),
           plot="stratigraphy:correlogram")
def acf(x, *, data=None, t=None, max_lag: int | None = None, confidence: float = 0.95):
    """Sample autocorrelation of an evenly spaced series at lags 0..max_lag.

    `x` is a one-column Measurements table with positions, a column name with `data=`, or values with
    optional `t=` positions. Positions must be evenly spaced (to 1e-9 relative); uneven series are
    refused, since lags in samples would then mean different distances. Lags are counted in samples
    and also given in position units (`lag_positions`). The band +/- z/sqrt(n) is the approximate
    pointwise interval for white noise.

    >>> import palaeokit as pk
    >>> r = pk.acf([1.0, 3.0, 2.0, 4.0, 3.0, 5.0], max_lag=2)
    >>> [round(v, 4) for v in r.acf.tolist()]
    [1.0, -0.1, 0.4]
    """
    from scipy.stats import norm
    confidence = _confidence(confidence)
    positions, y, info = series(x, data, t, "acf")
    step = even_step(positions, "acf")
    _require_variation(y, "acf")
    n = len(y)
    k = _lag(max_lag, n, 1)
    centred = y - y.mean()
    denominator = centred @ centred
    values = np.array([centred[: n - lag] @ centred[lag:] / denominator for lag in range(k + 1)])
    band = float(norm.ppf((1 + confidence) / 2) / math.sqrt(n))
    lags = np.arange(k + 1)
    return Result("acf", {"lags": lags, "lag_positions": lags * step, "acf": values, "band": band, "confidence": confidence,
                          "n": n, "step": step, "position_unit": info["unit"],
                          "table": Table({"lag_position": lags * step, "acf": values}, index=[str(v) for v in lags], index_name="lag")},
                  warnings=info["warnings"], diagnostics=info["notes"], headline=("acf", "band"))


@operation(domain="stratigraphy", summary="Cross-correlation of two evenly spaced series at positive and negative lags",
           keywords=("ccf", "cross", "correlation", "correlogram", "lag", "lead", "time series", "coherence"),
           conventions=("value at lag k estimates cor(x[t + k], y[t]), as stats::ccf(x, y)",
                        "c_xy(k) = sum (x_{t+k} - mean x)(y_t - mean y) / sqrt(sum (x - mean x)^2 sum (y - mean y)^2)",
                        "white-noise band = +/- qnorm((1 + confidence)/2) / sqrt(n)",
                        "default max_lag = floor(10 log10(n / 2)), capped at n - 1, as stats::ccf"),
           plot="stratigraphy:correlogram")
def ccf(x, y, *, data=None, t=None, max_lag: int | None = None, confidence: float = 0.95):
    """Sample cross-correlation of two evenly spaced series sampled at the same positions.

    `x` and `y` are values (with optional shared `t=` positions) or column names with `data=` a
    Measurements table with positions. The value at lag k estimates the correlation of x at position
    index t + k with y at index t, as R's `ccf(x, y)`: a peak at positive k means x lags behind y by
    k samples in table order. Positions must be evenly spaced.

    >>> import palaeokit as pk
    >>> r = pk.ccf([1.0, 2.0, 4.0, 3.0, 5.0], [2.0, 1.0, 3.0, 5.0, 4.0], max_lag=1)
    >>> r.lags.tolist()
    [-1, 0, 1]
    """
    from scipy.stats import norm
    confidence = _confidence(confidence)
    if data is not None:
        positions, a, info = series(x, data, t, "ccf")
        _, b, _ = series(y, data, None, "ccf")
    else:
        if isinstance(x, Measurements) or isinstance(y, Measurements):
            raise PalaeoError("invalid_call", "Pass data=<Measurements> with x and y names, or two value sequences")
        positions, a, info = series(x, None, t, "ccf")
        _, b, _ = series(y, None, t, "ccf")
        if len(a) != len(b):
            raise PalaeoError("pair_alignment", "x and y must have equal lengths", x=len(a), y=len(b))
    step = even_step(positions, "ccf")
    _require_variation(a, "ccf")
    _require_variation(b, "ccf")
    n = len(a)
    k = _lag(max_lag, n, 2)
    ca, cb = a - a.mean(), b - b.mean()
    scale = math.sqrt((ca @ ca) * (cb @ cb))
    lags = np.arange(-k, k + 1)
    values = np.array([(ca[lag:] @ cb[: n - lag] if lag >= 0 else ca[: n + lag] @ cb[-lag:]) / scale for lag in lags])
    band = float(norm.ppf((1 + confidence) / 2) / math.sqrt(n))
    return Result("ccf", {"lags": lags, "lag_positions": lags * step, "ccf": values, "band": band, "confidence": confidence,
                          "n": n, "step": step, "position_unit": info["unit"],
                          "table": Table({"lag_position": lags * step, "ccf": values}, index=[str(v) for v in lags], index_name="lag")},
                  warnings=info["warnings"], diagnostics=info["notes"], headline=("ccf", "band"))


# ---------------------------------------------------------------------------------------------------------------------
# Trend test

def _tie_sizes(values):
    _, counts = np.unique(values, return_counts=True)
    return counts[counts > 1]


@operation(domain="stratigraphy", summary="Mann-Kendall trend test with tie-corrected variance, Kendall's tau and the Sen slope",
           keywords=("mann", "kendall", "trend", "monotonic", "sen", "slope", "theil", "nonparametric", "time series", "tau"),
           conventions=("S = sum over pairs i < j of sign(y_j - y_i) * sign(t_j - t_i): positive S means y increases with position",
                        "var(S) = [n(n-1)(2n+5) - sum g(g-1)(2g+5)] / 18 over groups g of tied y",
                        "Z = (S - sign(S)) / sqrt(var S) (continuity correction); two-sided normal p-value, as Kendall::MannKendall",
                        "tau = S / sqrt((n0 - n1) n0), n0 = n(n-1)/2, n1 = sum g(g-1)/2 (tau-b with untied positions)",
                        "Sen slope = median of (y_j - y_i) / (t_j - t_i) over all pairs, in y units per position unit"))
def mann_kendall(x, *, data=None, t=None):
    """Mann-Kendall test for a monotonic trend, with Kendall's tau and the Theil-Sen slope.

    `x` is a one-column Measurements table with positions, a column name with `data=`, or values with
    optional `t=` positions. The trend is of y against increasing position value, so for ages or
    depths a positive S means y increases downwards or backwards in time. Ties in y are handled in the
    variance; positions are never tied. The p-value is the normal approximation with continuity
    correction (as Kendall::MannKendall); it assumes independent observations, and serial
    correlation inflates significance. A series with every value tied is refused.

    >>> import palaeokit as pk
    >>> r = pk.mann_kendall([1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 8.0, 7.0])
    >>> r.statistic, round(r.p_value, 6), r.sen_slope
    (22, 0.009375, 1.0)
    """
    from scipy.stats import norm
    positions, y, info = series(x, data, t, "mann_kendall")
    if np.ptp(y) == 0:
        raise PalaeoError("constant_series", "Every value is tied, so there is no ranking information for a trend test",
                          hint="The series is constant.")
    n = len(y)
    square_guard(n, 3, "Mann-Kendall pairwise differences")
    i, j = np.triu_indices(n, k=1)
    direction = np.sign(positions[j] - positions[i])
    s = int(np.sum(np.sign(y[j] - y[i]) * direction))
    ties = _tie_sizes(y)
    variance = (n * (n - 1) * (2 * n + 5) - float(np.sum(ties * (ties - 1) * (2 * ties + 5)))) / 18
    z = (s - np.sign(s)) / math.sqrt(variance)
    p_value = float(min(1.0, 2 * norm.sf(abs(z))))
    n0 = n * (n - 1) / 2
    n1 = float(np.sum(ties * (ties - 1) / 2))
    tau = s / math.sqrt((n0 - n1) * n0)
    slope = float(np.median((y[j] - y[i]) / (positions[j] - positions[i])))
    intercept = float(np.median(y - slope * positions))
    diagnostics = [{"code": "independence_assumed", "message": "The p-value assumes serially independent observations; "
                    "autocorrelation inflates significance", "details": {}}, *info["notes"]]
    return Result("mann_kendall", {"statistic": s, "variance": variance, "z": float(z), "p_value": p_value, "tau": tau,
                                   "sen_slope": slope, "sen_intercept": intercept, "n": n, "ties": ties.tolist(),
                                   "slope_unit": f"y per {_unit_text(info['unit'])}"},
                  warnings=info["warnings"], diagnostics=diagnostics, headline=("statistic", "p_value", "tau", "sen_slope"))


# ---------------------------------------------------------------------------------------------------------------------
# Smoothers

def _tricube(u):
    return np.where(u < 1, (1 - u**3) ** 3, 0.0)


def loess_fit(t, y, span, degree, robust):
    """Local polynomial fit at each sample, as stats::loess(surface = 'direct') with tricube weights."""
    n = len(t)
    q = min(n, int(math.floor(n * span + 1e-5)))
    fitted = np.empty(n)
    for i in range(n):
        distance = np.abs(t - t[i])
        h = np.partition(distance, q - 1)[q - 1]
        if span > 1:
            h = distance.max() * span
        weights = _tricube(distance / h) * robust
        design = np.vander(t - t[i], degree + 1, increasing=True)
        root = np.sqrt(weights)
        coefficients, _, rank, _ = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)
        if rank < degree + 1:
            raise PalaeoError("degenerate_local_fit", f"The local fit at sample {i + 1} has fewer usable points than the "
                              f"{degree + 1} polynomial coefficients (robustness weights or ties left too few)",
                              hint="Increase span or lower degree.", sample=i + 1, rank=int(rank))
        fitted[i] = coefficients[0]
    return fitted


def _robustness_weights(residuals, scale):
    """Bisquare weights on residuals scaled by six median absolute residuals (stats::loess family 'symmetric').

    Residuals at rounding level (6 * median below 64 eps of the data scale) are treated as an exact fit with unit
    weights; R's threshold is the smallest normal double, which lets rounding noise set the weights."""
    absolute = np.abs(residuals)
    cmad = 6 * np.median(absolute)
    if cmad <= 64 * np.finfo(float).eps * scale:
        return np.ones_like(residuals)
    u = absolute / cmad
    return np.where(u > 0.999, 0.0, np.where(u > 0.001, (1 - u**2) ** 2, 1.0))


@operation(domain="stratigraphy", summary="LOESS local polynomial smoother (span, degree, optional robustness iterations)",
           keywords=("loess", "lowess", "smoother", "smoothing", "local", "regression", "trend", "curve", "nonparametric",
                     "time series"),
           conventions=("matches stats::loess(y ~ t, span, degree, family, control = loess.control(surface = 'direct')): "
                        "an exact local fit at every sample, no k-d tree interpolation",
                        "neighbourhood = the floor(n * span) nearest samples; tricube weights on distance / largest "
                        "neighbourhood distance",
                        "robustness_iterations = k gives family 'symmetric' with iterations = k + 1: bisquare weights on "
                        "residuals scaled by 6 * median |residual|; residuals at rounding level count as an exact fit"),
           variants=("degree",), plot="stratigraphy:smoother")
def loess(x, *, data=None, t=None, span: float, degree: Literal[0, 1, 2] = 2, robustness_iterations: int = 0):
    """LOESS (locally weighted polynomial regression) smoother evaluated at the samples.

    `x` is a one-column Measurements table with positions, a column name with `data=`, or values with
    optional `t=` positions. At each sample a polynomial of `degree` 0, 1 or 2 is fitted by weighted
    least squares to the floor(n * span) nearest samples, with tricube weights falling to zero at the
    farthest of them. `robustness_iterations` > 0 downweights outliers by bisquare weights on the
    residuals, refitted that many times. This is R's `loess(..., surface = "direct")`; R's default
    interpolating surface gives slightly different values. Use it to show a trend, not to test one.

    >>> import palaeokit as pk
    >>> r = pk.loess([1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 3.5, 5.0], span=0.75, degree=1)
    >>> len(r.smooth)
    8
    """
    if degree not in (0, 1, 2) or isinstance(degree, bool):
        raise PalaeoError("invalid_option", "degree must be 0, 1 or 2", degree=degree)
    if isinstance(span, bool) or not isinstance(span, Real) or not 0 < span <= 1:
        raise PalaeoError("invalid_span", "span must be a fraction of the samples in (0, 1]", span=span)
    if isinstance(robustness_iterations, bool) or not isinstance(robustness_iterations, (int, np.integer)) or robustness_iterations < 0:
        raise PalaeoError("invalid_option", "robustness_iterations must be a non-negative integer")
    positions, y, info = series(x, data, t, "loess")
    n = len(y)
    q = min(n, int(math.floor(n * span + 1e-5)))
    if q < degree + 2:
        raise PalaeoError("invalid_span", f"floor(span * n) must be at least degree + 2 = {degree + 2}: the farthest "
                          "neighbour has zero weight, so fewer samples would leave the local polynomial underdetermined",
                          span=span, n=n)
    order = np.argsort(positions, kind="stable")
    tt, yy = positions[order], y[order]
    if len(np.unique(tt)) != len(tt):
        raise PalaeoError("order_mismatch", "Positions must be distinct")
    robust = np.ones(n)
    for iteration in range(int(robustness_iterations) + 1):
        smooth = loess_fit(tt, yy, float(span), int(degree), robust)
        if iteration < robustness_iterations:
            robust = _robustness_weights(yy - smooth, float(np.max(np.abs(yy))))
    out = np.empty(n)
    out[order] = smooth
    return Result("loess", {"t": positions, "y": y, "smooth": out, "residuals": y - out, "span": float(span),
                            "degree": int(degree), "robustness_iterations": int(robustness_iterations),
                            "neighbours": q, "position_name": info["name"], "position_unit": info["unit"]},
                  warnings=info["warnings"], diagnostics=info["notes"], headline=("smooth",))


def _window_values(y, half, statistic):
    n = len(y)
    function = np.mean if statistic == "mean" else np.median
    full = np.array([function(y[i - half:i + half + 1]) for i in range(half, n - half)])
    shrunk = [function(y[max(0, i - half):min(n, i + half + 1)]) for i in range(n)]
    return full, np.asarray(shrunk)


@operation(domain="stratigraphy", summary="Running mean or median over a centred window of samples, with a named edge rule",
           keywords=("running", "moving", "average", "median", "smoother", "smoothing", "filter", "window", "runmed",
                     "time series"),
           conventions=("centred window of `window` samples (odd), counted in samples, not position units",
                        "edges: 'nan' leaves the half-window at each end undefined (stats::filter sides = 2); 'shrink' "
                        "uses the samples available; 'keep' copies the data; 'constant' repeats the nearest full-window "
                        "value (stats::runmed endrule 'constant'); 'tukey' applies Tukey's end-point rule to the running "
                        "median with kept ends (median only; stats::runmed endrule 'median', i.e. stats::smoothEnds)"),
           unreachable=({"statistic": "mean", "edges": "tukey"},), variants=("statistic", "edges"), plot="stratigraphy:smoother")
def running_smooth(x, *, data=None, t=None, statistic: Literal["mean", "median"], window: int,
                   edges: Literal["nan", "shrink", "keep", "constant", "tukey"]):
    """Running mean or median of a series over a centred window of samples.

    `x` is a one-column Measurements table with positions, a column name with `data=`, or values with
    optional `t=` positions. `window` is an odd number of samples (at least 3). The first and last
    (window - 1)/2 samples have no full window; `edges` says what they get: "nan" (undefined),
    "shrink" (the window shrinks to the samples available), "keep" (the data value), "constant" (the
    nearest full-window value) or "tukey" (Tukey's end-point rule, running median only). Windows count
    samples, so on unevenly spaced positions they span different distances; a warning says so.

    >>> import palaeokit as pk
    >>> r = pk.running_smooth([1.0, 5.0, 2.0, 8.0, 3.0], statistic="median", window=3, edges="keep")
    >>> r.smooth.tolist()
    [1.0, 2.0, 5.0, 3.0, 3.0]
    """
    option(statistic, ("mean", "median"), "statistic")
    option(edges, ("nan", "shrink", "keep", "constant", "tukey"), "edges")
    if edges == "tukey" and statistic != "median":
        raise PalaeoError("invalid_option", "Tukey's end-point rule is defined for running medians only",
                          hint="Use edges='nan', 'shrink', 'keep' or 'constant' with a running mean.")
    positions, y, info = series(x, data, t, "running_smooth")
    n = len(y)
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 3 or window % 2 == 0 or window > n:
        raise PalaeoError("invalid_window", f"window must be an odd integer from 3 to the series length {n}", window=window)
    half = int(window) // 2
    full, shrunk = _window_values(y, half, statistic)
    out = np.empty(n)
    out[half:n - half] = full
    if edges == "nan":
        out[:half], out[n - half:] = np.nan, np.nan
    elif edges == "shrink":
        out[:half], out[n - half:] = shrunk[:half], shrunk[n - half:]
    elif edges == "keep":
        out[:half], out[n - half:] = y[:half], y[n - half:]
    elif edges == "constant":
        out[:half], out[n - half:] = full[0], full[-1]
    else:  # stats::smoothEnds applied to the running median with the data kept at the ends
        out[:half], out[n - half:] = y[:half], y[n - half:]
        kept = out.copy()
        for k in range(1, half):
            out[k] = np.median(kept[:2 * k + 1])
            out[n - 1 - k] = np.median(kept[n - 2 * k - 1:])
        out[0] = np.median([kept[0], out[1], out[1] - 2 * (out[2] - out[1])])
        out[-1] = np.median([kept[-1], out[-2], out[-2] - 2 * (out[-3] - out[-2])])
    warnings = []
    steps = np.diff(positions)
    if np.max(np.abs(steps - steps.mean())) > SPACING_TOLERANCE * abs(steps.mean()):
        warnings.append({"code": "uneven_spacing", "message": "Positions are unevenly spaced: windows of equal sample count "
                         "span unequal distances", "details": {"min_step": float(steps.min()), "max_step": float(steps.max())}})
    return Result("running_smooth", {"t": positions, "y": y, "smooth": out, "statistic": statistic, "window": int(window),
                                     "edges": edges, "position_name": info["name"], "position_unit": info["unit"]},
                  warnings=info["warnings"] + warnings, diagnostics=info["notes"], headline=("smooth",))
