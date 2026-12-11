"""Bivariate line fitting. Reduced major axis regression is the ported, verified kernel."""

import math
from typing import Literal

import numpy as np

from ._data import Measurements, _real, labels, pick_columns, repeated_warnings
from ._errors import PalaeoError, option
from ._registry import operation
from ._result import Result, Table

SUMMARY_KEYS = ("mean_x", "mean_y", "sd_x", "sd_y", "correlation", "slope", "intercept", "vertical_residual_rmse")
INFERENCE_MODEL = "independent pairs from a nonsingular bivariate normal on the analysed scale"
INFERENCE_SCOPE = ("Interval and test concern the magnitude sd(y)/sd(x); direction is tested separately; "
                   "no joint signed confidence set; intervals are marginal")
MAX_SERIES_TERMS = 10_000


def paired_input(x, y, data, sample_ids, op):
    """(x list, y list, ids, warnings) with None for declared missing values, from arrays or a Measurements table."""
    if data is not None:
        if not isinstance(data, Measurements):
            raise PalaeoError("wrong_kind", f"{op} data= must be a Measurements table",
                              hint="Declare it with measurements(x) or read_past(path, kind='measurements').")
        if not isinstance(x, str) or not isinstance(y, str):
            raise PalaeoError("invalid_call", f"With data=, name the x and y variables as strings; variables are {list(data.columns)}")
        if x == y:
            raise PalaeoError("same_column", "x and y must select different columns")
        (ix, iy), warnings = pick_columns(data, (x, y), ("x", "y"))
        if ix == iy:
            raise PalaeoError("same_column", "x and y must select different columns")
        to_cells = lambda column: [None if math.isnan(v) else v for v in column.tolist()]
        return to_cells(data.values[:, ix]), to_cells(data.values[:, iy]), list(data.samples), warnings
    if isinstance(x, str) or isinstance(y, str):
        raise PalaeoError("invalid_call", f"{op} got a variable name without data=",
                          hint="Pass data=<Measurements> with x and y names, or pass the two sequences directly.")
    x = x.tolist() if isinstance(x, np.ndarray) else list(x)
    y = y.tolist() if isinstance(y, np.ndarray) else list(y)
    ids = [str(i + 1) for i in range(len(x))] if sample_ids is None else list(sample_ids)
    if len(x) != len(y) or len(x) != len(ids):
        raise PalaeoError("pair_alignment", "x, y and sample IDs must have equal lengths")
    return x, y, labels(ids, "sample"), []


def real_or_none(value):
    """A finite float, or None for anything else (including integers beyond float range)."""
    try:
        return _real(value)
    except OverflowError:
        return None


def complete_pairs(x, y, ids, transform, missing):
    """Validated complete pairs and declared exclusions; log10 refuses non-positive measurements."""
    used, excluded = [], []
    for sample_id, xv, yv in zip(ids, x, y, strict=True):
        for column, value in (("x", xv), ("y", yv)):
            if value is not None and real_or_none(value) is None:
                raise PalaeoError("invalid_numeric", "Measurements must be finite real numbers within float64 range or declared missing",
                                  sample_id=sample_id, column=column)
        if xv is None or yv is None:
            excluded.append({"sample_id": sample_id, "reason": "declared_missing_pair",
                             "columns": [name for name, value in (("x", xv), ("y", yv)) if value is None]})
            continue
        if transform == "log10" and (xv <= 0 or yv <= 0):
            raise PalaeoError("nonpositive_log", "log10 requires positive measurements", sample_id=sample_id)
        used.append({"sample_id": sample_id, "x_raw": float(xv), "y_raw": float(yv)})
    if excluded and missing == "error":
        raise PalaeoError("missing_pairs", "Declared missing measurements require an explicit drop_pairs policy",
                          hint="Pass missing='drop_pairs' to analyse complete pairs only.", excluded=excluded)
    return used, excluded


def _line_diagnostics(x, residuals, slope, intercept, confidence, origin, var_slope):
    """Vertical residual diagnostics and fit/prediction bands on the analysed scale."""
    from scipy.stats import chi2, f, t
    n = len(x)
    rank = 1 if origin else 2
    df = n - rank
    rss = residuals @ residuals
    dw = float(np.diff(residuals) @ np.diff(residuals) / rss) if rss else None
    xc = x - x.mean()
    sq = residuals**2
    den = (xc @ xc) * np.sum((sq - sq.mean())**2)
    bp = float(n * (xc @ (sq - sq.mean()))**2 / den) if den > 0 else None
    fields = {"zero_intercept": origin, "durbin_watson": dw, "breusch_pagan":
              {"statistic": bp, "df": 1, "p_value": float(chi2.sf(bp, 1)) if bp is not None else None}}
    if df <= 0 or var_slope is None:
        return {**fields, "bands": None}
    residual_var = rss / df
    se2 = x * x * var_slope if origin else residual_var / n + xc * xc * var_slope
    fitted = intercept + slope * x
    wh = np.sqrt(rank * f.ppf(confidence, rank, df) * se2)
    pred = t.ppf((1 + confidence) / 2, df) * np.sqrt(se2 + residual_var)
    return {**fields, "bands": Table({"x": x, "fitted": fitted, "wh_lower": fitted - wh, "wh_upper": fitted + wh,
                                     "prediction_lower": fitted - pred, "prediction_upper": fitted + pred})}


def _origin_moments(xx, yy):
    sxx, syy, sxy = float(xx @ xx), float(yy @ yy), float(xx @ yy)
    if min(sxx, syy) == 0:
        raise PalaeoError("zero_variance", "Both variables must have a nonzero sum of squares through the origin")
    return 0., 0., sxx, syy, sxy


def fit_rma(xx, yy, origin=False):
    """Moments, RMA line and vertical residuals of analysed float64 pairs."""
    if origin:
        _, _, sxx, syy, sxy = _origin_moments(xx, yy)
        if not sxy:
            raise PalaeoError("zero_covariance", "The through-origin covariance is zero")
        slope = math.copysign(math.sqrt(syy / sxx), sxy)
        residuals = yy - slope * xx
        return dict(mean_x=float(xx.mean()), mean_y=float(yy.mean()), sd_x=float(xx.std(ddof=1)), sd_y=float(yy.std(ddof=1)),
                    correlation=float(np.clip(sxy / math.sqrt(sxx * syy), -1, 1)), slope=slope, intercept=0.,
                    vertical_residual_rmse=float(np.sqrt(np.mean(residuals**2))), residuals=residuals)
    try:
        with np.errstate(all="raise"):
            mean_x, mean_y = float(xx.mean()), float(yy.mean())
            sd_x, sd_y = float(xx.std(ddof=1)), float(yy.std(ddof=1))
            if sd_x == 0 or sd_y == 0:
                raise PalaeoError("zero_variance", "RMA requires variation in both measurements")
            r = float(np.mean(((xx - mean_x) / sd_x) * ((yy - mean_y) / sd_y)) * len(xx) / (len(xx) - 1))
            if r == 0:
                raise PalaeoError("zero_covariance", "RMA slope direction is undefined at zero covariance")
            r = float(np.clip(r, -1.0, 1.0))
            slope = float(np.copysign(sd_y / sd_x, r))
            intercept = float(mean_y - slope * mean_x)
            residuals = yy - (intercept + slope * xx)
            rmse = float(np.sqrt(np.mean(residuals ** 2)))
    except (FloatingPointError, OverflowError) as exc:
        raise PalaeoError("numerical_range", "Numerical range exceeded; inspect measurement scales") from exc
    values = [mean_x, mean_y, sd_x, sd_y, r, slope, intercept, rmse]
    if not np.isfinite(values).all():
        raise PalaeoError("numerical_range", "Computed summaries are not finite")
    return dict(zip(SUMMARY_KEYS, values), residuals=residuals)


def _log10_t_two_sided(t, df):
    """log10 of the two-sided t tail I_z(df/2, 1/2), z = df/(df + t^2), by the series DLMF 8.17.22 in log space."""
    from scipy.special import betaln
    a, b = df / 2, 0.5
    log_z = math.log(df) - 2 * math.log(abs(t)) - math.log1p(df / (t * t))
    total = 1.0
    for k in range(MAX_SERIES_TERMS):
        term = math.exp(betaln(a + 1, k + 1) - betaln(a + b, k + 1) + (k + 1) * log_z)
        total += term
        if term < 1e-17 * total:
            break
    else:
        raise PalaeoError("numerical_range", "The tail-probability series did not converge", t=t, df=df)
    log_one_minus_z = math.log(t * t / df) + log_z
    return (a * log_z + b * log_one_minus_z - math.log(a) - betaln(a, b) + math.log(total)) / math.log(10)


def t_test_record(t, df):
    """Two-sided t-test record; a p-value that underflows to zero is reported with its log10."""
    from scipy.stats import t as t_distribution
    p = float(min(1.0, 2 * t_distribution.sf(abs(t), df)))
    if p > 0:
        return {"t": t, "df": df, "p_value": p, "p_value_underflow": False, "log10_p_value": None}
    return {"t": t, "df": df, "p_value": 0.0, "p_value_underflow": True, "log10_p_value": _log10_t_two_sided(t, df)}


def rma_inference(xx, yy, fit, confidence, null_magnitude, origin=False):
    """Exact interval and Pitman-Morgan test for sd(y)/sd(x), and the correlation test of direction.

    Both are exact for independent pairs from a nonsingular bivariate normal on the analysed scale."""
    from scipy.stats import f as f_distribution
    n = len(xx)
    if n < 3:
        raise PalaeoError("inference_unavailable", "Inference needs at least three complete pairs", n=n)
    df, r, magnitude = n - 2 + int(origin), fit["correlation"], abs(fit["slope"])
    try:
        with np.errstate(all="raise"):
            if not 1 - r * r > 0:
                raise PalaeoError("degenerate_inference", "Perfect correlation leaves no sampling variation to infer from")
            b_term = (1 - r * r) * float(f_distribution.ppf(confidence, 1, df)) / df
            h = math.sqrt(1 + b_term) + math.sqrt(b_term)
            interval = [magnitude / h, magnitude * h]
            sx, sy = (np.sqrt(np.mean(xx**2)), np.sqrt(np.mean(yy**2))) if origin else (fit["sd_x"], fit["sd_y"])
            zx = (xx - (0 if origin else fit["mean_x"])) / sx
            zy = (yy - (0 if origin else fit["mean_y"])) / sy
            log_ratio = math.log(null_magnitude) + math.log(sx) - math.log(sy)
            u, v = (zy, math.exp(log_ratio) * zx) if log_ratio <= 0 else (math.exp(-log_ratio) * zy, zx)
            var_u, var_v, cov_uv = float(np.mean(u * u)), float(np.mean(v * v)), float(np.mean(u * v))
            r_rf = (var_u - var_v) / math.sqrt((var_u + var_v) ** 2 - 4 * cov_uv * cov_uv)
            if not 1 - r_rf * r_rf > 0:
                raise PalaeoError("degenerate_inference", "The magnitude test statistic is degenerate at this null magnitude")
            t_rf = r_rf * math.sqrt(df) / math.sqrt(1 - r_rf * r_rf)
            t_r = r * math.sqrt(df) / math.sqrt(1 - r * r)
    except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError) as exc:
        raise PalaeoError("numerical_range", "Inference exceeded floating-point range") from exc
    if not (np.isfinite(interval + [r_rf, t_rf, t_r]).all() and interval[0] > 0):
        raise PalaeoError("numerical_range", "Interval bounds or test statistics are not representable", interval=interval)
    direction = t_test_record(t_r, df)
    established = direction["p_value"] < 1 - confidence
    return {"confidence": confidence, "magnitude_estimate": magnitude, "magnitude_interval": interval,
            "null_magnitude": float(null_magnitude), "magnitude_test": {"r_rf": r_rf, **t_test_record(t_rf, df)},
            "direction_test": {"r": r, **direction,
                               "direction": ("positive" if r > 0 else "negative") if established else "not_established"},
            "model": INFERENCE_MODEL, "scope": INFERENCE_SCOPE}


def inference_settings(confidence, null_magnitude):
    if confidence is None and null_magnitude is None:
        return None
    if confidence is None or null_magnitude is None:
        raise PalaeoError("invalid_option", "Inference needs both confidence and null_magnitude",
                          hint="For isometry on log10 axes use null_magnitude=1.0; omit both for a descriptive fit.")
    if isinstance(confidence, bool) or not isinstance(confidence, float) or not 0 < confidence < 1:
        raise PalaeoError("invalid_option", "confidence must be a float strictly between 0 and 1")
    if (isinstance(null_magnitude, bool) or not isinstance(null_magnitude, (int, float)) or not math.isfinite(null_magnitude)
            or not null_magnitude > 0):
        raise PalaeoError("invalid_option", "null_magnitude must be a finite positive slope magnitude")
    return confidence, float(null_magnitude)


@operation(domain="univariate", summary="Reduced major axis (standardised major axis) regression with optional exact slope inference",
           keywords=("rma", "sma", "reduced major axis", "standardised major axis", "allometry", "scaling", "model II",
                     "regression", "isometry", "slope", "bivariate", "line"),
           conventions=("slope = sign(r) * sd(y)/sd(x) with N-1 standard deviations; intercept = mean(y) - slope*mean(x)",
                        "transform='log10' fits log10(y) on log10(x)",
                        "inference: Warton et al. 2006 exact interval |b|/H..|b|*H, H = sqrt(1+B)+sqrt(B), "
                        "B = (1-r^2) F(conf;1,n-2)/(n-2); Pitman-Morgan test of a declared magnitude; "
                        "correlation t-test of direction",
                        "PAST reports the same slope and intercept; its bootstrap interval is not reproduced"),
           variants=("transform", "missing", "zero_intercept"), plot="regression:line")
def rma(x, y, *, data=None, transform: Literal["none", "log10"] = "none",
        missing: Literal["error", "drop_pairs"] = "error", confidence: float | None = None,
        null_magnitude: float | None = None, sample_ids=None, zero_intercept: bool = False):
    """Reduced major axis regression of paired measurements.

    Pass two sequences, or `data=` a Measurements table with `x` and `y` naming variables. `None` (or a
    declared-missing cell) marks a missing value and needs `missing="drop_pairs"`. With
    `transform="log10"` the fit is on log10 axes, the usual allometric scale.

    Giving both `confidence` and `null_magnitude` adds exact inference under bivariate normality on
    the analysed scale: an interval and test for the slope magnitude sd(y)/sd(x), and a separate
    correlation test of direction. RMA magnitude does not depend on correlation strength, so a fitted
    line by itself does not establish association.

    Fields: `slope`, `intercept`, `correlation`, `n`, moments, `inference`, and a `pairs` table with
    analysed values and vertical residuals.

    Set zero_intercept=True to fit through the origin on the analysed scale. Durbin–Watson uses
    the input sample order and Breusch–Pagan tests squared vertical residuals against the predictor.
    Working–Hotelling and individual prediction bands use a model-II slope-variance approximation.

    >>> import palaeokit as pk
    >>> r = pk.rma([1, 2, 3, 4], [2.1, 3.9, 6.2, 7.8])
    >>> round(r.slope, 4), round(r.intercept, 4)
    (1.9442, 0.1394)
    """
    option(transform, ("none", "log10"), "transform")
    option(missing, ("error", "drop_pairs"), "missing")
    settings = inference_settings(confidence, null_magnitude)
    xs, ys, ids, selection_warnings = paired_input(x, y, data, sample_ids, "rma")
    used, excluded = complete_pairs(xs, ys, ids, transform, missing)
    if len(used) < 2:
        raise PalaeoError("insufficient_pairs", "At least two complete pairs are required", n=len(used))
    xx = np.asarray([row["x_raw"] for row in used], dtype=np.float64)
    yy = np.asarray([row["y_raw"] for row in used], dtype=np.float64)
    if transform == "log10":
        xx, yy = np.log10(xx), np.log10(yy)
    if not isinstance(zero_intercept, bool):
        raise PalaeoError("invalid_option", "zero_intercept must be boolean")
    fit = fit_rma(xx, yy, zero_intercept)
    inferred = None if settings is None else rma_inference(xx, yy, fit, *settings, origin=zero_intercept)
    r = fit["correlation"]
    warnings = [{"code": "small_computed_correlation",
                 "message": "Computed |r| is below 1e-8; this numerical diagnostic is not a statistical test of association"}] if abs(r) < 1e-8 else []
    if len(used) == 2:
        warnings.append({"code": "two_pairs", "message": "Two pairs determine a line; residual diagnostics cannot assess its adequacy"})
    retained = [row["sample_id"] for row in used]
    warnings += repeated_warnings([(row["x_raw"], row["y_raw"]) for row in used], retained, "pairs")
    warnings += selection_warnings
    pairs = Table({"x_raw": [row["x_raw"] for row in used], "y_raw": [row["y_raw"] for row in used],
                   "x": xx, "y": yy, "residual": fit["residuals"]}, index=retained, index_name="sample_id")
    raw_x, raw_y = pairs["x_raw"], pairs["y_raw"]
    return Result("rma", {
        "transform": transform, "missing": missing, "n_input": len(ids), "n": len(used), "excluded": excluded,
        **{key: fit[key] for key in SUMMARY_KEYS},
        "x_raw_range": [float(raw_x.min()), float(raw_x.max())], "y_raw_range": [float(raw_y.min()), float(raw_y.max())],
        "inference": inferred, "pairs": pairs,
        **_line_diagnostics(xx, fit["residuals"], fit["slope"], fit["intercept"], confidence or .95, zero_intercept,
                            (1 - r * r) * fit["slope"]**2 / (len(xx) - 2 + int(zero_intercept))
                            if len(xx) > 2 or zero_intercept else None)},
        warnings=warnings,
        diagnostics=[{"code": "magnitude_not_association",
                      "message": "RMA slope magnitude is sd(y)/sd(x), independent of correlation strength; a fitted line does not establish association"}]
        + ([] if inferred else [{"code": "descriptive_only", "message": "Descriptive fit only; pass confidence and null_magnitude for inference"}]),
        headline=("slope", "intercept", "correlation", "n"))


# ---------------------------------------------------------------------------------------------------------------------
# Ordinary least squares, major axis and multi-group (Warton et al. 2006) line fitting

def _analysed_pairs(x, y, data, sample_ids, transform, missing, op, minimum=3):
    """(xx, yy, used, excluded, ids, warnings) for a bivariate fit, refusing fewer than `minimum` complete pairs."""
    option(transform, ("none", "log10"), "transform")
    option(missing, ("error", "drop_pairs"), "missing")
    xs, ys, ids, selection = paired_input(x, y, data, sample_ids, op)
    used, excluded = complete_pairs(xs, ys, ids, transform, missing)
    if len(used) < minimum:
        raise PalaeoError("insufficient_pairs", f"{op} needs at least {minimum} complete pairs", n=len(used))
    xx = np.asarray([row["x_raw"] for row in used], dtype=np.float64)
    yy = np.asarray([row["y_raw"] for row in used], dtype=np.float64)
    if transform == "log10":
        xx, yy = np.log10(xx), np.log10(yy)
    if not (np.isfinite(xx).all() and np.isfinite(yy).all()):
        raise PalaeoError("numerical_range", "Analysed values are not finite")
    warnings = selection + repeated_warnings([(row["x_raw"], row["y_raw"]) for row in used],
                                             [row["sample_id"] for row in used], "pairs")
    return xx, yy, used, excluded, ids, warnings


def _confidence(confidence):
    if isinstance(confidence, bool) or not isinstance(confidence, float) or not 0 < confidence < 1:
        raise PalaeoError("invalid_option", "confidence must be a float strictly between 0 and 1")
    return confidence


def _moments(xx, yy):
    """Means and centred sums of squares and products (sxx, syy, sxy), refusing constant variables."""
    try:
        with np.errstate(all="raise"):
            mx, my = float(xx.mean()), float(yy.mean())
            dx, dy = xx - mx, yy - my
            sxx, syy, sxy = float(dx @ dx), float(dy @ dy), float(dx @ dy)
    except FloatingPointError as exc:
        raise PalaeoError("numerical_range", "Numerical range exceeded; inspect measurement scales") from exc
    if sxx == 0 or syy == 0:
        raise PalaeoError("zero_variance", "The fit needs variation in both measurements",
                          constant=[name for name, s in (("x", sxx), ("y", syy)) if s == 0])
    return mx, my, sxx, syy, sxy


def _pairs_table(used, xx, yy, extra):
    return Table({"x_raw": [row["x_raw"] for row in used], "y_raw": [row["y_raw"] for row in used], "x": xx, "y": yy,
                  **extra}, index=[row["sample_id"] for row in used], index_name="sample_id")


def _t_record(t, df):
    from scipy.stats import t as t_distribution
    if math.isinf(t):
        return {"t": t, "df": df, "p_value": 0.0}
    return {"t": t, "df": df, "p_value": float(min(1.0, 2 * t_distribution.sf(abs(t), df)))}


@operation(domain="univariate", summary="Ordinary least-squares regression of y on x with standard errors, intervals and residuals",
           keywords=("ols", "least squares", "linear regression", "lm", "model I", "slope", "intercept", "r squared",
                     "residuals", "bivariate", "line", "predict"),
           conventions=("model I: x is fixed and measured without error; errors in y are independent, normal and homoscedastic",
                        "standard errors from the residual variance RSS/(n-2); intervals estimate +/- t(1-(1-conf)/2; n-2) * SE",
                        "r_squared = MSS/(MSS + RSS) as in R summary.lm; tests are two-sided t-tests of zero coefficients",
                        "transform='log10' fits log10(y) on log10(x)"),
           variants=("transform", "missing", "zero_intercept"), plot="regression:line")
def ols(x, y, *, data=None, transform: Literal["none", "log10"] = "none", missing: Literal["error", "drop_pairs"] = "error",
        confidence: float = 0.95, sample_ids=None, zero_intercept: bool = False):
    """Ordinary least-squares (model I) regression of y on x.

    Use it to predict y from x or when x is controlled or measured with negligible error. For
    symmetric scaling relationships between two measured variables (allometry), prefer `rma` or
    `major_axis`: OLS slopes are attenuated by error in x. Inputs follow `rma`: two sequences, or
    `data=` a Measurements table with variable names; `missing="drop_pairs"` drops declared-missing pairs.

    Fields: `slope`, `intercept`, their `*_se` and `*_interval`, `slope_test` and `intercept_test`
    (t, df, p_value against zero), `r_squared`, `adj_r_squared`, `residual_se`, `df`, `n`, and a `pairs`
    table with fitted values and residuals.

    Set zero_intercept=True to fit through the origin on the analysed scale. Durbin–Watson uses
    the input sample order and Breusch–Pagan tests squared vertical residuals against the predictor.
    The fitted-mean Working–Hotelling and individual prediction bands use OLS sampling variance.

    >>> import palaeokit as pk
    >>> r = pk.ols([1, 2, 3, 4, 5], [2.0, 4.1, 5.9, 8.2, 9.9])
    >>> round(r.slope, 4), round(r.intercept, 4), round(r.r_squared, 4)
    (1.99, 0.05, 0.9983)
    """
    confidence = _confidence(confidence)
    xx, yy, used, excluded, ids, warnings = _analysed_pairs(x, y, data, sample_ids, transform, missing, "ols")
    from scipy.stats import t as t_distribution
    n = len(xx)
    if not isinstance(zero_intercept, bool):
        raise PalaeoError("invalid_option", "zero_intercept must be boolean")
    df = n - 2 + int(zero_intercept)
    mx, my, sxx, syy, sxy = _origin_moments(xx, yy) if zero_intercept else _moments(xx, yy)
    slope = sxy / sxx
    intercept = my - slope * mx
    fitted = intercept + slope * xx
    residuals = yy - fitted
    rss = float(residuals @ residuals)
    mss = float(fitted @ fitted) if zero_intercept else float((fitted - fitted.mean()) @ (fitted - fitted.mean()))
    sigma2 = rss / df
    slope_se = math.sqrt(sigma2 / sxx)
    intercept_se = 0. if zero_intercept else math.sqrt(sigma2 * (1 / n + mx * mx / sxx))
    q = float(t_distribution.ppf((1 + confidence) / 2, df))
    perfect = rss == 0
    if perfect:
        warnings.append({"code": "perfect_fit", "message": "Residuals are exactly zero; standard errors vanish and the tests are degenerate"})
    t_slope = math.copysign(math.inf, slope) if slope_se == 0 else slope / slope_se
    t_intercept = (0.0 if intercept == 0 else math.copysign(math.inf, intercept)) if intercept_se == 0 else intercept / intercept_se
    r_squared = mss / (mss + rss)
    return Result("ols", {
        "transform": transform, "missing": missing, "n_input": len(ids), "n": n, "excluded": excluded, "df": df,
        "slope": slope, "intercept": intercept, "slope_se": slope_se, "intercept_se": intercept_se, "confidence": confidence,
        "slope_interval": [slope - q * slope_se, slope + q * slope_se],
        "intercept_interval": [intercept - q * intercept_se, intercept + q * intercept_se],
        "slope_test": _t_record(t_slope, df), "intercept_test": None if zero_intercept else _t_record(t_intercept, df),
        "r_squared": r_squared, "adj_r_squared": 1 - (1 - r_squared) * (n - 1 + int(zero_intercept)) / df, "residual_se": math.sqrt(sigma2),
        "correlation": sxy / math.sqrt(sxx * syy),
        "pairs": _pairs_table(used, xx, yy, {"fitted": fitted, "residual": residuals}),
        **_line_diagnostics(xx, residuals, slope, intercept, confidence, zero_intercept, slope_se**2)},
        warnings=warnings,
        diagnostics=[{"code": "model_one", "message": "OLS treats x as fixed and error-free; with error in x the slope is "
                      "attenuated towards zero (use rma or major_axis for symmetric scaling)"}],
        headline=("slope", "intercept", "r_squared", "n"))


def _ma_slope(sxx, syy, sxy):
    fac = syy - sxx
    return (fac + math.sqrt(fac * fac + 4 * sxy * sxy)) / (2 * sxy)


def _ma_interval(sxx, syy, sxy, slope, n, confidence):
    """Warton et al. (2006) exact major-axis slope interval, as in smatr::slope.test, with its shape named."""
    from scipy.stats import f as f_distribution
    fac = syy - sxx
    q = float(f_distribution.ppf(confidence, 1, n - 2)) * (syy * sxx - sxy * sxy) / (n - 2)
    discriminant = fac * fac + 4 * sxy * sxy - 4 * q
    if discriminant < 0:
        return {"shape": "unbounded", "interval": None, "bounds": None}
    root = math.sqrt(discriminant)
    with np.errstate(divide="ignore"):
        first = (fac + root) / (2 * (sxy + math.sqrt(q))) if sxy + math.sqrt(q) != 0 else math.copysign(math.inf, fac + root)
        second = (fac + root) / (2 * (sxy - math.sqrt(q))) if sxy - math.sqrt(q) != 0 else math.copysign(math.inf, fac + root)
    low, high = min(first, second), max(first, second)
    if low <= slope <= high:
        return {"shape": "bounded", "interval": [low, high], "bounds": [low, high]}
    return {"shape": "through_vertical", "interval": None, "bounds": [low, high]}


def _ma_test(sxx, syy, sxy, n, null_slope):
    """smatr::slope.test for a major-axis slope: correlation of residual and fitted axes at the null slope."""
    from scipy.stats import f as f_distribution
    b = null_slope
    v11 = syy - 2 * b * sxy + b * b * sxx
    v12 = -b * b * sxy + b * (syy - sxx) + sxy
    v22 = b * b * syy + 2 * b * sxy + sxx
    r = v12 / math.sqrt(v11) / math.sqrt(v22)
    statistic = r * r / (1 - r * r) * (n - 2) if r * r < 1 else math.inf
    return {"null_slope": float(b), "r": r, "F": statistic, "df": [1, n - 2],
            "p_value": 0.0 if math.isinf(statistic) else float(f_distribution.sf(statistic, 1, n - 2))}


def _null_slope(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PalaeoError("invalid_option", "null_slope must be a finite number")
    return float(value)


@operation(domain="univariate", summary="Major axis (MA) regression with the Warton et al. 2006 exact slope interval and test",
           keywords=("major axis", "ma", "model II", "orthogonal regression", "allometry", "scaling", "isometry",
                     "slope", "bivariate", "line", "principal axis"),
           conventions=("slope of the first principal axis of the covariance matrix: (d + sqrt(d^2 + 4 sxy^2)) / (2 sxy), "
                        "d = syy - sxx",
                        "slope interval: Warton et al. 2006 exact interval as in smatr 3.5.2 slope.test; its shape is "
                        "'bounded', 'through_vertical' (two rays) or 'unbounded'",
                        "intercept interval: smatr line.cis large-sample form a +/- sqrt(F(conf;1,n-2) var_a)",
                        "slope test: smatr slope.test F = r^2/(1-r^2) (n-2) for the correlation of residual and fitted axes",
                        "MA depends on the units of x and y; use commensurate units or log10 axes"),
           variants=("transform", "missing", "zero_intercept"), plot="regression:line")
def major_axis(x, y, *, data=None, transform: Literal["none", "log10"] = "none",
               missing: Literal["error", "drop_pairs"] = "error", confidence: float = 0.95,
               null_slope: float | None = None, sample_ids=None, zero_intercept: bool = False):
    """Major axis regression: the line minimising perpendicular distances, with an exact slope interval.

    Use it for symmetric (model II) line fitting when x and y share units, or on log10 axes for
    allometry; it is not scale-invariant, so on raw axes in different units prefer `rma`. Inputs follow
    `rma`. The slope interval is the exact interval of Warton et al. (2006) under bivariate normality; when
    the data barely constrain direction it can pass through the vertical (two rays, reported in
    `slope_bounds`) or cover every slope. `null_slope` adds the exact test of a declared slope (for
    isometry on log axes, 1).

    Fields: `slope`, `intercept`, `slope_interval` (or None, with `interval_shape` and `slope_bounds`),
    `intercept_interval`, `slope_test`, `correlation`, `n`, and a `pairs` table.

    Set zero_intercept=True to fit through the origin on the analysed scale. Durbin–Watson uses
    the input sample order and Breusch–Pagan tests squared vertical residuals against the predictor.
    Working–Hotelling and individual prediction bands use a model-II slope-variance approximation.

    >>> import palaeokit as pk
    >>> r = pk.major_axis([1, 2, 3, 4, 5], [1.2, 1.9, 3.2, 3.8, 5.1])
    >>> round(r.slope, 4), r.interval_shape
    (0.9762, 'bounded')
    """
    confidence = _confidence(confidence)
    null_slope = _null_slope(null_slope)
    xx, yy, used, excluded, ids, warnings = _analysed_pairs(x, y, data, sample_ids, transform, missing, "major_axis")
    n = len(xx)
    if not isinstance(zero_intercept, bool):
        raise PalaeoError("invalid_option", "zero_intercept must be boolean")
    mx, my, sxx, syy, sxy = _origin_moments(xx, yy) if zero_intercept else _moments(xx, yy)
    df = n - 2 + int(zero_intercept)
    if sxy == 0:
        raise PalaeoError("zero_covariance", "The major axis is undefined (parallel to an axis by tie) at zero covariance")
    perfect = not syy * sxx - sxy * sxy > 0
    from scipy.stats import f as f_distribution
    slope = _ma_slope(sxx, syy, sxy)
    intercept = my - slope * mx
    interval = _ma_interval(sxx, syy, sxy, slope, n + int(zero_intercept), confidence)
    var_res = (syy - 2 * slope * sxy + slope * slope * sxx) / df
    var_fit = (slope * slope * syy + 2 * slope * sxy + sxx) / df
    var_slope = 0.0 if var_res == 0 else 1 / (var_res / var_fit + var_fit / var_res - 2) * (1 + slope * slope) ** 2 / df
    var_intercept = 0. if zero_intercept else var_res / n + var_slope * mx * mx
    half = math.sqrt(float(f_distribution.ppf(confidence, 1, df)) * var_intercept)
    if perfect:
        warnings.append({"code": "perfect_fit", "message": "The points lie exactly on a line; the slope interval collapses to the "
                         "estimate and no slope test is possible"})
    if interval["shape"] != "bounded":
        warnings.append({"code": "unbounded_slope_interval",
                         "message": "The slope interval is not a finite interval: " +
                                    ("it covers every slope" if interval["shape"] == "unbounded" else
                                     f"it is the two rays slope <= {interval['bounds'][0]:.6g} and slope >= "
                                     f"{interval['bounds'][1]:.6g}, through the vertical") +
                                    "; the data barely constrain the axis direction"})
    residuals = yy - (intercept + slope * xx)
    return Result("major_axis", {
        "transform": transform, "missing": missing, "n_input": len(ids), "n": n, "excluded": excluded,
        "slope": slope, "intercept": intercept, "confidence": confidence, "interval_shape": interval["shape"],
        "slope_interval": interval["interval"], "slope_bounds": interval["bounds"],
        "intercept_interval": [intercept - half, intercept + half],
        "slope_test": None if null_slope is None or perfect else _ma_test(sxx, syy, sxy, n + int(zero_intercept), null_slope),
        "correlation": sxy / math.sqrt(sxx * syy), "mean_x": mx, "mean_y": my,
        "pairs": _pairs_table(used, xx, yy, {"residual": residuals}),
        **_line_diagnostics(xx, residuals, slope, intercept, confidence, zero_intercept, var_slope)},
        warnings=warnings,
        diagnostics=[{"code": "scale_dependent", "message": "The major axis depends on the units of x and y; it suits "
                      "commensurate units or log10 axes (use rma otherwise)"}],
        headline=("slope", "intercept", "slope_interval", "n"))


GROUP_METHODS = ("rma", "major_axis")


def _group_slope(z, method):
    """Single-group slope from (var_y, var_x, cov_xy)."""
    if method == "rma":
        return math.copysign(math.sqrt(z[0] / z[1]), z[2])
    return _ma_slope(z[1], z[0], z[2])


def _eigen_terms(b, z, method):
    """smatr l1b, l2b: variances along the fitted and residual axes at slope b, per group (rows of z)."""
    if method == "rma":
        b = 1e-6 if b == 0 else b
        l1 = (b * b * z[:, 1] + 2 * b * z[:, 2] + z[:, 0]) / 2 / abs(b)
        l2 = (b * b * z[:, 1] - 2 * b * z[:, 2] + z[:, 0]) / 2 / abs(b)
    else:
        l1 = (z[:, 1] + 2 * b * z[:, 2] + b * b * z[:, 0]) / (1 + b * b)
        l2 = (b * b * z[:, 1] - 2 * b * z[:, 2] + z[:, 0]) / (1 + b * b)
    return l1, l2


def common_slope(z, n, method, tolerance=1e-14, max_iterations=10_000):
    """Warton et al. (2006) maximum-likelihood common slope by smatr's fixed-point iteration, run to convergence."""
    zcom = z.T @ (n - 1)
    previous = None
    for _ in range(max_iterations):
        if method == "rma":
            b = math.copysign(math.sqrt(zcom[0] / zcom[1]), zcom[2])
        else:
            if zcom[2] == 0:
                raise PalaeoError("zero_covariance", "The pooled covariance is zero; the common signed major-axis slope is undefined")
            b = _ma_slope(zcom[1], zcom[0], zcom[2])
        l1, l2 = _eigen_terms(b, z, method)
        weights = n * (1 / l2 + 1 / l1) if method == "rma" else n * (1 / l2 - 1 / l1)
        zcom = z.T @ weights
        if previous is not None and abs(b - previous) <= tolerance * max(1.0, abs(b)):
            return b, l1, l2
        previous = b
    raise PalaeoError("no_convergence", "The common-slope iteration did not converge", iterations=max_iterations)


def _common_interval(b, var_b, z, df, l1, l2, method, crit):
    """Roots of the Bartlett-corrected likelihood ratio for the common slope, as in smatr com.ci, solved tightly."""
    from scipy.optimize import brentq

    def excess(value):
        l1b, l2b = _eigen_terms(value, z, method)
        return float(np.sum((df - 0.5) * np.log(l1b * l2b / l1 / l2))) - crit

    step = 2 * math.sqrt(crit * var_b) if var_b > 0 else max(abs(b), 1.0) * 1e-3
    bounds = []
    for direction in (-1, 1):
        far = b + direction * step
        for _ in range(200):
            if method == "rma" and (far == 0 or math.copysign(1, far) != math.copysign(1, b)):
                far = b * 1e-12
            if excess(far) > 0:
                break
            step *= 2
            far = b + direction * step
        else:
            raise PalaeoError("no_convergence", "Could not bracket the common-slope interval")
        bounds.append(brentq(excess, *sorted((far, b)), xtol=1e-14 * max(1.0, abs(b)), rtol=4 * np.finfo(float).eps,
                             maxiter=500))
        step = 2 * math.sqrt(crit * var_b) if var_b > 0 else max(abs(b), 1.0) * 1e-3
    return bounds


@operation(domain="univariate", summary="Multi-group RMA or MA lines: common-slope test, common slope, and elevation test (Warton 2006)",
           keywords=("rma", "sma", "major axis", "groups", "common slope", "elevation", "allometry", "slope heterogeneity",
                     "ancova", "smatr", "compare slopes", "warton"),
           conventions=("common-slope test: likelihood ratio sum (n_i - 2.5) log(l1b l2b / det_i) with the Bartlett-type "
                        "-0.5 correction, chi-square on g-1 df (Warton et al. 2006; smatr slope.com)",
                        "common slope: maximum-likelihood fixed point iterated to |delta b| <= 1e-14 (smatr stops at 1e-6)",
                        "common-slope interval: roots of the corrected likelihood ratio at chi-square(conf; 1) (smatr com.ci, "
                        "solved to 1e-14 rather than uniroot's 1e-4)",
                        "elevation test: Wald chi-square on g-1 df for equal intercepts given the common slope, residual "
                        "variances SS/(n_i - 2) (smatr elev.com)",
                        "per-group slope intervals: rma Warton exact interval; major_axis Warton exact interval",
                        "group covariances must have the same sign for common-slope and elevation inference",
                        "groups are ordered by sorted label"),
           variants=("method", "transform", "missing"), plot="regression:line")
def rma_groups(x, y, groups, *, data=None, method: Literal["rma", "major_axis"] = "rma",
               transform: Literal["none", "log10"] = "none", missing: Literal["error", "drop_pairs"] = "error",
               confidence: float = 0.95, sample_ids=None):
    """Compare RMA (or major axis) lines among groups: do they share a slope, and given that, an elevation?

    The multi-group tests of Warton et al. (2006), as implemented in R's smatr: a likelihood-ratio test
    for a common slope, the common-slope estimate with its interval, and a Wald test for equal
    elevations (intercepts) along the common slope. Pass `groups` as a sequence aligned with x and y, or
    with `data=` the name of a metadata column. Every group needs at least three complete pairs. The
    signed slopes must point in the same direction. The elevation test presumes a common slope;
    a warning says when the slope test rejects it.

    Fields: `groups` (a table per group: n, slope and interval, intercept, elevation given the common
    slope and its interval), `slope_test` (statistic, df, p_value), `common_slope` (estimate, interval),
    `elevation_test` (statistic, df, p_value, common elevation and interval), `n`.

    >>> import palaeokit as pk
    >>> x = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    >>> y = [1.1, 2.3, 2.9, 4.2, 4.8, 2.0, 3.2, 3.9, 5.1, 6.2]
    >>> r = pk.rma_groups(x, y, ["a"] * 5 + ["b"] * 5, transform="none")
    >>> round(r.common_slope.estimate, 4), r.slope_test.p_value > 0.05, r.elevation_test.p_value < 0.05
    (1.0092, True, True)
    """
    option(method, GROUP_METHODS, "method")
    confidence = _confidence(confidence)
    option(transform, ("none", "log10"), "transform")
    option(missing, ("error", "drop_pairs"), "missing")
    from scipy.stats import chi2, f as f_distribution, t as t_distribution
    xs, ys, ids, selection = paired_input(x, y, data, sample_ids, "rma_groups")
    from ._data import group_labels
    group_of = dict(zip(ids, group_labels(groups, data, len(ids))))
    used, excluded = complete_pairs(xs, ys, ids, transform, missing)
    xx = np.asarray([row["x_raw"] for row in used], dtype=np.float64)
    yy = np.asarray([row["y_raw"] for row in used], dtype=np.float64)
    if transform == "log10":
        xx, yy = np.log10(xx), np.log10(yy)
    labels_used = np.asarray([group_of[row["sample_id"]] for row in used], dtype=object)
    order = sorted(set(labels_used.tolist()))
    if len(order) < 2:
        raise PalaeoError("too_few_groups", "A common-slope test needs at least two groups", groups=order)
    sizes = {g: int(np.sum(labels_used == g)) for g in order}
    small = {g: k for g, k in sizes.items() if k < 3}
    if small:
        raise PalaeoError("group_too_small", "Every group needs at least three complete pairs for a slope and its interval",
                          hint="Drop or merge the small groups.", groups=small)
    n = np.asarray([sizes[g] for g in order], dtype=float)
    df = n - 2
    z = np.empty((len(order), 3))
    means = np.empty((len(order), 2))
    rows = []
    moments = [_moments(xx[labels_used == g], yy[labels_used == g]) for g in order]
    signs = {g: np.sign(m[-1]) for g, m in zip(order, moments)}
    if min(signs.values()) < 0 < max(signs.values()):
        raise PalaeoError("discordant_slope_signs", "Group slopes have opposite signs. A common signed slope and its "
                          "conditional elevation test are undefined", hint="Report the groups' slopes separately.",
                          positive=[g for g in order if signs[g] > 0], negative=[g for g in order if signs[g] < 0])
    for i, (g, (mx, my, sxx, syy, sxy)) in enumerate(zip(order, moments)):
        if sxy == 0:
            raise PalaeoError("zero_covariance", "A group has zero covariance; its slope direction is undefined", group=g)
        if not syy * sxx - sxy * sxy > 0:
            raise PalaeoError("degenerate_inference", "A group lies exactly on a line; no sampling variation to infer from", group=g)
        k = sizes[g]
        z[i] = (syy / (k - 1), sxx / (k - 1), sxy / (k - 1))
        means[i] = (my, mx)
        slope = _group_slope(z[i], method)
        if method == "rma":
            r = sxy / math.sqrt(sxx * syy)
            big = float(f_distribution.ppf(confidence, 1, k - 2)) * (1 - r * r) / (k - 2)
            ends = sorted([slope * (math.sqrt(big + 1) - math.sqrt(big)), slope * (math.sqrt(big + 1) + math.sqrt(big))])
            shape = "bounded"
        else:
            found = _ma_interval(sxx, syy, sxy, slope, k, confidence)
            ends, shape = (found["interval"] or [math.nan, math.nan]), found["shape"]
        rows.append({"n": k, "slope": slope, "slope_lower": ends[0], "slope_upper": ends[1], "interval_shape": shape,
                     "intercept": my - slope * mx, "correlation": sxy / math.sqrt(sxx * syy)})
    b, l1, l2 = common_slope(z, n, method)
    dets = z[:, 0] * z[:, 1] - z[:, 2] ** 2
    l1b, l2b = _eigen_terms(b, z, method)
    statistic = float(np.sum((df - 0.5) * np.log(l1b * l2b / dets)))
    slope_df = len(order) - 1
    if method == "rma":
        var_bs = 1 / (l2 / l1 + l1 / l2 + 2) * (4 * b * b)
        l12 = (l1 + l2) ** 2 / (l1 * l2)
    else:
        var_bs = 1 / (l2 / l1 + l1 / l2 - 2) * (1 + b * b) ** 2
        l12 = (l1 - l2) ** 2 / (l1 * l2)
    var_b = float(np.sum(l12 ** 2 * var_bs * df) / np.sum(l12 * df) ** 2)
    crit = float(chi2.ppf(confidence, 1))
    interval = _common_interval(b, var_b, z, df, l1, l2, method, crit)
    # Elevation test given the common slope (smatr elev.com).
    elevations = means[:, 0] - b * means[:, 1]
    var_res = np.empty(len(order))
    for i, g in enumerate(order):
        residual = yy[labels_used == g] - b * xx[labels_used == g]
        var_res[i] = float(np.sum((residual - residual.mean()) ** 2)) / (n[i] - 2)
    var_elev = np.diag(var_res / n) + var_b * np.outer(means[:, 1], means[:, 1])
    contrast = np.hstack([np.ones((slope_df, 1)), -np.eye(slope_df)])
    difference = contrast @ elevations
    wald = float(difference @ np.linalg.solve(contrast @ var_elev @ contrast.T, difference))
    inverse = np.linalg.inv(var_elev)
    common_elevation = float(inverse.sum(axis=0) @ elevations / inverse.sum())
    var_common = float(1 / inverse.sum())
    half = math.sqrt(crit * var_common)
    group_t = np.asarray([float(t_distribution.ppf((1 + confidence) / 2, k - 2)) for k in n])
    spread = group_t * np.sqrt(np.diag(var_elev))
    table = Table({**{key: [row[key] for row in rows] for key in rows[0]},
                   "elevation": elevations, "elevation_lower": elevations - spread, "elevation_upper": elevations + spread},
                  index=order, index_name="group")
    slope_p = float(chi2.sf(statistic, slope_df))
    warnings = list(selection)
    if slope_p < 1 - confidence:
        warnings.append({"code": "slopes_differ",
                         "message": f"The common-slope test rejects a shared slope (p = {slope_p:.3g}); the common slope and the "
                                    "elevation test that assumes it should not be interpreted"})
    if any(row["interval_shape"] != "bounded" for row in rows):
        warnings.append({"code": "unbounded_slope_interval",
                         "message": "At least one group's major-axis slope interval is not finite (bounds reported as NaN)"})
    labelled = [(row["x_raw"], row["y_raw"], group_of[row["sample_id"]]) for row in used]
    warnings += repeated_warnings(labelled, [row["sample_id"] for row in used], "records")
    pairs = Table({"group": labels_used, "x_raw": [row["x_raw"] for row in used], "y_raw": [row["y_raw"] for row in used],
                   "x": xx, "y": yy}, index=[row["sample_id"] for row in used], index_name="sample_id")
    return Result("rma_groups", {
        "method": method, "transform": transform, "missing": missing, "n_input": len(ids), "n": len(used),
        "excluded": excluded, "confidence": confidence, "groups": table,
        "slope_test": {"statistic": statistic, "df": slope_df, "p_value": slope_p, "test": "likelihood ratio (Bartlett-corrected)"},
        "common_slope": {"estimate": b, "interval": interval, "variance": var_b},
        "elevation_test": {"statistic": wald, "df": slope_df, "p_value": float(chi2.sf(wald, slope_df)), "test": "Wald",
                           "common_elevation": common_elevation, "interval": [common_elevation - half, common_elevation + half]},
        "pairs": pairs},
        warnings=warnings,
        diagnostics=[{"code": "bivariate_normal_groups",
                      "message": "Tests assume independent pairs from bivariate normal distributions within each group on the analysed scale"}],
        headline=("common_slope", "slope_test", "elevation_test", "n"))
