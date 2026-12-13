"""Directional (circular) and axial statistics: summaries, uniformity tests and mean-direction comparison.

Angles are a sequence of numbers in `unit` ("degrees" or "radians"). Every statistic here is invariant
to the choice of zero direction and to the sense of rotation, so palaeokit does not impose one: a
mean direction is returned in the same reference frame as the input (same zero, same sense), reduced
to [0, 360) degrees or [0, 2*pi) radians. Choose the frame (for example geographic: 0 = north,
clockwise) when plotting. `axial=True` treats the values as undirected orientations (0 = 180): the
angles are doubled for the analysis and directions are halved back, so means lie in [0, 180).
"""

import math
from itertools import combinations
from typing import Literal

import numpy as np

from ._data import Container, group_labels, vector
from ._errors import LIMITS, PalaeoError, guard_bytes, option
from ._registry import operation, used_seed
from ._result import Result, Table

UNITS = ("degrees", "radians")
CI_METHOD = ("von Mises large-sample normal interval: mean +/- z * (n * kappa * Rbar)^(-1/2), the observed Fisher "
             "information at the maximum-likelihood estimates (A1(kappa) = Rbar)")
KAPPA_ESTIMATOR = "maximum likelihood: the root of A1(kappa) = I1(kappa)/I0(kappa) = Rbar (no small-sample bias correction)"
FRAME = ("mean directions are reported in the input's own frame (same zero direction and sense), reduced to "
         "[0, 360) degrees or [0, 2*pi) radians; axial means to [0, 180) or [0, pi)")
AXIAL = "axial=True doubles the angles before analysis and halves directions, spreads and intervals back"
EXACT_SPLIT_LIMIT = 20_000
ZERO_RESULTANT = 1e-12


# ---------------------------------------------------------------------------------------------------------------------
# Shared kernels

def _angles(angles, unit, axial, op, minimum, name="angles"):
    """Radians on the analysed circle (doubled when axial), validated and reduced to [0, 2*pi)."""
    option(unit, UNITS, "unit")
    if not isinstance(axial, bool):
        raise PalaeoError("invalid_option", "axial must be True or False")
    values = vector(angles, name)
    if len(values) < minimum:
        raise PalaeoError("insufficient_angles", f"{op} needs at least {minimum} angles; got {len(values)}",
                          n=len(values), minimum=minimum)
    radians = np.deg2rad(values) if unit == "degrees" else values.astype(float)
    if axial:
        radians = 2 * radians
    return np.mod(radians, 2 * np.pi), values


def _to_unit(theta, unit, axial):
    """A direction on the analysed circle back in the caller's unit (halved when axial), reduced to the full range."""
    theta = theta / 2 if axial else theta
    full = (np.pi if axial else 2 * np.pi)
    theta = float(np.mod(theta, full))
    if theta >= full:
        theta = 0.0
    return math.degrees(theta) if unit == "degrees" else theta


def _span_to_unit(width, unit, axial):
    """An angular width (spread, half-width) on the analysed circle in the caller's unit."""
    width = width / 2 if axial else width
    return math.degrees(width) if unit == "degrees" else float(width)


def resultant(theta):
    """(C, S, R, Rbar, mean direction or NaN) of angles in radians."""
    c, s = float(np.sum(np.cos(theta))), float(np.sum(np.sin(theta)))
    length = math.hypot(c, s)
    rbar = length / len(theta)
    mean = math.atan2(s, c) if rbar > ZERO_RESULTANT else math.nan
    return c, s, length, min(rbar, 1.0), mean


def a1(kappa):
    """A1(kappa) = I1(kappa) / I0(kappa), the mean resultant length of a von Mises distribution."""
    from scipy.special import i0e, i1e
    kappa = np.asarray(kappa, dtype=float)
    return i1e(kappa) / i0e(kappa)


def kappa_ml(rbar):
    """Maximum-likelihood von Mises concentration: the root of A1(kappa) = rbar (vectorised; inf at rbar = 1)."""
    rbar = np.atleast_1d(np.asarray(rbar, dtype=float))
    out = np.zeros_like(rbar)
    one = rbar >= 1 - 1e-15
    out[one] = np.inf
    work = (rbar > ZERO_RESULTANT) & ~one
    r = rbar[work]
    # Best & Fisher (1981) starting values, refined by Newton steps on A1 (monotone and concave in kappa).
    k = np.where(r < 0.53, 2 * r + r**3 + 5 * r**5 / 6, np.where(r < 0.85, -0.4 + 1.39 * r + 0.43 / (1 - r),
                                                                   1 / (r**3 - 4 * r**2 + 3 * r)))
    for _ in range(100):
        a = a1(k)
        derivative = 1 - a / k - a * a
        step = (a - r) / derivative
        k_next = np.where(k - step > 0, k - step, k / 2)
        if np.all(np.abs(k_next - k) <= 1e-15 * np.maximum(1.0, k)):
            k = k_next
            break
        k = k_next
    bad = np.abs(a1(k) - r) > 1e-12
    if bad.any():
        from scipy.optimize import brentq
        for i in np.flatnonzero(bad):
            hi = 1.0
            while a1(hi) < r[i]:
                hi *= 2
            k[i] = brentq(lambda value: float(a1(value)) - r[i], 0.0, hi, xtol=1e-14, rtol=4e-16)
    out[work] = k
    return out


def _check_simulations(simulations, name="simulations"):
    if isinstance(simulations, bool) or not isinstance(simulations, (int, np.integer)) or simulations < 1:
        raise PalaeoError("invalid_option", f"{name} must be a positive integer")
    if simulations > LIMITS["permutations"]:
        raise PalaeoError("resource_limit", f"{name}={simulations} exceeds the limit of {LIMITS['permutations']}",
                          hint="Raise it deliberately with palaeokit.limits(permutations=...).")
    return int(simulations)


def _common_fields(n, unit, axial, values):
    return {"n": n, "unit": unit, "axial": axial, "angles": np.asarray(values, dtype=float)}


# ---------------------------------------------------------------------------------------------------------------------
# Descriptive summary

@operation(domain="morphometrics", summary="Circular summary: mean direction, resultant length, spread, von Mises kappa and a CI",
           keywords=("circular", "directional", "direction", "orientation", "axial", "mean angle", "resultant",
                     "von mises", "kappa", "concentration", "palaeocurrent", "rose"),
           conventions=(FRAME, AXIAL, "Rbar = |sum exp(i theta)| / n; circular variance = 1 - Rbar; circular standard deviation = "
                        "sqrt(-2 ln Rbar) (as R circular's sd.circular)", "kappa: " + KAPPA_ESTIMATOR, "confidence interval: " + CI_METHOD),
           variants=("unit", "axial"), plot="morphometrics:rose")
def circular_summary(angles, *, unit: Literal["degrees", "radians"] = "degrees", axial: bool = False,
                     confidence: float = 0.95, kde_kappa: float | None = None, bins: int | None = None,
                     bootstrap: int = 0, seed: int | None = None):
    """Descriptive statistics of directions or axial orientations.

    Returns `mean_direction` (NaN, with a warning, when the resultant is zero), `mean_resultant_length`
    (Rbar, 0..1), `circular_variance` (1 - Rbar), `circular_sd` (sqrt(-2 ln Rbar), in `unit`), the
    maximum-likelihood von Mises concentration `kappa`, and `mean_ci`, a `confidence` interval for the
    mean direction from the von Mises large-sample normal approximation (`ci_method`). The interval runs
    in increasing angle from `mean_ci[0]` to `mean_ci[1]` and may wrap through zero. It is unreliable for
    small samples or wide spreads (a warning is raised when its half-width exceeds 45 degrees on the
    analysed circle) and is omitted when the mean direction is undefined.

    With `axial=True` (undirected orientations such as hinge lines or fault strikes) the angles are
    doubled; `mean_resultant_length`, `circular_variance` and `kappa` describe the doubled angles, and the
    mean, spread and interval are halved back to axis units. Supply von Mises kernel concentration
    `kde_kappa` for a density per input angle unit, `bins` for an equal-angle Pearson uniformity test,
    or `bootstrap` to estimate a percentile CI from angular differences around the observed mean.

    >>> import palaeokit as pk
    >>> r = pk.circular_summary([10, 20, 30, 340, 350])
    >>> round(r.mean_direction, 6), round(r.mean_resultant_length, 4)
    (6.053248, 0.9483)
    """
    if isinstance(confidence, bool) or not isinstance(confidence, float) or not 0 < confidence < 1:
        raise PalaeoError("invalid_option", "confidence must be a float strictly between 0 and 1")
    theta, values = _angles(angles, unit, axial, "circular_summary", 2)
    n = len(theta)
    _, _, length, rbar, mean = resultant(theta)
    kappa = float(kappa_ml(rbar)[0])
    warnings, diagnostics = [], []
    if math.isnan(mean):
        warnings.append({"code": "undefined_mean_direction",
                         "message": "The resultant vector is zero (for example a perfectly uniform set): the mean direction "
                                    "and its interval are undefined", "details": {"mean_resultant_length": rbar}})
    sd = math.sqrt(-2 * math.log(rbar)) if rbar > 0 else math.inf
    ci, half = None, None
    if not math.isnan(mean):
        from scipy.stats import norm
        z = float(norm.ppf((1 + confidence) / 2))
        if math.isinf(kappa):
            half = 0.0
            warnings.append({"code": "zero_dispersion",
                             "message": "All angles are identical: kappa is infinite and the interval has zero width"})
        else:
            half = z / math.sqrt(n * kappa * rbar)
        if half >= math.pi:
            warnings.append({"code": "interval_undefined",
                             "message": "The normal-approximation interval would cover the whole circle; the mean direction is "
                                        "not determined by these data", "details": {"half_width_radians": half}})
            half = None
        else:
            if half > math.pi / 4:
                warnings.append({"code": "wide_interval",
                                 "message": "The interval half-width exceeds 45 degrees on the analysed circle, where the "
                                            "large-sample approximation is unreliable", "details": {"half_width_radians": half}})
            ci = [_to_unit(mean - half, unit, axial), _to_unit(mean + half, unit, axial)]
    if n < 10:
        diagnostics.append({"code": "small_sample",
                            "message": "Fewer than 10 angles: kappa is biased upward and the interval approximation is rough",
                            "details": {"n": n}})
    kde = uniformity = bootstrap_ci = None
    if kde_kappa is not None:
        from scipy.special import i0e
        if isinstance(kde_kappa, bool) or not isinstance(kde_kappa, (int, float)) or not np.isfinite(kde_kappa) or kde_kappa < 0:
            raise PalaeoError("invalid_option", "kde_kappa must be a finite nonnegative concentration")
        grid = np.arange(180) * (2 * np.pi / 180)
        density = np.array([np.exp(kde_kappa * (np.cos(angle - theta) - 1)).mean() for angle in grid])
        jac = (2 if axial else 1) * (math.pi / 180 if unit == "degrees" else 1)
        kde = Table({"angle": grid / jac, "density": density * jac / (2 * np.pi * i0e(kde_kappa))})
    if bins is not None:
        from scipy.stats import chi2
        if type(bins) is not int or bins < 2:
            raise PalaeoError("invalid_option", "bins must be an integer of at least two")
        guard_bytes(32 * bins, "circular uniformity bins")
        counts = np.histogram(theta, bins=bins, range=(0, 2 * np.pi))[0]
        statistic = float(np.sum((counts - n / bins)**2) / (n / bins))
        uniformity = {"statistic": statistic, "df": bins - 1, "p_value": float(chi2.sf(statistic, bins - 1)),
                      "counts": counts, "expected": n / bins}
        if n / bins < 5:
            warnings.append({"code": "small_expected_counts", "message": "Some expected frequencies are below five"})
    if type(bootstrap) is not int or bootstrap < 0:
        raise PalaeoError("invalid_option", "bootstrap must be a nonnegative integer")
    if bootstrap:
        _check_simulations(bootstrap, "bootstrap")
        if not math.isnan(mean):
            guard_bytes(8 * bootstrap + n * 32, "circular mean bootstrap")
            rng = np.random.default_rng(used_seed(seed))
            phasors = np.exp(1j * theta)
            draws = np.empty(bootstrap)
            valid = 0
            for _ in range(bootstrap):
                v = phasors[rng.integers(n, size=n)].mean()
                if abs(v) > ZERO_RESULTANT:
                    draws[valid] = np.angle(v * np.exp(-1j * mean))
                    valid += 1
            if valid:
                quantiles = np.quantile(draws[:valid], [(1 - confidence) / 2, (1 + confidence) / 2])
                bootstrap_ci = [_to_unit(mean + q, unit, axial) for q in quantiles]
            if valid < bootstrap:
                warnings.append({"code": "undefined_bootstrap_means", "message": f"{bootstrap - valid} resamples have zero resultant"})
    return Result("circular_summary", {
        **_common_fields(n, unit, axial, values),
        "kde": kde, "uniformity": uniformity, "bootstrap_ci": bootstrap_ci, "bootstrap": bootstrap,
        "mean_direction": math.nan if math.isnan(mean) else _to_unit(mean, unit, axial),
        "mean_resultant_length": rbar, "resultant_length": length, "circular_variance": 1 - rbar,
        "circular_sd": sd if math.isinf(sd) else _span_to_unit(sd, unit, axial), "kappa": kappa,
        "kappa_estimator": KAPPA_ESTIMATOR, "confidence": confidence, "mean_ci": ci,
        "ci_half_width": None if half is None else _span_to_unit(half, unit, axial), "ci_method": CI_METHOD},
        warnings=warnings, diagnostics=diagnostics,
        headline=("mean_direction", "mean_resultant_length", "kappa", "mean_ci", "n"))


# ---------------------------------------------------------------------------------------------------------------------
# Tests of uniformity

def rayleigh_p(z, n):
    """Rayleigh p-value with the second-order expansion given by Mardia (1972), as in the PAST manual."""
    p = math.exp(-z) * (1 + (2 * z - z * z) / (4 * n) - (24 * z - 132 * z**2 + 76 * z**3 - 9 * z**4) / (288 * n * n))
    return min(max(p, 0.0), 1.0)


@operation(domain="morphometrics", summary="Rayleigh test of circular uniformity against a unimodal alternative",
           keywords=("rayleigh", "uniformity", "circular", "directional", "random", "preferred direction", "axial",
                     "orientation", "test"),
           conventions=(FRAME, AXIAL, "statistic Z = n * Rbar^2",
                        "p = exp(-Z) * [1 + (2Z - Z^2)/(4n) - (24Z - 132Z^2 + 76Z^3 - 9Z^4)/(288 n^2)], clipped to [0, 1], "
                        "at every n (Mardia 1972, as the PAST manual states). R circular applies the bracket only for n < 50"),
           variants=("unit", "axial"), plot="morphometrics:rose")
def rayleigh(angles, *, unit: Literal["degrees", "radians"] = "degrees", axial: bool = False):
    """Rayleigh test of uniformity against a unimodal (von Mises-like) alternative.

    The statistic is Z = n * Rbar^2. The test is powerful against a single preferred direction and has
    little power against bimodal or multimodal patterns; for bidirectional data use `axial=True` (doubled
    angles) or a test without a unimodal alternative (`rao_spacing`, `watson_u2`). Fields: `statistic`
    (Z), `mean_resultant_length`, `mean_direction`, `p_value`, `p_method`, `n`.

    >>> import palaeokit as pk
    >>> r = pk.rayleigh([10, 20, 30, 340, 350, 5, 15])
    >>> round(r.statistic, 4), r.p_value < 0.01
    (6.4714, True)
    """
    theta, values = _angles(angles, unit, axial, "rayleigh", 2)
    n = len(theta)
    _, _, _, rbar, mean = resultant(theta)
    z = n * rbar * rbar
    diagnostics = [{"code": "unimodal_alternative",
                    "message": "The Rayleigh test detects one preferred direction; it has little power against bimodal or "
                               "multimodal departures from uniformity"}]
    return Result("rayleigh", {
        **_common_fields(n, unit, axial, values), "statistic": z, "mean_resultant_length": rbar,
        "mean_direction": math.nan if math.isnan(mean) else _to_unit(mean, unit, axial), "p_value": rayleigh_p(z, n),
        "p_method": "second-order expansion of Mardia (1972), clipped to [0, 1]", "exact": False},
        diagnostics=diagnostics, headline=("statistic", "p_value", "n"))


def rao_u(theta):
    """Rao's spacing statistic U in degrees for angles in radians (rows of a 2-D array are separate samples)."""
    degrees = np.sort(np.rad2deg(np.atleast_2d(theta)), axis=1)
    n = degrees.shape[1]
    spacings = np.diff(degrees, axis=1)
    closing = degrees[:, :1] + 360 - degrees[:, -1:]
    return 0.5 * (np.abs(spacings - 360 / n).sum(axis=1) + np.abs(closing - 360 / n).ravel()).ravel()


@operation(domain="morphometrics", summary="Rao's spacing test of circular uniformity with a seeded Monte Carlo p-value",
           keywords=("rao", "spacing", "uniformity", "circular", "directional", "multimodal", "nonparametric", "test"),
           conventions=(FRAME, AXIAL, "U = 1/2 * sum |T_i - 360/n| in degrees of the analysed circle (Batschelet 1981, per the PAST manual)",
                        "p = (b + 1)/(m + 1) from m simulated uniform samples of the same size (b = simulated U >= observed); "
                        "resolution 1/(m + 1). PAST interpolates the Russell & Levitin (1995) table; R circular prints a "
                        "table bracket"),
           variants=("unit", "axial"))
def rao_spacing(angles, *, unit: Literal["degrees", "radians"] = "degrees", axial: bool = False,
                simulations: int = 9999, seed: int | None = None):
    """Rao's spacing test of uniformity, sensitive to any departure (including multimodal patterns).

    U is half the summed absolute deviation of the n circular spacings from the uniform spacing 360/n,
    always reported in degrees of the analysed circle (doubled angles when `axial=True`). The p-value is
    a seeded Monte Carlo estimate from `simulations` uniform samples of the same size, with resolution
    1/(simulations + 1); it is not interpolated from a critical-value table. Needs at least 4 angles.

    >>> import palaeokit as pk
    >>> r = pk.rao_spacing([0, 90, 180, 270], simulations=99, seed=1)
    >>> r.statistic, r.p_value
    (0.0, 1.0)
    """
    simulations = _check_simulations(simulations)
    theta, values = _angles(angles, unit, axial, "rao_spacing", 4)
    n = len(theta)
    observed = float(rao_u(theta)[0])
    rng = np.random.default_rng(used_seed(seed))
    exceed = 0
    batch = max(1, 2_000_000 // n)
    tolerance = 1e-9 * 360
    for start in range(0, simulations, batch):
        size = min(batch, simulations - start)
        exceed += int(np.sum(rao_u(rng.uniform(0, 2 * np.pi, (size, n))) >= observed - tolerance))
    return Result("rao_spacing", {
        **_common_fields(n, unit, axial, values), "statistic": observed, "statistic_unit": "degrees",
        "p_value": (exceed + 1) / (simulations + 1), "simulations": simulations, "exact": False,
        "p_method": "Monte Carlo under uniformity, (b + 1)/(m + 1)", "p_resolution": 1 / (simulations + 1)},
        headline=("statistic", "p_value", "n"))


# ---------------------------------------------------------------------------------------------------------------------
# Watson's U^2

def vonmises_u2(theta):
    """Watson's U^2 of fit to a von Mises distribution with ML mean and concentration (rows are samples)."""
    from scipy.stats import vonmises
    theta = np.atleast_2d(theta)
    n = theta.shape[1]
    c, s = np.cos(theta).sum(axis=1), np.sin(theta).sum(axis=1)
    mean = np.arctan2(s, c)
    kappa = kappa_ml(np.minimum(np.hypot(c, s) / n, 1.0))
    centred = np.mod(theta - mean[:, None], 2 * np.pi)
    z = np.sort(vonmises.cdf(centred, kappa[:, None]) - 0.5, axis=1)
    i = np.arange(1, n + 1)
    u2 = ((z - (2 * i - 1) / (2 * n)) ** 2).sum(axis=1) - n * (z.mean(axis=1) - 0.5) ** 2 + 1 / (12 * n)
    return u2, mean, kappa


def _two_sample_u2(order_flags, run_ends, run_sizes, n1, n2):
    """U^2 for rows of group-1 indicators over the pooled sorted values; ties are evaluated after each tied run."""
    a = np.cumsum(order_flags, axis=1)[:, run_ends]
    b = (run_ends + 1)[None, :] - a
    d = a / n1 - b / n2
    n = n1 + n2
    dbar = (d * run_sizes).sum(axis=1) / n
    return n1 * n2 / n**2 * (((d - dbar[:, None]) ** 2) * run_sizes).sum(axis=1)


@operation(domain="morphometrics", summary="Watson's U^2: one-sample fit to a von Mises distribution, or two-sample test of equal distributions",
           keywords=("watson", "U2", "goodness of fit", "von mises", "circular", "directional", "two-sample",
                     "homogeneity", "distribution", "test"),
           conventions=(FRAME, AXIAL, "one-sample (y=None): U^2 of fit to a von Mises distribution with ML mean and kappa "
                        "(Lockhart & Stephens 1985, as PAST); p by parametric bootstrap from the fitted distribution, "
                        "re-estimating both parameters in each draw",
                        "two-sample: Watson's U^2 = n1 n2 / N^2 * sum t_k (d_k - dbar)^2 over distinct pooled values "
                        "(t_k = multiplicity; equals R circular's watson.two.test without ties); p by permutation, enumerated "
                        f"exactly when C(N, n1) <= {EXACT_SPLIT_LIMIT}",
                        "Monte Carlo p = (b + 1)/(m + 1)"),
           variants=("unit", "axial", "y"))
def watson_u2(x, y: object = None, *, unit: Literal["degrees", "radians"] = "degrees", axial: bool = False,
              simulations: int = 999, seed: int | None = None):
    """Watson's U^2 test: von Mises goodness of fit (one sample) or equality of two circular distributions.

    One sample (`y=None`, what PAST 5.4 offers under this name): U^2 measures the departure of the data
    from a von Mises distribution with maximum-likelihood mean and concentration. The p-value is a seeded
    parametric bootstrap: `simulations` samples are drawn from the fitted distribution and both
    parameters are re-estimated in each, so the p-value accounts for estimation (PAST and R instead read
    tabulated critical values). Needs at least 5 angles and some dispersion.

    Two samples: Watson's two-sample U^2, a rank-based test of identical distributions sensitive to
    differences in location and spread, invariant to the choice of zero. The p-value comes from
    permuting the sample labels, enumerated exactly (`exact=True`) when there are at most 20,000
    distinct splits, otherwise from `simulations` random permutations.

    >>> import palaeokit as pk
    >>> r = pk.watson_u2([10, 20, 30, 40], [200, 210, 220, 230], seed=1)
    >>> round(r.statistic, 6), round(r.p_value, 6), r.exact
    (0.1875, 0.114286, True)
    """
    simulations = _check_simulations(simulations)
    if y is None:
        theta, values = _angles(x, unit, axial, "watson_u2", 5)
        n = len(theta)
        u2, mean, kappa = vonmises_u2(theta)
        if not np.isfinite(kappa[0]):
            raise PalaeoError("zero_dispersion", "All angles are identical: a von Mises distribution cannot be fitted",
                              hint="With no dispersion there is nothing to test.")
        rng = np.random.default_rng(used_seed(seed))
        draws = np.mod(rng.vonmises(mean[0], kappa[0], (simulations, n)), 2 * np.pi) if kappa[0] > 0 else \
            rng.uniform(0, 2 * np.pi, (simulations, n))
        simulated = np.concatenate([vonmises_u2(draws[i:i + 2000])[0] for i in range(0, simulations, 2000)])
        exceed = int(np.sum(simulated >= u2[0] - 1e-12))
        return Result("watson_u2", {
            **_common_fields(n, unit, axial, values), "test": "one_sample_von_mises", "statistic": float(u2[0]),
            "mean_direction": _to_unit(float(mean[0]), unit, axial), "kappa": float(kappa[0]),
            "kappa_estimator": KAPPA_ESTIMATOR, "p_value": (exceed + 1) / (simulations + 1), "simulations": simulations,
            "exact": False, "p_method": "parametric bootstrap from the fitted von Mises distribution, (b + 1)/(m + 1)"},
            diagnostics=[{"code": "fit_test",
                          "message": "A small p-value says a von Mises distribution fits poorly; a large one does not prove "
                                     "that it fits"}],
            headline=("statistic", "p_value", "kappa", "n"))
    theta1, values1 = _angles(x, unit, axial, "watson_u2", 2, "x")
    theta2, values2 = _angles(y, unit, axial, "watson_u2", 2, "y")
    n1, n2 = len(theta1), len(theta2)
    n = n1 + n2
    pooled = np.concatenate([theta1, theta2])
    order = np.argsort(pooled, kind="stable")
    sorted_values = pooled[order]
    flags = (order < n1).astype(np.int64)
    distinct = np.flatnonzero(np.diff(sorted_values) > 0)
    run_ends = np.append(distinct, n - 1)
    run_sizes = np.diff(np.concatenate([[-1], run_ends])).astype(float)
    observed = float(_two_sample_u2(flags[None, :], run_ends, run_sizes, n1, n2)[0])
    splits = math.comb(n, n1)
    exact = splits <= EXACT_SPLIT_LIMIT
    exceed, total = 0, 0
    tolerance = 1e-12
    if exact:
        rows = np.fromiter((i for combo in combinations(range(n), n1) for i in combo), dtype=np.int64).reshape(-1, n1)
        indicator = np.zeros((len(rows), n), dtype=np.int64)
        np.put_along_axis(indicator, rows, 1, axis=1)
        stats = _two_sample_u2(indicator, run_ends, run_sizes, n1, n2)
        exceed, total = int(np.sum(stats >= observed - tolerance)), len(rows)
        p = exceed / total
    else:
        rng = np.random.default_rng(used_seed(seed))
        batch = max(1, 2_000_000 // n)
        base = np.zeros(n, dtype=np.int64)
        base[:n1] = 1
        for start in range(0, simulations, batch):
            size = min(batch, simulations - start)
            indicator = rng.permuted(np.tile(base, (size, 1)), axis=1)
            exceed += int(np.sum(_two_sample_u2(indicator, run_ends, run_sizes, n1, n2) >= observed - tolerance))
        total = simulations
        p = (exceed + 1) / (simulations + 1)
    diagnostics = []
    if len(run_ends) < n:
        diagnostics.append({"code": "tied_angles",
                            "message": "Tied angles: U^2 is evaluated after each run of tied values (pooled empirical "
                                       "distribution), and the permutation p-value accounts for the ties",
                            "details": {"distinct_values": len(run_ends), "n": n}})
    return Result("watson_u2", {
        "n": n, "n_x": n1, "n_y": n2, "unit": unit, "axial": axial, "test": "two_sample", "statistic": observed,
        "p_value": p, "exact": exact, "permutations": total, "simulations": None if exact else simulations,
        "p_method": "exact enumeration of all label splits" if exact else "Monte Carlo permutation, (b + 1)/(m + 1)",
        "angles_x": values1, "angles_y": values2},
        diagnostics=diagnostics, headline=("statistic", "p_value", "exact", "n"))


# ---------------------------------------------------------------------------------------------------------------------
# Watson-Williams test of equal mean directions

def equal_kappa_test(theta, labels, levels):
    """Three-regime chi-squared test of equal von Mises concentrations (Mardia & Jupp 1999 §7.4; Jammalamadaka & SenGupta 2001 §5.3)."""
    from scipy.stats import chi2
    group_sizes = np.array([np.sum(labels == level) for level in levels], dtype=float)
    group_rbar = np.array([resultant(theta[labels == level])[3] for level in levels], dtype=float)
    pooled_rbar = resultant(theta)[3]
    k_groups, n_total = len(levels), len(theta)

    def _weighted_dispersion(transformed, weights):
        total_w = float(np.sum(weights))
        mean_g = float(np.sum(weights * transformed)) / total_w
        return float(np.sum(weights * (transformed - mean_g) ** 2))

    # Regime 1 (low concentration, Rbar < 0.45): arcsine variance-stabilizing transform.
    if pooled_rbar < 0.45:
        scaled = np.sqrt(3.0 / 2.0) * group_rbar
        if np.all(np.abs(scaled) <= 1.0):
            stat = _weighted_dispersion(np.arcsin(scaled), (4.0 / 3.0) * (group_sizes - 4.0))
            regime = "arcsine-transformed resultant lengths (Rbar < 0.45)"
            return {"statistic": stat, "df": k_groups - 1, "p_value": float(chi2.sf(stat, k_groups - 1)), "method": regime}

    # Regime 2 (intermediate concentration, 0.45 <= Rbar <= 0.70): arcsinh variance-stabilizing transform.
    if 0.45 <= pooled_rbar <= 0.70:
        stat = _weighted_dispersion(np.arcsinh((group_rbar - 1.089) / 0.258), (group_sizes - 3.0) / 0.798)
        regime = "arcsinh-transformed resultant lengths (0.45 <= Rbar <= 0.7)"
        return {"statistic": stat, "df": k_groups - 1, "p_value": float(chi2.sf(stat, k_groups - 1)), "method": regime}

    # Regime 3 (high concentration, Rbar > 0.70, or fallback when arcsine domain is exceeded): Bartlett-type circular-variance test.
    group_r = group_rbar * group_sizes
    df_group = group_sizes - 1.0
    df_pooled = float(n_total - k_groups)
    bartlett_factor = 1.0 + (float(np.sum(1.0 / df_group)) - 1.0 / df_pooled) / (3.0 * (k_groups - 1))
    pooled_var = (n_total - float(np.sum(group_r))) / df_pooled
    group_var = (group_sizes - group_r) / df_group
    stat = float((df_pooled * math.log(pooled_var) - float(np.sum(df_group * np.log(group_var)))) / bartlett_factor)
    regime = "Bartlett-type test on circular variances (Rbar > 0.7)"
    return {"statistic": stat, "df": k_groups - 1, "p_value": float(chi2.sf(stat, k_groups - 1)), "method": regime}


@operation(domain="morphometrics", summary="Watson-Williams test of equal mean directions in two or more samples",
           keywords=("watson williams", "mean direction", "circular", "anova", "groups", "compare", "directional",
                     "von mises", "test"),
           conventions=(FRAME, AXIAL, "F = g (n - k)(sum R_j - R) / ((k - 1)(n - sum R_j)) on (k - 1, n - k) df, "
                        "g = 1 + 3/(8 kappa), as R circular's watson.williams.test",
                        "kappa: " + KAPPA_ESTIMATOR + ", from the combined sample (the estimate under H0); R circular uses "
                        "the Best & Fisher (1981) approximation (its A1inv) and PAST a different correction (Mardia 1972a, per its manual)",
                        "concentration check: the equal-concentration test of R circular's equal.kappa.test, reported as a diagnostic"),
           variants=("unit", "axial"))
def watson_williams(angles, groups, *, unit: Literal["degrees", "radians"] = "degrees", axial: bool = False):
    """Watson-Williams test that two or more samples share a mean direction.

    A parametric test for von Mises samples with a common concentration. `angles` holds all values and
    `groups` one label per value (or, when `angles` is a one-variable table, the name of a metadata column). Fields: `statistic` (F), `uncorrected_statistic` (F / g),
    `correction_factor` g, `df`, `p_value`, `kappa` (combined-sample ML estimate), a per-group `table`, and
    `concentration_test`, a three-regime test of equal concentrations (Mardia & Jupp 1999 §7.4; Jammalamadaka & SenGupta 2001 §5.3). The test is unreliable when kappa is
    small (below 2 for two groups, 1 for more; a warning is raised) or concentrations differ (a warning
    when the concentration test gives p < 0.05); then prefer `watson_u2` for two samples.

    >>> import palaeokit as pk
    >>> r = pk.watson_williams([10, 20, 30, 15, 25, 60, 70, 80, 65, 75], ["a"] * 5 + ["b"] * 5)
    >>> round(r.statistic, 3), r.df
    (104.844, (1, 8))
    """
    theta, values = _angles(angles, unit, axial, "watson_williams", 4)
    labels = np.asarray(group_labels(groups, angles if isinstance(angles, Container) else None, len(theta)), dtype=object)
    levels = list(dict.fromkeys(labels.tolist()))
    k, n = len(levels), len(theta)
    if k < 2:
        raise PalaeoError("too_few_groups", "The Watson-Williams test needs at least two groups", groups=k)
    sizes = [int(np.sum(labels == level)) for level in levels]
    if min(sizes) < 2:
        raise PalaeoError("insufficient_angles", "Each group needs at least two angles",
                          sizes=dict(zip(levels, sizes)))
    stats = [resultant(theta[labels == level]) for level in levels]
    r_sum = sum(item[2] for item in stats)
    _, _, r_all, rbar_all, mean_all = resultant(theta)
    if n - r_sum <= 1e-12 * n:
        raise PalaeoError("zero_dispersion", "There is no dispersion within groups, so the F ratio is undefined",
                          hint="Identical angles within each group leave nothing to compare against.")
    kappa = float(kappa_ml(rbar_all)[0])
    if kappa == 0:
        raise PalaeoError("undefined_concentration", "The combined resultant is zero, so kappa and the correction are undefined")
    g = 1 + 3 / (8 * kappa)
    base = (n - k) * (r_sum - r_all) / ((k - 1) * (n - r_sum))
    base = max(base, 0.0)
    from scipy.stats import f as f_distribution
    statistic = g * base
    p = float(f_distribution.sf(statistic, k - 1, n - k))
    group_kappas = kappa_ml([item[3] for item in stats])
    table = Table({"n": sizes, "mean_direction": [math.nan if math.isnan(item[4]) else _to_unit(item[4], unit, axial) for item in stats],
                   "mean_resultant_length": [item[3] for item in stats], "kappa": group_kappas},
                  index=levels, index_name="group")
    warnings, diagnostics = [], []
    threshold = 2.0 if k == 2 else 1.0
    if kappa < threshold:
        warnings.append({"code": "low_concentration",
                         "message": f"Combined kappa = {kappa:.3g} < {threshold:g}: the Watson-Williams approximation is "
                                    "unreliable at low concentration", "details": {"kappa": kappa, "threshold": threshold}})
    concentration = None
    if min(sizes) >= 5:
        concentration = equal_kappa_test(theta, labels, levels)
        if concentration["p_value"] < 0.05:
            warnings.append({"code": "unequal_concentration",
                             "message": "Concentrations differ between groups (equal-concentration test p < 0.05); the test assumes a "
                                        "common kappa", "details": {"p_value": concentration["p_value"]}})
    else:
        diagnostics.append({"code": "concentration_test_skipped",
                            "message": "The equal-concentration test needs at least 5 angles per group; the common-kappa "
                                       "assumption was not checked", "details": {"sizes": sizes}})
    return Result("watson_williams", {
        "n": n, "groups": k, "unit": unit, "axial": axial, "statistic": statistic, "uncorrected_statistic": base,
        "correction_factor": g, "df": (k - 1, n - k), "p_value": p, "kappa": kappa, "kappa_estimator": KAPPA_ESTIMATOR,
        "mean_direction": math.nan if math.isnan(mean_all) else _to_unit(mean_all, unit, axial),
        "table": table, "concentration_test": concentration},
        warnings=warnings, diagnostics=diagnostics, headline=("statistic", "p_value", "df", "kappa"))
