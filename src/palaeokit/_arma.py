"""Exact stationary ARMA and intervention likelihoods.

Box & Tiao (1975), Ljung & Box (1978), Jones (1980), Mélard (1984),
Durbin & Koopman (2012) ch. 4, and Hammer, PAST 5.4 pp. 238–239.
The stationary state covariance is solved before the first observation.
"""

import math
from typing import Literal

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._registry import operation
from ._result import Result, Table
from ._timeseries import _require_variation, even_step, series


def _ar(raw):
    # Schur recursion, reflection coefficients strictly inside (-1, 1).
    result = np.empty(len(raw))
    for j, reflection in enumerate(np.tanh(raw)):
        result[:j] -= reflection * result[:j][::-1]
        result[j] = reflection
    return result


def _filter(columns, ar, ma):
    """Kalman innovations divided by unit-variance standard deviations.

    The first component of the companion state is observed without
    measurement noise. The same linear innovations filter acts on every
    column including the constant and deterministic interventions.
    """
    dim = max(len(ar), len(ma) + 1)
    transition = np.eye(dim, k=1)
    transition[: len(ar), 0] = ar
    shock = np.r_[1.0, ma, np.zeros(dim - 1 - len(ma))]
    noise = np.outer(shock, shock)
    cov = solve_discrete_lyapunov(transition, noise)
    state = np.zeros((dim, columns.shape[1]))
    innovations, variance = np.empty_like(columns, dtype=float), np.empty(len(columns))
    for i, row in enumerate(columns):
        v = cov[0, 0]
        if not np.isfinite(v) or v <= 0:
            raise np.linalg.LinAlgError("Nonpositive prediction variance")
        variance[i] = v
        error = row - state[0]
        innovations[i] = error / math.sqrt(v)
        cross = transition @ cov[:, 0]
        state = transition @ state + (cross / v)[:, None] * error
        cov = transition @ cov @ transition.T + noise - np.outer(cross, cross) / v
        cov = 0.5 * (cov + cov.T)
    return innovations, variance


def _profile(y, ar, ma, include_mean):
    columns = np.column_stack((y, np.ones(len(y))))
    transformed, factors = _filter(columns, ar, ma)
    obs, constant = transformed.T
    mean = float(constant @ obs / (constant @ constant)) if include_mean else 0.0
    residuals = obs - mean * constant
    var = float(residuals @ residuals / len(y))
    if var <= 0 or not math.isfinite(var):
        raise np.linalg.LinAlgError("Degenerate innovations")
    loss = 0.5 * (len(y) * (1 + math.log(2 * math.pi) + math.log(var)) + np.log(factors).sum())
    return float(loss), mean, var, residuals, factors


def _roots(ar, ma):
    ar_roots = np.roots(np.r_[-ar[::-1], 1.0])
    ma_roots = np.roots(np.r_[ma[::-1], 1.0])
    if np.any(abs(ar_roots) <= 1) or np.any(abs(ma_roots) <= 1):
        raise PalaeoError("unstable_fit", "AR and MA polynomial roots must be outside the unit circle")
    # Equal moduli alone do not imply common polynomial factors.
    distance = float(np.min(abs(ar_roots[:, None] - ma_roots))) if ar_roots.size and ma_roots.size else None
    return np.sort(abs(ar_roots)), np.sort(abs(ma_roots)), distance


def _fit(y, p, q, include_mean, lag):
    n = len(y)
    if type(include_mean) is not bool or any(type(j) is not int or j < 0 for j in (p, q)):
        raise PalaeoError("invalid_order", "Use nonnegative integer p, q and Boolean include_mean")
    size = p + q
    if n < max(5, 2 * size + 3):
        raise PalaeoError("insufficient_samples", "ARMA needs more observations for the requested orders")
    if size > 16:
        raise PalaeoError("resource_limit", "Fit at most 16 AR and MA coefficients in combination")
    lag = min(n - 1, max(size + 1, min(10, n // 5))) if lag is None else lag
    if type(lag) is not int or not size < lag < n:
        raise PalaeoError("invalid_lag", "Ljung–Box lag must exceed p+q and be smaller than the sample size")
    guard_work(n * ((size + 1) ** 3 + lag), "work_units", "ARMA likelihood")
    guard_bytes(n * 192 + 256 * (size + 1) ** 4, "ARMA filter")
    _require_variation(y, "arma")

    def objective(params):
        try:
            return _profile(y, _ar(params[:p]), -_ar(params[p:]), include_mean)[0] / n
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return 1e100

    params = np.zeros(size)
    iterations, converged = 0, True
    if size == 1:
        # A single large gradient step in reflection coordinates can land
        # on an almost horizontal near-unit-root plateau. Bracket all
        # visible minima before polishing the one-dimensional likelihood.
        grid = np.linspace(-6.0, 6.0, 25)
        loss_grid = [objective(np.array([v])) for v in grid]
        local = [j for j, v in enumerate(loss_grid) if v == min(loss_grid[max(0, j - 1) : j + 2])]
        fits = [
            minimize_scalar(
                lambda v: objective(np.array([v])),
                method="bounded",
                bounds=(grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]),
                options={"xatol": 1e-10},
            )
            for j in local
        ]
        fit = min(fits, key=lambda r: r.fun)
        params, iterations, converged = np.array([fit.x]), int(fit.nit), bool(fit.success)
    elif size:
        starts = [params]
        if p and q:
            for sign in (1.0, -1.0):
                start = np.zeros(size)
                start[0], start[p] = 0.65 * sign, 0.25 * sign
                starts.append(start)
        fits = [
            minimize(
                objective,
                start,
                bounds=[(-6.0, 6.0)] * size,
                method="L-BFGS-B",
                options={"maxiter": 300, "ftol": 1e-14, "gtol": 1e-9, "maxls": 40},
            )
            for start in starts
        ]
        fit = min(fits, key=lambda r: r.fun)
        params, iterations, converged = fit.x, int(fit.nit), bool(fit.success)
    ar, ma = _ar(params[:p]), -_ar(params[p:])
    ar_roots, ma_roots, distance = _roots(ar, ma)
    try:
        loss, mean, var, residuals, factors = _profile(y, ar, ma, include_mean)
    except np.linalg.LinAlgError as exc:
        raise PalaeoError("unstable_fit", "Failed to solve the stationary innovations system") from exc
    free = size + 1 + int(include_mean)
    z = residuals - residuals.mean()
    lags = np.arange(1, lag + 1)
    acf = np.array([z[k:] @ z[:-k] for k in lags]) / (z @ z)
    lb = n * (n + 2) * np.sum(acf**2 / (n - lags))
    diagnostics = []
    if not converged:
        diagnostics.append(Diagnostic("optimizer_stopped", "Likelihood optimiser stopped without convergence"))
    if np.any(np.r_[ar_roots, ma_roots] < 1.001):
        diagnostics.append(Diagnostic("near_unit_root", "A fitted root lies within 0.001 of the unit circle"))
    if distance is not None and distance < 0.05:
        diagnostics.append(Diagnostic("redundant_factors",
            "An AR root nearly cancels an MA root. Coefficients may be poorly determined. Check a lower order.",
            {"root_distance": distance}))
    return dict(
        n=n,
        p=p,
        q=q,
        ar=ar,
        ma=ma,
        mean=mean,
        sigma2=var,
        log_likelihood=-loss,
        aic=2 * loss + 2 * free,
        bic=2 * loss + free * math.log(n),
        parameters=free,
        residuals=residuals,
        fitted=y - residuals * np.sqrt(factors),
        prediction_variance=var * factors,
        stationary=True,
        invertible=True,
        ar_root_moduli=ar_roots,
        ma_root_moduli=ma_roots,
        min_root_distance=distance,
        iterations=iterations,
        converged=converged,
        ljung_box=dict(statistic=lb, df=lag - size, lag=lag, p_value=chi2.sf(lb, lag - size)),
    ), diagnostics


@operation(
    domain="stratigraphy",
    summary="Fit stationary ARMA noise by exact Gaussian Kalman likelihood",
    keywords=("autoregressive moving average", "fit stationary ARMA noise", "innovations", "Ljung Box"),
    conventions=("positive MA sign", "unconditional mean", "stationary initial state", "ML innovation variance"),
    variants=("include_mean",),
)
def arma(
    x: object,
    *,
    p: int = 1,
    q: int = 0,
    include_mean: bool = True,
    lag: int | None = None,
    data: object = None,
    t: object = None,
):
    """Fit a stationary invertible ARMA(p,q) to equally spaced observations.

    Innovation residuals account for start-up uncertainty. Mean is the
    process level. Inspect root moduli, convergence and Ljung–Box diagnostics
    before using this noise model. No differencing or imputation is performed.

    >>> import palaeokit as pk
    >>> round(pk.arma([1,2,3,4,5], p=0).sigma2, 5)
    2.0
    """
    positions, y, info = series(x, data, t, "arma")
    even_step(positions, "arma")
    fit, notes = _fit(y, p, q, include_mean, lag)
    return Result(
        "arma",
        {**fit, "positions": positions},
        warnings=info["warnings"],
        diagnostics=[*info["notes"], *notes],
        headline=("ar", "ma", "mean", "sigma2", "aic", "bic"),
    )


@operation(
    domain="stratigraphy",
    summary="Profile an intervention pulse or step under pre-event ARMA noise",
    keywords=("Box Jenkins", "Box Tiao", "intervention pulse", "decay profile",
              "ARMA intervention", "intervention analysis", "pulse or step"),
    conventions=(
        "onset is first exposed zero-based row",
        "fit pre-event noise",
        "closed grid [0,1]",
        "profile innovations RSS",
        "no impact p value",
    ),
    variants=("kind", "include_mean"),
)
def arma_intervention(
    x: object,
    *,
    onset: int,
    kind: Literal["step", "pulse"],
    p: int = 1,
    q: int = 0,
    include_mean: bool = True,
    grid_size: int = 101,
    data: object = None,
    t: object = None,
):
    """Profile a Box–Tiao decay over a single externally dated pulse or step.

    Noise coefficients and mean are fitted before onset. The full series
    and response are filtered identically. The conditional SE ignores model
    selection and noise estimation. A flat profile cannot identify decay.

    >>> import palaeokit as pk
    >>> r = pk.arma_intervention([-1,1,-1,1,-1,1,4,2,1], onset=6, kind="pulse", p=0)
    >>> r.delta
    0.5
    """
    option(kind, ("step", "pulse"), "kind")
    positions, y, info = series(x, data, t, "arma_intervention")
    even_step(positions, "arma_intervention")
    if type(onset) is not int or not 0 < onset < len(y):
        raise PalaeoError("invalid_onset", "onset is the zero-based index of the first affected observation")
    if type(grid_size) is not int or grid_size < 2:
        raise PalaeoError("invalid_grid", "Use at least two delta grid values")
    guard_bytes(64 * len(y) * grid_size, "intervention profile")
    fit, notes = _fit(y[:onset], p, q, include_mean, None)
    guard_work(len(y) * grid_size * (p + q + 1) ** 2, "work_units", "intervention profile")
    if not fit["converged"]:
        raise PalaeoError("unstable_fit", "Pre-intervention noise estimation did not converge")
    delta = np.linspace(0.0, 1.0, grid_size)
    responses = np.zeros((len(y), grid_size))
    for i in range(onset, len(y)):
        responses[i] = delta * responses[i - 1] + float(i == onset or kind == "step")
    filtered, _ = _filter(np.column_stack((y - fit["mean"], responses)), fit["ar"], fit["ma"])
    obs, design = filtered[:, 0], filtered[:, 1:]
    norms = (design**2).sum(axis=0)
    coefficients = (obs @ design) / norms
    errors = np.sqrt(fit["sigma2"] / norms)
    rss = ((obs[:, None] - design * coefficients) ** 2).sum(axis=0)
    index = int(np.argmin(rss))
    # Twice the profile log-likelihood difference with pre-fit variance.
    profile = (rss - rss[index]) / fit["sigma2"]
    flat = bool(profile.max() < 1.0)
    if flat:
        notes.append(Diagnostic("flat_profile", "All candidate decays are within one likelihood deviance unit"))
    transfer = responses[:, index] * coefficients[index]
    noise = {name: fit[name] for name in ("ar", "ma", "mean", "sigma2", "aic", "n", "stationary", "invertible")}
    return Result(
        "arma_intervention",
        dict(
            onset=onset,
            kind=kind,
            noise=noise,
            delta=delta[index],
            magnitude=coefficients[index],
            conditional_se=errors[index],
            flat_profile=flat,
            transfer=transfer,
            adjusted=y - transfer,
            residuals=obs - design[:, index] * coefficients[index],
            profile=Table(
                {"delta": delta, "magnitude": coefficients, "conditional_se": errors, "rss": rss, "deviance": profile}
            ),
        ),
        warnings=info["warnings"],
        diagnostics=[*info["notes"], *notes],
        headline=("magnitude", "delta", "flat_profile"),
    )
