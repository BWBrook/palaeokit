"""Regression, generalized linear models, nonlinear curves, finite mixtures and survival."""

import math
import warnings
from typing import Literal

import numpy as np
from scipy import optimize, special, stats

from ._data import group_labels
from ._errors import PalaeoError, guard_bytes, option
from ._factorial import fit_lm
from ._permute import check_permutations
from ._registry import operation, used_seed
from ._result import Result, Table
from ._sample_tests import matrix, sample, varying
from ._univariate import _confidence


def _design(x, y, degree=1):
    a = matrix(x)
    if type(degree) is not int or degree not in range(1, 6):
        raise PalaeoError("invalid_option", "Polynomial degree must be an integer from 1 to 5")
    if degree > 1:
        if a.shape[1] != 1:
            raise PalaeoError("invalid_design", "A polynomial design takes one explanatory variable")
        a = np.vander(a.ravel(), degree + 1, increasing=True)[:, 1:]
    if len(y) != len(a):
        raise PalaeoError("length_mismatch", "Response and predictor lengths must match")
    design = np.column_stack([np.ones(len(a)), a])
    if len(a) <= design.shape[1]:
        raise PalaeoError("insufficient_degrees", "The model must leave positive residual degrees of freedom")
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise PalaeoError("rank_deficient", "Predictors are linearly dependent")
    return design


def _rao(lam, p, q, error_df):
    t = math.sqrt((p * p * q * q - 4) / (p * p + q * q - 5)) if p * p + q * q > 5 and p * p * q * q > 4 else 1.
    df1 = p * q
    df2 = t * (error_df - (q - p + 1) / 2) - (df1 - 2) / 2
    if df2 <= 0:
        raise PalaeoError("insufficient_degrees", "There are insufficient residual degrees of freedom for Rao's F")
    root = lam**(1 / t)
    f = (1 - root) / root * df2 / df1 if root else math.inf
    return {"lambda": lam, "F": f, "df": [df1, df2], "p_value": stats.f.sf(f, df1, df2)}


@operation(domain="univariate", summary="Multiple, multivariate and polynomial ordinary least squares with Wilks' lambda",
           conventions=("Use an intercept and raw polynomial powers. Multivariate Gaussian AIC includes the fitted covariance parameters.",),
           keywords=("regression", "multivariate regression", "polynomial", "AIC", "Rao F"), plot="univariate:fitted")
def linear_model(x, y, *, degree: int = 1):
    """Fit a model with intercept and one or more responses by least squares.

    For a single predictor degree selects raw polynomial powers. The omnibus test compares all slopes
    to zero. AIC includes the Gaussian residual covariance parameters.

    >>> import palaeokit as pk
    >>> pk.linear_model([0,1,2,3],[1,3,4,8]).df_residual
    2
    """
    y = matrix(y, "y")
    design = _design(x, y, degree)
    n, k = design.shape
    p = y.shape[1]
    b, e = fit_lm(design, y)
    E = e.T @ e
    total = (y - y.mean(0)).T @ (y - y.mean(0))
    if np.linalg.matrix_rank(total) != p:
        raise PalaeoError("rank_deficient", "The response covariance is singular")
    adjusted_tol = np.finfo(float).eps * max(design.shape) * np.linalg.norm(y - y.mean(0), ord=2)
    ld = float(np.linalg.slogdet(E)[1]) if np.linalg.matrix_rank(e, tol=adjusted_tol) == p else -math.inf
    lam = min(1., math.exp(ld - np.linalg.slogdet(total)[1]))
    wilks = _rao(lam, k - 1, p, n - k)
    ll = -.5 * n * (p * (math.log(2 * math.pi) + 1) + ld - p * math.log(n))
    count = k * p + p * (p + 1) / 2
    return Result("linear_model", {"coefficients": b.ravel() if p == 1 else b, "residuals": e.squeeze(axis=1) if p == 1 else e,
                  "fitted": (y - e).ravel() if p == 1 else y - e, "observed": y.ravel() if p == 1 else y,
                  "wilks": wilks, "aic": 2 * count - 2 * ll, "log_likelihood": ll, "df_residual": n - k,
                  "r_squared": 1 - E.diagonal() / total.diagonal(), "degree": degree, "n": n}, headline=("coefficients", "wilks", "aic"))


@operation(domain="univariate", summary="Prais–Winsten feasible GLS regression with stationary AR(1) residuals",
           conventions=("Prais-Winsten weights the first observation by sqrt(1-rho^2) and iterates rho using raw residuals.",),
           keywords=("serial correlation", "autocorrelated regression", "Prais Winsten", "time series"), plot="univariate:fitted")
def ar1_regression(x, y, *, rho=None, max_iter: int = 200, tolerance: float = 1e-8):
    """Fit a regression to ordered, equally spaced data with first-order autocorrelated residuals.

    Supply a known rho or iteratively estimate it from residuals. Retain the initial observation
    with the stationary Prais–Winsten weight sqrt(1-rho²).

    >>> import palaeokit as pk
    >>> pk.ar1_regression([0,1,2,3],[1,3,4,8],rho=0.0).rho
    0.0
    """
    y = sample(y, 3)
    design = _design(x, y)
    if type(max_iter) is not int or max_iter < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise PalaeoError("invalid_option", "A positive tolerance and iteration limit are required")
    if rho is not None and (not np.isfinite(rho) or abs(rho) >= 1):
        raise PalaeoError("nonstationary", "A stationary AR(1) coefficient must have absolute value below one")
    v = 0. if rho is None else float(rho)
    for iteration in range(1, max_iter + 1):
        root = math.sqrt(1 - v * v)
        D = np.vstack([root * design[0], design[1:] - v * design[:-1]])
        z = np.r_[root * y[0], y[1:] - v * y[:-1]]
        beta, white = fit_lm(D, z)
        residual = y - design @ beta
        if rho is not None:
            break
        denom = residual[:-1] @ residual[:-1]
        if denom <= np.finfo(float).eps**2 * (y @ y):
            raise PalaeoError("degenerate_fit", "AR(1) cannot be estimated from a perfect fit")
        next_v = float(residual[1:] @ residual[:-1] / denom)
        if abs(next_v) >= 1:
            raise PalaeoError("nonstationary", "Residual iteration estimated a nonstationary coefficient")
        if abs(next_v - v) <= tolerance:
            break
        v = next_v
    else:
        raise PalaeoError("nonconvergence", "Prais–Winsten iterations did not converge")
    n, k = design.shape
    se = np.sqrt(np.diag(np.linalg.inv(D.T @ D)) * (white @ white) / (n - k))
    return Result("ar1_regression", {"coefficients": beta, "standard_errors": se, "rho": v, "iterations": iteration,
                  "fitted": design @ beta, "residuals": residual, "whitened_residuals": white, "observed": y, "n": n},
                  headline=("coefficients", "rho"))


_LINKS = {"normal": ("identity", "log", "reciprocal"), "gamma": ("reciprocal", "log", "identity"),
          "binomial": ("logit", "log", "identity"), "poisson": ("log", "identity", "sqrt")}


def _mean_link(eta, link):
    if link == "identity":
        return eta, np.ones_like(eta)
    if link == "log":
        mu = np.exp(eta)
        return mu, mu
    if link == "reciprocal":
        return 1 / eta, -1 / eta**2
    if link == "sqrt":
        return eta**2, 2 * eta
    mu = special.expit(eta)
    return mu, mu * (1 - mu)


def _deviance(y, m, w, family):
    if family == "normal":
        return np.sum((y - m)**2)
    if family == "gamma":
        return 2 * np.sum((y - m) / m - np.log(y / m))
    if family == "poisson":
        return 2 * np.sum(special.xlogy(y, y / m) - (y - m))
    return 2 * np.sum(w * (special.xlogy(y, y / m) + special.xlogy(1 - y, (1 - y) / (1 - m))))


def _valid_mean(m, family):
    return (np.isfinite(m).all() and (family == "normal" or np.all(m > 0))
            and (family != "binomial" or np.all(m < 1)))


def _irls_terms(eta, link, family, trials):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mean, derivative = _mean_link(eta, link)
        variance = {"normal": np.ones_like, "gamma": np.square, "poisson": lambda m: m,
                    "binomial": lambda m: m * (1 - m)}[family](mean)
        weights = np.sqrt(trials) * np.abs(derivative) / np.sqrt(variance)
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise PalaeoError("degenerate_fit", "IRLS requires positive finite weights at the fitted means")
    return mean, derivative, weights


def _separated(D, y, family):
    # Positive counts and interior proportions fix the recession direction to zero at those rows.
    boundary = (y == 0) | ((family == "binomial") & (y == 1))
    if not boundary.any():
        return False
    edges = (2 * y[boundary, None] - 1) * D[boundary]
    interior = D[~boundary]
    test = optimize.linprog(-edges.sum(axis=0), A_ub=-edges, b_ub=np.zeros(len(edges)),
                            A_eq=interior if len(interior) else None, b_eq=np.zeros(len(interior)) if len(interior) else None,
                            bounds=[(-1, 1)] * D.shape[1], method="highs")
    return bool(test.success and test.fun < -1e-8)


@operation(domain="univariate", summary="Design-matrix IRLS generalized linear models with likelihood, deviance, AIC and G-test",
           conventions=("Fit an intercept by IRLS. The omnibus test uses an intercept-only null: Gaussian scaled deviance and F, likelihood-ratio G otherwise. Gamma AIC profiles shape by maximum likelihood.",),
           keywords=("binomial logistic regression", "Poisson regression", "Gamma GLM", "normal GLM", "IRLS"),
           variants=("family", "link"), plot="univariate:fitted",
           unreachable=tuple({"family": f, "link": link} for f, valid in _LINKS.items()
                             for link in ("identity", "log", "reciprocal", "logit", "sqrt") if link not in valid))
def glm(x, y, *, family: Literal["normal", "gamma", "binomial", "poisson"] = "normal",
        link: Literal["identity", "log", "reciprocal", "logit", "sqrt"] | None = None, trials=None,
        response: Literal["proportion", "counts"] = "proportion", max_iter: int = 100, tolerance: float = 1e-9):
    """Fit a GLM with an intercept and one or more predictors by iteratively reweighted least squares.

    Binomial responses are binary or proportions with integer trials; response="counts" takes successes and trials.
    Each coefficient has a standard error, Wald statistic and two-sided p-value. Normal and Gamma
    use residual-df t tests, binomial and Poisson use z tests. The Gaussian omnibus statistic
    is F, with the deviance gain scaled by residual dispersion and model degrees of freedom.

    >>> import palaeokit as pk
    >>> pk.glm([0,1,2,3],[1,3,4,8]).link
    'identity'
    """
    option(family, tuple(_LINKS), "family")
    link = _LINKS[family][0] if link is None else option(link, _LINKS[family], "link")
    y = sample(y)
    predictors = matrix(x)
    predictor_centre = predictors.mean(axis=0)
    centred = predictors - predictor_centre
    units = np.max(np.abs(centred), axis=0)
    units[units == 0] = 1.
    D = _design(centred / units, y)
    n, k = D.shape
    if type(max_iter) is not int or max_iter < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise PalaeoError("invalid_option", "A positive tolerance and iteration limit are required")
    w = np.ones(n) if trials is None else sample(trials, 1)
    if len(w) != n or np.any(w != np.floor(w)) or np.any(w < 1) or (trials is not None and family != "binomial"):
        raise PalaeoError("invalid_trials", "Binomial trials must be one positive integer per observation")
    if family == "gamma" and np.any(y <= 0):
        raise PalaeoError("nonpositive_values", "Gamma responses must be positive")
    if family == "poisson" and (np.any(y < 0) or np.any(y != np.floor(y))):
        raise PalaeoError("invalid_counts", "Poisson responses must be nonnegative integers")
    option(response, ("proportion", "counts"), "response")
    if response == "counts":
        if family != "binomial" or trials is None or np.any(y != np.floor(y)) or np.any(y < 0) or np.any(y > w):
            raise PalaeoError("invalid_counts", "Count responses require binomial successes and one trials count per row")
        y = y / w
    if family == "binomial":
        if np.any(y < 0) or np.any(y > 1) or not np.allclose(w * y, np.rint(w * y), atol=1e-10, rtol=0):
            raise PalaeoError("invalid_counts", "Binomial proportions times trials must give integer successes")
    if family == "binomial" or (family == "poisson" and link == "log"):
        if _separated(D, y, family):
            raise PalaeoError("separation", "Separation precludes a finite maximum-likelihood estimate")
    centre = np.average(y, weights=w)
    if (not _valid_mean(centre, family) or (link in ("log", "sqrt") and centre <= 0)
            or (link == "reciprocal" and centre == 0)):
        raise PalaeoError("invalid_link_domain", "The intercept-only mean is outside the fitted family and link domain")
    init = {"identity": lambda z: z, "log": np.log, "sqrt": np.sqrt, "logit": special.logit, "reciprocal": lambda z: 1 / z}
    beta = np.r_[init[link](centre), np.zeros(k - 1)]
    old = _deviance(y, np.full(n, centre), w, family)
    null = float(old)
    for iteration in range(1, max_iter + 1):
        eta = D @ beta
        m, dm, weights = _irls_terms(eta, link, family, w)
        with np.errstate(over="ignore", invalid="ignore"):
            working = weights * (eta + (y - m) / dm)
        if not np.isfinite(working).all():
            raise PalaeoError("degenerate_fit", "The IRLS working response is outside the finite numerical range")
        new, _ = fit_lm(weights[:, None] * D, working)
        for _ in range(50):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                new_eta = D @ new
                m, _ = _mean_link(new_eta, link)
                valid = _valid_mean(m, family) and (link != "sqrt" or np.all(new_eta > 0))
                dev = _deviance(y, m, w, family) if valid else math.inf
            if dev <= old + 1e-12 * (1 + abs(old)):
                break
            new = (new + beta) / 2
        else:
            raise PalaeoError("nonconvergence", "No admissible IRLS step decreased deviance")
        change = np.max(np.abs(new_eta - eta) / (1 + np.abs(eta)))
        beta, old = new, dev
        if change < tolerance:
            break
    else:
        raise PalaeoError("nonconvergence", "IRLS did not converge within the iteration limit")
    if family == "binomial" and np.allclose(m, y, rtol=32*np.finfo(float).eps, atol=0):
        old = 0.
    old = max(0., old)
    if family == "normal":
        scale = old / n
        ll = -.5 * n * (1 + math.log(2 * math.pi * scale)) if scale > 0 else math.inf
        null_ll = -.5 * n * (1 + math.log(2 * math.pi * null / n)) if null > 0 else math.inf
        dispersion = old / (n - k)
    elif family == "gamma":
        def gam_ll(mu):
            delta = float(np.mean(y / mu - 1 - np.log(y / mu)))
            if delta <= 1e-15:
                return math.inf
            shape = optimize.brentq(lambda h: math.log(h) - special.digamma(h) - delta, 1e-8, max(1e4, 2 / delta))
            return float(np.sum(stats.gamma.logpdf(y, shape, scale=mu / shape)))
        ll, null_ll = gam_ll(m), gam_ll(centre)
        dispersion = np.sum(((y - m) / m)**2) / (n - k)
    elif family == "poisson":
        ll, null_ll = np.sum(stats.poisson.logpmf(y, m)), np.sum(stats.poisson.logpmf(y, centre))
        dispersion = 1.
    else:
        counts = np.rint(w * y)
        ll, null_ll = np.sum(stats.binom.logpmf(counts, w, m)), np.sum(stats.binom.logpmf(counts, w, centre))
        dispersion = 1.
    _, _, weights = _irls_terms(D @ beta, link, family, w)
    weighted_design = D * weights[:, None]
    _, R = np.linalg.qr(weighted_design)
    transform = np.diag(1 / np.r_[1., units])
    transform[0, 1:] = -predictor_centre / units
    beta = transform @ beta
    # The covariance in the original coordinates is dispersion * (J R⁻¹)(J R⁻¹)ᵀ.
    try:
        factor = np.linalg.solve(R.T, transform.T).T
    except np.linalg.LinAlgError as exc:
        raise PalaeoError("degenerate_fit", "The final IRLS information matrix is singular") from exc
    se = np.sqrt(dispersion) * np.linalg.norm(factor, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wald = beta / se
    estimated_dispersion = family in ("normal", "gamma")
    coefficient_p = 2 * (stats.t.sf(np.abs(wald), n - k) if estimated_dispersion else stats.norm.sf(np.abs(wald)))
    if family == "normal":
        gain = max(0., null - old)
        g = gain / dispersion if dispersion else (math.inf if gain else math.nan)
        test = g / (k - 1)
        omnibus_p = stats.f.sf(test, k - 1, n - k)
    else:
        g = 2 * (ll - null_ll) if np.isfinite(null_ll) else math.nan
        test = g
        omnibus_p = stats.chi2.sf(test, k - 1)
    return Result("glm", {"family": family, "link": link, "coefficients": beta, "fitted": m, "observed": y, "residuals": y - m,
                  "standard_errors": se, "wald_statistic": wald, "coefficient_p_values": coefficient_p,
                  "wald_distribution": "t" if estimated_dispersion else "z",
                  "deviance": old, "null_deviance": null, "dispersion": dispersion, "log_likelihood": ll,
                  "aic": 2 * (k + int(estimated_dispersion)) - 2 * ll, "G": g, "p_value": omnibus_p,
                  "test_statistic": test, "test_distribution": "F" if family == "normal" else "chi_square",
                  "df_residual": n - k, "n": n, "iterations": iteration}, headline=("coefficients", "deviance", "aic"))


def _curve_setup(kind, x, y):
    lo, hi = y.min(), y.max()
    width = max(float(np.ptp(x)), 1e-8)
    mid = np.median(x)
    formula = {
        "linear": (lambda x, a, b:a * x + b, ["a", "b"], [0., 0.]),
        "quadratic": (lambda x, a, b, c:a * x * x + b * x + c, ["a", "b", "c"], [0., 0., 0.]),
        "power": (lambda x, a, b, c:a * x**b + c, ["a", "b", "c"], [1., 1., lo]),
        "exponential": (lambda x, a, b, c:a * np.exp(b * x) + c, ["a", "b", "c"], [max(hi - lo, 1e-4), 1 / width, lo]),
        "von_bertalanffy": (lambda x, a, b, c:a * (1 - b * np.exp(-c * x)), ["a", "b", "c"], [hi, 1., 1 / width]),
        "michaelis_menten": (lambda x, a, b:a * x / (b + x), ["a", "b"], [hi, max(abs(mid), 1e-4)]),
        "logistic": (lambda x, a, b, c:a * special.expit(c * x - np.log(b)), ["a", "b", "c"], [hi * 1.05, 1., 1 / width]),
        "gompertz": (lambda x, a, b, c:a * np.exp(b * np.exp(c * x)), ["a", "b", "c"], [hi * 1.05, -1., -1 / width]),
        "gaussian": (lambda x, a, b, c:a * np.exp(-.5 * ((x - b) / c)**2), ["a", "b", "c"], [hi, x[y.argmax()], width / 3]),
        "hill": (lambda x, a, b, c, d:d + (a - d) / (1 + (x / b)**c), ["a", "b", "c", "d"], [lo, max(mid, 1e-4), 1., hi]),
    }
    func, names, start = formula[kind]
    if kind in ("linear", "quadratic") and len(np.unique(x)) >= len(names):
        start = np.polyfit(x, y, len(names) - 1)
    lower, upper = np.full(len(start), -np.inf), np.full(len(start), np.inf)
    if kind in ("power", "hill") and np.any(x <= 0):
        raise PalaeoError("nonpositive_values", f"{kind} requires positive predictor values")
    if kind in ("logistic", "hill", "michaelis_menten"):
        lower[1] = 1e-12
    if kind in ("gaussian", "hill", "von_bertalanffy"):
        lower[2] = 1e-12
    return func, names, start, (lower, upper)


@operation(domain="univariate", summary="Fit ten growth and ecological response curves with AIC and optional case bootstrap intervals",
           conventions=("Fit the named PAST growth curve by least squares. Bootstrap predictor-response pairs together and report successful fits.",),
           keywords=("von Bertalanffy", "Michaelis Menten", "Gompertz", "Gaussian", "logistic", "Hill 4PL"),
           variants=("model",), plot="univariate:curve")
def nonlinear_fit(x, y, *, model: Literal["linear", "quadratic", "power", "exponential", "von_bertalanffy", "michaelis_menten",
                  "logistic", "gompertz", "gaussian", "hill"] = "linear", start=None, n_boot: int = 0,
                  confidence: float = 0.95, seed: int | None = None):
    """Fit a named parametric curve by nonlinear least squares, optionally resampling paired observations.

    Linear and quadratic coefficients follow descending powers. Power and exponential use
    a*x**b+c and a*exp(b*x)+c. Von Bertalanffy and Michaelis–Menten use a*(1-b*exp(-c*x))
    and a*x/(b+x). Logistic and Gompertz use a/(1+b*exp(-c*x)) and a*exp(b*exp(c*x)).
    Gaussian uses a*exp(-0.5*((x-b)/c)**2) and Hill uses d+(a-d)/(1+(x/b)**c).

    The coefficient table names formula parameters in order. A supplied start is useful for weakly
    identified nonlinear curves. Gaussian observation likelihood includes the estimated residual variance.

    >>> import palaeokit as pk
    >>> pk.nonlinear_fit([1,2,3,4],[2,4,7,8]).coefficients.index
    ('a', 'b')
    """
    option(model, ("linear", "quadratic", "power", "exponential", "von_bertalanffy", "michaelis_menten", "logistic",
                  "gompertz", "gaussian", "hill"), "model")
    x, y = sample(x, 3), sample(y, 3)
    if len(x) != len(y):
        raise PalaeoError("length_mismatch", "The predictor and response lengths must match")
    varying(x)
    f, names, p0, bounds = _curve_setup(model, x, y)
    p0 = np.asarray(p0 if start is None else sample(start, 1))
    if len(p0) != len(names) or len(x) <= len(p0) or len(np.unique(x)) < len(p0):
        raise PalaeoError("insufficient_degrees", "The chosen curve needs sufficient distinct predictors and one start per parameter")
    if np.any(p0 < bounds[0]) or np.any(p0 > bounds[1]):
        raise PalaeoError("invalid_start", "Initial parameters violate the curve bounds")
    def fit(xx, yy, initial):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", optimize.OptimizeWarning)
            return optimize.curve_fit(f, xx, yy, p0=initial, bounds=bounds, maxfev=10000)[0]
    try:
        b = fit(x, y, p0)
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        raise PalaeoError("nonconvergence", "Curve optimization failed; inspect the model and starting values") from exc
    fitted = f(x, *b)
    rss = np.sum((y - fitted)**2)
    n = len(x)
    aic = n * (math.log(2 * math.pi * rss / n) + 1) + 2 * (len(b) + 1) if rss > 0 else -math.inf
    coeffs = {"estimate": b}
    ok = 0
    if n_boot:
        count = check_permutations(n_boot)
        alpha = 1 - _confidence(confidence)
        guard_bytes(16 * count * len(b), "bootstrap curve parameters")
        rng = np.random.default_rng(used_seed(seed))
        values = []
        for _ in range(count):
            ids = rng.integers(0, n, n)
            if len(set(x[ids])) < len(b):
                continue
            try:
                values.append(fit(x[ids], y[ids], b))
            except (RuntimeError, ValueError, FloatingPointError):
                continue
        ok = len(values)
        if ok < 2:
            raise PalaeoError("no_bootstrap_fits", "Fewer than two bootstrap fits converged")
        coeffs["lower"], coeffs["upper"] = np.quantile(values, [alpha / 2, 1 - alpha / 2], axis=0)
    return Result("nonlinear_fit", {"model": model, "coefficients": Table(coeffs, index=names, index_name="parameter"),
                  "fitted": fitted, "observed": y, "x": x, "residuals": y - fitted, "aic": aic, "rss": rss, "n": n, "n_boot_used": ok},
                  headline=("coefficients", "aic"))


@operation(domain="univariate", summary="One-dimensional finite mixture models by EM, with posterior assignments and AICc",
           conventions=("Fit the normalized mixture likelihood by EM with ordered component means. Gaussian and lognormal components have an explicit scale floor.",),
           keywords=("Gaussian mixture", "lognormal mixture", "exponential mixture", "Poisson mixture", "EM"), variants=("family",),
           plot="univariate:mixture")
def mixture(x, *, components: int = 2, family: Literal["normal", "lognormal", "exponential", "poisson"] = "normal",
            min_scale=None, max_iter: int = 1000, tolerance: float = 1e-8):
    """Estimate ordered mixture components with distinct starting means and posterior probabilities.

    For normal and lognormal fits, min_scale bounds the otherwise unbounded likelihood as
    a component SD approaches zero. The default is max(1e-4 times the pooled SD, 1e-12),
    on the log scale for lognormal data. EM prefers converged starts clear of the floor.
    A singular_component warning identifies components on the floor, with fewer than three
    effective observations, or with SD below 5% of the pooled SD. In these fits log_likelihood,
    aic and aicc are not comparable across components. On the floor they depend directly on
    min_scale. Lognormal likelihoods include the Jacobian. Poisson inputs must be integer counts.

    >>> import palaeokit as pk
    >>> pk.mixture([1,2,4,5],components=1).means.tolist()
    [3.0]
    """
    option(family, ("normal", "lognormal", "exponential", "poisson"), "family")
    a = sample(x)
    n = len(a)
    k = components
    if type(k) is not int or not 1 <= k <= len(np.unique(a)):
        raise PalaeoError("invalid_components", "Components must lie between one and the number of distinct observations")
    if family == "lognormal" and np.any(a <= 0) or family in ("poisson", "exponential") and np.any(a < 0):
        raise PalaeoError("invalid_domain", "Observations lie outside the selected mixture support")
    if family == "poisson" and np.any(a != np.floor(a)):
        raise PalaeoError("invalid_counts", "Poisson observations must be integer counts")
    v = np.log(a) if family == "lognormal" else a
    gaussian = family in ("normal", "lognormal")
    if (gaussian and not np.ptp(v)) or (family == "exponential" and not v.sum()):
        raise PalaeoError("zero_variance", "The continuous component scale cannot be estimated")
    pooled_sd = v.std()
    sd_floor = (max(pooled_sd * 1e-4, 1e-12) if min_scale is None else float(min_scale)) if gaussian else 0.
    if not np.isfinite(sd_floor) or (gaussian and sd_floor <= 0) or type(max_iter) is not int or max_iter < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise PalaeoError("invalid_option", "Invalid scale floor, convergence tolerance or iteration bound")
    guard_bytes(8 * 8 * n * k, "mixture posterior matrix")
    jacobian = -v.sum() if family == "lognormal" else 0.
    floor_limit = sd_floor * (1 + 1e-9)
    best = None
    best_key = (False, -math.inf)
    unique = np.unique(v)
    starts = [np.array([np.mean(v)])] if k == 1 else [unique[np.linspace(0, len(unique) - 1, k).round().astype(int)]]
    if 1 < k < len(unique):
        rng = np.random.default_rng(0)
        starts.extend(rng.choice(unique, size=k, replace=False) for _ in range(5))
    for mu in starts:
        if family == "poisson":
            mu = np.maximum(mu, .5)
        elif family == "exponential":
            mu = np.where(mu > 0, mu, v[v > 0].min())
        sd = np.full(k, max(pooled_sd / math.sqrt(k), sd_floor))
        weight = np.full(k, 1 / k)
        old = -math.inf
        for iteration in range(1, max_iter + 1):
            if gaussian:
                density = -.5 * ((v[:, None] - mu) / sd)**2 - np.log(sd) - .5 * math.log(2 * math.pi)
            elif family == "poisson":
                density = special.xlogy(v[:, None], mu) - mu - special.gammaln(v[:, None] + 1)
            else:
                if np.any(mu <= 0):
                    break
                density = -v[:, None] / mu - np.log(mu)
            joint = density + np.log(weight)
            total = special.logsumexp(joint, axis=1)
            ll = float(total.sum() + jacobian)
            if not np.isfinite(ll):
                break
            prob = np.exp(joint - total[:, None])
            mass = prob.sum(0)
            if np.any(mass < 1e-10):
                break
            if abs(ll - old) <= tolerance * (1 + abs(ll)):
                key = (not gaussian or np.all(sd > floor_limit), ll)
                if key > best_key:
                    best_key = key
                    best = ll, weight.copy(), mu.copy(), sd.copy(), prob.copy(), iteration
                break
            old = ll
            weight = mass / n
            mu = (v @ prob) / mass
            if gaussian:
                sd = np.maximum(np.sqrt(((v[:, None] - mu)**2 * prob).sum(0) / mass), sd_floor)
    if best is None:
        raise PalaeoError("nonconvergence", "No mixture start met the likelihood convergence criterion")
    ll, w, mu, sd, post, iteration = best
    means = np.exp(mu + sd**2 / 2) if family == "lognormal" else mu
    order = np.argsort(means)
    npar = (3 if gaussian else 2) * k - 1
    aic = 2 * npar - 2 * ll
    cautions = []
    if gaussian:
        scales, weights = sd[order], w[order]
        effective = n * weights
        on_floor = scales <= floor_limit
        affected = np.flatnonzero(on_floor | (effective < 3) | (scales < .05 * pooled_sd))
        if affected.size:
            message = (f"Near-singular components at zero-based indices {affected.tolist()}. "
                       "log_likelihood, aic and aicc are not comparable across components.")
            if on_floor.any():
                message += f" At the scale floor (indices {np.flatnonzero(on_floor).tolist()}) these values depend directly on min_scale."
            cautions.append({"code": "singular_component", "message": message,
                             "details": {"component_indices": affected.tolist(), "weights": weights[affected].tolist(),
                                         "effective_counts": effective[affected].tolist(), "scales": scales[affected].tolist(),
                                         "min_scale": sd_floor, "floor_components": np.flatnonzero(on_floor).tolist()}})
    return Result("mixture", {"family": family, "means": means[order], "weights": w[order], "locations": mu[order],
                  "scales": sd[order] if gaussian else None, "posterior": post[:, order], "assignment": post[:, order].argmax(1),
                  "log_likelihood": ll, "aic": aic, "aicc": aic + 2 * npar * (npar + 1) / (n - npar - 1) if n > npar + 1 else None,
                  "min_scale": sd_floor if gaussian else None, "iterations": iteration, "values": a, "n": n},
                  warnings=cautions, headline=("means", "weights", "aicc"))


@operation(domain="univariate", summary="Kaplan–Meier survival curves and weighted log-rank tests under right censoring",
           conventions=("Events precede censoring in tied risk sets. The three tests weight by one, risk-set size or its square root.",),
           keywords=("survivorship", "Kaplan Meier", "logrank", "Breslow Wilcoxon", "Tarone Ware"), variants=("method",),
           plot="univariate:survival")
def survival(time, event, groups=None, *, method: Literal["logrank", "breslow", "tarone_ware"] = "logrank",
             confidence: float = 0.95):
    """Estimate survival by group and compare event hazards with pooled risk-set weights.

    Right-censored observations contribute to the risk set at their censoring time. Confidence
    limits use Greenwood variance on the complementary log-log scale.

    >>> import palaeokit as pk
    >>> pk.survival([1,2,3],[1,0,1]).curves["survival"].tolist()
    [0.6666666666666667, 0.6666666666666667, 0.0]
    """
    option(method, ("logrank", "breslow", "tarone_ware"), "method")
    time = sample(time, 1)
    event = np.asarray(event)
    if event.shape != time.shape or not np.isin(event, [0, 1]).all() or np.any(time < 0):
        raise PalaeoError("invalid_survival", "Supply nonnegative times and one event indicator (0/1) per subject")
    labels = ["all"] * len(time) if groups is None else group_labels(groups, n=len(time))
    levels, codes = np.unique(labels, return_inverse=True)
    k = len(levels)
    guard_bytes(24 * k * k, "survival group covariance")
    critical = stats.norm.ppf((1 + _confidence(confidence)) / 2)
    score, cov = np.zeros(k), np.zeros((k, k))
    curves = []
    km, green = np.ones(k), np.zeros(k)
    risk = np.bincount(codes, minlength=k)
    order = np.argsort(time, kind="stable")
    i = 0
    while i < len(order):
        j = i + 1
        t = time[order[i]]
        while j < len(order) and time[order[j]] == t:
            j += 1
        idx = order[i:j]
        deaths = np.bincount(codes[idx], weights=event[idx], minlength=k)
        left = np.bincount(codes[idx], minlength=k)
        nrisk, nevent = risk.sum(), deaths.sum()
        w = {"logrank": 1., "breslow": nrisk, "tarone_ware": math.sqrt(nrisk)}[method]
        fractions = risk / nrisk
        score += w * (deaths - nevent * fractions)
        if nrisk > 1:
            cov += (w * w * nevent * (nrisk - nevent) / (nrisk - 1)) * (np.diag(fractions) - np.outer(fractions, fractions))
        for g in np.flatnonzero(left):
            d, r = deaths[g], risk[g]
            km[g] *= 1 - d / r
            if 0 < d < r:
                green[g] += d / (r * (r - d))
            if 0 < km[g] < 1:
                scale = critical * math.sqrt(green[g]) / abs(math.log(km[g]))
                low, high = np.exp(-np.exp(math.log(-math.log(km[g])) + np.array([scale, -scale])))
            else:
                low = high = km[g]
            curves.append((levels[g], t, int(r), int(d), left[g] - int(d), km[g], low, high))
        risk -= left
        i = j
    table = Table(dict(zip("group time risk events censored survival lower upper".split(), zip(*curves))), index_name="observation")
    s = p = None
    if k > 1:
        if np.linalg.matrix_rank(cov) < k - 1:
            raise PalaeoError("singular_risk_sets", "Group contrasts lack common event risk sets")
        s = score[:-1] @ np.linalg.solve(cov[:-1, :-1], score[:-1])
        p = stats.chi2.sf(s, k - 1)
    return Result("survival", {"curves": table, "statistic": s, "p_value": p, "df": k - 1, "method": method, "n": len(time),
                  "groups": levels.tolist()}, headline=("curves", "statistic", "p_value"))
