"""Run structure, discrete transitions and smoothing along a measured series."""

import math
from fractions import Fraction
from itertools import combinations
from typing import Literal

import numpy as np

from ._data import square_guard, vector
from ._errors import PalaeoError, guard_bytes, option
from ._permute import check_permutations
from ._registry import operation, used_seed
from ._result import Result, Table
from ._timeseries import even_step, series


def _runs(bits):
    return 1 + int(np.count_nonzero(bits[1:] != bits[:-1]))


def _arrangement_count(counts, cap):
    """Multinomial coefficient, stopped as soon as enumeration exceeds its budget."""
    total, space = 0, 1
    for count in counts:
        if not count:
            continue
        if total and total + count > cap // space:
            return cap + 1
        space *= math.comb(total + count, count)
        if space > cap:
            return cap + 1
        total += count
    return space


def _multiset_orders(values):
    """Distinct orderings in lexicographic order, reusing the array between yields."""
    a = np.sort(values)
    while True:
        yield a
        increases = np.flatnonzero(a[1:] > a[:-1])
        if not len(increases):
            return
        i = increases[-1]
        j = i + 1 + np.flatnonzero(a[i + 1:] > a[i])[-1]
        a[i], a[j] = a[j], a[i]
        a[i + 1:] = a[:i:-1]


@operation(
    conventions=("Binary nulls condition on category counts. Up/down permutations reorder the original multiset and treat ties as non-increasing.",),
    domain="stratigraphy",
    summary="Runs above zero, about the mean or up and down, with a permutation test",
    keywords=("runs", "serial randomness", "runs up and down", "clustered sequence"),
    variants=("mode",),
)
def runs_test(
    x, *, mode: Literal["zero", "mean", "up_down"] = "zero", permutations: int = 999, seed: int | None = None
):
    """Test clustering or alternation. For up/down the permutation null reorders the original values.

    In up/down mode ties count as non-increasing. The permutation tail uses the exact mean for
    the observed multiset. With ties, its normal approximation is available only when enumeration
    supplies a positive null variance. The binary moments separately condition on the sign totals.

    >>> import palaeokit as pk
    >>> pk.runs_test([0,0,1,1]).runs
    2
    """
    from scipy.stats import norm

    option(mode, ("zero", "mean", "up_down"), "mode")
    y = vector(x)
    if len(y) < 3:
        raise PalaeoError("insufficient_samples", "A runs test requires at least three values")
    up_down = mode == "up_down"
    bits = y[1:] > y[:-1] if up_down else y > (y.mean() if mode == "mean" else 0)
    positive = int(bits.sum())
    n = len(bits)
    negative = n - positive
    if not up_down and (not positive or not negative):
        raise PalaeoError("one_category", "Conditional binary runs require both categories")
    observed = _runs(bits)
    binary_mean = Fraction(n + 2 * positive * negative, n)
    binary_var = Fraction(2 * positive * negative * (2 * positive * negative - n), n * n * (n - 1))
    center, variance = binary_mean, binary_var
    requested = check_permutations(permutations)
    cap = min(10000, requested + 1)
    if up_down:
        length = len(y)
        counts = np.unique(y, return_counts=True)[1].tolist()
        # Among the six orders of any three labelled observations, four change sign
        # unless all three values tie. Equal steps belong to the non-increasing class.
        tied_triples = sum(math.comb(c, 3) for c in counts)
        center = 1 + Fraction(2 * (length - 2), 3) * (1 - Fraction(tied_triples, math.comb(length, 3)))
        variance = None
        if len(counts) == length:
            variance = Fraction(2, 9) if length == 3 else Fraction(16 * length - 29, 90)
        space = _arrangement_count(counts, cap)
    else:
        space = _arrangement_count([positive, negative], cap)
    exact = space <= cap
    if exact and up_down:
        draws = (_runs(a[1:] > a[:-1]) for a in _multiset_orders(y))
    elif exact:
        def conditional():
            pattern = np.zeros(n, dtype=bool)
            for ix in combinations(range(n), positive):
                pattern[:] = False
                pattern[list(ix)] = True
                yield _runs(pattern)
        draws = conditional()
    else:
        rng = np.random.default_rng(used_seed(seed))
        if up_down:
            orders = (rng.permutation(y) for _ in range(requested))
            draws = (_runs(a[1:] > a[:-1]) for a in orders)
        else:
            draws = (_runs(rng.permutation(bits)) for _ in range(requested))
    ndraw = space if exact else requested
    cutoff = abs(observed * center.denominator - center.numerator)
    extreme, squares = 0, 0
    for value in draws:
        extreme += abs(value * center.denominator - center.numerator) >= cutoff
        if exact and up_down and variance is None:
            squares += value * value
    if exact and up_down and variance is None:
        variance = Fraction(squares, ndraw) - center**2
    z = float(observed - center) / math.sqrt(variance) if variance is not None and variance > 0 else None
    p = extreme / ndraw if exact else (extreme + 1) / (ndraw + 1)
    return Result(
        "runs_test",
        {
            "mode": mode,
            "runs": observed,
            "expected_binary": float(binary_mean),
            "variance_binary": float(binary_var),
            "expected_runs": float(center),
            "variance_runs": float(variance) if variance is not None else None,
            "null_model": "original_observation_order" if up_down else "conditional_binary_order",
            "statistic": z,
            "p_normal": 2 * norm.sf(abs(z)) if z is not None else None,
            "p_value": p,
            "exact": exact,
            "permutations": ndraw,
            "n": len(y),
        },
        headline=("runs", "p_value"),
    )


@operation(
    conventions=("Weighted natural cubic smoothing penalises integrated squared curvature. CV uses individual leverages, GCV their average.",),
    domain="stratigraphy",
    summary="Weighted natural cubic smoothing spline with ordinary or generalized cross-validation",
    keywords=("smoothing spline", "de Boor", "GCV", "cross validation", "smooth"),
    variants=("method",),
    plot="data:series_line",
)
def smoothing_spline(
    x,
    *,
    t=None,
    data=None,
    weights=None,
    method: Literal["gcv", "cv"] = "gcv",
    penalty: float | None = None,
    new_t=None,
):
    """Fit a natural cubic smoothing spline minimizing weighted SSE plus lambda times integrated curvature.

    >>> import palaeokit as pk
    >>> pk.smoothing_spline([1,3,5,7,9],penalty=2).values.round(8).tolist()
    [1.0, 3.0, 5.0, 7.0, 9.0]
    """
    from scipy.interpolate import CubicSpline
    from scipy.linalg import eigh, solve
    from scipy.optimize import minimize_scalar

    option(method, ("gcv", "cv"), "method")
    time, y, info = series(x, data, t, "smoothing_spline", minimum=4)
    w = np.ones(len(y)) if weights is None else vector(weights, "weights")
    if len(w) != len(y) or np.any(w <= 0):
        raise PalaeoError("invalid_weights", "Supply one positive residual weight per observation")
    w = w / w.mean()
    reverse = time[0] > time[-1]
    if reverse:
        time, y, w = time[::-1], y[::-1], w[::-1]
    n = len(y)
    square_guard(n, 9, "Natural spline roughness and influence matrices")
    h = np.diff(time)
    q = np.zeros((n, n - 2))
    j = np.arange(n - 2)
    q[j, j], q[j + 1, j], q[j + 2, j] = 1 / h[:-1], -(1 / h[:-1] + 1 / h[1:]), 1 / h[1:]
    r = np.diag((h[:-1] + h[1:]) / 3) + np.diag(h[1:-1] / 6, 1) + np.diag(h[1:-1] / 6, -1)
    rootw = np.sqrt(w)
    q /= rootw[:, None]
    eigen, U = eigh(q @ solve(r, q.T, assume_a="pos"))
    eigen[:2] = 0.0
    uy = U.T @ (rootw * y)

    def fit(lam):
        shrink = 1 / (1 + lam * eigen)
        fitted = (U @ (shrink * uy)) / rootw
        leverage = (U**2) @ shrink
        return fitted, leverage

    def error(lam):
        pred, lev = fit(lam)
        den = 1 - (lev.mean() if method == "gcv" else lev)
        return np.mean(w * ((y - pred) / np.maximum(den, 1e-14)) ** 2)

    if penalty is None:
        scale = np.median(eigen[2:])
        search = minimize_scalar(lambda u: error(np.exp(u) / scale), bounds=(-18, 25), method="bounded")
        penalty = float(np.exp(search.x) / scale)
    if not isinstance(penalty, (int, float)) or not np.isfinite(penalty) or penalty < 0:
        raise PalaeoError("invalid_penalty", "Spline penalty must be finite and non-negative")
    fitted, leverage = fit(penalty)
    target = time[::-1] if new_t is None and reverse else time if new_t is None else vector(new_t, "new_t")
    if min(target) < time[0] or max(target) > time[-1]:
        raise PalaeoError("extrapolation", "Spline evaluation is restricted to the observed interval")
    return Result(
        "smoothing_spline",
        {
            "method": method,
            "positions": target,
            "values": CubicSpline(time, fitted, bc_type="natural")(target),
            "df": leverage.sum(),
            "cv_score": error(penalty),
            "lambda": penalty,
            "unit": info["unit"],
        },
        headline=("df", "lambda"),
    )


@operation(
    conventions=("Use an odd equiripple filter, explicit transition bands in cycles per position unit, centred convolution and reflected edges.",),
    domain="stratigraphy",
    summary="Parks–McClellan equiripple FIR lowpass, highpass, bandpass or bandstop filter",
    keywords=("remez", "low pass", "high pass", "band pass", "equiripple", "FIR"),
    variants=("kind",),
    plot="data:series_line",
)
def fir_filter(
    x,
    cutoff,
    *,
    kind: Literal["lowpass", "highpass", "bandpass", "bandstop"] = "lowpass",
    transition: float = 0.05,
    taps: int = 15,
    t=None,
    data=None,
):
    """Filter a regular series with a centered odd-length FIR and reflected endpoint extension.

    Frequencies are cycles per position unit. Cutoff denotes the edge of the named pass or stop band.

    >>> import palaeokit as pk
    >>> len(pk.fir_filter([1,2,1,0]*5,.15).coefficients)
    15
    """
    from scipy.signal import remez

    option(kind, ("lowpass", "highpass", "bandpass", "bandstop"), "kind")
    time, y, info = series(x, data, t, "fir_filter", minimum=4)
    fs = 1 / abs(even_step(time, "fir_filter"))
    edge = np.atleast_1d(cutoff).astype(float)
    if (
        len(edge) != (2 if kind.startswith("band") else 1)
        or not np.all(np.isfinite(edge))
        or not 0 < transition < fs / 2
        or type(taps) is not int
        or taps % 2 == 0
        or not 3 <= taps <= len(y)
    ):
        raise PalaeoError(
            "invalid_filter", "Check cutoffs, positive transition width, and an odd tap count within the series"
        )
    if kind == "lowpass":
        bands, gain = [0, edge[0], edge[0] + transition, fs / 2], [1, 0]
    elif kind == "highpass":
        bands, gain = [0, edge[0] - transition, edge[0], fs / 2], [0, 1]
    else:
        bands = [0, edge[0] - transition, edge[0], edge[1], edge[1] + transition, fs / 2]
        gain = [0, 1, 0] if kind == "bandpass" else [1, 0, 1]
    if np.min(np.diff(bands)) <= 0:
        raise PalaeoError(
            "invalid_filter", "Transition bands must lie strictly inside Nyquist and cannot overlap"
        )
    guard_bytes(8 * taps * taps, "Equiripple filter design")
    try:
        coef = remez(taps, bands, gain, fs=fs, maxiter=100)
        if not np.isfinite(coef).all():
            raise ValueError("nonfinite coefficients")
    except ValueError as exc:
        raise PalaeoError("filter_convergence", "Equiripple design did not converge") from exc
    filtered = np.convolve(np.pad(y, taps // 2, mode="reflect"), coef, mode="valid")
    return Result(
        "fir_filter",
        {
            "positions": time,
            "values": filtered,
            "coefficients": coef,
            "bands": bands,
            "kind": kind,
            "unit": info["unit"],
        },
        headline=("kind",),
    )


@operation(
    conventions=("EMA starts at the first observation. Local robust and non-local smoothers use reflected endpoint patches.",),
    domain="stratigraphy",
    summary="Savitzky–Golay, Gaussian, exponential, non-local means and Hampel smoothing",
    keywords=("savitzky golay", "Gaussian", "EMA", "nonlocal means", "Hampel", "outliers"),
    variants=("method",),
    plot="data:series_line",
)
def smooth_series(
    x,
    method: Literal["savgol", "gaussian", "ema", "nonlocal", "hampel"] = "savgol",
    *,
    window: int = 5,
    degree: int = 2,
    scale: float = 1.0,
    alpha: float = 0.5,
    t=None,
    data=None,
):
    """Smooth regular observations. Window is in samples, scale is sigma, patch bandwidth or MAD multiplier.

    >>> import palaeokit as pk
    >>> pk.smooth_series([1,1,10,1,1], "hampel").values.tolist()
    [1.0, 1.0, 1.0, 1.0, 1.0]
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import savgol_filter

    option(method, ("savgol", "gaussian", "ema", "nonlocal", "hampel"), "method")
    time, y, info = series(x, data, t, "smooth_series", minimum=2)
    even_step(time, "smooth_series")
    if not isinstance(scale, (float, int)) or not np.isfinite(scale) or scale <= 0:
        raise PalaeoError("invalid_scale", "The smoothing scale must be finite and positive")
    if method in {"savgol", "hampel", "nonlocal"} and (
        type(window) is not int or not 3 <= window <= len(y) or window % 2 != 1
    ):
        raise PalaeoError("invalid_window", "An odd window of at least three samples must fit in the series")
    if method == "savgol":
        if type(degree) is not int or not 0 <= degree < window:
            raise PalaeoError("invalid_degree", "The polynomial degree must be below window length")
        out = savgol_filter(y, window, degree, mode="interp")
    elif method == "gaussian":
        out = gaussian_filter1d(y, scale, mode="reflect")
    elif method == "ema":
        if not 0 < alpha <= 1:
            raise PalaeoError("invalid_option", "Exponential smoothing needs 0 < alpha <= 1")
        out = y.copy()
        for i in range(1, len(y)):
            out[i] = alpha * y[i] + (1 - alpha) * out[i - 1]
    else:
        width = window // 2
        patches = np.lib.stride_tricks.sliding_window_view(np.pad(y, width, mode="reflect"), window)
        if method == "hampel":
            median = np.median(patches, axis=1)
            mad = np.median(abs(patches - median[:, None]), axis=1)
            out = np.where(abs(y - median) > scale * 1.4826 * mad, median, y)
        else:
            guard_bytes(16 * len(y) * window, "Non-local means patch comparisons")
            out = np.empty(len(y))
            for j, patch in enumerate(patches):
                sl = slice(max(0, j - len(y) // 2), min(len(y), j + len(y) // 2 + 1))
                weights = np.exp(-np.mean((patches[sl] - patch) ** 2, axis=1) / scale**2)
                out[j] = weights @ y[sl] / weights.sum()
    return Result(
        "smooth_series",
        {"positions": time, "values": out, "method": method, "unit": info["unit"]},
        headline=("method",),
    )


def _markov_margins(fitted, rows, columns):
    tolerance = 64 * np.finfo(float).eps
    return (
        np.all(np.abs(fitted.sum(axis=1) - rows) <= tolerance * np.maximum(1, rows))
        and np.all(np.abs(fitted.sum(axis=0) - columns) <= tolerance * np.maximum(1, columns))
    )


def _embedded_expected(support, rows, columns):
    """Quasi-independence on the feasible off-diagonal support, preserving both margins."""
    fitted = support.astype(float)
    for _ in range(256):
        fitted *= np.divide(rows, fitted.sum(axis=1), out=np.zeros_like(rows), where=rows > 0)[:, None]
        fitted *= np.divide(columns, fitted.sum(axis=0), out=np.zeros_like(columns), where=columns > 0)
        if _markov_margins(fitted, rows, columns):
            return fitted

    # Close to a tight margin, alternating scaling can converge arbitrarily slowly.
    # Fit column log multipliers instead, renormalizing each row exactly at each evaluation.
    from scipy.optimize import root
    from scipy.special import logsumexp

    ri, ci = np.flatnonzero(rows), np.flatnonzero(columns)
    base = fitted[np.ix_(ri, ci)]
    with np.errstate(divide="ignore"):
        log_base = np.log(base)

    def prediction(theta):
        log_weights = log_base + np.r_[theta, 0.]
        probs = np.exp(log_weights - logsumexp(log_weights, axis=1, keepdims=True))
        return probs * rows[ri, None], probs

    def score(theta):
        expected, _ = prediction(theta)
        return (expected.sum(axis=0) - columns[ci])[:-1]

    def jacobian(theta):
        expected, probs = prediction(theta)
        return (np.diag(expected.sum(axis=0)) - probs.T @ expected)[:-1, :-1]

    fit = root(score, np.zeros(len(ci) - 1), jac=jacobian, options={"xtol": 1e-12})
    fitted[np.ix_(ri, ci)] = prediction(fit.x)[0]
    if not _markov_margins(fitted, rows, columns):
        raise PalaeoError("nonconvergence", "Embedded transition expectations did not reproduce both margins")
    return fitted


@operation(
    conventions=("Embedded chains collapse consecutive equal states and forbid self-transitions. The fitted null respects attainable transition margins.",),
    domain="stratigraphy",
    summary="Observed transition counts and probabilities for ordinary or embedded Markov chains",
    keywords=("Markov", "facies transitions", "embedded chain", "sequence"),
    variants=("mode",),
    plot="stratigraphy:transitions",
)
def markov_chain(x, *, mode: Literal["ordinary", "embedded"] = "ordinary"):
    """Estimate a first-order transition matrix. Embedded chains merge adjacent identical states.

    Expected counts fit independent row and column effects on the feasible support at the
    observed margins. Diagonal cells are structural zeros for embedded chains. Saturated
    margins give an exact fitted table, zero degrees of freedom and no asymptotic p-value.

    >>> import palaeokit as pk
    >>> pk.markov_chain(["a","a","b","a"], mode="embedded").counts.tolist()
    [[0, 1], [1, 0]]
    """
    from scipy.stats import chi2

    option(mode, ("ordinary", "embedded"), "mode")
    states = list(x)
    if any(v is None or not isinstance(v, (str, int, np.integer)) or isinstance(v, bool) for v in states):
        raise PalaeoError("invalid_state", "Supply a sequence of named or integer states")
    labels = list(dict.fromkeys(states))
    if len(labels) < 2:
        raise PalaeoError("insufficient_states", "At least two observed states are required")
    square_guard(len(labels), 6, "Markov transition table")
    ids = {s: i for i, s in enumerate(labels)}
    codes = np.array([ids[s] for s in states])
    if mode == "embedded":
        codes = codes[np.r_[True, codes[1:] != codes[:-1]]]
    k = len(labels)
    counts = np.zeros((k, k), dtype=int)
    np.add.at(counts, (codes[:-1], codes[1:]), 1)
    row, col = counts.sum(axis=1), counts.sum(axis=0)
    allowed = (row[:, None] > 0) & (col > 0)
    if mode == "embedded":
        np.fill_diagonal(allowed, False)
    total = int(row.sum())
    if mode == "embedded":
        # A row with r_i + c_i = N consumes the entire capacity outside column i.
        # All other rows must send every transition to i. For an off-diagonal table
        # these singleton cuts are the only possible tight cuts with positive margins.
        idx = np.arange(k)
        for tight in np.flatnonzero(row + col == total):
            allowed &= (idx[:, None] == tight) | (idx == tight)

    from scipy.sparse import bmat, csr_matrix
    from scipy.sparse.csgraph import connected_components

    links = csr_matrix(allowed)
    graph = bmat([[None, links], [links.T, None]], format="csr")
    components, _ = connected_components(graph, directed=False)
    df = int(allowed.sum()) - 2 * k + components
    if df == 0:
        expected = counts.astype(float)
        stat = 0.
    else:
        if mode == "ordinary":
            expected = np.outer(row.astype(float), col) / total
        else:
            expected = _embedded_expected(allowed, row.astype(float), col.astype(float))
        observed = counts > 0
        stat = max(0., float(2 * np.sum(counts[observed] * np.log(counts[observed] / expected[observed]))))
    chi_square = float(np.sum((counts[allowed] - expected[allowed]) ** 2 / expected[allowed]))
    prob = np.divide(counts, row[:, None], out=np.zeros((k, k)), where=row[:, None] > 0)
    warnings = (
        [
            {
                "code": "terminal_state",
                "message": "A state with no observed outgoing transition has a zero probability row",
            }
        ]
        if np.any(row == 0)
        else []
    )
    return Result(
        "markov_chain",
        {
            "mode": mode,
            "states": labels,
            "counts": counts,
            "probabilities": prob,
            "expected": expected,
            "feasible_support": allowed,
            "statistic": stat,
            "G": stat,
            "chi_square": chi_square,
            "chi_square_p_value": chi2.sf(chi_square, df) if df > 0 else None,
            "df": df,
            "p_value": chi2.sf(stat, df) if df > 0 else None,
            "transitions": len(codes) - 1,
        },
        warnings=warnings,
        headline=("mode", "transitions", "df"),
    )
