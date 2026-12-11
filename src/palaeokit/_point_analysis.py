"""Quadrat dispersion and distance-class analyses of mapped observations."""

import math

import numpy as np

from ._data import square_guard, vector
from ._errors import PalaeoError, guard_bytes
from ._registry import operation, used_seed
from ._result import Result, Table
from ._shape_analysis import _replicates
from ._spatial import _points, _window


@operation(domain="morphometrics", summary="Morisita and Smith–Gill standardised dispersion for counts in equal-area quadrats",
           keywords=("quadrat counts", "Smith Gill", "Morisita index", "dispersion", "clumping"),
           conventions=("condition on the total count and equal quadrat areas; the analytical upper tail uses Pearson chi-square",
                        "Smith–Gill cut points derive from the lower and upper 2.5% chi-square quantiles"),
           plot="morphometrics:quadrat_plot")
def quadrat_dispersion(counts, *, simulations: int = 0, seed: int | None = None):
    """Estimate Morisita's index, its uniform and clumped bounds and the standardised Smith–Gill index.

    Counts must be nonnegative integers in at least two equal-area quadrats. Optional conditional
    simulations allocate the same individuals independently to equally likely quadrats.

    >>> import palaeokit as pk
    >>> pk.quadrat_dispersion([3,0,0]).morisita
    3.0
    """
    from scipy.stats import chi2
    counts = vector(counts, "counts")
    if len(counts) < 2 or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise PalaeoError("invalid_counts", "At least two nonnegative integer quadrat counts are required")
    n, total = len(counts), float(counts.sum())
    if total < 2:
        raise PalaeoError("insufficient_individuals", "Morisita dispersion needs at least two individuals")
    index = float(n * (counts @ (counts - 1)) / (total * (total - 1)))
    low, high = (chi2.ppf([0.025, 0.975], n - 1) - n + total) / (total - 1)
    if index >= high and high < n:
        standardised = 0.5 + 0.5 * (index - high) / (n - high)
    elif index >= 1:
        standardised = 0.5 * (index - 1) / (high - 1)
    elif index > low or low <= 0:
        standardised = 0.5 * (index - 1) / (1 - low)
    else:
        standardised = -0.5 + 0.5 * (index - low) / low
    statistic = float(np.sum((counts - total / n)**2) / (total / n))
    sims = _replicates(simulations, "simulations")
    p_mc = None
    if sims:
        rng = np.random.default_rng(used_seed(seed))
        prob = np.full(n, 1 / n)
        threshold = counts @ (counts - 1)
        tail = 0
        for _ in range(sims):
            simulated = rng.multinomial(int(total), prob).astype(float)
            tail += simulated @ (simulated - 1) >= threshold
        p_mc = (int(tail) + 1) / (sims + 1)
    return Result("quadrat_dispersion", {"morisita": index, "smith_gill": float(standardised),
                  "uniform_limit": float(low), "clumped_limit": float(high), "statistic": statistic,
                  "f_ratio": statistic / (n - 1), "df": n - 1, "p_value": float(chi2.sf(statistic, n - 1)),
                  "p_mc": p_mc, "counts": counts, "n": n, "total": int(total), "simulations": sims},
                  headline=("morisita", "smith_gill", "p_value"))


def _edges(edges, maximum):
    if type(edges) is int:
        if edges < 1 or maximum <= 0:
            raise PalaeoError("invalid_bins", "Use positive bin count and a nonzero distance range")
        guard_bytes(8 * (edges + 1) * 20, "distance class summaries")
        return np.linspace(0, maximum, edges + 1)
    e = vector(edges, "bins")
    if len(e) < 2 or e[0] < 0 or (np.diff(e) <= 0).any():
        raise PalaeoError("invalid_bins", "Bin edges must be nonnegative and strictly increasing")
    return e


@operation(domain="morphometrics", summary="Distance-class Moran autocorrelation with Legendre–Legendre randomisation bounds",
           keywords=("spatial autocorrelation", "Moran I", "correlogram", "distance classes", "Legendre"),
           conventions=("symmetric binary weights and ordered-pair normalisation; distance classes are (lo, hi]",
                        "two-sided normal p-values; one-sided 95% Legendre–Legendre critical bounds with randomisation variance"),
           plot="morphometrics:correlogram")
def moran_correlogram(points, values, *, bins: int | list = 5):
    """Measure Moran's I within distance classes for mapped scalar observations.

    Returns pair counts, I, its finite-population randomisation variance and pointwise lower/upper
    critical values. Two-sided normal p-values use E[I] = −1/(n−1). Empty distance classes
    and zero randomisation variances have undefined p-values. Four or more observations are needed.

    >>> import palaeokit as pk
    >>> pk.moran_correlogram([[0,0],[1,0],[2,0],[3,0]], [0,1,2,3], bins=[0,1.1,4]).table["pairs"].tolist()
    [3, 3]
    """
    from scipy.spatial.distance import pdist
    from scipy.stats import norm
    xy, z = _points(points, "moran_correlogram"), vector(values, "values")
    n = len(xy)
    if n < 4 or len(z) != n:
        raise PalaeoError("invalid_observations", "At least four points with one scalar observation each are needed")
    square_guard(n, 4, "Moran distance classes")
    centred = z - z.mean()
    ss = centred @ centred
    if ss == 0:
        raise PalaeoError("zero_dispersion", "Moran autocorrelation requires values that vary")
    d = pdist(xy)
    edges = _edges(bins, d.max())
    left, right = np.triu_indices(n, 1)
    b2 = n * np.sum(centred**4) / ss**2
    observed, var, probability, upper, lower, pairs = [], [], [], [], [], []
    expectation = -1 / (n - 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        index = (d > lo) & (d <= hi)
        p = int(index.sum())
        pairs.append(p)
        if not p:
            for dest in (observed, var, upper, lower, probability):
                dest.append(math.nan)
            continue
        a, b = left[index], right[index]
        degree = np.bincount(np.r_[a, b], minlength=n)
        w = float(2 * p)
        i = float(n * (centred[a] @ centred[b]) / (p * ss))
        s1, s2 = 2*w, 4 * float(degree @ degree)
        numerator = n * ((n*n-3*n+3)*s1 - n*s2 + 3*w*w) - b2 * ((n*n-n)*s1 - 2*n*s2 + 6*w*w)
        second_moment = numerator / ((n-1)*(n-2)*(n-3)*w*w)
        variance = second_moment - expectation**2
        if variance <= 8 * np.finfo(float).eps * expectation**2:
            variance = 0.0
        k = math.sqrt(0.5) if 4*(n-math.sqrt(n)) < w <= 4*(2*n-3*math.sqrt(n)+1) else 1.0
        margin = float(norm.ppf(0.95)) * math.sqrt(variance)
        observed.append(i)
        var.append(variance)
        upper.append(k * expectation + margin)
        lower.append(k * expectation - margin)
        probability.append(float(2 * norm.sf(abs(i - expectation) / math.sqrt(variance))) if variance else math.nan)
    warnings = [{"code": "empty_distance_class", "message": "Moran statistics are undefined in empty distance classes"}] if 0 in pairs else []
    if 0.0 in var:
        warnings.append({"code": "zero_variance", "message": "Normal p-values are undefined in classes with zero randomisation variance"})
    return Result("moran_correlogram", {"table": Table({"lower_distance": edges[:-1], "upper_distance": edges[1:],
                  "pairs": pairs, "moran_i": observed, "variance": var, "upper": upper, "lower": lower, "p_value": probability}),
                  "expectation": expectation, "n": n}, warnings=warnings, headline=("table",))


@operation(domain="morphometrics", summary="Correlation length analysis of point-pattern distances with a rectangular CSR envelope",
           keywords=("correlation length analysis", "pair distances", "pair distance histogram", "point pattern", "CLA", "CSR"),
           conventions=("each unordered pair contributes once; CSR replicates condition on the count and fixed rectangle",
                        "pointwise percentile envelope; doubled smaller Monte Carlo tail for the mean pair distance"),
           plot="morphometrics:cla_plot")
def cla(points, *, window: str | tuple = "bounding_box", bins: int | list = 10, simulations: int = 99,
        confidence: float = 0.95, seed: int | None = None):
    """Count pairs in distance classes and compare their frequencies with complete spatial randomness.

    Each interval is a pointwise envelope for one bin. The global test uses the mean of all pair
    distances. Simulations condition on the supplied rectangle or the fitted bounding box and the
    observed count. A fitted box introduces window-estimation uncertainty that these intervals and
    the global test omit. Zero simulations returns just the observed data.

    >>> import palaeokit as pk
    >>> pk.cla([[0,0],[1,0],[1,1]], bins=[0,1.1,2], simulations=0).table["count"].tolist()
    [2, 1]
    """
    from scipy.spatial.distance import pdist
    xy = _points(points, "cla")
    area = _window(xy, window, ("bounding_box",))
    bounds = area["bounds"]
    n = len(xy)
    square_guard(n, 2, "CLA pair distances")
    edges = _edges(bins, math.hypot(bounds[1]-bounds[0], bounds[3]-bounds[2]))
    distances = pdist(xy)
    observed = float(distances.mean())
    fields = {"lower_distance": edges[:-1], "upper_distance": edges[1:], "count": np.histogram(distances, edges)[0]}
    simulations = _replicates(simulations, "simulations")
    if not 0 < confidence < 1:
        raise PalaeoError("invalid_option", "confidence must lie between zero and one")
    p_value = expected_mean = None
    if simulations:
        guard_bytes(8 * simulations * (len(edges) + 1) * 2, "CLA simulation envelope")
        rng = np.random.default_rng(used_seed(seed))
        histograms = np.empty((simulations, len(edges)-1), dtype=int)
        means = np.empty(simulations)
        for i in range(simulations):
            sim = rng.uniform([bounds[0], bounds[2]], [bounds[1], bounds[3]], size=(n,2))
            d = pdist(sim)
            histograms[i], means[i] = np.histogram(d, edges)[0], d.mean()
        fields["expected"] = histograms.mean(axis=0)
        fields["low"], fields["high"] = np.quantile(histograms, [(1-confidence)/2, (1+confidence)/2], axis=0)
        expected_mean = float(means.mean())
        p_value = min(1.0, 2 * (1 + min(np.count_nonzero(means <= observed), np.count_nonzero(means >= observed))) / (1 + simulations))
    return Result("cla", {"table": Table(fields), "mean_distance": observed, "expected_mean_distance": expected_mean,
                  "p_value": p_value, "points": xy, "bounds": bounds, "window_fixed": area["type"] == "rectangle",
                  "n": n, "simulations": simulations},
                  headline=("mean_distance", "p_value", "table"))
