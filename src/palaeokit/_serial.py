"""Serial association for categories and assemblages.

Davis (1986), Legendre & Legendre (1998), Hammer (2007,
doi:10.1016/j.palaeo.2006.08.009) and PAST 5.4 pp. 228–232.
"""

from typing import Literal

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import chi2

from ._data import Abundance, Container, Counts, Distance, Measurements, Occurrences, Transformed, as_container
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._registry import operation
from ._result import Result, Table
from ._timeseries import even_step


def _sequence(x):
    if isinstance(x, Measurements):
        if x.shape[1] != 1:
            raise PalaeoError("invalid_vector", "Supply one sequence")
        if x.positions is not None:
            even_step(np.array(x.positions.values), "autoassociation")
        x = [None if np.isnan(v) else v for v in x.values[:, 0]]
    if isinstance(x, (Container, str, bytes, dict)):
        raise PalaeoError("invalid_vector", "Supply a sequence of discrete codes")
    try:
        items = list(x)
    except TypeError as exc:
        raise PalaeoError("invalid_vector", "Supply a sequence of discrete codes") from exc
    codes, result = {}, []
    for v in items:
        if v is None:
            result.append(-1)
        elif (isinstance(v, str) and v.strip()) or (
            isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer()
        ):
            result.append(codes.setdefault(v, len(codes)))
        else:
            raise PalaeoError("not_categorical", "Use integer codes, text labels or None for missing")
    if len(items) < 4 or len(codes) < 2:
        raise PalaeoError("insufficient_states", "Supply at least four positions and two distinct states")
    return np.array(result)


def _counts(x, lags):
    return np.array([np.count_nonzero((x[k:] == x[:-k]) & (x[k:] >= 0)) for k in lags])


def _transition_null(x, lags, observed):
    if len(x) > 40:
        raise PalaeoError("resource_limit", "Exact transition enumeration is limited to 40 positions")
    if np.any(x < 0) or np.any(np.diff(x) == 0):
        raise PalaeoError("invalid_transition", "The transition null needs complete data with no immediate repeats")
    counts = np.bincount(x)
    row = np.zeros_like(x)
    hits = np.zeros_like(lags)
    matches = np.zeros_like(lags)
    space = nodes = 0

    def extend(i, previous):
        nonlocal space, nodes
        nodes += 1
        guard_work(nodes, "search_nodes", "transition enumeration")
        if i == len(x):
            space += 1
            guard_work(space, "permutations", "transition enumeration")
            guard_work(space * len(x) * len(lags), "work_units", "transition matches")
            values = _counts(row, lags)
            hits[:] += values >= observed
            matches[:] += values
            return
        for j in np.flatnonzero(counts):
            if j != previous:
                row[i] = j
                counts[j] -= 1
                extend(i + 1, j)
                counts[j] += 1

    extend(0, -1)
    return matches / space, hits / space, space


@operation(
    domain="stratigraphy",
    summary="Categorical autoassociation and lithology matches by lag",
    keywords=("categorical autoassociation", "lithology matches by lag", "transition sequence", "Davis"),
    conventions=("positive lags", "overlap without duplicate positions", "Yates two-tailed or exact upper tail"),
    variants=("no_repeats",),
)
def autoassociation(x: object, *, max_lag: int | None = None, no_repeats: bool = False) -> Result:
    """Compare matches by lag to a permutation expectation for nominal states.

    None preserves a missing position. The usual p-values are approximate
    and unadjusted across lags. For a transition sequence use no_repeats
    to enumerate all distinct admissible orders with fixed state counts.

    >>> import palaeokit as pk
    >>> pk.autoassociation([1,2,1,2,1,2]).lags["association"].tolist()
    [0.0, 1.0, 0.0]
    """
    x = _sequence(x)
    n = len(x)
    m = n // 2 if max_lag is None else max_lag
    if type(m) is not int or not 1 <= m < n or type(no_repeats) is not bool:
        raise PalaeoError("invalid_option", "Use Boolean no_repeats and positive integer max_lag below n")
    guard_work(n * m, "work_units", "categorical lag counts")
    guard_bytes(256 * n, "lag tables")
    lags = np.arange(1, m + 1)
    observed = _counts(x, lags)
    totals, means = [], []
    for k in lags:
        valid = np.flatnonzero((x[k:] >= 0) & (x[:-k] >= 0))
        if not len(valid):
            raise PalaeoError("no_overlap", "At least one lag has no complete comparisons", lag=int(k))
        overlap = x[np.union1d(valid, valid + k)]
        counts = np.bincount(overlap)
        totals.append(len(valid))
        means.append(len(valid) * np.sum(counts * (counts - 1)) / (len(overlap) * (len(overlap) - 1)))
    pairs = np.array(totals)
    notes = [Diagnostic("multiple_lags", "Unadjusted comparisons across dependent lags")]
    if no_repeats:
        means, p, space = _transition_null(x, lags, observed)
    else:
        means = np.array(means)
        space = None
        delta = np.maximum(abs(observed - means) - 0.5, 0.0)
        denom = means * (pairs - means)
        stat = np.divide(delta**2 * pairs, denom, where=denom > 0, out=np.zeros(m))
        p = chi2.sf(stat, 1)
        notes.append(
            Diagnostic("overlap", "The continuity-corrected test approximates overlapping pairs as independent")
        )
    counts = np.bincount(x[x >= 0])
    size = counts.sum()
    baseline = np.sum(counts * (counts - 1)) / (size * (size - 1))
    table = Table(
        dict(
            lag=lags,
            comparisons=pairs,
            matches=observed,
            association=observed / pairs,
            expected=means / pairs,
            p_value=p,
        )
    )
    return Result(
        "autoassociation",
        dict(n=n, random_baseline=baseline, lags=table, exact=no_repeats, permutations=space),
        diagnostics=notes,
        headline=("n", "random_baseline", "exact"),
    )


@operation(
    domain="stratigraphy",
    summary="Multivariate serial correlogram and Mantel periodogram for evenly spaced assemblages",
    keywords=("multivariate serial correlogram", "Mantel periodogram", "Hammer", "lagged similarity"),
    conventions=("all nonnegative lags", "similarity averaged per lag", "pair-count weighted symmetric DFT",
                 "Pearson correlation of off-diagonal similarities with each positive-lag indicator"),
    variants=("metric",),
)
def mantel_correlogram(
    x: object, *, metric: Literal["cosine", "inner_product", "bray_curtis", "euclidean", "distance"] = "cosine"
) -> Result:
    """Compute lagged mean similarities and their pair-weighted Fourier spectrum.

    Use an assemblage table with evenly spaced samples or supply a Distance
    with metric='distance'. The positive-frequency real transform weights
    each lag by the fraction of pairs available. Non-kernel similarities
    may give negative spectral values. mantel_r compares each positive lag
    with all other unordered pairs. Positive values mean greater similarity.
    The correlogram stores a missing r at lag zero and for constant pairs.

    >>> import palaeokit as pk
    >>> pk.mantel_correlogram([[1,0],[0,1]]*3).peak_frequency
    0.5
    """
    option(metric, ("cosine", "inner_product", "bray_curtis", "euclidean", "distance"), "metric")
    if metric == "distance":
        table = as_container(x, (Distance,), "mantel_correlogram")
    else:
        kinds = (
            (Measurements, Counts, Abundance, Occurrences, Transformed) if isinstance(x, Container) else (Measurements,)
        )
        table = as_container(x, kinds, "mantel_correlogram")
    n = len(table.samples)
    if n < 4:
        raise PalaeoError("insufficient_samples", "The periodogram needs at least four samples")
    dt = abs(even_step(np.array(table.positions.values), "mantel_correlogram")) if table.positions else 1.0
    guard_bytes(32 * n * n + 96 * table.values.size, "Mantel similarities")
    guard_work(n * n * (1 if metric == "distance" else table.shape[1]), "work_units", "Mantel pair comparisons")
    values = np.asarray(table.values, dtype=float)
    if not np.isfinite(values).all():
        raise PalaeoError("missing_values", "Use complete assemblages for lag comparisons")
    if metric in ("cosine", "bray_curtis") and np.any(~values.any(axis=1)):
        raise PalaeoError("empty_sample", "This similarity needs nonempty assemblages")
    if metric == "bray_curtis" and np.any(values < 0):
        raise PalaeoError("negative_values", "Bray-Curtis needs nonnegative observations")
    if metric == "inner_product":
        similarity = values @ values.T
    elif metric == "distance":
        similarity = -values
    else:
        method = "braycurtis" if metric == "bray_curtis" else metric
        similarity = float(metric != "euclidean") - squareform(pdist(values, metric=method))
    lags = np.arange(n)
    sums = np.array([np.trace(similarity, offset=int(k)) for k in lags])
    average = sums / (n - lags)
    # Folding +/- k onto the DFT grid gives the same expansion as summing
    # S_ij exp[-2 pi i (j-i) f] over all pairs, divided by n.
    power = (2 * np.fft.rfft(sums).real - sums[0])[1:] / n
    freq = np.fft.rfftfreq(n, dt)[1:]
    notes = []
    # Each class is binary across the N distinct pairs. Its point-biserial
    # correlation needs just the class mean, global spread and m/(N-m).
    pairs = similarity[np.triu_indices(n, 1)]
    mantel_r = np.full(n, np.nan)
    low, high = pairs.min(), pairs.max()
    if low == high:
        notes.append(Diagnostic("constant_pairs", "Mantel r is undefined for constant pair similarities"))
    else:
        # Centre before averaging nearly equal similarities. Scale before
        # squaring so r survives a very small or large change of units.
        offset = pairs[0] if low >= 0 or high <= 0 else 0.0
        pairs -= offset
        scale = max(high - offset, offset - low)
        pairs /= scale
        means = np.array([((similarity.diagonal(k) - offset) / scale).mean() for k in range(1, n)])
        m = n - lags[1:]
        r = (means - pairs.mean()) / pairs.std() * np.sqrt(m / (len(pairs) - m))
        mantel_r[1:] = np.clip(r, -1, 1)
    if np.any(power < -1e-12):
        notes.append(
            Diagnostic("indefinite_similarity", "Signed spectral estimates arise with indefinite similarities")
        )
    peak = float(freq[np.argmax(power)]) if np.ptp(power) > 1e-13 * max(1.0, abs(power).max()) else None
    if peak is None:
        notes.append(Diagnostic("flat_spectrum", "No resolved spectral peak"))
    return Result(
        "mantel_correlogram",
        dict(
            n=n,
            metric=metric,
            peak_frequency=peak,
            mantel_r=mantel_r[1:],
            correlogram=Table(
                dict(lag=lags, separation=dt * lags, pairs=n - lags, similarity=average, mantel_r=mantel_r)
            ),
            periodogram=Table(dict(frequency=freq, period=1 / freq, power=power)),
        ),
        warnings=table.warnings,
        diagnostics=notes,
        headline=("metric", "peak_frequency"),
    )
