"""Single-sample, paired, distributional and categorical inference on finite observations."""

import math
import warnings
from itertools import combinations, product
from typing import Literal

import numpy as np
from scipy import special, stats
from scipy.integrate import quad

from ._data import Container, group_labels
from ._errors import LIMITS, PalaeoError, guard_bytes, option
from ._permute import check_permutations
from ._registry import operation, used_seed
from ._result import Result, Table
from ._univariate import _confidence, finite_vector, two_samples


def sample(x, n=2):
    a = finite_vector(x, "x")
    if len(a) < n:
        raise PalaeoError("insufficient_observations", f"At least {n} observations are required")
    return a


def varying(a):
    if not np.ptp(a):
        raise PalaeoError("zero_variance", "A variable has no variation")


def matrix(x, name="x"):
    try:
        a = np.asarray(x.values if isinstance(x, Container) else x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PalaeoError("invalid_numeric", f"{name} must be a rectangular numeric array") from exc
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not min(a.shape) or not np.all(np.isfinite(a)):
        raise PalaeoError("invalid_matrix", f"{name} must be a nonempty finite observations-by-variables matrix")
    return a


def _summaries(a):
    n = len(a)
    m, sd = np.mean(a), np.std(a, ddof=1)
    q1, med, q3 = np.quantile(a, [.25, .5, .75], method="weibull")
    v, count = np.unique(a, return_counts=True)
    mode = v[count == count.max()]
    z = (a - m) / sd if sd else np.zeros_like(a)
    skew = n**2 / ((n - 1) * (n - 2)) * np.mean(z**3) if n > 2 and sd else np.nan
    kurt = ((n * n * (n + 1) * np.mean(z**4) / (n - 1) - 3 * (n - 1)**2) / ((n - 2) * (n - 3))) if n > 3 and sd else np.nan
    positive = np.all(a > 0)
    return np.array([n, a.min(), a.max(), m, sd / math.sqrt(n), sd**2, sd, med, q1, q3,
                     mode[0] if len(mode) == 1 else np.nan, skew, kurt,
                     np.exp(np.mean(np.log(a))) if positive else np.nan,
                     1 / np.mean(1 / a) if positive else np.nan, 100 * sd / m if m else np.nan])


@operation(domain="univariate", summary="Descriptive statistics and optional basic, percentile or BCa bootstrap intervals",
           conventions=("Use sample variance, corrected skew and excess kurtosis, and p(n+1) quartiles. BCa uses midrank bias and jackknife acceleration.",),
           keywords=("mean", "median", "quantiles", "mode", "skewness", "kurtosis", "coefficient of variation"),
           variants=("bootstrap",), plot="univariate:histogram")
def summary_stats(x, *, bootstrap: Literal["none", "basic", "percentile", "bca"] = "none", n_boot: int = 999,
                  confidence: float = 0.95, seed: int | None = None):
    """Summarize a sample using sample moments, Weibull quartiles and the unique mode.

    Bootstrap intervals omit extrema, sample size and undefined resample statistics.
    Undefined jackknife acceleration leaves the corresponding BCa interval missing.

    >>> import palaeokit as pk
    >>> pk.summary_stats([1, 2, 3, 4, 5]).statistics.row("mean")["estimate"]
    3.0
    """
    option(bootstrap, ("none", "basic", "percentile", "bca"), "bootstrap")
    confidence = _confidence(confidence)
    a = sample(x, 3)
    names = "n min max mean standard_error variance sd median q25 q75 mode skewness kurtosis geometric_mean harmonic_mean cv_percent".split()
    values = _summaries(a)
    fields = {"estimate": values}
    if bootstrap != "none":
        count = check_permutations(n_boot)
        guard_bytes((count + len(a)) * len(values) * 8, "bootstrap statistics")
        rng = np.random.default_rng(used_seed(seed))
        draws = np.asarray([_summaries(rng.choice(a, len(a))) for _ in range(count)])
        jack = np.asarray([_summaries(np.delete(a, j)) for j in range(len(a))]) if bootstrap == "bca" else None
        lower, upper = np.full((2, len(values)), np.nan)
        alpha = (1 - confidence) / 2
        for i in range(3, len(values)):
            d = draws[np.isfinite(draws[:, i]), i]
            if not len(d) or not np.isfinite(values[i]):
                continue
            q = np.array([alpha, 1 - alpha])
            if jack is not None:
                v = jack[:, i].mean() - jack[:, i]
                if not np.isfinite(v).all() or (v @ v) == 0:
                    continue
                acc = np.sum(v**3) / (6 * (v @ v)**1.5)
                bias = stats.norm.ppf((np.sum(d < values[i]) + .5 * np.sum(d == values[i])) / len(d))
                if not np.isfinite(bias):
                    continue
                z = bias + stats.norm.ppf(q)
                q = stats.norm.cdf(bias + z / (1 - acc * z))
            ends = np.quantile(d, q)
            lower[i], upper[i] = 2 * values[i] - ends[::-1] if bootstrap == "basic" else ends
        fields.update(lower=lower, upper=upper)
    return Result("summary_stats", {"statistics": Table(fields, index=names, index_name="metric"),
                  "n": len(a), "values": a, "bootstrap": bootstrap, "confidence": confidence}, headline=("statistics",))


def jzs_t(t, df, effective_n):
    """Rouder et al. (2009) mixture integral using a half-normal reciprocal square root of g."""
    if not np.isfinite(t):
        return math.inf
    q = float(t)**2 / df
    def integrand(u):
        scale = 1 + .5 * effective_n / u**2
        log_bf = .5 * ((df + 1) * (math.log1p(q) - math.log1p(q / scale)) - math.log(scale))
        return math.exp(min(709, log_bf - .5 * u * u)) * math.sqrt(2 / math.pi)
    return quad(integrand, 0, np.inf)[0]


def _signed(a, method, permutations, seed):
    a = a[a != 0]
    if not len(a):
        return {"statistic": 0., "p_value": 1., "exact": True, "n_nonzero": 0}
    ranks = stats.rankdata(np.abs(a))
    w = float(ranks[a > 0].sum())
    shift = abs(2 * w - ranks.sum())
    n = len(a)
    if method == "asymptotic":
        p = float(2 * stats.norm.sf(shift / np.linalg.norm(ranks)))
    elif method == "exact":
        scores = np.rint(2 * ranks).astype(int)
        if n > 128:
            raise PalaeoError("resource_limit", "Exact signed ranks support at most 128 nonzero pairs")
        freq = [1] + [0] * int(scores.sum())
        end = 0
        for score in scores:
            s = int(score)
            for k in range(end, -1, -1):
                freq[k + s] += freq[k]
            end += s
        p = sum(f for k, f in enumerate(freq) if abs(k - ranks.sum()) >= shift) / 2**n
    else:
        count = check_permutations(permutations)
        rng = np.random.default_rng(used_seed(seed))
        exceed = sum(abs(rng.choice([-1, 1], n) @ ranks) >= shift for _ in range(count))
        p = (1 + exceed) / (1 + count)
    return {"statistic": w, "p_value": p, "exact": method == "exact", "n_nonzero": n}


@operation(domain="univariate", summary="One-sample location, single-case Crawford–Howell and binomial proportion tests",
           conventions=("Signed ranks omit zero differences and use midranks. Proportion tests include Clopper-Pearson and Wald limits.",),
           keywords=("student t", "signed ranks", "wilcoxon", "binomial", "Clopper Pearson"), variants=("method",))
def one_sample_test(x, null: float | None = None, *, method: Literal["t", "wilcoxon_exact", "wilcoxon_asymptotic",
                     "crawford_howell", "binomial"] = "t", trials=None, confidence: float = 0.95):
    """Test a sample against a reference. Crawford–Howell compares the single case in null to controls x.

    For a binomial test pass successes as x with trials, or supply individual 0/1 observations.

    >>> import palaeokit as pk
    >>> pk.one_sample_test([1, 2, 3], 2).p_value
    1.0
    """
    confidence = _confidence(confidence)
    option(method, ("t", "wilcoxon_exact", "wilcoxon_asymptotic", "crawford_howell", "binomial"), "method")
    if null is None:
        null = .5 if method == "binomial" else 0.
    if not np.isfinite(null):
        raise PalaeoError("invalid_numeric", "null must be finite")
    if method == "binomial":
        if trials is None:
            a = sample(x, 1)
            if not np.isin(a, [0, 1]).all():
                raise PalaeoError("invalid_counts", "Individual binomial observations must be zero or one")
            k, n = int(sum(a)), len(a)
        else:
            if type(x) is not int or type(trials) is not int or not 0 <= x <= trials or trials <= 0:
                raise PalaeoError("invalid_counts", "Binomial successes and trials must be valid integer counts")
            k, n = x, trials
        if not 0 < null < 1:
            raise PalaeoError("invalid_probability", "The binomial null probability must lie strictly within (0,1)")
        p = k / n
        z = (p - null) / math.sqrt(null * (1 - null) / n)
        test = stats.binomtest(k, n, null)
        ci = test.proportion_ci(confidence)
        half = stats.norm.ppf((1 + confidence) / 2) * math.sqrt(p * (1 - p) / n)
        out = {"n": n, "statistic": z, "p_value": 2 * stats.norm.sf(abs(z)), "p_exact": test.pvalue,
               "proportion": p, "clopper_pearson": [ci.low, ci.high], "wald": [p - half, p + half]}
    else:
        a = sample(x)
        if method.startswith("wilcoxon"):
            out = _signed(a - null, method.split("_")[-1], 0, None)
        else:
            varying(a)
            n = len(a)
            sd = a.std(ddof=1)
            t = ((null - a.mean()) / (sd * math.sqrt(1 + 1 / n)) if method == "crawford_howell"
                 else (a.mean() - null) * math.sqrt(n) / sd)
            out = {"statistic": t, "p_value": 2 * stats.t.sf(abs(t), n - 1), "df": n - 1}
        out["n"] = len(a)
    return Result("one_sample_test", {**out, "method": method, "null": null}, headline=("statistic", "p_value"))


@operation(domain="univariate", summary="Paired Student, permutation, signed-rank and sign tests",
           conventions=("Pair observations by their submitted order. Permutations flip the sign of whole differences. The paired t JZS scale is 1/sqrt(2).",),
           keywords=("matched pairs", "repeated measures", "Wilcoxon", "JZS", "sign flip"), variants=("method",))
def paired_test(x, y, *, method: Literal["t", "permutation", "wilcoxon_exact", "wilcoxon_monte_carlo",
                "wilcoxon_asymptotic", "sign"] = "t", permutations: int = 999, seed: int | None = None):
    """Compare paired observations in x and y. Labelled containers are aligned by sample ID.

    The permutation statistic is mean(x-y). The Student test includes a two-sided JZS Bayes factor.

    >>> import palaeokit as pk
    >>> pk.paired_test([1, 3, 2], [2, 2, 3], method="sign").n
    3
    """
    option(method, ("t", "permutation", "wilcoxon_exact", "wilcoxon_monte_carlo", "wilcoxon_asymptotic", "sign"), "method")
    a, b = two_samples(x, y, 2)
    if len(a) != len(b):
        raise PalaeoError("length_mismatch", "Each observation must have a paired observation")
    if isinstance(x, Container) and isinstance(y, Container):
        x_ids = x.samples if x.values.shape[1] == 1 else x.columns
        y_ids = y.samples if y.values.shape[1] == 1 else y.columns
        if set(x_ids) != set(y_ids):
            raise PalaeoError("sample_mismatch", "Paired sample IDs must match")
        lookup = dict(zip(y_ids, b))
        b = np.array([lookup[i] for i in x_ids])
    d = a - b
    n = len(d)
    if method.startswith("wilcoxon"):
        out = _signed(d, method.removeprefix("wilcoxon_"), permutations, seed)
    elif method == "sign":
        nonzero = int(np.count_nonzero(d))
        k = int(sum(d > 0))
        out = {"statistic": k, "p_value": stats.binomtest(k, nonzero).pvalue if nonzero else 1.,
               "n_nonzero": nonzero, "exact": True}
    elif method == "permutation":
        count = check_permutations(permutations)
        exact = n <= 16 and 2**n - 1 <= count
        rng = np.random.default_rng(used_seed(seed))
        signs = product((-1, 1), repeat=n) if exact else (rng.choice([-1, 1], n) for _ in range(count))
        total = 2**n if exact else count
        exceed = sum(abs(np.dot(s, d)) >= abs(d.sum()) - 1e-13 * sum(abs(d)) for s in signs)
        out = {"statistic": d.mean(), "p_value": (exceed + int(not exact)) / (total + int(not exact)),
               "exact": exact, "permutations": total}
    else:
        varying(d)
        t = d.mean() * math.sqrt(n) / d.std(ddof=1)
        out = {"statistic": t, "p_value": 2 * stats.t.sf(abs(t), n - 1), "df": n - 1, "bf10": jzs_t(t, n - 1, n)}
    return Result("paired_test", {**out, "n": n, "mean_difference": d.mean(), "method": method}, headline=("statistic", "p_value"))


def _lilliefors(a):
    z = stats.norm.cdf((np.sort(a) - a.mean()) / a.std(ddof=1))
    i = np.arange(len(a)) / len(a)
    return max(np.max(z - i), np.max(i + 1 / len(a) - z))


@operation(domain="univariate", summary="Normality tests with fitted-normal Anderson–Darling and Lilliefors calibration",
           conventions=("Anderson-Darling estimates the normal parameters. Lilliefors draws from a fitted normal null and restandardises each sample.",),
           keywords=("normal distribution", "Shapiro Wilk", "Jarque Bera", "goodness of fit"), variants=("method",),
           plot="univariate:qq")
def normality_test(x, *, method: Literal["shapiro_wilk", "anderson_darling", "lilliefors", "jarque_bera"] = "shapiro_wilk",
                   simulations: int = 999, seed: int | None = None):
    """Test a sample for departure from a normal distribution with unspecified parameters.

    Lilliefors simulates the fitted-null statistic and Anderson–Darling uses Stephens' correction.

    >>> import palaeokit as pk
    >>> pk.normality_test([1, 2, 3, 4]).n
    4
    """
    option(method, ("shapiro_wilk", "anderson_darling", "lilliefors", "jarque_bera"), "method")
    a = sample(x, 3)
    n = len(a)
    varying(a)
    if method == "shapiro_wilk":
        s, p = stats.shapiro(a)
    elif method == "jarque_bera":
        s, p = stats.jarque_bera(a)
    elif method == "lilliefors":
        s = _lilliefors(a)
        count = check_permutations(simulations)
        rng = np.random.default_rng(used_seed(seed))
        p = (1 + sum(_lilliefors(rng.standard_normal(n)) >= s for _ in range(count))) / (count + 1)
    else:
        z = (np.sort(a) - a.mean()) / a.std(ddof=1)
        s = -n - np.arange(1, 2 * n, 2) @ (special.log_ndtr(z) + special.log_ndtr(-z[::-1])) / n
        v = s * (1 + .75 / n + 2.25 / n**2)
        if v < .2:
            p = -math.expm1(-13.436 + 101.14 * v - 223.73 * v * v)
        elif v < .34:
            p = -math.expm1(-8.318 + 42.796 * v - 59.938 * v * v)
        elif v < .6:
            p = math.exp(.9177 - 4.279 * v - 1.38 * v * v)
        else:
            p = math.exp(1.2937 - 5.709 * v + .0186 * v * v) if v < 100 else 0.
    return Result("normality_test", {"method": method, "statistic": s, "p_value": p, "n": n, "values": a},
                  headline=("statistic", "p_value"))


def _dixon(a):
    n = len(a)
    omit = 0 if n <= 7 else (1 if n <= 13 else 2)
    gap = 1 if n <= 10 else 2
    s = np.sort(a)
    lo = (s[gap] - s[0]) / (s[-1 - omit] - s[0]) if s[-1 - omit] > s[0] else 0.
    hi = (s[-1] - s[-1 - gap]) / (s[-1] - s[omit]) if s[-1] > s[omit] else 0.
    return max(lo, hi), int(np.argmin(a) if lo > hi else np.argmax(a))


@operation(domain="univariate", summary="Grubbs, Dixon Q and Rosner generalized ESD outlier tests",
           conventions=("Dixon tests both extremes with sample-size-specific ratios. Generalised ESD retains removals through the last critical exceedance.",),
           keywords=("outliers", "extreme value", "masking", "studentized deviate"), variants=("method",),
           plot="univariate:histogram")
def outlier_test(x, *, method: Literal["grubbs", "dixon", "rosner"] = "grubbs", max_outliers: int = 1,
                 confidence: float = 0.95, simulations: int = 999, seed: int | None = None):
    """Identify potential outliers under normal sampling, retaining original zero-based observation indices.

    Rosner includes all candidates through the last critical exceedance, including masked candidates.

    >>> import palaeokit as pk
    >>> pk.outlier_test([0,1,1,1,12]).indices
    (4,)
    """
    option(method, ("grubbs", "dixon", "rosner"), "method")
    a = sample(x, 3)
    varying(a)
    n = len(a)
    alpha = 1 - _confidence(confidence)
    if method == "dixon":
        if n > 30:
            raise PalaeoError("invalid_sample_size", "Dixon ratios apply for 3 to 30 observations")
        s, idx = _dixon(a)
        count = check_permutations(simulations)
        rng = np.random.default_rng(used_seed(seed))
        p = (1 + sum(_dixon(rng.standard_normal(n))[0] >= s for _ in range(count))) / (count + 1)
        out = {"statistic": s, "p_value": p, "indices": [idx] if p < alpha else []}
    else:
        k = max_outliers if method == "rosner" else 1
        if type(k) is not int or not 1 <= k <= n - 2:
            raise PalaeoError("invalid_option", "max_outliers must leave at least two observations")
        ids = np.arange(n)
        removed, scores, limits = [], [], []
        for _ in range(k):
            m = len(ids)
            d = abs(a[ids] - a[ids].mean())
            sd = a[ids].std(ddof=1)
            if sd == 0:
                break
            j = int(d.argmax())
            scores.append(d[j] / sd)
            removed.append(int(ids[j]))
            t = stats.t.isf(alpha / (2 * m), m - 2)
            limits.append((m - 1) * t / math.sqrt(m * (m - 2 + t * t)))
            ids = np.delete(ids, j)
        last = max((i + 1 for i, (s, c) in enumerate(zip(scores, limits)) if s > c), default=0)
        s = scores[0]
        denom = (n - 1)**2 - n * s * s
        p = min(1., 2 * n * stats.t.sf(s * math.sqrt(n * (n - 2) / denom), n - 2)) if denom > 0 else 0.
        out = {"statistic": s, "p_value": p if method == "grubbs" else None, "indices": removed[:last],
               "candidates": removed, "statistics": scores, "critical": limits}
    return Result("outlier_test", {**out, "n": n, "values": a, "method": method}, headline=("statistic", "indices"))


def _two_group_null(a, b, score, observed, count, seed):
    count = check_permutations(count)
    pool = np.r_[a, b]
    n, na = len(pool), len(a)
    space = math.comb(n, na)
    exact = space <= min(10000, count + 1)
    rng = np.random.default_rng(used_seed(seed))
    draws = combinations(range(n), na) if exact else (rng.choice(n, na, replace=False) for _ in range(count))
    exceed = 0
    for ids in draws:
        mask = np.zeros(n, dtype=bool)
        mask[list(ids)] = True
        s = score(pool[mask], pool[~mask])
        exceed += s >= observed - 1e-12 * max(1, abs(observed)) if np.isfinite(observed) else np.isinf(s)
    total = space if exact else count
    return {"p_permutation": (exceed + int(not exact)) / (total + int(not exact)), "permutations": total, "exact": exact}


@operation(domain="univariate", summary="Compare group variances or coefficients of variation",
           conventions=("For permutation F, centre each group at its own mean. Relative-scale Fligner-Killeen uses observations divided by their group mean.",),
           keywords=("F ratio", "permutation", "Levene", "Brown Forsythe", "Bartlett", "Fligner Killeen"),
           variants=("method",))
def variance_test(x, y, *, method: Literal["f", "levene", "brown_forsythe", "bartlett", "fligner_killeen_cv"] = "f",
                  permutations: int = 0, seed: int | None = None):
    """Compare scale in two independent samples. F permutation recentres each sample before reassignment.

    The CV test uses mean-standardized observations and Fligner–Killeen median-centred rank scores.

    >>> import palaeokit as pk
    >>> pk.variance_test([1,2,3],[2,3,4]).statistic
    1.0
    """
    option(method, ("f", "levene", "brown_forsythe", "bartlett", "fligner_killeen_cv"), "method")
    a, b = two_samples(x, y, 2)
    varying(a)
    varying(b)
    extra = {}
    if permutations and method != "f":
        raise PalaeoError("invalid_option", "Centred permutations are available for the variance ratio")
    if method == "f":
        ratio = a.var(ddof=1) / b.var(ddof=1)
        df = [len(a) - 1, len(b) - 1]
        s, p = ratio, min(1., 2 * min(stats.f.cdf(ratio, *df), stats.f.sf(ratio, *df)))
        if permutations:
            def departure(u, v):
                a2, b2 = u.var(ddof=1), v.var(ddof=1)
                return abs(math.log(a2 / b2)) if min(a2, b2) > 0 else math.inf
            extra = _two_group_null(a - a.mean(), b - b.mean(), departure, abs(math.log(ratio)), permutations, seed)
    elif method == "bartlett":
        s, p = stats.bartlett(a, b)
    elif method == "fligner_killeen_cv":
        if min(a.mean(), b.mean()) <= 0:
            raise PalaeoError("nonpositive_mean", "Comparing coefficients of variation requires positive means")
        s, p = stats.fligner(a / a.mean(), b / b.mean(), center="median")
    else:
        s, p = stats.levene(a, b, center="mean" if method == "levene" else "median")
    if not np.isfinite(s):
        raise PalaeoError("degenerate_test", "The group scale statistic is undefined")
    return Result("variance_test", {"method": method, "statistic": s, "p_value": p, "n": len(a) + len(b), **extra},
                  headline=("statistic", "p_value"))


def _bm(a, b):
    ranks = stats.rankdata(np.r_[a, b])
    la, lb = ranks[:len(a)] - stats.rankdata(a), ranks[len(a):] - stats.rankdata(b)
    pa, pb = la / len(b), lb / len(a)
    delta = .5 - pa.mean()
    va, vb = pa.var(ddof=1) / len(a), pb.var(ddof=1) / len(b)
    if va + vb == 0:
        return (math.copysign(math.inf, delta) if delta else 0.), math.inf
    return delta / math.sqrt(va + vb), (va + vb)**2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))


def _anderson(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return stats.anderson_ksamp([a, b])


@operation(domain="univariate", summary="Two-sample distribution tests with optional studentized or empirical-CDF permutations",
           conventions=("The Brunner-Munzel permutation refits the studentized placement statistic. Mood assigns median ties to the lower group.",),
           keywords=("Kolmogorov Smirnov", "Anderson Darling", "Brunner Munzel", "Mood median"), variants=("method",))
def distribution_test(x, y, *, method: Literal["ks", "anderson_darling", "brunner_munzel", "mood_median"] = "ks",
                      permutations: int = 0, seed: int | None = None):
    """Test two independent distributions, their relative effect, or their medians.

    For KS, Anderson–Darling and Brunner–Munzel, permutations calibrate the chosen statistic.

    >>> import palaeokit as pk
    >>> pk.distribution_test([1,2,3],[4,5,6]).statistic
    1.0
    """
    option(method, ("ks", "anderson_darling", "brunner_munzel", "mood_median"), "method")
    a, b = two_samples(x, y, 2)
    varying(np.r_[a, b])
    extra = {}
    if method == "ks":
        s, p = stats.ks_2samp(a, b)
        def score(u, v):
            vals = np.sort(np.r_[u, v])
            return np.max(abs(np.searchsorted(np.sort(u), vals, side="right") / len(u)
                              - np.searchsorted(np.sort(v), vals, side="right") / len(v)))
    elif method == "anderson_darling":
        res = _anderson(a, b)
        s, p = res.statistic, res.pvalue
        def score(u, v):
            return float(_anderson(u, v).statistic)
    elif method == "brunner_munzel":
        s, df = _bm(a, b)
        p = 2 * stats.t.sf(abs(s), df)
        extra["df"] = df
        def score(u, v):
            return abs(_bm(u, v)[0])
    else:
        try:
            s, p, mid, table = stats.median_test(a, b, correction=False)
        except ValueError as exc:
            raise PalaeoError("degenerate_table", "Median split has an empty margin") from exc
        extra.update(median=mid, counts=table)
    if permutations:
        if method == "mood_median":
            raise PalaeoError("invalid_option", "Mood's median uses a contingency-table approximation")
        extra.update(_two_group_null(a, b, score, abs(s) if method == "brunner_munzel" else s, permutations, seed))
    return Result("distribution_test", {"method": method, "statistic": s, "p_value": p, "n": len(a) + len(b), **extra},
                  headline=("statistic", "p_value"))


@operation(domain="univariate", summary="Correlation, partial correlation, Lovell proportionality or covariance between columns",
           conventions=("Pearson BF uses the integrated Jeffreys alternative. Partial correlations condition on the remaining columns. Lovell phi is directional.",),
           keywords=("Pearson", "Spearman", "Kendall", "partial correlation", "Jeffreys Bayes factor", "compositional"),
           variants=("method",), plot="univariate:association")
def correlation(x, y=None, *, method: Literal["pearson", "spearman", "kendall", "partial", "phi", "covariance"] = "pearson"):
    """Estimate pairwise associations in an observations-by-variables table or two vectors.

    Partial correlations condition on every other column. Lovell phi uses the variance of log ratios
    divided by the variance of the reference CLR variable, so the matrix is directional.

    >>> import palaeokit as pk
    >>> round(pk.correlation([1,2,3], [3,2,1]).statistic, 6)
    -1.0
    """
    option(method, ("pearson", "spearman", "kendall", "partial", "phi", "covariance"), "method")
    a = matrix(x) if y is None else np.column_stack(two_samples(x, y, 2 if method == "covariance" else 3))
    n, k = a.shape
    if n < (2 if method == "covariance" else 3) or k < 2:
        raise PalaeoError("invalid_matrix", "Insufficient variables or observations for the requested association")
    labels = list(x.columns) if isinstance(x, Container) and y is None else [f"v{i + 1}" for i in range(k)]
    if method == "phi":
        if np.any(a <= 0):
            raise PalaeoError("nonpositive_values", "Lovell phi requires strictly positive compositional parts")
        a = np.log(a)
        a -= a.mean(axis=1, keepdims=True)
    if method != "covariance" and np.any(np.ptp(a, axis=0) == 0):
        raise PalaeoError("zero_variance", "Every variable must vary")
    guard_bytes(32 * k * k, "pairwise association matrices")
    r, p, bf = np.eye(k), np.full((k, k), np.nan), np.full((k, k), np.nan)
    if method == "covariance":
        r = np.cov(a.T)
    elif method == "partial":
        if n <= k or np.linalg.matrix_rank(a - a.mean(axis=0)) < k:
            raise PalaeoError("rank_deficient", "Partial correlation needs a full-rank covariance and positive residual df")
        precision = np.linalg.inv(np.cov(a.T))
        r = -precision / np.sqrt(np.outer(precision.diagonal(), precision.diagonal()))
        np.fill_diagonal(r, 1)
        for i, j in combinations(range(k), 2):
            v = abs(r[i, j])
            p[i, j] = p[j, i] = 2 * stats.t.sf(v * math.sqrt((n - k) / (1 - v * v)), n - k) if v < 1 else 0.
    elif method == "phi":
        for i in range(k):
            r[i] = np.var(a - a[:, [i]], axis=0, ddof=1) / np.var(a[:, i], ddof=1)
    else:
        test = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[method]
        for i, j in combinations(range(k), 2):
            val, tail = test(a[:, i], a[:, j])
            r[i, j] = r[j, i] = val
            p[i, j] = p[j, i] = tail
            if method == "pearson":
                factor = .5 * math.sqrt(math.pi) * math.exp(special.gammaln((n + 1) / 2) - special.gammaln((n + 2) / 2))
                bf[i, j] = bf[j, i] = factor * special.hyp2f1((2 * n - 3) / 4, (2 * n - 1) / 4, (n + 2) / 2, min(1., val * val))
    def table(v):
        return Table({name: v[:, i] for i, name in enumerate(labels)}, index=labels, index_name="variable")
    return Result("correlation", {"coefficients": table(r), "p_values": table(p), "bf10": table(bf) if method == "pearson" else None,
                  "statistic": r[0, 1], "p_value": p[0, 1], "n": n, "method": method}, headline=("coefficients",))


def _fisher_table(table):
    """Exact conditional probability ordering by multivariate hypergeometric row allocations."""
    tab = np.asarray(table, dtype=int)
    if tab.shape[1] > tab.shape[0]:
        tab = tab.T
    rows, columns = list(map(int, tab.sum(1))), list(map(int, tab.sum(0)))
    if sum(tab.shape) > 256 or sum(rows) > 10000:
        raise PalaeoError("resource_limit", "Exact table enumeration exceeds its size limit")
    limit = min(LIMITS["permutations"], 1000000)
    observed, norm = 1, 1
    caps = columns.copy()
    for row, data in zip(rows[:-1], tab[:-1]):
        norm *= math.comb(sum(caps), row)
        observed *= math.prod(math.comb(c, int(v)) for c, v in zip(caps, data))
        caps = [c - int(v) for c, v in zip(caps, data)]

    nodes = 0
    def visit(i, caps, weight):
        nonlocal nodes
        nodes += 1
        if nodes > limit:
            raise PalaeoError("resource_limit", "Exact Fisher table enumeration exceeded its allocation budget")
        if weight > observed:
            return 0
        if i == len(rows) - 1:
            return weight
        total = 0
        def allocate(j, left, remain, w):
            nonlocal total, nodes
            if j == len(caps) - 1:
                if 0 <= left <= caps[j]:
                    total += visit(i + 1, remain + [caps[j] - left], w * math.comb(caps[j], left))
                return
            low = max(0, left - sum(caps[j + 1:]))
            for v in range(low, min(left, caps[j]) + 1):
                nodes += 1
                if nodes > limit:
                    raise PalaeoError("resource_limit", "Exact Fisher table enumeration exceeded its allocation budget")
                factor = w * math.comb(caps[j], v)
                if factor <= observed:
                    allocate(j + 1, left - v, remain + [caps[j] - v], factor)
        allocate(0, rows[i], [], weight)
        return total

    return observed / norm, visit(0, columns, 1) / norm


@operation(domain="univariate", summary="Contingency tables, fixed-margin tests, multinomial goodness of fit and count-ratio intervals",
           conventions=("Fisher exact orders fixed-margin tables by conditional probability. Escarguel ratio-of-counts limits use the arcsine-normal simulation.",),
           keywords=("chi square", "Cramer's V", "Fisher exact", "Yates", "G test", "Escarguel", "adjusted residuals"), variants=("method",),
           plot="univariate:counts")
def contingency(x, *, method: Literal["chi_square", "yates", "monte_carlo", "g_test", "fisher", "ratio_counts"] = "chi_square",
                probabilities=None, simulations: int = 999, confidence: float = 0.95, seed: int | None = None):
    """Test a contingency table with nonnegative integer counts, or a one-way goodness-of-fit vector.

    ratio_counts takes (a,b,c) and returns (a+c)/(b+c) with the Escarguel arcsine Monte Carlo interval.

    >>> import palaeokit as pk
    >>> pk.contingency([[2,2],[2,2]]).statistic
    0.0
    """
    option(method, ("chi_square", "yates", "monte_carlo", "g_test", "fisher", "ratio_counts"), "method")
    a = matrix(x)
    if np.any(a >= 2**53):
        raise PalaeoError("invalid_counts", "Integer counts must be representable exactly by float64")
    if (a < 0).any() or np.any(a != np.floor(a)):
        raise PalaeoError("invalid_counts", "Counts must be nonnegative integers")
    n = int(a.sum())
    if n == 0:
        raise PalaeoError("empty_table", "The table contains no observations")
    if method == "ratio_counts":
        if a.size != 3 or min(a.shape) != 1:
            raise PalaeoError("invalid_counts", "The ratio requires the three counts [a,b,c]")
        az, bz, cz = a.ravel()
        if bz + cz == 0:
            raise PalaeoError("zero_denominator", "The count ratio has a zero denominator")
        count = check_permutations(simulations)
        alpha = 1 - _confidence(confidence)
        rng = np.random.default_rng(used_seed(seed))
        guard_bytes(48 * count, "ratio-of-counts Monte Carlo")
        ang = np.arcsin(np.sqrt(np.array([az, cz]) / n))
        freq = np.sin(rng.normal(ang, 1 / (2 * math.sqrt(n)), (count, 2)))**2
        ratio = (az + cz) / (bz + cz)
        bounds = np.quantile(freq.sum(axis=1) / (1 - freq[:, 0]), [alpha / 2, 1 - alpha / 2])
        return Result("contingency", {"method": method, "statistic": ratio, "interval": bounds, "n": n, "counts": a},
                      headline=("statistic", "interval"))
    if min(a.shape) == 1:
        if method not in ("chi_square", "g_test"):
            raise PalaeoError("invalid_table", "This method requires a two-dimensional contingency table")
        freq = a.ravel()
        prob = np.ones(len(freq)) / len(freq) if probabilities is None else finite_vector(probabilities, "probabilities")
        if len(prob) != len(freq) or np.any(prob <= 0) or not np.isclose(prob.sum(), 1):
            raise PalaeoError("invalid_probability", "Expected probabilities must be positive and sum to one")
        res = stats.power_divergence(freq, f_exp=prob * n, lambda_="log-likelihood" if method == "g_test" else "pearson")
        out = {"statistic": res.statistic, "p_value": res.pvalue, "df": len(freq) - 1, "expected": prob * n}
    else:
        if np.any(a.sum(0) == 0) or np.any(a.sum(1) == 0):
            raise PalaeoError("empty_margin", "Every table margin must be positive")
        if method == "yates" and a.shape != (2, 2):
            raise PalaeoError("invalid_table", "This method requires a two-by-two table")
        exp = np.outer(a.sum(1), a.sum(0)) / n
        pearson = np.sum((a - exp)**2 / exp)
        s, p, df, _ = stats.chi2_contingency(a, correction=method == "yates", lambda_="log-likelihood" if method == "g_test" else "pearson")
        if method == "fisher":
            s, p = stats.fisher_exact(a) if a.shape == (2, 2) else _fisher_table(a)
        if method == "monte_carlo":
            count = check_permutations(simulations)
            rng = np.random.default_rng(used_seed(seed))
            null = stats.random_table(a.sum(1).astype(int), a.sum(0).astype(int), seed=rng)
            exceed = sum(np.sum((null.rvs() - exp)**2 / exp) >= pearson - 1e-12 for _ in range(count))
            p = (exceed + 1) / (count + 1)
        var = exp * (1 - a.sum(axis=1, keepdims=True) / n) * (1 - a.sum(axis=0) / n)
        out = {"statistic": s, "p_value": p, "df": df, "expected": exp, "adjusted_residuals": (a - exp) / np.sqrt(var),
               "cramers_v": math.sqrt(pearson / (n * min(a.shape[0] - 1, a.shape[1] - 1)))}
    return Result("contingency", {**out, "method": method, "n": n, "counts": a}, headline=("statistic", "p_value"))
