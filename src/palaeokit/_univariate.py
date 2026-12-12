"""Assumption-aware, labelled comparisons of two or more groups of continuous values."""

import math
from fractions import Fraction
from itertools import combinations, islice
from typing import Literal

import numpy as np
from scipy import stats

from ._data import Container, Measurements, group_labels, pick_columns, vector
from ._errors import LIMITS, PalaeoError, option
from ._registry import operation, used_seed
from ._result import Result, Table

ALTERNATIVES = ("two_sided", "less", "greater")
ALTERNATIVE_TEXT = {"two_sided": "two-sided", "less": "x below y", "greater": "x above y"}
NORMALITY_ALPHA = 0.01
TIE_TOLERANCE = 1e-9


# ---------------------------------------------------------------------------------------------------------------------
# Inputs

def finite_vector(x, name):
    """vector(), with integers beyond float range refused like any other non-finite value."""
    try:
        return vector(x, name)
    except OverflowError as exc:
        raise PalaeoError("invalid_numeric", f"{name} must contain finite real numbers") from exc


def two_samples(x, y, minimum):
    """Two validated finite samples, each with at least `minimum` values."""
    xs, ys = finite_vector(x, "x"), finite_vector(y, "y")
    for name, values in (("x", xs), ("y", ys)):
        if len(values) < minimum:
            raise PalaeoError("insufficient_observations", f"Sample {name} needs at least {minimum} values", sample=name,
                              n=len(values))
    return xs, ys


def grouped_values(x, groups, data, op):
    """(values, labels, sorted group names, warnings) from a value sequence and groups, or data= with names."""
    warnings = []
    if data is not None:
        if not isinstance(data, Measurements):
            raise PalaeoError("wrong_kind", f"{op} data= must be a Measurements table",
                              hint="Declare it with measurements(x) or read_past(path, kind='measurements').")
        if not isinstance(x, str):
            raise PalaeoError("invalid_call", f"With data=, name the variable as a string; variables are {list(data.columns)}")
        (column,), warnings = pick_columns(data, (x,), ("x",))
        values = data.values[:, column]
        if np.isnan(values).any():
            missing = [data.samples[i] for i in np.flatnonzero(np.isnan(values))]
            raise PalaeoError("missing_values", f"{op} found declared missing values in {x!r}",
                              hint="Remove those samples first with exclude(data, samples, reason=...).", samples=missing)
        labels = group_labels(groups, data, len(values))
    else:
        if isinstance(x, str):
            raise PalaeoError("invalid_call", f"{op} got a variable name without data=",
                              hint="Pass data=<Measurements> with a variable name, or pass the values directly.")
        values = finite_vector(x, "x")
        labels = group_labels(groups, x if isinstance(x, Container) else None, len(values))
    order = sorted(set(labels))
    if len(order) < 2:
        raise PalaeoError("too_few_groups", f"{op} needs at least two groups", groups=order)
    return np.asarray(values, dtype=float), np.asarray(labels, dtype=object), order, warnings


def group_summary(samples, names):
    rows = {"n": [], "mean": [], "sd": [], "median": [], "min": [], "max": []}
    for values in samples:
        rows["n"].append(len(values))
        rows["mean"].append(float(np.mean(values)))
        rows["sd"].append(float(np.std(values, ddof=1)) if len(values) > 1 else math.nan)
        rows["median"].append(float(np.median(values)))
        rows["min"].append(float(np.min(values)))
        rows["max"].append(float(np.max(values)))
    return Table(rows, index=names, index_name="group")


def values_table(samples, names):
    """Every analysed value with its group label, for plots and audit."""
    return Table({"group": [name for name, sample in zip(names, samples) for _ in sample],
                  "value": np.concatenate(samples)}, index_name="observation")


def shapiro(values, name):
    """Shapiro-Wilk check of one sample as a diagnostic record (None when not computable)."""
    if len(values) < 3 or len(values) > 5000 or np.ptp(values) == 0:
        return {"group": name, "W": None, "p_value": None,
                "note": "not computed: needs 3 to 5000 values that are not all equal"}
    result = stats.shapiro(values)
    return {"group": name, "W": float(result.statistic), "p_value": float(result.pvalue), "note": None}


def normality_warnings(checks, suggestion):
    flagged = [check["group"] for check in checks if check["p_value"] is not None and check["p_value"] < NORMALITY_ALPHA]
    if not flagged:
        return []
    return [{"code": "non_normal", "message": f"Shapiro-Wilk p < {NORMALITY_ALPHA} for {', '.join(map(str, flagged))}; "
                                              f"the normal-theory p-value may be unreliable ({suggestion})",
             "details": {"groups": flagged}}]


def _p_from_t(t, df, alternative):
    if alternative == "two_sided":
        return float(min(1.0, 2 * stats.t.sf(abs(t), df)))
    return float(stats.t.cdf(t, df) if alternative == "less" else stats.t.sf(t, df))


def _alternative(alternative):
    return option(alternative, ALTERNATIVES, "alternative")


def _confidence(confidence):
    if isinstance(confidence, bool) or not isinstance(confidence, float) or not 0 < confidence < 1:
        raise PalaeoError("invalid_option", "confidence must be a float strictly between 0 and 1")
    return confidence


# ---------------------------------------------------------------------------------------------------------------------
# Two-sample tests

@operation(domain="univariate", summary="Two-sample t-test (Welch or Student) with interval, group summaries and assumption checks",
           keywords=("t-test", "t test", "welch", "student", "compare means", "two groups", "difference in means",
                     "parametric", "two-sample"),
           conventions=("statistic t = (mean(x) - mean(y)) / SE; 'less' and 'greater' refer to mean(x) - mean(y), as in R t.test",
                        "welch: SE^2 = var_x/n_x + var_y/n_y, Welch-Satterthwaite df; student: pooled variance, df = n_x + n_y - 2",
                        "variances with N-1; interval for the mean difference at `confidence`, one-sided intervals are half-open",
                        "checks: Shapiro-Wilk per group and the F ratio of variances (R var.test), warned at p < 0.01"),
           variants=("variance", "alternative"), plot="univariate:groups")
def t_test(x, y, *, variance: Literal["welch", "student"] = "welch",
           alternative: Literal["two_sided", "less", "greater"] = "two_sided", confidence: float = 0.95):
    """Two-sample t-test for a difference in means, labelled with its assumptions and their checks.

    Welch's test (the default) does not assume equal variances; `variance="student"` pools them.
    Both assume independent observations and approximately normal sampling distributions of the means.
    The result checks normality (Shapiro-Wilk per group) and the variance ratio and warns when either is
    clearly violated (p < 0.01); with small samples those checks have little power, and with skewed data
    or outliers `mann_whitney` or `permutation_test` may suit better.

    Fields: `test`, `statistic` (t), `df`, `p_value`, `alternative`, `mean_difference` (x minus y),
    `interval`, `groups` (n, mean, sd, median, min, max), `checks`, `assumptions`, `n`.

    Cohen's d uses the pooled standard deviation. The two-sided JZS BF10 uses the pooled t, effective
    sample size and a Cauchy prior of scale sqrt(1/2), including when variance="welch".

    >>> import palaeokit as pk
    >>> r = pk.t_test([5.1, 4.9, 5.6, 5.8, 6.0], [6.5, 6.9, 7.1, 6.2, 7.4])
    >>> round(r.statistic, 4), round(r.df, 3), round(r.p_value, 5)
    (-4.4967, 7.996, 0.00201)
    """
    option(variance, ("welch", "student"), "variance")
    _alternative(alternative)
    confidence = _confidence(confidence)
    xs, ys = two_samples(x, y, 2)
    nx, ny = len(xs), len(ys)
    mx, my = float(xs.mean()), float(ys.mean())
    vx, vy = float(xs.var(ddof=1)), float(ys.var(ddof=1))
    if variance == "welch":
        se_x, se_y = vx / nx, vy / ny
        se = math.sqrt(se_x + se_y)
        df = (se_x + se_y) ** 2 / (se_x ** 2 / (nx - 1) + se_y ** 2 / (ny - 1)) if se > 0 else math.nan
    else:
        df = nx + ny - 2
        pooled = ((nx - 1) * vx + (ny - 1) * vy) / df
        se = math.sqrt(pooled * (1 / nx + 1 / ny))
    if se < 10 * np.finfo(float).eps * max(abs(mx), abs(my)) or se == 0:
        raise PalaeoError("zero_variance", "Both samples are (essentially) constant; the t statistic is undefined",
                          hint="Report the values directly; no sampling variation is observed.")
    difference = mx - my
    t = difference / se
    p = _p_from_t(t, df, alternative)
    if alternative == "two_sided":
        q = float(stats.t.ppf(1 - (1 - confidence) / 2, df))
        interval = [difference - q * se, difference + q * se]
    else:
        q = float(stats.t.ppf(confidence, df))
        interval = [-math.inf, difference + q * se] if alternative == "less" else [difference - q * se, math.inf]
    normality = [shapiro(xs, "x"), shapiro(ys, "y")]
    ratio = vx / vy if vy > 0 else math.inf
    if vx > 0 and vy > 0:
        f_low = stats.f.cdf(ratio, nx - 1, ny - 1)
        ratio_p = float(min(1.0, 2 * min(f_low, stats.f.sf(ratio, nx - 1, ny - 1))))
    else:
        ratio_p = None
    checks = {"normality": normality,
              "variance_ratio": {"ratio": ratio, "p_value": ratio_p, "test": "F test of var(x)/var(y) = 1 (R var.test), two-sided"}}
    warnings = normality_warnings(normality, "consider mann_whitney or permutation_test")
    if variance == "student" and (ratio_p is None or ratio_p < NORMALITY_ALPHA):
        warnings.append({"code": "unequal_variances",
                         "message": "The variance ratio differs clearly from 1 (F-test p < 0.01); the pooled Student test is "
                                    "unreliable, use variance='welch'", "details": {"ratio": ratio}})
    name = "Welch two-sample t-test" if variance == "welch" else "Student two-sample t-test (pooled variance)"
    assumptions = ("independent observations within and between samples",
                   "approximately normal sampling distribution of each mean",
                   "equal variances" if variance == "student" else "variances may differ (Welch-Satterthwaite df)")
    from ._sample_tests import jzs_t
    pooled_sd = math.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    d = difference / pooled_sd
    pooled_t = d / math.sqrt(1 / nx + 1 / ny)
    return Result("t_test", {
        "cohens_d": d, "bf10": jzs_t(pooled_t, nx + ny - 2, nx * ny / (nx + ny)),
        "test": name, "variance": variance, "alternative": alternative, "statistic": t, "df": df, "p_value": p,
        "mean_difference": difference, "standard_error": se, "confidence": confidence, "interval": interval,
        "n": nx + ny, "groups": group_summary([xs, ys], ["x", "y"]), "assumptions": assumptions, "checks": checks,
        "values": values_table([xs, ys], ["x", "y"])},
        warnings=warnings,
        diagnostics=[{"code": "assumption_checks",
                      "message": "Checked: Shapiro-Wilk normality per sample and the F ratio of variances; not checked: "
                                 "independence, which follows from the design"}],
        headline=("statistic", "df", "p_value", "mean_difference", "interval"))


def _location(values, statistic):
    return values.mean(axis=-1) if statistic == "mean_difference" else np.median(values, axis=-1)


def _extreme(null, observed, alternative):
    tolerance = TIE_TOLERANCE * max(1.0, abs(observed))
    if alternative == "two_sided":
        return np.abs(null) >= abs(observed) - tolerance
    if alternative == "less":
        return null <= observed + tolerance
    return null >= observed - tolerance


@operation(domain="univariate", summary="Two-sample permutation test of a difference in means or medians, exact when small",
           keywords=("permutation", "randomisation", "randomization", "exact test", "resampling", "two groups",
                     "difference in means", "difference in medians", "nonparametric", "monte carlo"),
           conventions=("statistic = location(x) - location(y), location the mean or the median (named by `statistic`)",
                        "null: all splits of the pooled values into groups of the observed sizes are equally likely",
                        "exact enumeration of all C(n, n_x) splits when that number is at most `permutations`; p = count/C",
                        "otherwise Monte Carlo with p = (b + 1)/(m + 1); 'as extreme' allows a 1e-9 relative tolerance "
                        "for floating-point ties; two_sided compares |statistic|"),
           variants=("statistic", "alternative"), plot="univariate:groups")
def permutation_test(x, y, *, statistic: Literal["mean_difference", "median_difference"] = "mean_difference",
                     alternative: Literal["two_sided", "less", "greater"] = "two_sided", permutations: int = 9999,
                     seed: int | None = None):
    """Two-sample permutation (randomisation) test of a difference in means or medians.

    Assumes only that the observations are exchangeable between groups under the null hypothesis of
    identical distributions; it makes no normality assumption. When the number of distinct splits of
    the pooled data is at most `permutations`, every split is enumerated and the p-value is exact
    (`exact=True`); otherwise `permutations` random splits give a Monte Carlo p-value (b + 1)/(m + 1).

    Fields: `test`, `statistic_name`, `statistic` (observed difference x minus y), `p_value`, `exact`,
    `permutations` (splits evaluated), `alternative`, `groups`, `assumptions`, `n`.

    >>> import palaeokit as pk
    >>> r = pk.permutation_test([1.1, 2.3, 1.9], [3.0, 3.4, 2.8, 3.9], seed=1)
    >>> r.exact, r.permutations, round(r.p_value, 4)
    (True, 35, 0.0286)
    """
    option(statistic, ("mean_difference", "median_difference"), "statistic")
    _alternative(alternative)
    if isinstance(permutations, bool) or not isinstance(permutations, (int, np.integer)) or not 1 <= permutations <= LIMITS["permutations"]:
        raise PalaeoError("invalid_option", f"permutations must be an integer from 1 to {LIMITS['permutations']}")
    xs, ys = two_samples(x, y, 1)
    pooled = np.concatenate([xs, ys])
    n, nx = len(pooled), len(xs)
    observed = float(_location(xs, statistic) - _location(ys, statistic))
    total = math.comb(n, nx)
    if np.ptp(pooled) == 0:
        raise PalaeoError("all_tied", "All values are equal; every split gives the same statistic and the test is uninformative")
    if total <= permutations:
        exact = True
        splits, count, rows = combinations(range(n), nx), 0, max(1, 2_000_000 // n)
        while True:
            chosen = np.asarray(list(islice(splits, rows)), dtype=np.int64).reshape(-1, nx)
            if not len(chosen):
                break
            mask = np.zeros((len(chosen), n), dtype=bool)
            mask[np.arange(len(chosen))[:, None], chosen] = True
            first = pooled[chosen]
            second = np.broadcast_to(pooled, (len(chosen), n))[~mask].reshape(len(chosen), n - nx)
            null = _location(first, statistic) - _location(second, statistic)
            count += int(_extreme(null, observed, alternative).sum())
        p, evaluated = count / total, total
    else:
        exact = False
        rng = np.random.default_rng(used_seed(seed))
        count, done, chunk = 0, 0, max(1, 2_000_000 // n)
        while done < permutations:
            size = min(chunk, permutations - done)
            shuffled = rng.permuted(np.broadcast_to(pooled, (size, n)), axis=1)
            null = _location(shuffled[:, :nx], statistic) - _location(shuffled[:, nx:], statistic)
            count += int(_extreme(null, observed, alternative).sum())
            done += size
        p, evaluated = (count + 1) / (permutations + 1), permutations
    word = "means" if statistic == "mean_difference" else "medians"
    return Result("permutation_test", {
        "test": f"Two-sample permutation test of the difference in {word}" + (" (exact enumeration)" if exact else " (Monte Carlo)"),
        "statistic_name": statistic, "alternative": alternative, "statistic": observed, "p_value": p, "exact": exact,
        "permutations": evaluated, "distinct_splits": total, "n": n, "groups": group_summary([xs, ys], ["x", "y"]),
        "values": values_table([xs, ys], ["x", "y"]),
        "assumptions": ("observations exchangeable between groups under the null (identical distributions)",
                        "independent observations; no normality assumption")},
        diagnostics=[{"code": "exchangeability", "message": "Not checked: exchangeability, which follows from the design "
                      "(randomised allocation or independent random samples)"}],
        headline=("statistic", "p_value", "exact", "permutations"))


def _ranks(values):
    return stats.rankdata(values, method="average")


def _tie_sizes(values):
    _, counts = np.unique(values, return_counts=True)
    return counts[counts > 1]


def _u_distribution(m, n):
    """Exact null frequencies of the Mann-Whitney U for sample sizes m and n without ties (integer counts)."""
    # Generating function prod_{i=1..m} (1 - q^(n+i)) / (1 - q^i), expanded with exact integers.
    size = m * n + 1
    poly = [0] * size
    poly[0] = 1
    for i in range(1, m + 1):
        k = n + i
        for u in range(size - 1, k - 1, -1):
            poly[u] -= poly[u - k]
        for u in range(i, size):
            poly[u] += poly[u - i]
    return poly


def _u_cdf(u, poly, total):
    if u < 0:
        return 0.0
    return float(Fraction(sum(poly[:int(u) + 1]), total))


@operation(domain="univariate", summary="Mann-Whitney U (Wilcoxon rank-sum) test, exact or normal with named corrections",
           keywords=("mann-whitney", "wilcoxon", "rank sum", "u test", "nonparametric", "two groups", "ranks",
                     "median", "stochastic dominance", "two-sample"),
           conventions=("U = sum of x ranks - n_x(n_x+1)/2 with mid-ranks for ties (R wilcox.test's W)",
                        "exact: permutation distribution of U without ties; two-sided p = min(1, 2 min(P(U<=u), P(U>=u)))",
                        "normal: z = (U - n_x n_y/2 - c)/sigma with the tie-corrected variance; continuity correction "
                        "c = 0.5 sign (R correct=TRUE) unless correct=False",
                        "auto: exact when there are no ties and both samples have fewer than 50 values (R's rule), else normal",
                        "effect size: probability of superiority U/(n_x n_y) and rank-biserial 2U/(n_x n_y) - 1"),
           variants=("alternative", "method", "correct"), plot="univariate:groups")
def mann_whitney(x, y, *, alternative: Literal["two_sided", "less", "greater"] = "two_sided",
                 method: Literal["auto", "exact", "normal"] = "auto", correct: bool = True):
    """Mann-Whitney U test (Wilcoxon rank-sum test) for a shift between two independent samples.

    Tests whether values in x tend to be larger or smaller than values in y (stochastic ordering); it
    is a test of medians only if both distributions have the same shape. The exact p-value is used for
    small samples without ties; otherwise the normal approximation, with the tie-corrected variance and,
    unless `correct=False`, a continuity correction. `method="exact"` refuses data with ties rather than
    silently switching.

    Fields: `test`, `statistic` (U for x), `p_value`, `method` (as used), `z` (normal only),
    `probability_superiority`, `rank_biserial`, `groups`, `ties`, `assumptions`, `n`.

    >>> import palaeokit as pk
    >>> r = pk.mann_whitney([1.1, 2.3, 1.9, 2.0], [3.0, 3.4, 2.8, 3.9, 2.5])
    >>> r.statistic, r.method, round(r.p_value, 5)
    (0.0, 'exact', 0.01587)
    """
    _alternative(alternative)
    option(method, ("auto", "exact", "normal"), "method")
    if not isinstance(correct, bool):
        raise PalaeoError("invalid_option", "correct must be True or False")
    xs, ys = two_samples(x, y, 1)
    nx, ny = len(xs), len(ys)
    pooled = np.concatenate([xs, ys])
    if np.ptp(pooled) == 0:
        raise PalaeoError("all_tied", "All values are tied; ranks carry no information and the test is undefined")
    ranks = _ranks(pooled)
    u = float(ranks[:nx].sum() - nx * (nx + 1) / 2)
    ties = _tie_sizes(pooled)
    used = method
    if method == "auto":
        used = "exact" if len(ties) == 0 and nx < 50 and ny < 50 else "normal"
    if used == "exact" and len(ties):
        raise PalaeoError("ties_present", "The exact null distribution assumes no ties; the data contain tied values",
                          hint="Use method='normal' (tie-corrected), or permutation_test.", tie_groups=len(ties))
    z = None
    if used == "exact":
        poly = _u_distribution(nx, ny)
        total = math.comb(nx + ny, nx)
        k = int(round(u))
        lower = _u_cdf(k, poly, total)
        upper = 1.0 - _u_cdf(k - 1, poly, total)
        if alternative == "two_sided":
            p = min(1.0, 2 * (upper if u > nx * ny / 2 else lower))
        else:
            p = lower if alternative == "less" else upper
    else:
        n = nx + ny
        sigma = math.sqrt((nx * ny / 12) * ((n + 1) - float(np.sum(ties ** 3 - ties)) / (n * (n - 1))))
        centred = u - nx * ny / 2
        correction = 0.0
        if correct:
            correction = (math.copysign(0.5, centred) if centred != 0 else 0.0) if alternative == "two_sided" else (
                0.5 if alternative == "greater" else -0.5)
        z = (centred - correction) / sigma
        if alternative == "two_sided":
            p = float(2 * min(stats.norm.cdf(z), stats.norm.sf(z)))
        else:
            p = float(stats.norm.cdf(z) if alternative == "less" else stats.norm.sf(z))
        p = min(1.0, p)
    superiority = u / (nx * ny)
    label = ("exact null distribution" if used == "exact" else
             "normal approximation, tie-corrected variance" + (", continuity correction" if correct else ", no continuity correction"))
    diagnostics = [{"code": "method_used", "message": f"p-value from the {label}"}]
    if method == "auto" and used == "normal" and len(ties):
        diagnostics.append({"code": "ties", "message": f"{len(ties)} groups of tied values; the exact distribution does not apply"})
    return Result("mann_whitney", {
        "test": "Mann-Whitney U test (Wilcoxon rank-sum)", "alternative": alternative, "method": used, "correct": correct,
        "statistic": u, "p_value": p, "z": z, "probability_superiority": superiority, "rank_biserial": 2 * superiority - 1,
        "ties": int(len(ties)), "n": nx + ny, "groups": group_summary([xs, ys], ["x", "y"]),
        "values": values_table([xs, ys], ["x", "y"]),
        "assumptions": ("independent observations within and between samples",
                        "a location (median) interpretation needs both distributions to share a shape; otherwise the test "
                        "concerns P(X > Y)")},
        diagnostics=diagnostics, headline=("statistic", "p_value", "method", "rank_biserial"))


# ---------------------------------------------------------------------------------------------------------------------
# k-sample tests

ADJUSTMENTS = ("holm", "bonferroni", "none")


def adjust_p(p, method):
    """Holm (step-down, monotone, as R p.adjust), Bonferroni or no adjustment."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if method == "none" or m == 0:
        return p.copy()
    if method == "bonferroni":
        return np.minimum(1.0, p * m)
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adjusted
    return out


def _pairs(order):
    return [(i, j) for i in range(len(order)) for j in range(i + 1, len(order))]


@operation(domain="univariate", summary="Kruskal-Wallis rank test across groups with tie correction and Dunn post hoc comparisons",
           keywords=("kruskal-wallis", "kruskal", "rank", "nonparametric anova", "groups", "dunn", "post hoc",
                     "multiple comparisons", "k samples", "compare groups"),
           conventions=("H = [12/(N(N+1)) sum R_i^2/n_i - 3(N+1)] / [1 - sum(t^3 - t)/(N^3 - N)] with mid-ranks; "
                        "chi-square on k-1 df (R kruskal.test)",
                        "Dunn: z = (mean rank_j - mean rank_i)/sqrt((N(N+1)/12 - sum(t^3-t)/(12(N-1)))(1/n_i + 1/n_j)); "
                        "two-sided p (dunn.test altp=TRUE), adjusted across all k(k-1)/2 pairs",
                        "holm adjustment is R p.adjust's monotone step-down; groups ordered by sorted label; pair 'b - a'"),
           variants=("adjust",), plot="univariate:groups")
def kruskal_wallis(x, groups, *, data=None, adjust: Literal["holm", "bonferroni", "none"] = "holm"):
    """Kruskal-Wallis rank test of whether k groups come from the same distribution, with Dunn's post hoc tests.

    The rank-based analogue of one-way ANOVA: it needs no normality, but a location interpretation
    needs groups of similar shape and spread. Pass the values and a `groups` sequence of labels, or
    `data=` a Measurements table with the variable name and a metadata column name. Dunn's pairwise
    z-tests use the pooled ranks and are adjusted for multiplicity (`adjust`, default Holm).

    Fields: `test`, `statistic` (H), `df`, `p_value`, `groups` (n, mean rank and summaries), `posthoc`
    (pair, z, p_value, p_adjusted), `adjust`, `ties`, `assumptions`, `n`.

    >>> import palaeokit as pk
    >>> r = pk.kruskal_wallis([2.1, 2.5, 1.9, 3.2, 3.6, 3.0, 4.1, 4.4, 4.0], ["a"] * 3 + ["b"] * 3 + ["c"] * 3)
    >>> round(r.statistic, 4), r.df, round(r.p_value, 5)
    (7.2, 2, 0.02732)
    """
    option(adjust, ADJUSTMENTS, "adjust")
    values, labels, order, warnings = grouped_values(x, groups, data, "kruskal_wallis")
    n = len(values)
    if np.ptp(values) == 0:
        raise PalaeoError("all_tied", "All values are tied; ranks carry no information and the test is undefined")
    ranks = _ranks(values)
    ties = _tie_sizes(values)
    tie_term = float(np.sum(ties ** 3 - ties))
    sizes = np.asarray([np.sum(labels == g) for g in order], dtype=float)
    rank_sums = np.asarray([ranks[labels == g].sum() for g in order])
    h = (12 * float(np.sum(rank_sums ** 2 / sizes)) / (n * (n + 1)) - 3 * (n + 1)) / (1 - tie_term / (n ** 3 - n))
    df = len(order) - 1
    p = float(stats.chi2.sf(h, df))
    mean_ranks = rank_sums / sizes
    variance = n * (n + 1) / 12 - tie_term / (12 * (n - 1))
    pairs = _pairs(order)
    z = np.asarray([(mean_ranks[j] - mean_ranks[i]) / math.sqrt(variance * (1 / sizes[i] + 1 / sizes[j])) for i, j in pairs])
    raw = 2 * stats.norm.sf(np.abs(z))
    posthoc = Table({"group_1": [order[j] for i, j in pairs], "group_2": [order[i] for i, j in pairs], "z": z,
                     "p_value": raw, "p_adjusted": adjust_p(raw, adjust)},
                    index=[f"{order[j]} - {order[i]}" for i, j in pairs], index_name="pair")
    samples = [values[labels == g] for g in order]
    summary = group_summary(samples, order)
    summary = Table({**{name: summary[name] for name in summary.names}, "mean_rank": mean_ranks}, index=order, index_name="group")
    if np.any(sizes == 1):
        warnings = warnings + [{"code": "singleton_group", "message": "At least one group has a single value; its comparisons have very low power"}]
    return Result("kruskal_wallis", {
        "test": "Kruskal-Wallis rank-sum test", "statistic": h, "df": df, "p_value": p, "adjust": adjust,
        "ties": int(len(ties)), "n": n, "groups": summary, "posthoc": posthoc, "values": values_table(samples, order),
        "assumptions": ("independent observations within and between groups",
                        "a location interpretation needs groups of similar distribution shape and spread")},
        warnings=warnings,
        diagnostics=[{"code": "posthoc", "message": f"Dunn z-tests on pooled ranks, two-sided, {adjust} adjustment over "
                      f"{len(pairs)} pairs"}],
        headline=("statistic", "df", "p_value", "posthoc"))


def levene(samples):
    """Brown-Forsythe (median-centred) Levene test: one-way ANOVA F on |x - median| (R car::leveneTest default)."""
    deviations = [np.abs(sample - np.median(sample)) for sample in samples]
    f, df1, df2 = _oneway(deviations)[:3]
    return {"statistic": f, "df": [df1, df2], "p_value": None if f is None else float(stats.f.sf(f, df1, df2)),
            "test": "Levene (Brown-Forsythe, median-centred)"}


def _oneway(samples):
    sizes = np.asarray([len(s) for s in samples], dtype=float)
    pooled = np.concatenate(samples)
    grand = pooled.mean()
    means = np.asarray([s.mean() for s in samples])
    between = float(np.sum(sizes * (means - grand) ** 2))
    within = float(sum(np.sum((s - s.mean()) ** 2) for s in samples))
    df1, df2 = len(samples) - 1, len(pooled) - len(samples)
    f = None if within == 0 or df2 == 0 else (between / df1) / (within / df2)
    return f, df1, df2, between, within, means, sizes


@operation(domain="univariate", summary="One-way ANOVA with F, sums of squares, eta squared, Tukey HSD and variance checks",
           keywords=("anova", "analysis of variance", "one-way", "f test", "tukey", "hsd", "post hoc", "compare means",
                     "groups", "multiple comparisons", "parametric"),
           conventions=("F = (SS_between/(k-1)) / (SS_within/(N-k)); eta_squared = SS_between/SS_total",
                        "Tukey HSD: diff = mean_j - mean_i for pair 'b - a', q = |diff|/sqrt(MSE/2 (1/n_i + 1/n_j)), p from the "
                        "studentised range on (k, N-k), interval diff +/- q(conf; k, N-k) sqrt(MSE/2 (1/n_i + 1/n_j)) (R TukeyHSD)",
                        "checks: Levene (median-centred, Brown-Forsythe), Bartlett, Shapiro-Wilk on residuals; warned at p < 0.01",
                        "groups ordered by sorted label"),
           plot="univariate:groups")
def anova(x, groups, *, data=None, confidence: float = 0.95):
    """One-way analysis of variance across k groups, with Tukey HSD comparisons and assumption checks.

    Assumes independent observations, normal residuals and equal variances. The result checks equal
    variances (Levene, Brown-Forsythe form, and Bartlett) and residual normality (Shapiro-Wilk) and warns
    when they are clearly violated (p < 0.01); `kruskal_wallis` is the rank-based alternative. Pass the
    values and a `groups` sequence, or `data=` a Measurements table with the variable and a metadata
    column name.

    Fields: `test`, `statistic` (F), `df` ([between, within]), `p_value`, `sums_of_squares`,
    `mean_square_error`, `eta_squared`, `tukey` (pair, diff, lower, upper, p_adjusted), `groups`,
    `checks`, `assumptions`, `n`.

    Additional fields give omega_squared, the Welch F test, random-effects variance components and
    ICC, and the fixed-effect JZS bf10 with prior scale 0.5 on orthonormal factor contrasts.

    >>> import palaeokit as pk
    >>> r = pk.anova([2.1, 2.5, 1.9, 3.2, 3.6, 3.0, 4.1, 4.4, 4.0], ["a"] * 3 + ["b"] * 3 + ["c"] * 3)
    >>> round(r.statistic, 3), r.df, round(r.eta_squared, 4)
    (39.261, (2, 6), 0.929)
    """
    confidence = _confidence(confidence)
    values, labels, order, warnings = grouped_values(x, groups, data, "anova")
    samples = [values[labels == g] for g in order]
    f, df1, df2, between, within, means, sizes = _oneway(samples)
    if df2 == 0:
        raise PalaeoError("insufficient_observations", "Every group has a single value; there are no within-group degrees of freedom")
    if within == 0:
        raise PalaeoError("zero_variance", "There is no variation within groups; F and the Tukey intervals are undefined",
                          hint="Report the group values directly.")
    p = float(stats.f.sf(f, df1, df2))
    mse = within / df2
    k = len(order)
    pairs = _pairs(order)
    diff = np.asarray([means[j] - means[i] for i, j in pairs])
    se = np.asarray([math.sqrt(mse / 2 * (1 / sizes[i] + 1 / sizes[j])) for i, j in pairs])
    q_crit = float(stats.studentized_range.ppf(confidence, k, df2))
    tukey = Table({"group_1": [order[j] for i, j in pairs], "group_2": [order[i] for i, j in pairs], "diff": diff,
                   "lower": diff - q_crit * se, "upper": diff + q_crit * se,
                   "p_adjusted": [float(stats.studentized_range.sf(abs(d) / s, k, df2)) for d, s in zip(diff, se)]},
                  index=[f"{order[j]} - {order[i]}" for i, j in pairs], index_name="pair")
    residuals = np.concatenate([s - s.mean() for s in samples])
    variances = levene(samples)
    if all(len(s) >= 2 for s in samples) and all(np.var(s) > 0 for s in samples):
        result = stats.bartlett(*samples)
        bartlett = {"statistic": float(result.statistic), "df": k - 1, "p_value": float(result.pvalue), "test": "Bartlett"}
    else:
        bartlett = {"statistic": None, "df": k - 1, "p_value": None, "test": "Bartlett",
                    "note": "not computed: needs every group to have at least two values that are not all equal"}
    checks = {"levene": variances, "bartlett": bartlett, "residual_normality": shapiro(residuals, "residuals")}
    if variances["p_value"] is not None and variances["p_value"] < NORMALITY_ALPHA:
        warnings = warnings + [{"code": "unequal_variances",
                                "message": "Levene's test rejects equal variances (p < 0.01); F and Tukey p-values may be "
                                           "unreliable (consider kruskal_wallis)"}]
    warnings = warnings + normality_warnings([checks["residual_normality"]], "consider kruskal_wallis")
    if np.any(sizes == 1):
        warnings = warnings + [{"code": "singleton_group", "message": "At least one group has a single value; it adds no within-group information"}]
    summary = group_summary(samples, order)
    from ._factorial import oneway_extensions
    return Result("anova", {
        **oneway_extensions(values, labels, order, samples, between, within, sizes),
        "test": "One-way analysis of variance", "statistic": f, "df": (df1, df2), "p_value": p,
        "sums_of_squares": {"between": between, "within": within, "total": between + within},
        "mean_square_error": mse, "eta_squared": between / (between + within), "confidence": confidence,
        "n": len(values), "groups": summary, "tukey": tukey, "checks": checks, "values": values_table(samples, order),
        "assumptions": ("independent observations", "normally distributed residuals", "equal variances among groups")},
        warnings=warnings,
        diagnostics=[{"code": "assumption_checks",
                      "message": "Checked: equal variances (Levene, Bartlett) and residual normality (Shapiro-Wilk); not checked: "
                                 "independence, which follows from the design"}],
        headline=("statistic", "df", "p_value", "eta_squared", "tukey"))
