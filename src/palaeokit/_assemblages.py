"""Richness across quadrats, taxonomic structure and comparative abundance distributions."""

import math
from itertools import combinations
from typing import Literal

import numpy as np

from ._data import Counts, Occurrences, as_container, require_nonempty, square_guard
from ._diversity import _fisher_alpha_row, _row_index
from ._errors import PalaeoError, option
from ._permute import check_permutations
from ._registry import operation, used_seed
from ._result import Result, Table


@operation(
    conventions=("Chao2 uses the finite-sample bias-corrected incidence form. The bootstrap sums taxon absence probabilities across quadrats.",),
    domain="diversity",
    summary="Incidence-based Chao2, first and second jackknife and bootstrap richness",
    keywords=("quadrat", "incidence", "richness", "jackknife", "chao2", "bootstrap"),
)
def incidence_richness(x):
    """Estimate pooled richness across sampling units from species incidence frequencies.

    >>> import palaeokit as pk
    >>> pk.incidence_richness(pk.counts([[1,0],[1,1]])).jack1
    2.5
    """
    table = as_container(x, (Counts, Occurrences), "incidence_richness")
    m = len(table)
    if m < 2:
        raise PalaeoError(
            "insufficient_samples", "Incidence extrapolation requires at least two sampling units"
        )
    f = np.count_nonzero(table.values, axis=0)
    f = f[f > 0]
    s, q1, q2 = len(f), int((f == 1).sum()), int((f == 2).sum())
    chao = s + (m - 1) / m * q1 * (q1 - 1) / (2 * (q2 + 1))
    fields = {
        "observed": s,
        "units": m,
        "uniques": q1,
        "duplicates": q2,
        "chao2": chao,
        "jack1": s + (m - 1) / m * q1,
        "jack2": s + (2 * m - 3) / m * q1 - (m - 2) ** 2 / (m * (m - 1)) * q2,
        "bootstrap": s + float(np.sum((1 - f / m) ** m)),
    }
    return Result("incidence_richness", fields, headline=("observed", "chao2", "jack1", "jack2", "bootstrap"))


@operation(
    conventions=("Pool in supplied row order. ln(E) = H - ln(S) with natural logarithms.",),
    domain="diversity",
    summary="Cumulative richness, Shannon entropy and evenness along a sample sequence",
    keywords=("SHE", "Buzas", "Hayek", "gradient", "assemblage"),
    plot="diversity:she",
)
def she(x):
    """Accumulate counts in supplied row order and report ln S, H, and ln E = H − ln S.

    >>> import palaeokit as pk
    >>> pk.she(pk.counts([[1,0],[0,1]])).table["richness"].tolist()
    [1, 2]
    """
    from scipy.special import entr

    table = as_container(x, (Counts,), "she")
    counts = np.cumsum(table.values, axis=0, dtype=float)
    n = counts.sum(axis=1)
    if n[0] == 0:
        raise PalaeoError("empty_samples", "SHE is undefined until the first specimen is observed")
    s = np.count_nonzero(counts, axis=1)
    h = entr(counts / n[:, None]).sum(axis=1)
    out = Table(
        {"total": n, "richness": s, "ln_s": np.log(s), "shannon": h, "ln_e": h - np.log(s)},
        index=table.samples,
        index_name="sample",
    )
    return Result("she", {"table": out}, headline=("table",))


@operation(
    conventions=("Delta includes conspecific pairs at distance zero. The funnel samples taxon sets of equal richness without replacement.",),
    domain="diversity",
    summary="Taxonomic diversity and distinctness with richness-conditioned sampling funnels",
    keywords=("clarke", "warwick", "taxonomy", "delta", "lambda", "funnel"),
    plot="diversity:distinctness",
)
def taxonomic_distinctness(
    x, taxonomy: dict, *, simulations: int = 0, confidence: float = 0.95, seed: int | None = None
):
    """Compute Δ, Δ*, Δ+ and Λ+ from species-to-broader-rank paths in a common taxonomic pool.

    >>> import palaeokit as pk
    >>> pk.taxonomic_distinctness(pk.counts([[1,1]], taxa=["a","b"]), {"a":["G"],"b":["G"]}).table["delta_plus"].tolist()
    [1.0]
    """
    table = as_container(x, (Counts, Occurrences), "taxonomic_distinctness")
    require_nonempty(table, "taxonomic_distinctness")
    if not isinstance(taxonomy, dict) or not set(table.taxa) <= set(taxonomy):
        raise PalaeoError("taxon_mismatch", "The reference taxonomy must include every sample taxon")
    labels = list(taxonomy)
    paths = [taxonomy[k] for k in labels]
    if any(
        not isinstance(p, (tuple, list)) or not p or any(not isinstance(v, str) or not v for v in p)
        for p in paths
    ):
        raise PalaeoError(
            "invalid_taxonomy", "Supply a path of named ranks, from genus outwards, for each species"
        )
    if len(set(map(len, paths))) != 1:
        raise PalaeoError("invalid_taxonomy", "All paths need the same number of ranks")
    square_guard(len(labels), 3, "Taxonomic path distances")
    dist = np.zeros((len(labels), len(labels)))
    for i, j in combinations(range(len(labels)), 2):
        # Complete ancestral suffixes disambiguate repeated lower-rank names.
        level = next(
            (k + 1 for k in range(len(paths[i])) if tuple(paths[i][k:]) == tuple(paths[j][k:])),
            len(paths[i]) + 1,
        )
        dist[i, j] = dist[j, i] = level
    if not 0 < confidence < 1:
        raise PalaeoError("invalid_confidence", "confidence must be inside (0,1)")
    if simulations:
        check_permutations(simulations)
        rng = np.random.default_rng(used_seed(seed))
    lookup = {s: i for i, s in enumerate(labels)}
    sub = np.asarray([lookup[s] for s in table.taxa])
    rows = []
    for xrow in table.values:
        positive = xrow > 0
        count = xrow[positive].astype(float)
        s, n = len(count), count.sum()
        if s < 2:
            raise PalaeoError(
                "insufficient_taxa", "Distinctness requires at least two observed taxa per sample"
            )
        pair = np.triu_indices(s, 1)
        d = dist[np.ix_(sub[positive], sub[positive])][pair]
        weights = (count[:, None] * count)[pair]
        row = {
            "richness": s,
            "delta": float(d @ weights / (n * (n - 1) / 2)),
            "delta_star": float(d @ weights / weights.sum()),
            "delta_plus": d.mean(),
            "lambda_plus": d.var(),
        }
        if simulations:
            draws = np.empty((simulations, 2))
            for b in range(simulations):
                chosen = rng.choice(len(labels), s, replace=False)
                dd = dist[np.ix_(chosen, chosen)][pair]
                draws[b] = dd.mean(), dd.var()
            bounds = np.quantile(draws, [(1 - confidence) / 2, (1 + confidence) / 2], axis=0)
            for j, key in enumerate(("delta_plus", "lambda_plus")):
                row[key + "_lower"], row[key + "_upper"] = bounds[:, j]
        rows.append(row)
    out = Table({k: [r[k] for r in rows] for k in rows[0]}, index=table.samples, index_name="sample")
    return Result(
        "taxonomic_distinctness",
        {"table": out, "pool_size": len(labels), "simulations": simulations},
        headline=("table",),
    )


def index_variance(row, name):
    n = float(sum(row))
    p = np.asarray(row, dtype=float)
    p = p[p > 0] / n
    if n < 2:
        raise PalaeoError("insufficient_specimens", "Diversity variances require at least two individuals")
    if name == "shannon":
        logp = np.log(p)
        return max(0.0, (p @ logp**2 - (p @ logp) ** 2) / n + (len(p) - 1) / (2 * n * n))
    d = p @ p
    return max(0.0, (4 * (n - 2) * sum(p**3) + 2 * d - 2 * (2 * n - 3) * d * d) / (n * (n - 1)))


def analytical_interval(row, name, estimate, z):
    """Normal intervals for diversity, Colwell's asymmetric intervals for estimated richness."""
    positive = np.asarray(row, dtype=float)
    positive = positive[positive > 0]
    n, s = positive.sum(), len(positive)
    if name in ("shannon", "gini_simpson", "dominance"):
        half = z * math.sqrt(index_variance(row, name))
        return estimate - half, estimate + half
    if name == "fisher_alpha":
        if not np.isfinite(estimate):
            return math.nan, math.inf
        x = n / (n + estimate)
        sensitivity = s / estimate - x
        variance = estimate * (math.log1p(x) - x * (1 - x)) / sensitivity**2
        half = z * math.sqrt(variance)
        return estimate - half, estimate + half
    f1, f2 = (int(np.sum(positive == k)) for k in (1, 2))
    factor = (n - 1) / n
    unseen = estimate - s
    if unseen <= 0:
        absence = np.exp(-positive)
        p = absence.mean()
        variance = np.sum(absence * (1 - absence)) - (positive @ absence) ** 2 / n
        half = z * math.sqrt(max(0.0, variance))
        return max(s, (s - half) / (1 - p)), (s + half) / (1 - p)
    if f2 == 0:
        variance = unseen + factor**2 * (f1 * (2 * f1 - 1) ** 2 - f1**4 / estimate) / 4
    elif name == "chao1_classic":
        r = f1 / f2
        variance = f2 * (factor * r * r / 2 + factor**2 * (r**3 + r**4 / 4))
    else:
        variance = (
            unseen
            + factor**2 * f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
            + factor**2 * f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4)
        )
    spread = math.exp(z * math.sqrt(math.log1p(variance / unseen**2)))
    return s + unseen / spread, s + unseen * spread


@operation(
    conventions=("Hutcheson uses the small-sample subtraction from Shannon. Permutations preserve sample totals and pooled taxon counts.",),
    domain="diversity",
    summary="Hutcheson Shannon, Brower Simpson and fixed-margin tests between two assemblages",
    keywords=("diversity test", "hutcheson", "brower", "permutation", "simpson"),
    variants=("method",),
)
def diversity_test(
    x,
    *,
    method: Literal["hutcheson", "brower", "permutation"] = "hutcheson",
    index: str = "shannon",
    permutations: int = 999,
    seed: int | None = None,
):
    """Compare two rows of specimen counts. Permutations condition on both sample and taxon totals.

    >>> import palaeokit as pk
    >>> pk.diversity_test(pk.counts([[3,2],[2,3]])).p_value
    1.0
    """
    from scipy.stats import t

    option(method, ("hutcheson", "brower", "permutation"), "method")
    table = as_container(x, (Counts,), "diversity_test")
    require_nonempty(table, "diversity_test")
    if len(table) != 2:
        raise PalaeoError("sample_count", "A diversity comparison needs exactly two samples")
    a, b = table.values
    totals = table.values.sum(axis=1)
    if method == "permutation":
        option(index, ("shannon", "gini_simpson", "richness"), "index")
        obs = _row_index(index, a) - _row_index(index, b)
        pool = a + b
        nfirst = int(totals[0])
        requested = check_permutations(permutations)
        # Distinct labelled specimen allocations are equiprobable, including repeated count vectors.
        m = math.comb(int(sum(totals)), min(totals)) if sum(totals) < 100 else requested + 2
        exact = m <= min(10000, requested + 1)
        if exact:
            labels = np.repeat(np.arange(len(pool)), pool)
            draws = (
                np.bincount(labels[list(c)], minlength=len(pool))
                for c in combinations(range(len(labels)), nfirst)
            )
            ndraw = m
        else:
            rng = np.random.default_rng(used_seed(seed))
            draws = (
                rng.multivariate_hypergeometric(pool, nfirst, method="marginals") for _ in range(requested)
            )
            ndraw = requested
        extreme = sum(
            abs(_row_index(index, v) - _row_index(index, pool - v)) >= abs(obs) - 1e-14 for v in draws
        )
        p = extreme / ndraw if exact else (1 + extreme) / (1 + ndraw)
        return Result(
            "diversity_test",
            {
                "method": method,
                "index": index,
                "statistic": obs,
                "p_value": p,
                "n": totals,
                "exact": exact,
                "permutations": ndraw,
            },
            headline=("statistic", "p_value"),
        )
    measure = "shannon" if method == "hutcheson" else "dominance"
    est = np.asarray([_row_index(measure, v) for v in (a, b)])
    if method == "hutcheson":
        est -= (np.count_nonzero(table.values, axis=1) - 1) / (2 * totals)
    var = np.asarray([index_variance(v, measure) for v in (a, b)])
    if var.sum() == 0:
        raise PalaeoError("zero_variance", "Both diversity estimates have zero sampling variance")
    obs = (est[0] - est[1]) / math.sqrt(var.sum())
    df = var.sum() ** 2 / np.sum(var**2 / totals)
    return Result(
        "diversity_test",
        {
            "method": method,
            "statistic": obs,
            "p_value": 2 * t.sf(abs(obs), df),
            "df": df,
            "estimates": est,
            "variances": var,
            "n": totals,
            "exact": False,
            "permutations": 0,
        },
        headline=("statistic", "p_value"),
    )


def _logseries_octaves(starts, alpha, n, richness):
    """Integrate Fisher's logarithmic series over each octave in bounded space."""
    from scipy.integrate import quad

    rate = math.log1p(alpha / n)  # -log(x), including when x rounds to 1.
    normalizer = math.log1p(n / alpha)
    expected = []
    for i, start in enumerate(starts):
        lower = start * rate
        last = i == len(starts) - 1

        def integrand(r):
            # Sum exp(-rate*k)/k by integrating exp(-k*t) from rate to infinity.
            # At t = rate*exp(r), the finite geometric sum contributes 1 - exp(-start*t).
            offset = lower * math.expm1(r)
            t = rate + offset / start
            weight = 1.0 if last else -math.expm1(-lower - offset)
            return math.exp(-offset) * (t / -math.expm1(-t)) * weight

        # Factoring out exp(-lower) keeps quadrature relative even for rare octaves.
        # Beyond the integration limit the decaying exponential is below exp(-50).
        mass, _ = quad(integrand, 0.0, math.log1p(50.0 / lower), epsabs=0.0, epsrel=1e-12)
        expected.append(richness * math.exp(-lower) * mass / normalizer)
    return np.asarray(expected)


def _broken_stick_exact(n, expected, observed_stat):
    """Conditional Dirichlet-multinomial upper tail over equally likely positive compositions."""
    s = len(expected)
    if n - s <= 1:
        return 1.0
    # Bound both the combinatorial count and the amount of sorting within each draw.
    allocations = 1
    for j in range(1, min(s - 1, n - s) + 1):
        allocations = allocations * (n - j) // j
        if allocations * s > 50_000:
            return None
    extreme = 0
    for cuts in combinations(range(1, n), s - 1):
        ranked = np.sort(np.diff((0, *cuts, n)))[::-1]
        stat = float(np.sum((ranked - expected) ** 2 / expected))
        extreme += stat >= observed_stat or math.isclose(stat, observed_stat, rel_tol=1e-13)
    return extreme / allocations


@operation(
    conventions=("Geometric and broken stick describe ranks. Logseries and lognormal describe octave frequencies. Broken-stick inference conditions on observing every taxon.",),
    domain="diversity",
    summary="Rank-abundance and octave fits for four species abundance distributions",
    keywords=("SAD", "geometric", "logseries", "Preston", "MacArthur", "broken stick"),
    variants=("model",),
    plot="diversity:sad",
)
def sad_fit(x, model: Literal["geometric", "logseries", "lognormal", "broken_stick"] = "geometric"):
    """Fit one assemblage. The goodness-of-fit table identifies rank or octave units and fitted counts.

    The last octave pools the upper tail. For broken sticks, `pearson_reference_p_value` uses
    fixed mean rank frequencies. The model `p_value` conditions on all taxa being observed and
    enumerates positive labelled compositions when their count times richness is at most 50,000.
    Larger enumerations yield None. Censuses with at most one specimen beyond richness give 1.

    >>> import palaeokit as pk
    >>> round(pk.sad_fit([8,4,2,1], "geometric").parameters["ratio"], 8)
    0.5
    """
    from scipy.stats import chi2, norm

    table = as_container(x, (Counts,), "sad_fit")
    option(model, ("geometric", "logseries", "lognormal", "broken_stick"), "model")
    if len(table) != 1:
        raise PalaeoError("sample_count", "Fit one assemblage at a time")
    v = np.sort(table.values[0][table.values[0] > 0].astype(float))[::-1]
    if len(v) < 2:
        raise PalaeoError("insufficient_taxa", "At least two taxa are required for a rank distribution")
    n, s = int(table.values[0].sum()), len(v)
    if model in {"geometric", "broken_stick"}:
        ranks = np.arange(s)
        if model == "broken_stick":
            expected = (n / s) * np.cumsum(1 / np.arange(s, 0, -1))[::-1]
            params = {}
        else:
            slope, intercept = np.polyfit(ranks, np.log(v), 1)
            expected = np.exp(slope * ranks)
            expected *= n / expected.sum()
            params = {"ratio": math.exp(slope), "log_intercept": math.log(expected[0]),
                      "regression_log_intercept": float(intercept)}
        observed = v
        labels = list(range(1, s + 1))
        estimated = int(model == "geometric")
        unit = "rank"
    else:
        classes = [int(count).bit_length() - 1 for count in v]
        observed = np.bincount(classes)
        if model == "logseries":
            if n == s:
                raise PalaeoError("unidentifiable_distribution", "All singletons give an unbounded Fisher alpha")
            alpha = _fisher_alpha_row(n, s)
            prob = n / (n + alpha)
            starts = [1 << j for j in range(len(observed))]
            expected = _logseries_octaves(starts, alpha, n, s)
            params = {"alpha": alpha, "x": prob, "log_x": -math.log1p(alpha / n)}
            estimated = 1
        else:
            if np.ptp(v) == 0:
                raise PalaeoError("unidentifiable_distribution", "A lognormal scale requires varying abundances")
            logs = np.log2(v)
            mu, sigma = float(logs.mean()), float(logs.std())
            edges = np.r_[-np.inf, (np.arange(1, len(observed)) - mu) / sigma, np.inf]
            params = {"mean_log2": mu, "sd_log2": sigma}
            estimated = 2
            expected = s * np.where(edges[:-1] >= 0, -np.diff(norm.sf(edges)), np.diff(norm.cdf(edges)))
        labels = list(range(1, len(observed) + 1))
        unit = "octave"
    if np.any(expected <= 0):
        raise PalaeoError("numeric_range", "An expected class frequency is numerically zero")
    df = len(observed) - 1 - estimated
    stat = float(np.sum((observed - expected) ** 2 / expected))
    warnings = []
    if df <= 0 or min(expected) < 5:
        warnings.append(
            {
                "code": "sparse_gof",
                "message": "Sparse classes or low degrees of freedom limit the chi-square approximation",
            }
        )
    reference_p = float(chi2.sf(stat, df)) if df > 0 else None
    fields = {
        "model": model,
        "parameters": params,
        "table": Table({"observed": observed, "expected": expected}, index=labels, index_name=unit),
        "statistic": stat,
        "df": df,
        "p_value": reference_p,
    }
    diagnostics = []
    if model == "broken_stick":
        fields["pearson_reference_p_value"] = reference_p
        fields["p_value"] = _broken_stick_exact(n, expected, stat)
        diagnostics.append({
            "code": "broken_stick_reference",
            "message": "The Pearson chi-square reference treats mean rank frequencies as fixed. "
                       "MacArthur proportions vary among communities. The model p-value uses the exact "
                       "conditional distribution given all taxa were observed, when enumeration fits the budget.",
            "details": {"exact_available": fields["p_value"] is not None},
        })
    return Result("sad_fit", fields, warnings=warnings, diagnostics=diagnostics,
                  headline=("model", "statistic", "p_value"))
