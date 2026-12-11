"""Factorial designs, within-subject contrasts, blocked ranks and covariance adjustment."""

import math
from itertools import combinations
from typing import Literal

import numpy as np
from scipy import linalg, stats

from ._data import Container, group_labels
from ._errors import PalaeoError, guard_bytes, option
from ._permute import check_permutations, sample_schedule
from ._registry import operation
from ._result import Result, Table
from ._sample_tests import _signed, matrix, sample
from ._univariate import adjust_p


def _factor(labels, n, name):
    labels = np.array(group_labels(labels, n=n, name=name))
    levels, codes = np.unique(labels, return_inverse=True)
    if len(levels) < 2:
        raise PalaeoError("too_few_groups", f"Factor {name} needs two or more levels")
    guard_bytes(16 * len(levels) * (n + len(levels)), "factor contrasts")
    return levels, codes, linalg.helmert(len(levels)).T[codes]


def fit_lm(design, y):
    if len(y) != len(design):
        raise PalaeoError("length_mismatch", "The response and design must have the same observations")
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1]:
        raise PalaeoError("rank_deficient", "The model matrix has linearly dependent columns")
    resid = y - design @ beta
    return beta, resid


def _rss(y, *terms):
    design = np.column_stack((np.ones(len(y)), *terms))
    _, e = fit_lm(design, y)
    return float(e @ e)


def _ftest(ss, df, error, edf):
    if edf <= 0 or df <= 0:
        raise PalaeoError("insufficient_degrees", "The design has no residual degrees of freedom")
    stat = (max(0., ss) / df) / (error / edf) if error > 0 else (math.inf if ss > 0 else math.nan)
    return (max(0., ss), df, edf, stat, float(stats.f.sf(stat, df, edf)))


def _cell_ems(counts, design):
    """Trace of the cell random-intercept kernel on a fitted subspace, in cell-mean coordinates."""
    q, _ = np.linalg.qr(design * np.sqrt(counts)[:, None], mode="reduced")
    return float(counts @ np.sum(q * q, axis=1))


def _satterthwaite(weight, ss_random, df_random, sse, df_error):
    first = weight * ss_random / df_random
    second = (1 - weight) * sse / df_error
    denom = first + second
    if denom <= 0:
        raise PalaeoError("invalid_denominator", "The estimated expected-mean-square denominator is nonpositive")
    df = denom**2 / (first**2 / df_random + second**2 / df_error)
    return denom * df, df


def _tests(rows):
    return Table(dict(zip(("sum_squares", "df", "df_error", "F", "p_value"), zip(*[v for _, v in rows]))),
                 index=[k for k, _ in rows], index_name="effect")


@operation(domain="univariate", summary="Two-way fixed, crossed random, blocked or nested analysis of variance",
           conventions=("For unbalanced crossed cells choose Type II or III sums of squares. Test interaction against the additive fit and permute reduced residuals within strata.",),
           keywords=("factorial", "interaction", "unbalanced factorial", "type II", "type III"), variants=("model", "ss",))
def anova_two_way(y, a, b, *, model: Literal["fixed", "random", "nested", "blocked"] = "fixed", ss: Literal["type2", "type3"] | None = None,
                  strata=None, permutations: int = 0, seed: int | None = None):
    """Test crossed factors with sum-to-zero contrasts, or a random factor nested in A.

    Unbalanced crossed designs need explicit type2 or type3 sums of squares. Balanced random models
    use the interaction mean square as denominator, and nested models use B(A) to test A.

    >>> import palaeokit as pk
    >>> pk.anova_two_way([1,2,2,4,3,4,4,7],list("aaaabbbb"),list("aabbaabb")).tests.index
    ('A', 'B', 'A:B')
    """
    option(model, ("fixed", "random", "nested", "blocked"), "model")
    y = sample(y, 4)
    n = len(y)
    la, ia, A = _factor(a, n, "a")
    lb, ib, B = _factor(b, n, "b")
    guard_bytes(8 * len(la) * len(lb), "factorial cell counts")
    counts = np.zeros((len(la), len(lb)), dtype=int)
    np.add.at(counts, (ia, ib), 1)
    if model != "nested" and np.any(counts == 0):
        raise PalaeoError("empty_cells", "A crossed factorial design needs every A by B cell")
    present = counts[counts > 0]
    balanced = len(set(present)) == 1
    if not balanced and ss is None:
        raise PalaeoError("ss_required", "Unbalanced designs require ss='type2' or 'type3'")
    ss = "type2" if ss is None else option(ss, ("type2", "type3"), "ss")
    permutation_result = None
    if strata is not None and not permutations:
        raise PalaeoError("invalid_option", "Permutation strata require a positive permutation count")
    if permutations and model not in ("fixed", "random"):
        raise PalaeoError("invalid_option", "The interaction permutation test requires a crossed design")
    if model in ("nested", "random"):
        if n == len(present):
            raise PalaeoError("insufficient_degrees", "Replicates are required to estimate the error mean square")
        observed_cells = np.argwhere(counts > 0)
        cell_a = linalg.helmert(len(la)).T[observed_cells[:, 0]]
        cell_b = linalg.helmert(len(lb)).T[observed_cells[:, 1]]
        ones = np.ones(len(present))
        tr0 = _cell_ems(present, ones[:, None])
        tr_a = _cell_ems(present, np.column_stack([ones, cell_a]))
    df_a, df_b = A.shape[1], B.shape[1]
    if model == "nested":
        cells = [y[(ia == i) & (ib == j)] for i, j in zip(*np.nonzero(counts))]
        sse = sum(sum((v - v.mean())**2) for v in cells)
        ncell = len(cells)
        part = _rss(y, A) - sse
        df_nested = ncell - len(la)
        if df_nested < 1:
            raise PalaeoError("insufficient_degrees", "A nested test requires distinct subgroups within A")
        numerator_ems = (tr_a - tr0) / df_a
        error_ems = (n - tr_a) / df_nested
        denominator = ((part, df_nested) if balanced and not np.ptp(np.count_nonzero(counts, axis=1))
                       else _satterthwaite(numerator_ems / error_ems, part, df_nested, sse, n - ncell))
        rows = [("A", _ftest(_rss(y) - _rss(y, A), df_a, *denominator)),
                ("B(A)", _ftest(part, ncell - len(la), sse, n - ncell))]
    else:
        guard_bytes(32 * n * len(la) * len(lb), "two-way factorial design")
        interaction = (A[:, :, None] * B[:, None, :]).reshape(n, -1)
        additive = _rss(y, A, B)
        if model == "blocked":
            df_res = n - 1 - df_a - df_b
            rows = [("A", _ftest(_rss(y, B) - additive, df_a, additive, df_res)),
                    ("B", _ftest(_rss(y, A) - additive, df_b, additive, df_res))]
            sse = additive
        else:
            sse = _rss(y, A, B, interaction)
            df_ab = interaction.shape[1]
            df_res = n - 1 - df_a - df_b - df_ab
            ss_ab = additive - sse
            a_ss = _rss(y, B) - additive if ss == "type2" else _rss(y, B, interaction) - sse
            b_ss = _rss(y, A) - additive if ss == "type2" else _rss(y, A, interaction) - sse
            den_a = den_b = (ss_ab, df_ab) if model == "random" else (sse, df_res)
            if model == "random" and not balanced:
                cell_ab = (cell_a[:, :, None] * cell_b[:, None, :]).reshape(len(present), -1)
                add_trace = _cell_ems(present, np.column_stack([ones, cell_a, cell_b]))
                coeff = (n - add_trace) / df_ab
                without_a = np.column_stack([ones, cell_b]) if ss == "type2" else np.column_stack([ones, cell_b, cell_ab])
                without_b = np.column_stack([ones, cell_a]) if ss == "type2" else np.column_stack([ones, cell_a, cell_ab])
                full_trace = add_trace if ss == "type2" else n
                den_a = _satterthwaite((full_trace - _cell_ems(present, without_a)) / (df_a * coeff), ss_ab, df_ab, sse, df_res)
                den_b = _satterthwaite((full_trace - _cell_ems(present, without_b)) / (df_b * coeff), ss_ab, df_ab, sse, df_res)
            rows = [("A", _ftest(a_ss, df_a, *den_a)), ("B", _ftest(b_ss, df_b, *den_b)),
                    ("A:B", _ftest(ss_ab, df_ab, sse, df_res))]
            if permutations:
                _, residual = fit_lm(np.column_stack([np.ones(n), A, B]), y)
                fitted = y - residual
                labels = group_labels(strata, n=n) if strata is not None else ["all"] * n
                members = [np.flatnonzero(np.array(labels) == g) for g in dict.fromkeys(labels)]
                mode, _, schedule = sample_schedule(n, check_permutations(permutations), seed, members)
                observed = rows[-1][1][3]
                exceed = 0
                for ids in schedule:
                    pseudo = fitted + residual[ids]
                    full_error = _rss(pseudo, A, B, interaction)
                    f = _ftest(_rss(pseudo, A, B) - full_error, df_ab, full_error, df_res)[3]
                    exceed += f >= observed - 1e-12 * max(1, abs(observed)) if np.isfinite(observed) else np.isinf(f)
                correction = int(mode != "exact")
                permutation_result = {"p_value": (exceed + correction) / (len(schedule) + correction),
                                      "permutations": len(schedule), "exact": mode == "exact"}
    return Result("anova_two_way", {"model": model, "ss": ss, "interaction_permutation": permutation_result,
                                  "tests": _tests(rows), "residual_ss": sse, "cell_counts": counts, "n": n},
                  headline=("tests",))


@operation(domain="univariate", summary="One- or two-factor repeated-measures ANOVA with Greenhouse–Geisser and Huynh–Feldt corrections",
           conventions=("Complete subjects supply the contrast-specific error term. Report both Greenhouse-Geisser and Huynh-Feldt corrections.",),
           keywords=("within subjects", "sphericity", "paired measures", "repeated measures", "epsilon"))
def anova_rm(x):
    """Analyze complete within-subject arrays with axes subject, condition A and optional condition B.

    Separate orthonormal contrast subspaces provide each effect's subject-by-effect error and epsilon.

    >>> import palaeokit as pk
    >>> pk.anova_rm([[1,2],[2,4],[4,5]]).tests.index
    ('A',)
    """
    try:
        a = np.asarray(x.values if isinstance(x, Container) else x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PalaeoError("invalid_matrix", "A complete rectangular repeated-measures array is required") from exc
    if a.ndim not in (2, 3) or any(k < 2 for k in a.shape) or not np.isfinite(a).all():
        raise PalaeoError("invalid_matrix", "Each subject must supply a complete one- or two-factor design with at least two levels")
    n = len(a)
    guard_bytes(16 * (a.size + math.prod(a.shape[1:])**2), "within-subject contrast covariance")
    ca = linalg.helmert(a.shape[1])
    if a.ndim == 2:
        effects = {"A": a @ ca.T}
    else:
        cb = linalg.helmert(a.shape[2])
        effects = {"A": math.sqrt(a.shape[2]) * a.mean(axis=2) @ ca.T,
                   "B": math.sqrt(a.shape[1]) * a.mean(axis=1) @ cb.T,
                   "A:B": np.einsum("ij,njk,lk->nil", ca, a, cb).reshape(n, -1)}
    rows = []
    for name, u in effects.items():
        df = u.shape[1]
        v = u - u.mean(axis=0)
        ss = n * np.sum(u.mean(axis=0)**2)
        err = np.sum(v * v)
        _, _, df2, f, p = _ftest(ss, df, err, df * (n - 1))
        gram = v.T @ v
        gg = float(np.trace(gram)**2 / (df * np.sum(gram**2))) if err else math.nan
        denom = df * (n - 1 - df * gg)
        hf = np.clip((n * df * gg - 2) / denom, 1 / df, 1) if denom > 0 else 1.
        rows.append((name, ss, err, df, df2, f, p, gg, hf, stats.f.sf(f, df * gg, df2 * gg), stats.f.sf(f, df * hf, df2 * hf)))
    keys = "sum_squares error_ss df df_error F p_value epsilon_gg epsilon_hf p_gg p_hf".split()
    table = Table(dict(zip(keys, zip(*[v[1:] for v in rows]))), index=list(effects), index_name="effect")
    return Result("anova_rm", {"tests": table, "n": n}, headline=("tests",))


@operation(domain="univariate", summary="Friedman blocked rank test and multiplicity-adjusted paired signed-rank comparisons",
           conventions=("Rank treatments within blocks with midranks and a tie correction. Paired Wilcoxon comparisons use the requested multiplicity correction.",),
           keywords=("nonparametric repeated measures", "rank within blocks", "Wilcoxon post hoc"), variants=("adjust",))
def friedman(x, *, adjust: Literal["holm", "bonferroni", "none"] = "holm"):
    """Compare at least three conditions observed for every subject, including exact pairwise signed ranks.

    Tied values within blocks use midranks. For more than 128 pairs the pairwise tail is asymptotic.

    >>> import palaeokit as pk
    >>> pk.friedman([[1,2,3],[3,1,2],[1,2,3]]).df
    2
    """
    option(adjust, ("holm", "bonferroni", "none"), "adjust")
    a = matrix(x)
    n, k = a.shape
    if n < 2 or k < 3:
        raise PalaeoError("invalid_matrix", "Friedman requires at least two subjects and three conditions")
    if np.all(np.ptp(a, axis=1) == 0):
        raise PalaeoError("all_tied", "All within-subject observations are tied")
    s, p = stats.friedmanchisquare(*a.T)
    pairs = list(combinations(range(k), 2))
    pv = [_signed(a[:, i] - a[:, j], "exact" if n <= 128 else "asymptotic", 0, None)["p_value"] for i, j in pairs]
    tab = Table({"a": [i for i, j in pairs], "b": [j for i, j in pairs], "p_value": pv, "p_adjusted": adjust_p(pv, adjust)})
    return Result("friedman", {"statistic": s, "p_value": p, "df": k - 1, "n": n, "pairs": tab, "adjust": adjust},
                  headline=("statistic", "p_value", "pairs"))


@operation(domain="univariate", summary="One-way ANCOVA with adjusted group means and a test of parallel slopes",
           conventions=("Evaluate adjusted means at the pooled covariate mean. Test slope homogeneity against the common-slope model.",),
           keywords=("ANCOVA", "analysis of covariance", "adjusted means", "slope homogeneity", "covariate"), plot="univariate:adjusted")
def ancova(y, x, groups):
    """Test group differences adjusted for a continuous covariate and test slope homogeneity.

    Adjusted means come from the parallel-slope model at the pooled covariate mean.

    >>> import palaeokit as pk
    >>> pk.ancova([1,3,4,3,4,7],[1,2,3,1,2,3],list("aaabbb")).adjusted_means.index
    ('a', 'b')
    """
    y, x = sample(y, 4), sample(x, 4)
    if len(x) != len(y):
        raise PalaeoError("length_mismatch", "Covariate and response lengths must match")
    n = len(y)
    groups, codes, G = _factor(groups, n, "groups")
    k = len(groups)
    z = x - x.mean()
    additive = np.column_stack([np.ones(n), G, z])
    beta, residual = fit_lm(additive, y)
    sse = residual @ residual
    full = _rss(y, G, z, G * z[:, None])
    tests = _tests([("adjusted_means", _ftest(_rss(y, z) - sse, k - 1, sse, n - k - 1)),
                    ("parallel_slopes", _ftest(sse - full, k - 1, full, n - 2 * k))])
    adjusted = beta[0] + linalg.helmert(k).T @ beta[1:-1]
    return Result("ancova", {"tests": tests, "adjusted_means": Table({"mean": adjusted}, index=groups.tolist(), index_name="group"),
                  "slope": beta[-1], "covariate_mean": x.mean(), "n": n}, headline=("tests", "adjusted_means"))


def oneway_extensions(values, labels, order, samples, between, within, sizes):
    """Fixed-effect JZS marginal likelihood and one-way variance components with unequal group sizes."""
    from scipy.integrate import quad
    n, k = len(values), len(samples)
    df1, df2 = k - 1, n - k
    mse, msb = within / df2, between / df1
    size = (n - sizes @ sizes / n) / df1
    component = (msb - mse) / size
    welch = None
    if all(len(v) > 1 and np.var(v) > 0 for v in samples):
        weights = sizes / np.array([v.var(ddof=1) for v in samples])
        means = np.array([v.mean() for v in samples])
        w = weights / weights.sum()
        c = np.sum((1 - w)**2 / (sizes - 1))
        dfw = (k * k - 1) / (3 * c)
        f = (weights @ (means - w @ means)**2 / df1) / (1 + 2 * (k - 2) * c / (k * k - 1))
        welch = {"F": f, "df": [df1, dfw], "p_value": stats.f.sf(f, df1, dfw)}
    _, codes = np.unique(labels, return_inverse=True)
    contrasts = linalg.helmert(k).T[codes]
    contrasts -= contrasts.mean(0)
    eig, vec = np.linalg.eigh(contrasts.T @ contrasts)
    projections = (vec.T @ contrasts.T @ (values - values.mean()))**2
    ss = within + between
    def marginal(u):
        g = .25 / u**2
        adj = 1 - np.sum(projections / (1 / g + eig)) / ss
        log_bf = -.5 * (np.log1p(g * eig).sum() + (n - 1) * math.log(max(adj, 1e-300)))
        return math.exp(min(709, log_bf - .5 * u * u)) * math.sqrt(2 / math.pi)
    return {"omega_squared": (between - df1 * mse) / (ss + mse), "welch": welch,
            "random_effects": {"between_variance": component, "within_variance": mse, "icc": component / (component + mse)},
            "bf10": quad(marginal, 0, np.inf)[0]}
