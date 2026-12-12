"""Correspondence analysis and constrained ordination (CCA, RDA), following vegan's algebra and scalings."""

import math
from typing import Literal

import numpy as np

from ._data import Abundance, Counts, Measurements, Occurrences, as_container, empty_sample_ids
from ._errors import PalaeoError, guard_bytes, option
from ._ordination import axis_table, linear_table, orient
from ._permute import TIE_TOLERANCE, blocks, check_permutations, sample_schedule, strata_notes
from ._registry import operation
from ._result import Result

ZERO = math.sqrt(np.finfo(np.float64).eps)
QR_TOLERANCE = 1e-7
SCALINGS = ("sites", "species", "symmetric")
SCALING_CONVENTIONS = (
    "scaling='sites' (vegan 1): site scores multiplied by sqrt(eigenvalue), species scores unscaled; 'species' (vegan 2): "
    "the reverse; 'symmetric' (vegan 3): both multiplied by eigenvalue^(1/4)",)


def _ca_matrix(values):
    """Chi-square standardised matrix (P - rc') / sqrt(rc') with row and column weights, as vegan's initCA."""
    P = values / values.sum()
    r, c = P.sum(axis=1), P.sum(axis=0)
    rc = np.outer(r, c)
    Y = (P - rc) / np.sqrt(rc)
    # The independence profile has unit norm after chi-square standardisation.
    if np.linalg.norm(Y) <= np.finfo(float).eps * max(values.shape):
        raise PalaeoError("no_variation", "All sample profiles are identical to numerical precision")
    return Y, r, c


def _assemblage(x, op):
    table = as_container(x, (Counts, Abundance, Occurrences), op,
                         "Correspondence analysis needs non-negative abundances; use rda() for measurements or transformed data")
    values = np.asarray(table.values, dtype=np.float64)
    empty = empty_sample_ids(table)
    if empty:
        raise PalaeoError("empty_samples", f"{op} is undefined for samples with zero total",
                          hint="Remove them explicitly: exclude(x, empty=True, reason='...').", excluded=list(empty))
    warnings, columns = list(table.warnings), list(table.columns)
    zero = values.sum(axis=0) == 0
    if zero.any():
        warnings.append({"code": "empty_taxa_dropped", "message": f"{int(zero.sum())} taxa with zero total were dropped (they carry no inertia)",
                         "details": {"taxa": [c for c, z in zip(columns, zero) if z]}})
        values, columns = values[:, ~zero], [c for c, z in zip(columns, zero) if not z]
    return table, values, columns, warnings


def _svd_axes(Y):
    """(eigenvalues, u, v) of Y, keeping axes whose eigenvalue is at least sqrt(eps) times the largest.

    vegan also applies an absolute floor of sqrt(eps), which makes results depend on the units of the response;
    palaeokit uses the relative threshold only."""
    u, s, vt = np.linalg.svd(Y, full_matrices=False)
    lam = s**2
    keep = (lam >= ZERO * lam[0]) & (lam > 0) if len(lam) else np.zeros(0, dtype=bool)
    return lam[keep], u[:, keep], vt[keep].T


def _design(X, weights):
    shifted = X - X[0]
    if weights is None:
        return shifted - shifted.mean(axis=0)
    return (shifted - np.average(shifted, axis=0, weights=weights)) * np.sqrt(weights)[:, None]


def _environment(env, table, weights):
    """Centred design, retained predictor values and the names of retained and aliased columns."""
    if not isinstance(env, Measurements):
        raise PalaeoError("wrong_kind", "env must be a Measurements table of explanatory variables",
                          hint="Declare it with measurements(...); categorical predictors are not supported in this release.")
    if tuple(env.samples) != tuple(table.samples):
        raise PalaeoError("matrix_alignment", "env must have the same samples, in the same order, as the response table",
                          hint="Select or reorder with select(env, samples, reason=...).")
    X = np.asarray(env.values, dtype=np.float64)
    if np.isnan(X).any():
        raise PalaeoError("missing_values", "env has missing cells", hint="Remove incomplete samples explicitly from both tables.")
    Xw = _design(X, weights)
    kept, basis = [], np.zeros((len(Xw), 0))
    for j in range(Xw.shape[1]):
        column = Xw[:, j]
        residual = column - basis @ (basis.T @ column)
        norm = float(np.sqrt(column @ column))
        if norm > 0 and float(np.sqrt(residual @ residual)) > QR_TOLERANCE * norm:
            kept.append(j)
            basis = np.column_stack([basis, residual / np.sqrt(residual @ residual)])
    names = list(env.columns)
    return Xw[:, kept], X[:, kept], [names[j] for j in kept], [names[j] for j in range(len(names)) if j not in kept]


def _partition(Y, Q):
    """Use the same projected and residual sums of squares for observed and shuffled rows."""
    fitted = Q @ (Q.T @ Y)
    residual = Y - fitted
    fit, resid = float(np.sum(fitted**2)), float(np.sum(residual**2))
    tol = (np.finfo(float).eps * max(Y.shape))**2 * (fit + resid)
    if fit <= tol:
        fit = 0.0
    if resid <= tol:
        resid = 0.0
        residual.fill(0)
    rank = Q.shape[1]
    statistic = (fit / rank) / (resid / (len(Y) - rank - 1)) if resid else math.inf
    return fitted, residual, fit, resid, statistic


def _scale(scaling, lam, total, method, n):
    """(site multiplier, species multiplier, biplot multiplier) per axis, as vegan's scores.cca / scores.rda."""
    if method == "cca":
        slam, const = np.sqrt(lam), 1.0
    else:
        slam, const = np.sqrt(lam / total), ((n - 1) * total) ** 0.25
    site = {"sites": slam, "species": np.ones_like(slam), "symmetric": np.sqrt(slam)}[scaling]
    species = {"sites": np.ones_like(slam), "species": slam, "symmetric": np.sqrt(slam)}[scaling]
    return const * site, const * species, site


def _permutation_test(Ybar, Q, Xraw, weights, statistic, permutations, seed, members):
    mode, space, schedule = sample_schedule(len(Ybar), permutations, seed, members)
    bound = statistic - TIE_TOLERANCE * max(1.0, statistic) if math.isfinite(statistic) else math.inf
    extreme = 0
    for perm in schedule:
        basis = Q
        if weights is not None and not np.array_equal(weights[perm], weights):
            basis = np.linalg.qr(_design(Xraw, weights[perm]))[0]
        extreme += _partition(Ybar[perm], basis)[-1] >= bound
    exact = mode == "exact"
    p = extreme / space if exact else (extreme + 1) / (permutations + 1)
    return {"p_value": p, "permutations": len(schedule), "exact": exact, "count_extreme": extreme}


def _constrained(op, table, columns, Ybar, weights, colweights, env, scaling, permutations, strata, exchangeable, seed, warnings,
                 diagnostics, passive=None, passive_env=None):
    option(scaling, SCALINGS, "scaling")
    if not isinstance(permutations, int) or isinstance(permutations, bool) or permutations < 0:
        raise PalaeoError("invalid_option", "permutations must be a non-negative integer")
    n = len(Ybar)
    X, Xraw, kept, aliased = _environment(env, table, weights)
    if permutations:
        check_permutations(permutations)
        strata_labels, members = blocks(strata, table, exchangeable, op, env)
    rank = X.shape[1]
    if aliased:
        warnings.append({"code": "aliased_constraints", "message": "Constant or collinear explanatory variables were dropped as redundant",
                         "details": {"variables": aliased}})
    if rank == 0:
        raise PalaeoError("no_constraints", "No explanatory variable varies independently, so nothing constrains the ordination",
                          variables=list(env.columns))
    if n - rank - 1 < 1:
        raise PalaeoError("insufficient_samples", "Constrained ordination needs more samples than explanatory variables plus one",
                          samples=n, constraints=rank)
    Q, _ = np.linalg.qr(X)
    fitted, residual, constrained, unconstrained, statistic = _partition(Ybar, Q)
    if constrained == 0:
        raise PalaeoError("no_constrained_inertia", "The explanatory variables explain none of the inertia")
    lam, u, v = _svd_axes(fitted)
    lam_r, u_r, v_r = _svd_axes(residual)
    wa = Ybar @ v / np.sqrt(lam)
    bp = (X.T @ u) / np.sqrt((X**2).sum(axis=0))[:, None]
    total = float((Ybar**2).sum())
    if weights is not None:
        u, wa, u_r = u / np.sqrt(weights)[:, None], wa / np.sqrt(weights)[:, None], u_r / np.sqrt(weights)[:, None]
        v, v_r = v / np.sqrt(colweights)[:, None], v_r / np.sqrt(colweights)[:, None]
    v, u, wa, bp = orient(v, u, wa, bp)
    v_r, u_r = orient(v_r, u_r)
    method = "cca" if weights is not None else "rda"
    site, species, biplot = _scale(scaling, lam, total, method, n)
    site_r, species_r, _ = _scale(scaling, lam_r, total, method, n)
    prefix, rprefix = ("CCA", "CA") if method == "cca" else ("RDA", "PC")
    role = "variable" if isinstance(table, Measurements) else "taxon"
    df_resid = n - rank - 1
    fields = {
        "scores": axis_table(wa * site, table.samples, prefix), "lc_scores": axis_table(u * site, table.samples, prefix),
        "species_scores": axis_table(v * species, columns, prefix, role),
        "biplot_scores": axis_table(bp * biplot, kept, prefix, "variable"),
        "residual_scores": axis_table(u_r * site_r, table.samples, rprefix),
        "residual_species_scores": axis_table(v_r * species_r, columns, rprefix, role),
        "constrained_eigenvalues": lam, "unconstrained_eigenvalues": lam_r,
        "inertia": {"total": total, "constrained": constrained, "unconstrained": unconstrained},
        "constrained_proportion": constrained / total, "explained": lam / total, "rank": rank,
        "constraints": tuple(kept), "scaling": scaling, "statistic": statistic, "df": (rank, df_resid),
        "samples": table.samples, "metadata": table.metadata}
    if passive is not None or passive_env is not None:
        from ._ordination_extensions import aligned_columns
        if passive is not None:
            if not isinstance(passive, type(table)):
                raise PalaeoError("wrong_kind", "Passive responses must have the same semantic kind as the fitted response")
            query = aligned_columns(passive, table.columns)
            if weights is not None:
                remove = [j for j, label in enumerate(table.columns) if label not in columns]
                if remove and np.any(query[:, remove] > 0):
                    raise PalaeoError("unknown_taxa", "A passive sample contains taxa absent from the fit")
                keep = [table.columns.index(label) for label in columns]
                query = query[:, keep]
                totals = query.sum(axis=1)
                if np.any(totals <= 0):
                    raise PalaeoError("empty_samples", "Passive CA rows need positive totals")
                projection = (query/totals[:, None] - colweights) @ v
            else:
                projection = ((query-table.values.mean(axis=0))/np.sqrt(n-1)) @ v
            fields["passive_scores"] = axis_table(projection * site/np.sqrt(lam), passive.samples, prefix)
        if passive_env is not None:
            if not isinstance(passive_env, Measurements):
                raise PalaeoError("wrong_kind", "Passive explanatory predictors must be Measurements")
            query = aligned_columns(passive_env, env.columns)
            query = query[:, [env.columns.index(label) for label in kept]]
            fit_design = np.column_stack((np.ones(n), Xraw))
            rootw = np.ones(n) if weights is None else np.sqrt(weights)
            regression = np.linalg.lstsq(fit_design*rootw[:, None], u*rootw[:, None], rcond=None)[0]
            projection = np.column_stack((np.ones(len(query)), query)) @ regression
            fields["passive_lc_scores"] = axis_table(projection*site, passive_env.samples, prefix)
    if permutations:
        test = _permutation_test(Ybar, Q, Xraw, weights, statistic, permutations, seed, members)
        fields.update(test)
        fields["strata"] = None if strata_labels is None else tuple(strata_labels)
        diagnostics.append({"code": "permutation_scheme", "message": "Response rows permuted against the fixed explanatory table",
                            "details": {"scheme": "free" if strata_labels is None else "within_strata"}})
        diagnostics.extend(strata_notes(strata_labels, members, None, table, exchangeable, op, env))
    diagnostics.append({"code": "axis_orientation", "message": "Axis signs fixed by orienting each axis's largest-magnitude species score positive",
                        "details": {}})
    return Result(op, fields, warnings=warnings, diagnostics=diagnostics, headline=("constrained_proportion", "statistic"))


@operation(domain="ordination", summary="Correspondence analysis (reciprocal averaging) of an assemblage table",
           keywords=("ca", "correspondence analysis", "reciprocal averaging", "chi-square", "inertia", "ordination", "gradient"),
           conventions=("SVD of the chi-square standardised matrix (P - rc')/sqrt(rc'), as vegan::cca(x) without constraints",
                        "eigenvalues sum to the total inertia (Pearson chi-square / grand total)",
                        "unscaled scores have weighted mean 0 and weighted variance 1 (row and column masses)",
                        *SCALING_CONVENTIONS,
                        "each axis is oriented so that its largest-magnitude species score is positive",
                        "CTR is the point's fraction of axis inertia; COR is the axis fraction of point inertia; relay orders use unscaled species scores"),
           variants=("scaling",), plot="ordination:plot")
def ca(x, dimensions: int = 2, *, scaling: Literal["sites", "species", "symmetric"] = "species",
       supplementary: Measurements | None = None):
    """Correspondence analysis of counts, abundances or occurrences.

    Samples and taxa are placed so that each sample sits near the taxa that dominate it. Use it for
    unimodal responses along a gradient (PAST case studies 9 and 10). Empty samples are refused; taxa with
    zero total are dropped with a warning. `scaling` decides which scores carry the eigenvalues:
    "species" (default, vegan scaling 2) suits relations among taxa, "sites" (vegan scaling 1) relations
    among samples, and "symmetric" (vegan scaling 3) is a compromise.

    Row and column CTR quantify contribution to each axis and COR is the fraction of the
    point's squared distance explained by that axis. Both are independent of display scaling.
    Relay order follows first-axis taxon scores. Supplementary Measurements are correlated
    with fitted site axes and are excluded from the fit.

    Fields: `scores` (samples), `species_scores` (taxa), `eigenvalues` (all axes), `total_inertia`,
    `explained` (eigenvalue / total inertia), `row_weights`, `column_weights`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[10, 5, 0, 0], [2, 8, 6, 0], [0, 3, 9, 4], [0, 0, 4, 12]])
    >>> r = pk.ca(c)
    >>> round(float(r.explained[0]), 4)
    0.6973
    """
    option(scaling, SCALINGS, "scaling")
    table, values, columns, warnings = _assemblage(x, "ca")
    n, p = values.shape
    guard_bytes(8 * n * p * 4, "Correspondence analysis matrices")
    Ybar, r, c = _ca_matrix(values)
    lam, u, v = _svd_axes(Ybar)
    if not isinstance(dimensions, int) or isinstance(dimensions, bool) or not 1 <= dimensions <= len(lam):
        raise PalaeoError("insufficient_rank", "dimensions must lie between 1 and the number of CA axes", requested=dimensions,
                          available=len(lam))
    total = float((Ybar**2).sum())
    u, v = u / np.sqrt(r)[:, None], v / np.sqrt(c)[:, None]
    v, u = orient(v, u)
    site, species, _ = _scale(scaling, lam, total, "cca", n)
    k = dimensions
    row_inertia, col_inertia = (u*u)*lam, (v*v)*lam
    def representation(point_inertia, names, role):
        total_point = point_inertia.sum(axis=1, keepdims=True)
        correlation = np.divide(point_inertia[:, :k], total_point, out=np.zeros((len(names), k)), where=total_point > 0)
        return axis_table(correlation, names, "CA", role)
    extras = {"row_ctr": axis_table(r[:, None]*u[:, :k]**2, table.samples, "CA"),
              "column_ctr": axis_table(c[:, None]*v[:, :k]**2, columns, "CA", "taxon"),
              "row_cor": representation(row_inertia, table.samples, "sample"),
              "column_cor": representation(col_inertia, columns, "taxon"),
              "relay_order": tuple(columns[j] for j in np.argsort(v[:, 0], kind="stable"))}
    if supplementary is not None:
        from ._ordination_extensions import supplementary_correlations
        extras["supplementary_correlations"] = supplementary_correlations(supplementary, table.samples, u[:, :k], "CA")
    return Result("ca", {**extras,
        "scores": axis_table(u[:, :k] * site[:k], table.samples, "CA"),
        "species_scores": axis_table(v[:, :k] * species[:k], columns, "CA", "taxon"),
        "eigenvalues": lam, "total_inertia": total, "explained": lam / total, "dimensions": k, "scaling": scaling,
        "row_weights": r, "column_weights": c, "samples": table.samples, "metadata": table.metadata},
        warnings=warnings,
        diagnostics=[{"code": "axis_orientation", "message": "Axis signs fixed by orienting each axis's largest-magnitude species score positive",
                      "details": {}}], headline=("explained",))


@operation(domain="ordination", summary="Canonical correspondence analysis: CA constrained by explanatory variables",
           keywords=("cca", "canonical correspondence", "constrained", "environment", "gradient", "triplot", "ordination",
                     "explanatory", "direct gradient analysis"),
           conventions=("vegan::cca algebra: chi-square standardised response projected on weighted-centred explanatory variables "
                        "(row masses as weights); residual CA on what is left",
                        "scores = weighted-average (WA) site scores; lc_scores = linear combinations of the constraints",
                        "biplot scores = weighted correlations of the explanatory variables with the LC scores",
                        *SCALING_CONVENTIONS,
                        "statistic = pseudo-F (constrained inertia / rank) / (residual inertia / (n - rank - 1)); permutation p-value "
                        "(b + 1)/(m + 1), or exact b/M over all M permitted row orders when M <= min(10,000, permutations + 1); "
                        "finite F ties use sqrt(machine epsilon) times max(1, observed F); perfect fits have F = +inf",
                        "passive assemblages and explanatory rows project independently to WA and LC scores in the fitted scaling"),
           variants=("scaling",), plot="ordination:plot")
def cca(x, env, *, scaling: Literal["sites", "species", "symmetric"] = "species", permutations: int = 0, strata=None,
        exchangeable: bool = False, passive=None, passive_env: Measurements | None = None, seed: int | None = None):
    """Canonical correspondence analysis of an assemblage constrained by an explanatory `Measurements` table.

    `env` must list the same samples in the same order; constant or collinear variables are dropped with
    a warning. Categorical predictors are not supported in this release (code them as 0/1 columns, leaving
    one level out). With `permutations` > 0 the overall model is tested by permuting samples (rows of the
    response) against the fixed explanatory table. Samples carrying ordered positions require `strata`
    (exchange only within blocks) or `exchangeable=True` to declare free exchange justified.

    Passive response rows can be projected through the fitted species scores with passive=.
    Set passive_env= to predict site positions from their explanatory variables alone.

    Fields: `scores` (WA site scores), `lc_scores`, `species_scores`, `biplot_scores` (constrained axes),
    `residual_scores` and `residual_species_scores` (unconstrained axes), `constrained_eigenvalues`,
    `unconstrained_eigenvalues`, `inertia` (total, constrained, unconstrained), `constrained_proportion`,
    `explained`, `statistic` (pseudo-F) and `df`; with a test, `p_value`, `permutations`, `exact`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[10, 5, 0, 1], [2, 8, 6, 0], [0, 3, 9, 4], [1, 0, 4, 12], [6, 6, 2, 1]])
    >>> e = pk.measurements({"depth": [1.0, 2.0, 3.5, 5.0, 1.5]})
    >>> r = pk.cca(c, e)
    >>> round(r.constrained_proportion, 4)
    0.6592
    """
    table, values, columns, warnings = _assemblage(x, "cca")
    n, p = values.shape
    guard_bytes(8 * n * p * 6, "Constrained ordination matrices")
    Ybar, r, c = _ca_matrix(values)
    return _constrained("cca", table, columns, Ybar, r, c, env, scaling, permutations, strata, exchangeable, seed, warnings, [],
                        passive, passive_env)


@operation(domain="ordination", summary="Redundancy analysis: PCA constrained by explanatory variables (multivariate regression)",
           keywords=("rda", "redundancy analysis", "constrained", "environment", "triplot", "ordination", "explanatory",
                     "multivariate regression", "direct gradient analysis"),
           conventions=("vegan::rda algebra: column-centred response / sqrt(n - 1) projected on centred explanatory variables; "
                        "residual PCA on what is left; eigenvalues are variances",
                        "scores = WA site scores; lc_scores = linear combinations; biplot scores = correlations of the explanatory "
                        "variables with the LC scores",
                        "scaling as vegan's scores.rda: multipliers use sqrt(eigenvalue / total variance) and the general constant "
                        "((n - 1) * total variance)^(1/4)",
                        *SCALING_CONVENTIONS,
                        "statistic and permutation test as for cca",
                        "passive responses and explanatory rows project independently to WA and LC scores in the fitted scaling"),
           variants=("scaling",), plot="ordination:plot")
def rda(x, env, *, scaling: Literal["sites", "species", "symmetric"] = "species", permutations: int = 0, strata=None,
        exchangeable: bool = False, counts_reason: str | None = None, passive=None,
        passive_env: Measurements | None = None, seed: int | None = None):
    """Redundancy analysis of a response table constrained by an explanatory `Measurements` table.

    The response is a `Measurements`, `Transformed` (for example `hellinger(counts)`, the usual choice for
    assemblages) or `Abundance` table; raw counts need `counts_reason`. The response is analysed on its
    covariance scale (standardise it first if its variables are in different units). Everything else is as
    in `cca`: same fields, the same alignment rule for `env`, and the same permutation test.

    Supply passive response rows or passive_env predictors to obtain projections in the fitted axes.

    >>> import palaeokit as pk
    >>> h = pk.hellinger(pk.counts([[10, 5, 0, 1], [2, 8, 6, 0], [0, 3, 9, 4], [1, 0, 4, 12], [6, 6, 2, 1]]))
    >>> e = pk.measurements({"depth": [1.0, 2.0, 3.5, 5.0, 1.5]})
    >>> round(pk.rda(h, e).constrained_proportion, 4)
    0.6182
    """
    table, values, diagnostics = linear_table(x, "rda", counts_reason)
    n, p = values.shape
    if n < 3:
        raise PalaeoError("insufficient_samples", "RDA needs at least three samples", samples=n)
    guard_bytes(8 * n * p * 6, "Constrained ordination matrices")
    Ybar = _design(values, None) / math.sqrt(n - 1)
    if not (Ybar**2).sum() > 0:
        raise PalaeoError("no_variation", "The response table has no variance")
    return _constrained("rda", table, list(table.columns), Ybar, None, None, env, scaling, permutations, strata, exchangeable, seed,
                        list(table.warnings), diagnostics, passive, passive_env)
