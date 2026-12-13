"""Orthogonal factor models, Q-mode analysis and two-block covariation.

Kaiser (1958) orthomax criterion, Jöreskog (1967) profile likelihood,
Imbrie & Kipp (1971), Klovan & Imbrie (1971), Rohlf & Corti (2000),
Hammer & Harper (2024) §6.2.5 and PAST 5.4 pp. 119, 122. Cyclic plane
rotations maximise the quartic objective analytically in each plane.
"""

import math
from itertools import combinations
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from ._data import Abundance, Container, Counts, Measurements, Transformed, as_container, require_nonempty
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._ordination import axis_table
from ._permute import blocks, check_permutations, record, sample_schedule, tail
from ._registry import operation
from ._result import Result, Table


def _orthomax(matrix, gamma):
    """Kaiser normalisation followed by Jacobi sweeps. Return an orthogonal rotation."""
    norm = np.linalg.norm(matrix, axis=1)
    x = matrix[norm > 1e-14] / norm[norm > 1e-14, None]
    n, k = x.shape
    r = np.eye(k)
    if k == 1:
        return r, 0
    for sweep in range(1, 301):
        largest = 0.0
        for a, b in combinations(range(k), 2):
            u, v = x[:, a], x[:, b]
            # Contrast of squared loadings at theta equals p cos(2theta)+q sin(2theta).
            p = u**2 - v**2
            q = 2 * u * v
            c = (p @ p - q @ q) - gamma * (p.sum() ** 2 - q.sum() ** 2) / n
            s = 2 * (p @ q - gamma * p.sum() * q.sum() / n)
            if math.hypot(c, s) < 1e-14 * n:
                continue
            angle = 0.25 * math.atan2(s, c)
            largest = max(largest, abs(angle))
            cs, sn = math.cos(angle), math.sin(angle)
            step = np.array([[cs, -sn], [sn, cs]])
            x[:, [a, b]] = x[:, [a, b]] @ step
            r[:, [a, b]] = r[:, [a, b]] @ step
        if largest < 1e-9:
            return r, sweep
    raise PalaeoError("no_convergence", "Orthogonal rotation did not converge within 300 sweeps")


def _orient(loadings, rotation):
    rotated = loadings @ rotation
    order = np.argsort(-np.round(np.sum(rotated**2, axis=0), 12), kind="stable")
    peak = np.argmax(np.round(abs(rotated), 13), axis=0)
    signs = np.where(rotated[peak, np.arange(len(order))] < 0, -1.0, 1.0)
    return (rotation * signs)[:, order]


def _factor_count(factors, n, p, op):
    if type(factors) is not int or not 1 <= factors <= min(n, p):
        raise PalaeoError("invalid_factors", "Choose a positive integer factor count within the data dimensions")
    guard_bytes(112 * (n * p + min(n, p) ** 2), op)
    guard_work(n * p * min(n, p) + n * factors**2, "work_units", op)


def _normalise(x):
    scale = x.max(axis=1)
    if np.any(scale <= 0):
        raise PalaeoError("empty_sample", "Each assemblage needs at least one represented taxon")
    scaled = x / scale[:, None]
    return scaled / np.linalg.norm(scaled, axis=1)[:, None]


def _qmode(x, factors):
    _factor_count(factors, *x.shape, "Q-mode factorisation")
    unit = _normalise(x)
    u, s, vt = np.linalg.svd(unit, full_matrices=False)
    if s[factors - 1] <= s[0] * 1e-12:
        raise PalaeoError("rank_deficient", "Insufficient assemblage rank for the requested factors")
    if factors < len(s) and (s[factors - 1] - s[factors]) < s[0] * 1e-10:
        raise PalaeoError("tied_axes", "A repeated singular value spans the requested cutoff")
    matrix = u[:, :factors] * s[:factors]
    r, iterations = _orthomax(matrix, 1.0)
    r = _orient(matrix, r)
    return matrix @ r, vt[:factors].T @ r, s**2, r, iterations


@operation(
    domain="ordination",
    summary="CABFAC communalities and varimax Q mode factors for assemblages",
    keywords=("Q mode factors", "CABFAC communalities", "Klovan", "Imbrie Kipp"),
    conventions=(
        "unit Euclidean sample vectors",
        "uncentred SVD",
        "Kaiser normalised varimax",
        "sample loadings and orthonormal taxon scores",
    ),
)
def cabfac(x: object, *, factors: int) -> Result:
    """Ordinate compositional assemblages by the Q-mode cosine matrix.

    Pass counts or declared abundances. Sample scores are conventional
    Q-mode loadings. The squared lengths retained after projection give
    sample communalities. Use imbrie_kipp to calibrate an environment.

    >>> import palaeokit as pk
    >>> r = pk.cabfac([[1,0],[1,1],[0,1]], factors=2)
    >>> r.scores.values.shape
    (3, 2)
    """
    data = as_container(x, (Counts, Abundance), "cabfac")
    require_nonempty(data, "cabfac")
    load, axes, eigen, rotation, it = _qmode(data.values, factors)
    communalities = np.sum(load**2, axis=1)
    return Result(
        "cabfac",
        dict(
            factors=factors,
            scores=axis_table(load, data.samples, "Q"),
            taxon_scores=axis_table(axes, data.taxa, "Q", "taxon"),
            communalities=Table({"communality": communalities}, index=data.samples, index_name="sample"),
            eigenvalues=eigen,
            explained=eigen / len(data),
            rotation=rotation,
            rotation_iterations=it,
            rotated_explained=np.sum(load**2, axis=0) / len(data),
            variance_retained=communalities.mean(),
        ),
        warnings=data.warnings,
        headline=("factors", "variance_retained"),
    )


def _pa(corr, start, k, limit, tol):
    h = 1 - start
    reduced = corr.copy()
    for iteration in range(1, limit + 1):
        np.fill_diagonal(reduced, h)
        eig, axes = np.linalg.eigh(reduced)
        if eig[-k] <= 1e-12:
            raise PalaeoError("rank_deficient", "The reduced correlation matrix lacks positive factor roots")
        load = axes[:, ::-1][:, :k] * np.sqrt(eig[::-1][:k])
        updated = np.sum(load**2, axis=1)
        if np.max(abs(updated - h)) <= tol:
            if np.any(updated >= 1):
                raise PalaeoError("heywood_case", "Principal axes yielded a nonpositive uniqueness")
            return load, 1 - updated, iteration, {}
        h = updated
    raise PalaeoError("no_convergence", "Principal-axis communalities did not converge", iterations=limit)


def _ml(corr, start, k, limit, tol, n, df):
    # Condition on diagonal uniqueness Psi. Whitened fitted eigenvalues are
    # max(1, lambda_i) for the first k, and one for the remainder.
    def profile(psi):
        root = np.sqrt(psi)
        eig, v = np.linalg.eigh(corr / root[:, None] / root)
        retained = np.maximum(eig[::-1][:k] - 1.0, 0.0)
        load = root[:, None] * v[:, ::-1][:, :k] * np.sqrt(retained)
        discarded = eig[: len(eig) - np.count_nonzero(retained)]
        loss = float(np.sum(discarded - np.log(discarded) - 1.0))
        gradient = (psi + np.sum(load**2, axis=1) - 1) / psi**2
        return loss, gradient, load

    opt = minimize(
        lambda d: profile(d)[:2],
        np.clip(start, 0.005, 1.0),
        method="L-BFGS-B",
        bounds=[(0.005, 1.0)] * len(corr),
        jac=True,
        options={"ftol": 1e-14, "gtol": tol, "maxiter": limit, "maxls": 50},
    )
    if not opt.success:
        raise PalaeoError("no_convergence", "Normal-theory factor likelihood did not converge", reason=str(opt.message))
    value, gradient, load = profile(opt.x)
    if np.linalg.matrix_rank(load) < k:
        raise PalaeoError("rank_deficient", "A requested common factor has zero estimated variance")
    statistic = max(0.0, (n - 1 - (2 * len(corr) + 5) / 6 - 2 * k / 3) * value)
    return (
        load,
        opt.x,
        int(opt.nit),
        dict(
            discrepancy=value,
            chi_squared=statistic,
            p_value=float(chi2.sf(statistic, df)) if df else None,
            boundary=bool(np.any((opt.x < 0.00500001) | (opt.x >= 1 - 1e-8))),
        ),
    )


def _continuous(x, op):
    kinds = (Measurements, Transformed) if isinstance(x, Container) else (Measurements,)
    table = as_container(x, kinds, op)
    if not np.isfinite(table.values).all():
        raise PalaeoError("missing_values", f"{op} needs complete observations")
    return table


def _center(values, standardize):
    center = values.mean(axis=0)
    if np.any(np.ptp(values, axis=0) == 0):
        raise PalaeoError("constant_columns", "A variable is constant")
    scale = values.std(axis=0, ddof=1) if standardize else np.ones(values.shape[1])
    return (values - center) / scale, center, scale


@operation(
    domain="ordination",
    summary="Common factor analysis by principal axes or maximum likelihood with orthogonal rotation",
    name_terms=("factor",),
    keywords=("principal axis factoring", "quartimax factor rotation", "varimax", "ML factors", "uniqueness"),
    conventions=(
        "correlation matrix",
        "squared multiple correlations start",
        "Kaiser normalised orthomax",
        "ML uniqueness range [.005,1]",
        "regression scores",
    ),
    variants=("method", "rotation"),
)
def factor_analysis(
    x: object,
    *,
    factors: int,
    method: Literal["principal_axis", "ml"] = "principal_axis",
    rotation: Literal["varimax", "quartimax"] = "varimax",
    max_iter: int = 1000,
    tolerance: float = 1e-8,
) -> Result:
    """Fit a common factor model to complete continuous variables.

    Returns rotated loadings, communalities, uniqueness, residuals and
    regression scores. Choose the factor dimension in advance. ML assumes
    multivariate normality. Inspect any boundary diagnostic before inference.

    >>> import palaeokit as pk
    >>> x = [[0,1,0],[1,0,1],[1,2,0],[2,1,2],[3,2,2],[4,4,3],[3,3,4],[5,4,4]]
    >>> pk.factor_analysis(x, factors=1, method="ml").factors
    1
    """
    option(method, ("principal_axis", "ml"), "method")
    option(rotation, ("varimax", "quartimax"), "rotation")
    if (
        type(max_iter) is not int
        or max_iter < 1
        or isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not 0 < tolerance < 1
    ):
        raise PalaeoError("invalid_option", "Use a positive iteration cap and tolerance between zero and one")
    data = _continuous(x, "factor_analysis")
    n, p = data.shape
    _factor_count(factors, n, p, "factor analysis")
    df = (p - factors) ** 2 - p - factors
    if df < 0 or n <= p:
        raise PalaeoError("unidentified_model", "Require more samples than variables and nonnegative model df")
    guard_bytes(144 * p * p + 96 * n * p, "factor extraction")
    guard_work(p**3 * max_iter, "work_units", "factor extraction")
    z, mean, scale = _center(data.values, True)
    corr = (z.T @ z) / (n - 1)
    if np.linalg.eigvalsh(corr)[0] <= 1e-10:
        raise PalaeoError("rank_deficient", "The sample correlation matrix must be positive definite")
    start = 1 / np.diag(np.linalg.inv(corr))
    args = corr, start, factors, max_iter, tolerance
    load, psi, it, extra = _pa(*args) if method == "principal_axis" else _ml(*args, n, df // 2)
    r, sweeps = _orthomax(load, 1.0 if rotation == "varimax" else 0.0)
    r = _orient(load, r)
    load = load @ r
    weights = np.linalg.solve(corr, load)
    common = load @ load.T
    notes = []
    if extra.get("boundary"):
        notes.append(Diagnostic("uniqueness_boundary", "At least one uniqueness reached the ML bound"))
    return Result(
        "factor_analysis",
        dict(
            factors=factors,
            method=method,
            rotation=rotation,
            rotation_matrix=r,
            scores=axis_table(z @ weights, data.samples, "F"),
            score_weights=axis_table(weights, data.columns, "F", "variable"),
            loadings=axis_table(load, data.columns, "F", "variable"),
            common=common,
            communalities=np.diag(common),
            uniqueness=psi,
            mean=mean,
            scale=scale,
            reproduced=common + np.diag(psi),
            residual=corr - common - np.diag(psi),
            eigenvalues=np.linalg.eigvalsh(corr)[::-1],
            explained=np.sum(load**2, axis=0) / p,
            iterations=it,
            rotation_iterations=sweeps,
            converged=True,
            df=df // 2,
            **extra,
        ),
        warnings=data.warnings,
        diagnostics=notes,
        headline=("method", "rotation", "factors"),
    )


def _aligned_blocks(x, y):
    left, right = (_continuous(v, "two_block_pls") for v in (x, y))
    if len(left) < 3 or len(right) < 3:
        raise PalaeoError("insufficient_samples", "Use at least three paired observations")
    if set(left.samples) != set(right.samples):
        raise PalaeoError("matrix_alignment", "PLS blocks must have matching sample IDs")
    lookup = {name: i for i, name in enumerate(right.samples)}
    order = [lookup[name] for name in left.samples]
    if left.positions is not None and right.positions is not None:
        if not np.array_equal(left.positions.values, np.array(right.positions.values)[order]):
            raise PalaeoError("order_mismatch", "Sample positions must agree across blocks")
    return left, right, order


def _rv_permutation(a, b, denom, requested, seed, members, value):
    n = len(a)
    draws = min(requested + 1, math.factorial(n)) if n < 8 else requested
    guard_work(n * draws * a.shape[1] * b.shape[1], "work_units", "PLS permutations")
    mode, space, orders = sample_schedule(n, requested, seed, members)
    values = np.empty(len(orders))
    for i, order in enumerate(orders):
        cross = a.T @ b[order]
        values[i] = np.sum(cross**2) / denom
    p, extreme, total = tail(values, value, mode, space, requested)
    return dict(
        permutations=len(orders),
        p_value=p,
        permuted=values,
        exact=mode == "exact",
        permutation=record(mode, requested, space, extreme, total, seed, None),
    )


@operation(
    domain="ordination",
    summary="Two block PLS estimates covariation between blocks of variables on the same samples",
    keywords=("two block PLS", "covariation between blocks", "Rohlf Corti", "RV coefficient", "paired ordination"),
    conventions=("centre variables", "cross-covariance SVD", "exact IDs", "RV upper tail by row permutations"),
    variants=("standardize",),
)
def two_block_pls(
    x: object,
    y: object,
    *,
    standardize: bool = False,
    permutations: int = 999,
    exchangeable: bool = False,
    seed: int | None = None,
) -> Result:
    """Relate paired continuous blocks by maximum covariance.

    Supply two sample-by-variable tables. Use standardize for correlation
    scaling. The RV test permutes the second block as whole rows. For
    ordered data justify free exchange or set permutations to zero. Loadings,
    paired score correlations and squared covariance shares describe axes.

    >>> import palaeokit as pk
    >>> data = [[1],[2],[3],[4]]
    >>> round(pk.two_block_pls(data,data).rv, 4)
    1.0
    """
    if (
        type(standardize) is not bool
        or type(exchangeable) is not bool
        or type(permutations) is not int
        or permutations < 0
    ):
        raise PalaeoError("invalid_option", "Use Boolean switches and a nonnegative integer permutation count")
    left, right, order = _aligned_blocks(x, y)
    n, p = left.shape
    q = right.shape[1]
    guard_bytes(96 * (n * (p + q) + (p + q) ** 2), "PLS cross-covariances")
    guard_work((n + min(p, q)) * (p + q) ** 2, "work_units", "PLS cross-covariances")
    a, ma, sa = _center(left.values, standardize)
    b, mb, sb = _center(right.values[order], standardize)
    cross = a.T @ b
    u, s, v = np.linalg.svd(cross, full_matrices=False)
    denom = float(np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b))
    if s[0] ** 2 <= 1e-26 * denom:
        raise PalaeoError("zero_covariance", "No nonzero PLS axis is resolved")
    k = int((s > s[0] * 1e-12).sum())
    signs = np.sign(u[np.argmax(abs(u[:, :k]), axis=0), np.arange(k)])
    u, v = u[:, :k] * signs, v[:k].T * signs
    xx, yy = a @ u, b @ v
    correlations = np.sum(xx * yy, axis=0) / (np.linalg.norm(xx, axis=0) * np.linalg.norm(yy, axis=0))
    rv = float(np.sum(cross**2) / denom)
    extra = {"permutations": 0, "exact": False, "p_value": None}
    notes = []
    if permutations:
        _, members = blocks(None, left, exchangeable, "two_block_pls", right)
        extra = _rv_permutation(a, b, denom, check_permutations(permutations), seed, members, rv)
    if np.any(-np.diff(s[:k]) < 1e-10 * s[0]):
        notes.append(Diagnostic("tied_axes", "Equal singular values identify a joint subspace only"))
    unit_cross = (
        cross / (n - 1) if standardize else cross / (np.linalg.norm(a, axis=0)[:, None] * np.linalg.norm(b, axis=0))
    )
    return Result(
        "two_block_pls",
        dict(
            n=n,
            rv=rv,
            statistic=rv,
            singular_values=s[:k] / (n - 1),
            covariance_explained=s[:k] ** 2 / np.sum(s**2),
            squared_covariance_percent=100 * np.mean(unit_cross**2),
            x_scores=axis_table(xx, left.samples, "PLS"),
            y_scores=axis_table(yy, left.samples, "PLS"),
            x_loadings=axis_table(u, left.columns, "PLS", "variable"),
            y_loadings=axis_table(v, right.columns, "PLS", "variable"),
            correlations=correlations,
            cross_covariance=cross / (n - 1),
            x_center=ma,
            y_center=mb,
            x_scale=sa,
            y_scale=sb,
            **extra,
        ),
        diagnostics=notes,
        warnings=[*left.warnings, *right.warnings],
        headline=("rv", "p_value", "n"),
    )
