"""Unconstrained ordination: PCA, PCoA and NMDS. Principal coordinates analysis is the ported, verified kernel."""

from typing import Literal

import numpy as np

from ._data import Abundance, Counts, Distance, Measurements, Transformed, as_container, square_guard
from ._errors import PalaeoError, guard_bytes, option
from ._registry import operation, used_seed
from ._result import Result, Table

EIGENGAP_THRESHOLD = 1e-8


def axis_table(matrix, rows, prefix, index_name="sample"):
    """A scores table with columns `<prefix>1..k`."""
    matrix = np.asarray(matrix)
    return Table({f"{prefix}{k + 1}": matrix[:, k] for k in range(matrix.shape[1])}, index=rows, index_name=index_name)


def selected_subspace_info(eigenvalues, k, eigenvalue_tolerance):
    """Describe whether a cutoff retains complete numerically resolved positive blocks."""
    values = np.asarray(eigenvalues, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all() or
        np.any(values[:-1] < values[1:]) or not np.isfinite(eigenvalue_tolerance) or eigenvalue_tolerance <= 0):
        raise ValueError("Expected a finite descending spectrum and positive eigenvalue tolerance")
    rank = int(np.sum(values > eigenvalue_tolerance))
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or not 1 <= k <= rank:
        raise ValueError("Selected dimensions must lie within the positive eigenvalue rank")
    gaps = {cutoff: float((values[cutoff - 1] - values[cutoff]) / values[0])
            for cutoff in range(1, rank)}
    allowed = [cutoff for cutoff in range(1, rank + 1)
               if cutoff == rank or gaps[cutoff] > EIGENGAP_THRESHOLD]
    return {"identifiable": k in allowed, "requested_dimensions": int(k), "positive_rank": rank,
            "relative_cutoff_gap": gaps.get(k), "threshold": EIGENGAP_THRESHOLD,
            "allowed_identifiable_dimensions": allowed,
            "largest_allowed_dimensions_at_or_below_requested": max((cutoff for cutoff in allowed if cutoff <= k), default=0)}


@operation(domain="ordination", summary="Principal coordinates analysis (classical/metric MDS) of a dissimilarity matrix",
           keywords=("pcoa", "principal coordinates", "mds", "metric", "classical", "ordination", "gower", "torgerson"),
           conventions=("Gower double centring of -d^2/2; coordinates = eigenvectors * sqrt(eigenvalue)",
                        "positive axes only; negative eigenvalues are reported, never corrected (no Cailliez or Lingoes)",
                        "axis proportions are of positive inertia, not of total variance",
                        "PAST's transformation exponent c = 2 corresponds to this convention",
                        "these defaults describe exponent=2 and correction=none; Lingoes or Cailliez can be requested after distance exponentiation"),
           variants=("correction",), plot="ordination:plot")
def pcoa(x, dimensions: int = 2, *, exponent: float = 2.0,
         correction: Literal["none", "lingoes", "cailliez"] = "none"):
    """Principal coordinates analysis of a `Distance`.

    Gower centring applies the supplied exponent to distances. Lingoes adds a constant to
    squared effective distances and Cailliez to effective distances, both off the diagonal.
    Returns `scores` (samples by `dimensions` axes), the full `eigenvalues` spectrum,
    `axis_positive_inertia`, the Gram matrix over all positive axes (`positive_gram`, which is
    sign- and rotation-free), and negative-eigenvalue diagnostics. A cutoff that would split a
    numerically tied eigenvalue pair is refused (`nonidentifiable_axes`) because the retained axes
    would be arbitrary; the error lists the dimensions that are identifiable.

    >>> import palaeokit as pk
    >>> d = pk.distance(pk.counts([[9, 1, 0], [5, 5, 0], [0, 2, 8], [1, 1, 8]]), "bray_curtis")
    >>> pk.pcoa(d, dimensions=2).scores.values.shape
    (4, 2)
    """
    table = as_container(x, (Distance,), "pcoa", "Compute one with distance(x, method)")
    if not isinstance(dimensions, int) or isinstance(dimensions, bool) or dimensions < 1:
        raise PalaeoError("invalid_dimensions", "dimensions must be a positive integer")
    distances = table.values
    n = len(distances)
    if n <= dimensions:
        raise PalaeoError("insufficient_samples", "More retained samples than ordination dimensions are required",
                          retained=n, dimensions=dimensions)
    option(correction, ("none", "lingoes", "cailliez"), "correction")
    square_guard(n, 16 if correction == "cailliez" else 6, "PCoA distance and eigen matrices")
    from ._ordination_extensions import corrected_distances
    squared, additive_constant = corrected_distances(distances, exponent, correction)
    centred = -0.5 * (squared - squared.mean(axis=0)[None, :] - squared.mean(axis=1)[:, None] + squared.mean())
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(centred)
    except np.linalg.LinAlgError as exc:
        raise PalaeoError("ordination_failed", "Symmetric eigendecomposition did not converge") from exc
    eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
    tolerance = float(np.finfo(np.float64).eps * n * max(1.0, np.abs(eigenvalues).max()))
    positive = eigenvalues > tolerance
    if int(positive.sum()) < dimensions:
        raise PalaeoError("insufficient_positive_axes", "Requested dimensions exceed positive PCoA rank",
                          requested=dimensions, available=int(positive.sum()), eigenvalue_tolerance=tolerance)
    subspace = selected_subspace_info(eigenvalues, dimensions, tolerance)
    if not subspace["identifiable"]:
        raise PalaeoError("nonidentifiable_axes", "Requested PCoA cutoff is numerically unresolved between retained and excluded positive axes",
                          hint=f"Identifiable dimensions: {subspace['allowed_identifiable_dimensions']}.",
                          eigenvalues=eigenvalues.tolist(), **subspace)
    coordinates = eigenvectors[:, :dimensions] * np.sqrt(eigenvalues[:dimensions])
    positive_coordinates = eigenvectors[:, positive] * np.sqrt(eigenvalues[positive])
    positive_gram = positive_coordinates @ positive_coordinates.T
    negative = eigenvalues[eigenvalues < -tolerance]
    negative_magnitude = float(-negative.sum())
    positive_total = float(eigenvalues[positive].sum())
    warnings = list(table.warnings)
    if len(negative):
        warnings.append({"code": "negative_eigenvalues", "message": "Dissimilarities have material negative PCoA eigenvalues; no correction applied",
                         "details": {"count": len(negative), "threshold": tolerance,
                                     "negative_inertia_magnitude": negative_magnitude}})
    return Result("pcoa", {
        "scores": axis_table(coordinates, table.samples, "PCo"), "eigenvalues": eigenvalues,
        "axis_positive_inertia": eigenvalues[:dimensions] / positive_total, "dimensions": dimensions,
        "metric": table.metric, "samples": table.samples, "positive_gram": positive_gram,
        "exponent": exponent, "correction": correction, "additive_constant": additive_constant,
        "eigenvalue_tolerance": tolerance, "negative_eigenvalues": negative,
        "negative_inertia_magnitude": negative_magnitude,
        "negative_to_positive_inertia": negative_magnitude / positive_total, "identifiability": subspace,
        "metadata": table.metadata},
        warnings=warnings,
        diagnostics=[{"code": "axis_orientation", "message": "Eigenaxis signs and orientations within tied eigenspaces are arbitrary",
                      "details": {}}],
        headline=("axis_positive_inertia",))


# ---------------------------------------------------------------------------------------------------------------------
# Shared helpers for the linear (Euclidean) ordinations and clustering

RAW_COUNTS_HINT = ("Transform first, for example pca(hellinger(x), ...), which makes Euclidean geometry meaningful for "
                   "assemblages; or pass counts_reason='...' to analyse raw counts deliberately.")


def linear_table(x, op, counts_reason=None):
    """(table, float values, diagnostics) for methods built on Euclidean geometry of the table's columns.

    Measurements, transformed tables and abundances are accepted. Raw counts are refused unless a reason is
    stated, because Euclidean geometry on raw counts is dominated by the most abundant taxa and by sample size."""
    table = as_container(x, (Measurements, Transformed, Abundance, Counts), op,
                         "Declare continuous data with measurements(x), or transform an assemblage first")
    diagnostics = []
    if isinstance(table, Counts):
        if counts_reason is None or not str(counts_reason).strip():
            raise PalaeoError("raw_counts", f"{op} on raw specimen counts is rarely meaningful: Euclidean geometry is "
                              "dominated by abundant taxa and by unequal sample totals", hint=RAW_COUNTS_HINT)
        diagnostics.append({"code": "raw_counts_analysed", "message": f"Raw counts analysed as stated: {str(counts_reason).strip()}",
                            "details": {"counts_reason": str(counts_reason).strip()}})
    elif counts_reason is not None:
        raise PalaeoError("invalid_option", "counts_reason applies only to raw Counts tables")
    values = np.asarray(table.values, dtype=np.float64)
    if np.isnan(values).any():
        raise PalaeoError("missing_values", f"{op} needs a complete table; this one has missing cells",
                          hint="Remove incomplete samples or variables explicitly with exclude(...) or exclude_taxa(...).",
                          missing_cells=int(np.isnan(values).sum()))
    return table, values, diagnostics


def orient(vectors, *others):
    """Flip each column so that its largest-magnitude entry is positive (first such entry on ties); apply the same
    signs to the matching columns of `others`."""
    vectors = np.array(vectors, dtype=np.float64)
    if vectors.size == 0:
        return (vectors, *[np.array(o, dtype=np.float64) for o in others])
    pick = np.argmax(np.abs(vectors), axis=0)
    signs = np.sign(vectors[pick, np.arange(vectors.shape[1])])
    signs[signs == 0] = 1.0
    return (vectors * signs, *[np.array(o, dtype=np.float64) * signs for o in others])


def check_dimensions(dimensions, available, op, eigenvalues=None, tolerance=None):
    """Validate a requested number of axes against the positive rank; refuse a cutoff inside a tied eigenvalue pair."""
    if dimensions is None:
        return available
    if not isinstance(dimensions, (int, np.integer)) or isinstance(dimensions, bool) or dimensions < 1:
        raise PalaeoError("invalid_dimensions", "dimensions must be a positive integer")
    if dimensions > available:
        raise PalaeoError("insufficient_rank", f"{op}: requested dimensions exceed the number of non-null axes",
                          requested=int(dimensions), available=int(available))
    if eigenvalues is not None:
        subspace = selected_subspace_info(np.asarray(eigenvalues, dtype=float), int(dimensions), tolerance)
        if not subspace["identifiable"]:
            raise PalaeoError("nonidentifiable_axes", f"{op}: the requested cutoff splits numerically tied eigenvalues",
                              hint=f"Identifiable dimensions: {subspace['allowed_identifiable_dimensions']}.", **subspace)
    return int(dimensions)


# ---------------------------------------------------------------------------------------------------------------------
# Principal components analysis

@operation(domain="ordination", summary="Principal components analysis (SVD) on the covariance or correlation matrix",
           keywords=("pca", "principal components", "eigen", "biplot", "loadings", "variance", "correlation", "covariance",
                     "ordination", "svd", "prcomp"),
           conventions=("SVD of the column-centred (and, for matrix='correlation', unit-variance) table",
                        "eigenvalues are component variances with denominator N - 1, as stats::prcomp sdev^2",
                        "scores = U * S (= centred data times loadings); loadings are unit-length eigenvectors",
                        "explained = eigenvalue / sum of all eigenvalues (total variance)",
                        "each axis is oriented so that its largest-magnitude loading is positive",
                        "constant columns are refused (or dropped on request) under correlation scaling",
                        "mode=within fits group-centred residuals with the usual N-1 PCA denominator; between fits equally weighted group centroids",
                        "supplementary variables report Pearson correlations with observation scores"),
           variants=("matrix", "constant", "mode"), plot="ordination:plot")
def pca(x, dimensions: int | None = None, *, matrix: Literal["covariance", "correlation"],
        constant: Literal["error", "drop"] = "error", counts_reason: str | None = None,
        mode: Literal["pooled", "within", "between"] = "pooled", groups=None, supplementary=None):
    """Principal components analysis by singular value decomposition.

    `matrix` must be named: "covariance" analyses centred values (use it when variables share a unit and
    their variances matter, for example Hellinger-transformed assemblages); "correlation" also scales each
    column to unit variance (use it for measurements in different units). Accepts `Measurements`,
    `Transformed` and `Abundance` tables. Raw `Counts` are refused unless `counts_reason` says why, because
    PCA on raw counts is dominated by abundant taxa; transform with `hellinger()` first. Works when there
    are fewer samples than variables and when the table is rank-deficient: only non-null axes are kept.

    Within-group fits subtract group means for eigenanalysis, between-group fits use equally
    weighted group means. Both project the original observations on the fitted axes. A separate
    supplementary Measurements table supplies correlations with the scores. Sphericity and
    (for correlation PCA) KMO are reported where the fitting covariance is nonsingular.

    Under correlation scaling a constant column has no defined correlation, so it is refused unless
    `constant="drop"`, which drops it and records that. Under covariance scaling constant columns are kept
    (they get zero loadings) unless `constant="drop"`.

    Fields: `scores` (samples by axes), `loadings` (variables by axes), `eigenvalues` (variance of every
    component, N - 1 denominator), `explained` (proportion of total variance), `singular_values`,
    `total_variance`, `rank`, `center`, `scale`, `dropped_columns`. `dimensions` defaults to the rank.

    >>> import palaeokit as pk
    >>> m = pk.measurements({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.1, 5.9, 8.2], "c": [1.0, 0.0, 1.0, 0.0]})
    >>> r = pk.pca(m, matrix="correlation")
    >>> round(float(r.explained[0]), 4)
    0.7749
    """
    option(matrix, ("covariance", "correlation"), "matrix")
    option(constant, ("error", "drop"), "constant")
    table, values, diagnostics = linear_table(x, "pca", counts_reason)
    option(mode, ("pooled", "within", "between"), "mode")
    original = values
    effective_n = len(values)
    if mode != "pooled":
        from ._data import group_labels
        if groups is None:
            raise PalaeoError("missing_groups", "Grouped PCA requires group labels")
        labels = group_labels(groups, table, len(table))
        levels, inverse = np.unique(labels, return_inverse=True)
        if len(levels) < 2:
            raise PalaeoError("too_few_groups", "Grouped PCA requires at least two groups")
        means = np.stack([values[inverse == j].mean(axis=0) for j in range(len(levels))])
        values = values - means[inverse] if mode == "within" else means
        effective_n = len(table) - len(levels) + 1 if mode == "within" else len(levels)
    elif groups is not None:
        raise PalaeoError("invalid_option", "Select within or between mode when supplying groups")
    n, p = values.shape
    if n < 2:
        raise PalaeoError("insufficient_samples", "PCA needs at least two samples", retained=n)
    guard_bytes(8 * n * p * 4, "PCA working matrices")
    columns = list(table.columns)
    is_constant = np.ptp(values, axis=0) == 0
    warnings = list(table.warnings)
    dropped = [columns[j] for j in np.flatnonzero(is_constant)]
    if dropped and matrix == "correlation" and constant == "error":
        raise PalaeoError("constant_columns", "Correlation scaling is undefined for constant columns",
                          hint="Remove them with exclude_taxa(...), or pass constant='drop' to drop them with a record.",
                          columns=dropped)
    if dropped and constant == "drop":
        keep = ~is_constant
        values, columns = values[:, keep], [c for c, k in zip(columns, keep) if k]
        original = original[:, keep]
        warnings.append({"code": "constant_columns_dropped", "message": f"{len(dropped)} constant column(s) dropped before PCA",
                         "details": {"columns": dropped}})
    else:
        dropped = []
    if values.shape[1] == 0:
        raise PalaeoError("no_variation", "Every column is constant, so there is no variance to analyse")
    center = values.mean(axis=0)
    centred = values - center
    scale = values.std(axis=0, ddof=1) if matrix == "correlation" else np.ones(values.shape[1])
    work = centred / scale
    try:
        u, s, vt = np.linalg.svd(work, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise PalaeoError("ordination_failed", "Singular value decomposition did not converge") from exc
    m = min(n - 1, values.shape[1])
    u, s, vt = u[:, :m], s[:m], vt[:m]
    if s[0] == 0:
        raise PalaeoError("no_variation", "The table has no variance to analyse")
    singular_tolerance = float(max(n, values.shape[1]) * np.finfo(np.float64).eps * s[0])
    rank = int(np.sum(s > singular_tolerance))
    eigenvalues = s**2 / (n - 1)
    eigenvalue_tolerance = singular_tolerance**2 / (n - 1)
    k = check_dimensions(dimensions, rank, "pca", eigenvalues, eigenvalue_tolerance)
    loadings, scores = orient(vt[:k].T, u[:, :k] * s[:k])
    if mode != "pooled":
        center = original.mean(axis=0) if mode == "within" else center
        scores = ((original-center) / scale) @ loadings
    from ._ordination_extensions import adequacy, supplementary_correlations
    extras = adequacy(work, eigenvalues, rank, matrix, effective_n)
    if supplementary is not None:
        extras["supplementary_correlations"] = supplementary_correlations(supplementary, table.samples, scores, "PC")
    total = float(eigenvalues.sum())
    role = "variable" if isinstance(table, Measurements) else "taxon"
    if rank < m:
        diagnostics.append({"code": "rank_deficient", "message": f"The table has rank {rank} below its {m} possible axes; null axes are not returned",
                            "details": {"rank": rank, "possible_axes": m}})
    diagnostics.append({"code": "axis_orientation", "message": "Axis signs are fixed by orienting each axis's largest-magnitude loading positive",
                        "details": {}})
    return Result("pca", {
        "scores": axis_table(scores, table.samples, "PC"), "loadings": axis_table(loadings, columns, "PC", role),
        "eigenvalues": eigenvalues, "explained": eigenvalues / total, "singular_values": s,
        "total_variance": total, "rank": rank, "dimensions": k, "matrix": matrix,
        "center": dict(zip(columns, center.tolist())), "scale": dict(zip(columns, scale.tolist())),
        "dropped_columns": tuple(dropped), "samples": table.samples, "metadata": table.metadata, "mode": mode, **extras},
        warnings=warnings, diagnostics=diagnostics, headline=("explained",))


# ---------------------------------------------------------------------------------------------------------------------
# Non-metric multidimensional scaling

NMDS_SMIN = 1e-6


def _disparities(d, rank, order, ties):
    """Monotone (isotonic) least-squares fit of configuration distances `d` on the dissimilarity order.

    `rank` is the dense rank of each dissimilarity and `order` sorts by it. Primary ties: tied dissimilarities may
    receive different disparities (sorted by `d` within each tie block before PAVA). Secondary ties: tied
    dissimilarities share one disparity (their block mean enters PAVA with the block size as weight)."""
    from scipy.optimize import isotonic_regression
    out = np.empty_like(d)
    if ties == "primary":
        sequence = np.lexsort((d, rank))
        out[sequence] = isotonic_regression(d[sequence]).x
        return out
    sizes = np.bincount(rank)
    means = np.bincount(rank, weights=d) / sizes
    fitted = isotonic_regression(means, weights=sizes).x
    return fitted[rank]


def _stress1(d, dhat):
    denominator = float(np.dot(d, d))
    return float(np.sqrt(np.dot(d - dhat, d - dhat) / denominator)) if denominator > 0 else float("inf")


def _smacof(delta_rank, order, ties, X, max_iter, tolerance):
    """Non-metric SMACOF (Guttman transform with disparities normalised to the number of pairs)."""
    from scipy.spatial.distance import pdist, squareform
    n = len(X)
    pairs = n * (n - 1) / 2
    d = pdist(X)
    dhat = _disparities(d, delta_rank, order, ties)
    stress = _stress1(d, dhat)
    iterations, converged = 0, max_iter == 0 or stress < NMDS_SMIN
    while not converged and iterations < max_iter:
        dhat = dhat * np.sqrt(pairs / max(float(np.dot(dhat, dhat)), np.finfo(float).tiny))
        ratio = np.divide(dhat, d, out=np.zeros_like(d), where=d > 0)
        B = -squareform(ratio)
        B[np.diag_indices(n)] = -B.sum(axis=1)
        X = B @ X / n
        d = pdist(X)
        dhat = _disparities(d, delta_rank, order, ties)
        new = _stress1(d, dhat)
        iterations += 1
        converged = new < NMDS_SMIN or (stress - new) <= tolerance * stress
        stress = new
    return X, stress, iterations, converged


def _classical_start(squared, k):
    centred = -0.5 * (squared - squared.mean(axis=0)[None, :] - squared.mean(axis=1)[:, None] + squared.mean())
    values, vectors = np.linalg.eigh(centred)
    values, vectors = values[::-1][:k], vectors[:, ::-1][:, :k]
    return vectors * np.sqrt(np.clip(values, 0, None))


@operation(domain="ordination", summary="Non-metric multidimensional scaling (Kruskal stress-1, multi-start, Shepard diagnostics)",
           keywords=("nmds", "nmd", "non-metric", "nonmetric", "mds", "multidimensional scaling", "kruskal", "stress", "shepard",
                     "isomds", "monomds", "metamds", "ordination"),
           conventions=("Kruskal stress-1 = sqrt(sum (d - dhat)^2 / sum d^2) as a fraction (MASS::isoMDS prints 100 x this)",
                        "monotone regression by pool-adjacent-violators; ties='primary' lets tied dissimilarities take different "
                        "disparities (vegan::monoMDS weakties = TRUE), ties='secondary' forces them equal (weakties = FALSE)",
                        "optimised by non-metric SMACOF (Guttman transform); start 1 is classical scaling, the rest are seeded "
                        "uniform random configurations",
                        "final configuration centred, rotated to principal axes, each axis's largest-magnitude score positive, and "
                        "scaled so that configuration distances best match the dissimilarities in least squares"),
           variants=("ties",), plot="ordination:plot")
def nmds(x, dimensions: int = 2, *, ties: Literal["primary", "secondary"] = "primary", starts: int = 10,
         max_iter: int = 500, tolerance: float = 1e-7, init=None, seed: int | None = None):
    """Kruskal non-metric multidimensional scaling of a `Distance`.

    Finds a configuration whose inter-point distances are as monotone as possible with the dissimilarities
    (only their rank order is used). Each of `starts` starting configurations is optimised; the first is
    classical scaling (or `init`, a samples-by-`dimensions` array, when given) and the others are seeded
    random configurations. The best is kept. `max_iter=0` with `init` evaluates the stress of a given
    configuration without optimising it. Stress-1 below about 0.05 is a good fit and above 0.2 a poor one
    (Kruskal's rules of thumb); several starts reaching the same lowest stress suggest a global optimum.

    Fields: `scores` (samples by axes), `stress` (stress-1 as a fraction), `stress_by_start`,
    `converged`, `iterations`, `best_start`, `repeated_best` (starts within 1e-4 of the best), and
    `shepard` (one row per pair: dissimilarity, ordination distance, disparity, sorted by dissimilarity).

    >>> import palaeokit as pk
    >>> d = pk.as_distance([[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]])
    >>> r = pk.nmds(d, dimensions=1, starts=2, seed=1)
    >>> r.stress < 1e-4
    True
    """
    option(ties, ("primary", "secondary"), "ties")
    table = as_container(x, (Distance,), "nmds", "Compute one with distance(x, method)")
    if not isinstance(dimensions, int) or isinstance(dimensions, bool) or dimensions < 1:
        raise PalaeoError("invalid_dimensions", "dimensions must be a positive integer")
    for name, value, low in (("starts", starts, 1), ("max_iter", max_iter, 0)):
        if not isinstance(value, int) or isinstance(value, bool) or value < low:
            raise PalaeoError("invalid_option", f"{name} must be an integer of at least {low}")
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) or not 0 <= tolerance < 1:
        raise PalaeoError("invalid_option", "tolerance must be a number in [0, 1)")
    delta_matrix = np.asarray(table.values, dtype=np.float64)
    n = len(delta_matrix)
    if n < dimensions + 2:
        raise PalaeoError("insufficient_samples", "NMDS needs at least dimensions + 2 samples", retained=n, dimensions=dimensions)
    square_guard(n, 6, "NMDS distance and Guttman matrices")
    delta = delta_matrix[np.triu_indices(n, k=1)]
    if np.ptp(delta) == 0:
        raise PalaeoError("degenerate_dissimilarities", "All dissimilarities are equal, so their rank order carries no information")
    order = np.argsort(delta, kind="stable")
    _, rank = np.unique(delta, return_inverse=True)
    if init is not None:
        try:
            first = np.array(init.values if hasattr(init, "values") and not isinstance(init, np.ndarray) else init, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise PalaeoError("invalid_init", "init must be a numeric samples-by-dimensions array") from exc
        if first.shape != (n, dimensions) or not np.isfinite(first).all():
            raise PalaeoError("invalid_init", "init must be a finite samples-by-dimensions array",
                              expected=[n, dimensions], got=list(first.shape))
        if np.ptp(first, axis=0).max() == 0:
            raise PalaeoError("invalid_init", "init places every sample at the same point")
    else:
        first = _classical_start(delta_matrix**2, dimensions)
        if np.ptp(first, axis=0).max() == 0:
            first = None
    rng = np.random.default_rng(used_seed(seed)) if starts > 1 or first is None else None
    configurations, stresses, iterations, converged = [], [], [], []
    for start in range(starts):
        X = first if start == 0 and first is not None else rng.uniform(-1, 1, size=(n, dimensions))
        X = X - X.mean(axis=0)
        X, stress, its, ok = _smacof(rank, order, ties, X, max_iter, tolerance)
        configurations.append(X)
        stresses.append(stress)
        iterations.append(its)
        converged.append(ok)
    best = int(np.argmin(stresses))
    X = configurations[best] - configurations[best].mean(axis=0)
    if max_iter > 0:
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        X = orient(X @ vt.T)[0]
    from scipy.spatial.distance import pdist
    d = pdist(X)
    scale = float(np.dot(delta, d) / np.dot(d, d)) if max_iter > 0 else 1.0
    X, d = X * scale, d * scale
    dhat = _disparities(d, rank, order, ties)
    stress = _stress1(d, dhat)
    stresses = np.asarray(stresses)
    repeated = int(np.sum(stresses - stresses[best] <= 1e-4))
    i, j = np.triu_indices(n, k=1)
    labels = table.samples
    warnings, diagnostics = list(table.warnings), []
    if max_iter == 0:
        diagnostics.append({"code": "stress_evaluated_only", "message": "max_iter=0: the stress of the starting configuration was evaluated without optimisation",
                            "details": {}})
    elif not converged[best]:
        warnings.append({"code": "not_converged", "message": f"The best start did not converge within max_iter={max_iter}; increase max_iter",
                         "details": {"iterations": iterations[best], "stress": stress}})
    if max_iter > 0 and starts > 1 and repeated == 1:
        diagnostics.append({"code": "best_not_repeated", "message": "Only one start reached the lowest stress; more starts may find a better solution",
                            "details": {"starts": starts}})
    if np.any(delta == 0):
        diagnostics.append({"code": "zero_dissimilarities", "message": "Some distinct samples have zero dissimilarity",
                            "details": {"pairs": int(np.sum(delta == 0))}})
    shepard = Table({"sample_a": [labels[a] for a in i[order]], "sample_b": [labels[b] for b in j[order]],
                     "dissimilarity": delta[order], "distance": d[order], "disparity": dhat[order]},
                    index=list(range(1, len(order) + 1)), index_name="pair")
    diagnostics.append({"code": "axis_orientation", "message": "Axes are principal axes of the configuration; signs fixed by the largest-magnitude score",
                        "details": {}})
    return Result("nmds", {
        "scores": axis_table(X, labels, "NMDS"), "stress": stress, "stress_by_start": stresses,
        "converged": bool(converged[best]), "iterations": int(iterations[best]), "best_start": best + 1,
        "repeated_best": repeated, "starts": starts, "ties": ties, "dimensions": dimensions, "shepard": shepard,
        "metric": table.metric, "samples": labels, "metadata": table.metadata},
        warnings=warnings, diagnostics=diagnostics, headline=("stress",))
