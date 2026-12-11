"""Distance-based multivariate tests and indicators: ANOSIM, PERMDISP, Mantel, partial Mantel, SIMPER, IndVal."""

from itertools import combinations
from typing import Literal

import numpy as np

from ._data import (Abundance, Counts, Distance, Occurrences, Transformed, as_container,
                    group_labels, require_nonempty, square_guard)
from ._errors import PalaeoError, guard_bytes, option
from ._permanova import principal_axes, signed_squares
from ._permute import (TIE_TOLERANCE, allocation_schedule, blocks, check_permutations, grouping, record,
                       sample_schedule, strata_notes, tail)
from ._registry import operation
from ._result import Result, Table

CHUNK_CELLS = 2**22
MEDIAN_TOLERANCE = 1e-13
MEDIAN_ITERATIONS = 100_000


def _chunks(draws, width):
    step = max(1, CHUNK_CELLS // max(1, width))
    return [(start, min(draws, start + step)) for start in range(0, draws, step)]


def _relabel(indices, codes):
    """Group code of every sample under each allocation: slot p keeps codes[p] and receives sample indices[k, p]."""
    labels = np.empty_like(indices)
    np.put_along_axis(labels, indices, np.broadcast_to(codes, indices.shape), axis=1)
    return labels


def _no_variation(table, op):
    if not np.any(table.values):
        raise PalaeoError("zero_total_variation", f"{op} needs some dissimilarity between samples; every distance is zero",
                          hint="All samples are identical under this dissimilarity, so there is nothing to test.")


# ANOSIM ----------------------------------------------------------------------------------------------------------

def _anosim_statistics(ranks, iu, indices, codes):
    m = len(ranks)
    out = np.empty(len(indices))
    for start, stop in _chunks(len(indices), m):
        labels = _relabel(indices[start:stop], codes)
        within = labels[:, iu[0]] == labels[:, iu[1]]
        count = within.sum(axis=1)
        mean_within = (within @ ranks) / count
        mean_between = ((~within) @ ranks) / (m - count)
        out[start:stop] = (mean_between - mean_within) / (m / 2)
    return out


@operation(domain="multivariate", summary="ANOSIM: rank-based permutation test of separation between groups of samples",
           keywords=("anosim", "analysis of similarities", "clarke", "groups", "compare groups", "rank", "assemblage",
                     "dissimilarity", "permutation", "separation", "strata"),
           conventions=("R = (mean rank between - mean rank within) / (M/2), M = n(n-1)/2 dissimilarities ranked with "
                        "average ranks for ties (Clarke 1993; vegan anosim)",
                        "exact enumeration of distinct group allocations when small (observed once, p = b/M), otherwise "
                        "p = (b+1)/(B+1) from B seeded draws; ties within sqrt(machine epsilon) count as exceedances",
                        "strata: labels permuted only within blocks"),
           variants=("pairwise",), plot="multivariate:null_distribution")
def anosim(x, groups, *, strata=None, permutations: int = 9999, exchangeable: bool = False, pairwise: bool = False,
           seed: int | None = None):
    """Analysis of similarities (Clarke 1993): do between-group dissimilarities rank higher than within-group ones?

    `x` is a `Distance`; `groups` is one label per sample or a metadata column name; each group needs
    at least two samples. R lies in [-1, 1]: near 0 when grouping explains nothing, 1 when every
    between-group dissimilarity exceeds every within-group one. Like PERMANOVA, a large R can reflect
    different dispersions as well as different locations. `strata` restricts permutations to blocks.

    Fields: `statistic` (R), `p_value`, `exact`, `permutations`, `n`, `mean_rank_between`,
    `mean_rank_within`, `group_sizes`, `permuted` and `permutation`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[8, 1, 0], [7, 2, 1], [9, 1, 1], [1, 8, 2], [2, 7, 1], [1, 9, 0]])
    >>> r = pk.anosim(pk.distance(c, "bray_curtis"), ["A", "A", "A", "B", "B", "B"])
    >>> round(r.statistic, 4), r.exact, r.p_value
    (1.0, True, 0.1)
    """
    from scipy.stats import rankdata
    table = as_container(x, (Distance,), "anosim", "Compute one with distance(x, method)")
    if not isinstance(pairwise, bool):
        raise PalaeoError("invalid_option", "pairwise must be True or False")
    requested = check_permutations(permutations)
    n = len(table.samples)
    square_guard(n, 4, "ANOSIM ranked dissimilarities")
    labels, order, sizes, warnings = grouping(groups, table, n, op="anosim")
    strata_labels, members = blocks(strata, table, exchangeable, "anosim")
    mode, space, indices = allocation_schedule(labels, requested, seed, members)
    _no_variation(table, "anosim")
    iu = np.triu_indices(n, k=1)
    ranks = rankdata(table.values[iu])
    codes = np.asarray([order.index(label) for label in labels], dtype=np.int64)
    statistic = float(_anosim_statistics(ranks, iu, np.arange(n)[None, :], codes)[0])
    permuted = _anosim_statistics(ranks, iu, indices, codes)
    p_value, extreme, denominator = tail(permuted, statistic, mode, space, requested)
    within = codes[iu[0]] == codes[iu[1]]
    warnings = list(table.warnings) + warnings
    if len(set(sizes.values())) > 1:
        warnings.append({"code": "unequal_group_sizes", "message": "Unequal group sizes or dispersions can make R large without a shift in location",
                         "details": {"group_sizes": sizes}})
    return Result("anosim", {
        "pairwise": _distance_posthoc("anosim", table, labels, order, strata_labels, requested, exchangeable, seed) if pairwise else None,
        "statistic": statistic, "p_value": p_value, "exact": mode == "exact", "permutations": len(indices), "n": n,
        "mean_rank_between": float(ranks[~within].mean()), "mean_rank_within": float(ranks[within].mean()),
        "groups": tuple(labels), "group_labels": tuple(order), "group_sizes": sizes,
        "strata": None if strata_labels is None else tuple(strata_labels), "metric": table.metric,
        "permuted": permuted, "permutation": record(mode, requested, space, extreme, denominator, seed, strata_labels)},
        warnings=warnings, diagnostics=strata_notes(strata_labels, members, labels, table, exchangeable, "anosim"),
        headline=("statistic", "p_value", "exact", "n"))


# PERMDISP --------------------------------------------------------------------------------------------------------

def _spatial_median(points):
    """Geometric median by Weiszfeld iteration with the Vardi-Zhang step at data points, from the coordinatewise median."""
    if points.shape[1] == 0:
        return np.empty(0), True
    current = np.median(points, axis=0)
    scale = max(1.0, float(np.abs(points).max()))
    for _ in range(MEDIAN_ITERATIONS):
        gaps = np.sqrt(((points - current) ** 2).sum(axis=1))
        at = gaps <= 1e-15 * scale
        weights = 1 / gaps[~at]
        if not len(weights):
            return current, True
        target = (weights[:, None] * points[~at]).sum(axis=0) / weights.sum()
        if at.any():
            pull = np.sqrt((((points[~at] - current) * weights[:, None]).sum(axis=0) ** 2).sum())
            share = min(1.0, at.sum() / pull) if pull > 0 else 1.0
            target = (1 - share) * target + share * current
        step = float(np.sqrt(((target - current) ** 2).sum()))
        current = target
        if step <= MEDIAN_TOLERANCE * scale:
            return current, True
    return current, False


def _anova(values, positions):
    """(F, SS_between, SS_within) for one-way ANOVA of each row of `values` with fixed group positions."""
    grand = values.mean(axis=1, keepdims=True)
    between = np.zeros(len(values))
    within = np.zeros(len(values))
    for where in positions:
        part = values[:, where]
        mean = part.mean(axis=1, keepdims=True)
        between += len(where) * ((mean - grand) ** 2)[:, 0]
        within += ((part - mean) ** 2).sum(axis=1)
    return between, within


def _f_values(between, within, magnitude, df_between, df_within, observed):
    """ANOVA F; sums of squares within 64 eps of the distances' squared magnitude count as zero."""
    tolerance = 64 * np.finfo(float).eps * magnitude
    zero = within <= tolerance
    if observed and zero.any():
        raise PalaeoError("undefined_observed_statistic",
                          "Every sample is equally far from its group centre within groups, so the ANOVA F is not finite",
                          ss_between=float(between[0]), ss_within=float(within[0]))
    if np.any(zero & (between <= tolerance)):
        raise PalaeoError("undefined_permutation_statistic", "A permuted allocation has no variation in distances to centres")
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (between / df_between) / (within / df_within)
    f[zero] = np.inf
    return f


@operation(domain="multivariate",
           summary="PERMDISP: multivariate dispersion (distance to group centroid or median) with ANOVA and permutation test",
           keywords=("permdisp", "betadisper", "dispersion", "homogeneity", "multivariate spread", "beta diversity",
                     "variance", "groups", "centroid", "spatial median", "anderson"),
           conventions=("vegan betadisper: PCoA of the full double-centred eigensystem, axes with |lambda| > "
                        "max(sqrt(eps), sqrt(eps)*lambda_1); squared distance to the group centre = positive-axis part "
                        "minus negative-axis part; negative values truncated to zero; bias.adjust=FALSE",
                        "centre='median': spatial (geometric) median found separately in the positive- and negative-axis "
                        "subspaces, by Weiszfeld iteration to 1e-13 (vegan uses optim BFGS)",
                        "F = (SS_between/(G-1)) / (SS_within/(n-G)) on the distances",
                        "vegan permutest: subtract each group's mean distance and permute these full-model residuals across "
                        "fixed group slots within strata; p = (b+1)/(B+1) for B residual shuffles, excluding identity "
                        "when enumerating all nonidentity sample orders"),
           variants=("centre","pairwise"), plot="multivariate:distances_by_group")
def permdisp(x, groups, *, centre: Literal["centroid", "median"] = "centroid", strata=None, permutations: int = 9999,
             exchangeable: bool = False, pairwise: bool = False, seed: int | None = None):
    """Homogeneity of multivariate dispersions (Anderson 2006): distances of samples to their group centre.

    Principal coordinates of the `Distance` (keeping negative-eigenvalue axes, as vegan's
    `betadisper`) locate each group's centroid or spatial median; each sample's distance to its group
    centre measures dispersion. A one-way ANOVA F compares the groups, with a parametric p
    (`f_test_p_value`) and a permutation p (`p_value`) from shuffling within-group centred distances
    across fixed group slots, restricted to `strata` when given (vegan's `permutest`). Use it
    beside `permanova` or `anosim`: a difference in dispersion can make those tests significant without a
    shift in location.

    Fields: `distances` (per sample), `group_means`, `statistic` (F), `df_between`, `df_within`,
    `p_value`, `f_test_p_value`, `exact`, `permutations`, the eigenvalue spectrum and truncation counts.

    >>> import palaeokit as pk
    >>> c = pk.counts([[8, 1, 0], [7, 2, 1], [9, 1, 1], [1, 8, 2], [2, 7, 1], [1, 9, 0]])
    >>> r = pk.permdisp(pk.distance(c, "bray_curtis"), ["A", "A", "A", "B", "B", "B"])
    >>> r.group_means["mean"].round(4).tolist(), r.exact
    ([0.0773, 0.0931], True)
    """
    from scipy.stats import f as f_distribution
    option(centre, ("centroid", "median"), "centre")
    if not isinstance(pairwise, bool):
        raise PalaeoError("invalid_option","pairwise must be True or False")
    table = as_container(x, (Distance,), "permdisp", "Compute one with distance(x, method)")
    requested = check_permutations(permutations)
    n = len(table.samples)
    square_guard(n, 6, "PERMDISP eigendecomposition")
    labels, order, sizes, warnings = grouping(groups, table, n, op="permdisp")
    strata_labels, members = blocks(strata, table, exchangeable, "permdisp")
    if all(len({labels[i] for i in where}) == 1 for where in members):
        raise PalaeoError("no_alternative_allocation", "No residual can move between groups within these strata")
    mode, space, indices = sample_schedule(n, requested, seed, members)
    if mode == "exact":
        indices = indices[1:]  # The identity has F = 0 for centred residuals; add the observed F once below.
    _no_variation(table, "permdisp")
    eigenvalues, coordinates, signs, keep, threshold = principal_axes(np.asarray(table.values, dtype=np.float64))
    group_array = np.asarray(labels, dtype=object)
    diagnostics = strata_notes(strata_labels, members, labels, table, exchangeable, "permdisp")
    centres = None
    if centre == "median":
        centres, unconverged = {}, []
        for label in order:
            points = coordinates[group_array == label]
            parts = []
            for side in (signs > 0, signs < 0):
                point, converged = _spatial_median(points[:, side])
                parts.append(point)
                if not converged:
                    unconverged.append(label)
            merged = np.empty(coordinates.shape[1])
            merged[signs > 0], merged[signs < 0] = parts
            centres[label] = merged
        if unconverged:
            raise PalaeoError("median_not_converged", "The spatial median iteration did not converge",
                              groups=sorted(set(unconverged)))
        if any(size == 2 for size in sizes.values()):
            diagnostics.append({"code": "two_sample_median",
                                "message": "The spatial median of two samples is any point between them; the midpoint is used"})
    signed = signed_squares(coordinates, signs, labels, order, centres)
    truncated = signed < 0
    z = np.sqrt(np.maximum(signed, 0))
    positions = [np.flatnonzero(group_array == label) for label in order]
    df_between, df_within = len(order) - 1, n - len(order)
    between, within = _anova(z[None, :], positions)
    magnitude = float((z**2).sum())
    statistic = float(_f_values(between, within, magnitude, df_between, df_within, True)[0])
    residuals = z.copy()
    for where in positions:
        residuals[where] -= z[where].mean()
    permuted = np.empty(len(indices))
    for start, stop in _chunks(len(indices), n):
        b, w = _anova(residuals[indices[start:stop]], positions)
        permuted[start:stop] = _f_values(b, w, float(within[0]), df_between, df_within, False)
    extreme = int(np.count_nonzero(permuted >= statistic - TIE_TOLERANCE))
    denominator = len(indices) + 1
    p_value = (extreme + 1) / denominator
    warnings = list(table.warnings) + warnings
    if np.any(eigenvalues < -threshold):
        warnings.append({"code": "negative_eigenvalues", "message": "Distances to centres include signed negative-eigenvalue axes; no correction applied",
                         "details": {"threshold": threshold}})
    if truncated.any():
        warnings.append({"code": "negative_squared_dispersion", "message": "Negative signed squared distances to centres were truncated to zero",
                         "details": {"sample_ids": [s for s, flag in zip(table.samples, truncated) if flag]}})
    return Result("permdisp", {
        "pairwise": _distance_posthoc("permdisp", table, labels, order, strata_labels, requested, exchangeable, seed, z) if pairwise else None,
        "statistic": statistic, "p_value": p_value, "f_test_p_value": float(f_distribution.sf(statistic, df_between, df_within)),
        "exact": mode == "exact", "permutations": len(indices), "n": n, "centre": centre,
        "df_between": df_between, "df_within": df_within, "ss_between": float(between[0]), "ss_within": float(within[0]),
        "distances": Table({"group": labels, "distance": z, "squared_distance": signed}, index=table.samples, index_name="sample"),
        "group_means": Table({"n": [sizes[label] for label in order],
                              "mean": [float(z[group_array == label].mean()) for label in order],
                              "median": [float(np.median(z[group_array == label])) for label in order]},
                             index=order, index_name="group"),
        "eigenvalues": eigenvalues, "threshold": threshold,
        "retained_positive_axes": int(np.sum(eigenvalues > threshold)), "retained_negative_axes": int(np.sum(eigenvalues < -threshold)),
        "negative_squared_count": int(truncated.sum()), "groups": tuple(labels), "group_labels": tuple(order),
        "strata": None if strata_labels is None else tuple(strata_labels), "metric": table.metric,
        "permuted": permuted, "permutation": {**record(mode, requested, space, extreme, denominator, seed, strata_labels),
                                              "draws": len(indices), "response": "within_group_residuals"}},
        warnings=warnings, diagnostics=diagnostics, headline=("statistic", "p_value", "exact", "n"))


# Mantel ----------------------------------------------------------------------------------------------------------

def _pair_vectors(tables, method, op):
    first = tables[0]
    for other in tables[1:]:
        if other.samples != first.samples:
            raise PalaeoError("matrix_alignment", f"{op} needs dissimilarity matrices over the same samples in the same order",
                              hint="Build both from tables with identical sample labels, or select() them into the same order.")
    from scipy.stats import rankdata
    n = len(first.samples)
    if n < 3:
        raise PalaeoError("insufficient_samples", f"{op} needs at least three samples", retained=n)
    iu = np.triu_indices(n, k=1)
    vectors = []
    for table in tables:
        values = np.asarray(table.values, dtype=np.float64)[iu]
        if method == "spearman":
            values = rankdata(values)
        if np.all(values == values[0]):
            raise PalaeoError("constant_distances", f"{op} correlation is undefined when every dissimilarity in a matrix is equal")
        vectors.append(values)
    return iu, vectors


def _centred_matrix(vector, iu, n):
    centred = vector - vector.mean()
    matrix = np.zeros((n, n))
    matrix[iu] = centred / np.sqrt((centred**2).sum())
    return matrix + matrix.T


def _permuted_correlations(matrix, iu, others, indices):
    """Correlation of the row/column-permuted matrix's upper triangle with each unit-length centred vector in `others`."""
    n = len(matrix)
    out = np.empty((len(others), len(indices)))
    stack = np.stack(others, axis=1)
    for start, stop in _chunks(len(indices), n * n):
        block = indices[start:stop]
        permuted = matrix[block[:, :, None], block[:, None, :]][:, iu[0], iu[1]]
        out[:, start:stop] = (permuted @ stack).T
    return out


def _unit(vector):
    centred = vector - vector.mean()
    return centred / np.sqrt((centred**2).sum())


def _mantel_setup(tables, method, strata, permutations, exchangeable, seed, op):
    requested = check_permutations(permutations)
    iu, vectors = _pair_vectors(tables, method, op)
    n = len(tables[0].samples)
    square_guard(n, 4, f"{op} matrices")
    strata_labels, members = blocks(strata, tables[0], exchangeable, op, *tables[1:])
    mode, space, indices = sample_schedule(n, requested, seed, members)
    return requested, iu, vectors, n, strata_labels, members, mode, space, indices


MANTEL_CONVENTIONS = ("statistic: Pearson correlation of the upper-triangle dissimilarities, or Spearman (Pearson on "
                      "average ranks); vegan mantel",
                      "rows and columns of x are permuted together; one-sided test of a larger correlation, ties within "
                      "sqrt(machine epsilon) counted as exceedances",
                      "exact over all n! sample orders (or within strata) when small, p = b/n!; otherwise "
                      "p = (b+1)/(B+1) from B seeded permutations")


@operation(domain="multivariate", summary="Mantel test: permutation test of correlation between two dissimilarity matrices",
           keywords=("mantel", "matrix correlation", "distance decay", "isolation by distance", "environment", "geography",
                     "spatial", "dissimilarity", "correlation", "permutation"),
           conventions=MANTEL_CONVENTIONS, variants=("method","alternative"), plot="multivariate:null_distribution")
def mantel(x, y, *, method: Literal["pearson", "spearman"] = "pearson", strata=None, permutations: int = 9999,
           exchangeable: bool = False, alternative: Literal["greater","two_sided"] = "greater", seed: int | None = None):
    """Mantel test: is dissimilarity in `x` correlated with dissimilarity in `y` across the same samples?

    Both are `Distance` containers over the same samples in the same order (for example assemblage
    Bray-Curtis and geographic or environmental Euclidean distance). The statistic is the Pearson or
    Spearman correlation of the n(n-1)/2 pairs; the p-value is one-sided (positive association). The
    pairs are not independent, which is why significance comes from permuting samples, not from the
    correlation's textbook p. Ordered samples require `strata` or `exchangeable=True`.

    Fields: `statistic` (r), `method`, `p_value`, `exact`, `permutations`, `n`, `pairs`, `permuted`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[9, 1, 0], [6, 3, 1], [4, 4, 2], [2, 5, 4], [1, 3, 7]])
    >>> e = pk.as_distance([[0, 1, 2, 3, 4], [1, 0, 1, 2, 3], [2, 1, 0, 1, 2], [3, 2, 1, 0, 1], [4, 3, 2, 1, 0]])
    >>> r = pk.mantel(pk.distance(c, "bray_curtis"), e)
    >>> round(r.statistic, 4), r.exact, round(r.p_value, 4)
    (0.9617, True, 0.0167)
    """
    option(method, ("pearson", "spearman"), "method")
    option(alternative, ("greater","two_sided"), "alternative")
    xt = as_container(x, (Distance,), "mantel", "Compute one with distance(x, method) or as_distance(matrix)")
    yt = as_container(y, (Distance,), "mantel", "Compute one with distance(x, method) or as_distance(matrix)")
    requested, iu, (xv, yv), n, strata_labels, members, mode, space, indices = _mantel_setup(
        (xt, yt), method, strata, permutations, exchangeable, seed, "mantel")
    matrix = _centred_matrix(xv, iu, n)
    unit_y = _unit(yv)
    statistic = float(_permuted_correlations(matrix, iu, [unit_y], np.arange(n)[None, :])[0, 0])
    permuted = _permuted_correlations(matrix, iu, [unit_y], indices)[0]
    p_value, extreme, denominator = tail(np.abs(permuted), abs(statistic), mode, space, requested) if alternative == "two_sided" else tail(permuted, statistic, mode, space, requested)
    warnings = list(xt.warnings) + [w for w in yt.warnings if w not in xt.warnings]
    return Result("mantel", {
        "statistic": statistic, "method": method, "alternative": alternative, "p_value": p_value, "exact": mode == "exact",
        "permutations": len(indices), "n": n, "pairs": len(xv),
        "strata": None if strata_labels is None else tuple(strata_labels),
        "permuted": permuted, "permutation": record(mode, requested, space, extreme, denominator, seed, strata_labels)},
        warnings=warnings, diagnostics=strata_notes(strata_labels, members, None, xt, exchangeable, "mantel", yt),
        headline=("statistic", "method", "p_value", "exact", "n"))


def _partial(rxy, rxz, ryz):
    return (rxy - rxz * ryz) / np.sqrt(1 - rxz * rxz) / np.sqrt(1 - ryz * ryz)


@operation(domain="multivariate",
           summary="Partial Mantel test: correlation of two dissimilarity matrices controlling for a third",
           keywords=("partial mantel", "mantel", "matrix correlation", "control", "covariate", "environment", "geography",
                     "spatial", "dissimilarity", "permutation"),
           conventions=("statistic: partial correlation (r_xy - r_xz r_yz) / sqrt((1 - r_xz^2)(1 - r_yz^2)) of the "
                        "upper-triangle dissimilarities, Pearson or Spearman (vegan mantel.partial)",
                        *MANTEL_CONVENTIONS[1:]),
           variants=("method",), plot="multivariate:null_distribution")
def partial_mantel(x, y, z, *, method: Literal["pearson", "spearman"] = "pearson", strata=None, permutations: int = 9999,
                   exchangeable: bool = False, seed: int | None = None):
    """Partial Mantel test: association of `x` and `y` dissimilarities after removing their linear relation to `z`.

    All three are `Distance` containers over the same samples in the same order. The rows and columns
    of `x` are permuted, recomputing r_xy and r_xz while r_yz stays fixed (Smouse et al. 1986, as
    vegan). Partial Mantel tests have inflated type I error when the matrices are spatially structured
    (Guillot & Rousset 2013); treat p as indicative. One-sided (positive partial association).

    Fields: `statistic` (partial r), `method`, `r_xy`, `r_xz`, `r_yz`, `p_value`, `exact`,
    `permutations`, `n`, `permuted`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[9, 1, 0], [6, 3, 1], [4, 4, 2], [2, 5, 4], [1, 3, 7], [0, 2, 9]])
    >>> e = pk.as_distance([[abs(a - b) for b in [1, 2, 4, 5, 8, 9]] for a in [1, 2, 4, 5, 8, 9]])
    >>> g = pk.as_distance([[abs(a - b) for b in [3, 1, 4, 1.5, 5, 9]] for a in [3, 1, 4, 1.5, 5, 9]])
    >>> r = pk.partial_mantel(pk.distance(c, "bray_curtis"), e, g, permutations=999, seed=1)
    >>> round(r.statistic, 4), r.exact
    (0.9104, True)
    """
    option(method, ("pearson", "spearman"), "method")
    tables = [as_container(item, (Distance,), "partial_mantel", "Compute one with distance(x, method) or as_distance(matrix)")
              for item in (x, y, z)]
    requested, iu, (xv, yv, zv), n, strata_labels, members, mode, space, indices = _mantel_setup(
        tables, method, strata, permutations, exchangeable, seed, "partial_mantel")
    unit_y, unit_z = _unit(yv), _unit(zv)
    tol = 64 * np.finfo(float).eps
    ryz = float(unit_y @ unit_z)
    if 1 - ryz * ryz <= tol:
        raise PalaeoError("collinear_controls", "y and z dissimilarities are perfectly correlated, so the partial correlation is undefined")
    matrix = _centred_matrix(xv, iu, n)
    observed = _permuted_correlations(matrix, iu, [unit_y, unit_z], np.arange(n)[None, :])[:, 0]
    rxy, rxz = float(observed[0]), float(observed[1])
    if 1 - rxz * rxz <= tol:
        raise PalaeoError("collinear_controls", "x and z dissimilarities are perfectly correlated, so the partial correlation is undefined")
    statistic = float(_partial(rxy, rxz, ryz))
    both = _permuted_correlations(matrix, iu, [unit_y, unit_z], indices)
    with np.errstate(divide="ignore", invalid="ignore"):
        permuted = _partial(both[0], both[1], ryz)
    if np.any(1 - both[1] ** 2 <= tol) or not np.isfinite(permuted).all():
        raise PalaeoError("undefined_permutation_statistic", "A permuted x is perfectly correlated with z")
    p_value, extreme, denominator = tail(permuted, statistic, mode, space, requested)
    warnings = []
    for table in tables:
        warnings += [w for w in table.warnings if w not in warnings]
    return Result("partial_mantel", {
        "statistic": statistic, "method": method, "alternative": "greater", "r_xy": rxy, "r_xz": rxz, "r_yz": ryz,
        "p_value": p_value, "exact": mode == "exact", "permutations": len(indices), "n": n, "pairs": len(xv),
        "strata": None if strata_labels is None else tuple(strata_labels),
        "permuted": permuted, "permutation": record(mode, requested, space, extreme, denominator, seed, strata_labels)},
        warnings=warnings,
        diagnostics=strata_notes(strata_labels, members, None, tables[0], exchangeable, "partial_mantel", *tables[1:])
        + [{"code": "partial_mantel_type_one_error",
            "message": "Partial Mantel tests can have inflated type I error under spatial autocorrelation (Guillot & Rousset 2013)"}],
        headline=("statistic", "method", "p_value", "exact", "n"))


# SIMPER ----------------------------------------------------------------------------------------------------------

@operation(domain="multivariate", summary="SIMPER: each taxon's average contribution to Bray-Curtis dissimilarity between groups",
           keywords=("simper", "similarity percentages", "contribution", "discriminating taxa", "bray curtis",
                     "groups", "which taxa", "clarke", "assemblage"),
           conventions=("contribution of taxon k to pair (i, j): |x_ik - x_jk| / sum_k (x_ik + x_jk), on the values as "
                        "given; averaged over all between-group sample pairs (Clarke 1993; vegan simper)",
                        "sd: N-1 standard deviation over those pairs; ratio = average / sd",
                        "average contributions sum to the mean between-group Bray-Curtis dissimilarity (overall); "
                        "cumulative = running sum in decreasing order / overall",
                        "PAST reports contributions as percentages of overall; palaeokit reports dissimilarity units"),
           variants=("method",), plot="multivariate:contributions")
def simper(x, groups, *, method: Literal["bray_curtis","euclidean","cosine","chord"] = "bray_curtis"):
    """Similarity percentages (Clarke 1993): which taxa drive the Bray-Curtis dissimilarity between groups?

    `x` is an assemblage table (counts, abundances, occurrences, or a non-negative transform such as
    `sqrt`); Bray-Curtis is computed on the values as given, so standardise first if you want
    proportions. `groups` is one label per sample or a metadata column. For every pair of groups,
    each taxon's contribution is averaged over all between-group sample pairs. SIMPER is descriptive:
    taxa with high variance contribute heavily even without a consistent difference (Warton et al. 2012),
    so read `ratio` (average / sd) beside `average`.

    Fields: `contributions` maps `"A|B"` to a table of taxa in decreasing order of `average`, with
    `sd`, `ratio`, `mean_a`, `mean_b` and `cumulative`; `overall` maps each pair to its mean
    between-group Bray-Curtis dissimilarity.

    >>> import palaeokit as pk
    >>> c = pk.counts([[8, 1, 0], [7, 2, 1], [1, 8, 2], [2, 7, 1]], taxa=["a", "b", "c"])
    >>> r = pk.simper(c, ["X", "X", "Y", "Y"])
    >>> r.contributions["X|Y"].index, round(r.overall["X|Y"], 4)
    (('a', 'b', 'c'), 0.6508)
    """
    option(method, ("bray_curtis","euclidean","cosine","chord"), "method")
    table = as_container(x, (Counts, Abundance, Occurrences, Transformed), "simper")
    values = np.asarray(table.values, dtype=np.float64)
    if (values < 0).any():
        raise PalaeoError("negative_values", "SIMPER's Bray-Curtis contributions need non-negative values",
                          hint="Use counts, abundances or a non-negative transform such as sqrt or hellinger.")
    if method != "euclidean":
        require_nonempty(table, "simper")
    n = len(table.samples)
    labels = group_labels(groups, table, n)
    order = list(dict.fromkeys(labels))
    if len(order) < 2:
        raise PalaeoError("insufficient_groups", "SIMPER compares at least two groups", groups=order)
    group_array = np.asarray(labels, dtype=object)
    sizes = [labels.count(label) for label in order]
    largest = max(a * b for a, b in combinations(sizes, 2))
    guard_bytes(3 * largest * values.shape[1] * 8, "SIMPER pairwise contributions")
    totals = values.sum(axis=1)
    warnings, diagnostics = list(table.warnings), []
    contributions, overall = {}, {}
    for a, b in combinations(order, 2):
        first, second = np.flatnonzero(group_array == a), np.flatnonzero(group_array == b)
        pairs = np.array([(i, j) for i in first for j in second]).reshape(-1, 2)
        lo, hi = pairs.min(axis=1), pairs.max(axis=1)
        if method == "bray_curtis":
            parts = np.abs(values[lo] - values[hi]) / (totals[lo] + totals[hi])[:, None]
        else:
            coordinates = values
            if method in ("cosine","chord"):
                coordinates = values / np.linalg.norm(values,axis=1,keepdims=True)
            delta2 = (coordinates[lo] - coordinates[hi])**2
            distance = np.sqrt(delta2.sum(axis=1,keepdims=True))
            parts = delta2/2 if method == "cosine" else np.divide(delta2,distance,out=np.zeros_like(delta2),where=distance>0)
        average = parts.mean(axis=0)
        key = f"{a}|{b}"
        if len(pairs) > 1:
            sd = parts.std(axis=0, ddof=1)
        else:
            sd = np.full(values.shape[1], np.nan)
            warnings.append({"code": "single_pair", "message": f"{key} has one between-group sample pair; sd and ratio are undefined (NaN)",
                             "details": {"pair": key}})
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = average / sd
        undefined = [taxon for taxon, s in zip(table.taxa, sd) if s == 0]
        if undefined:
            diagnostics.append({"code": "undefined_ratio", "message": f"{key}: ratio is undefined (NaN or inf) for taxa with zero sd",
                                "details": {"pair": key, "taxa": undefined}})
        rank = np.argsort(-average, kind="stable")
        total = float(average.sum())
        contributions[key] = Table({"average": average[rank], "sd": sd[rank], "ratio": ratio[rank],
                                    "mean_a": values[first].mean(axis=0)[rank], "mean_b": values[second].mean(axis=0)[rank],
                                    "cumulative": np.cumsum(average[rank]) / total if total > 0 else np.full(len(rank), np.nan)},
                                   index=[table.taxa[k] for k in rank], index_name="taxon")
        overall[key] = total
    return Result("simper", {"contributions": contributions, "overall": overall, "pairs": tuple(contributions),
                             "method": method,
                             "groups": tuple(labels), "group_labels": tuple(order), "n": n},
                  warnings=warnings,
                  diagnostics=diagnostics + [{"code": "descriptive_only",
                                              "message": "SIMPER is descriptive; high-variance taxa contribute heavily without a consistent group difference"}],
                  headline=("overall",))


# IndVal ----------------------------------------------------------------------------------------------------------

def _indval_components(values, present, labels, k):
    """(A, B) arrays of shape (draws, k, taxa) for group code arrays `labels` (draws by samples)."""
    onehot = (labels[:, :, None] == np.arange(k)[None, None, :]).astype(np.float64)
    sizes = onehot.sum(axis=1)
    means = np.einsum("dnk,np->dkp", onehot, values) / sizes[:, :, None]
    fidelity = np.einsum("dnk,np->dkp", onehot, present) / sizes[:, :, None]
    specificity = means / means.sum(axis=1, keepdims=True)
    return specificity, fidelity


def _holm(p):
    order = np.argsort(p, kind="stable")
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def _distance_posthoc(op, table, group, order, strata, requested, exchangeable, seed, dispersion=None):
    """Holm-adjusted contrasts, retaining full-data centre distances for PERMDISP."""
    from ._permanova import permanova
    group = np.asarray(group)
    rows, probabilities = [], []
    for a,b in combinations(order, 2):
        subset = np.flatnonzero((group==a) | (group==b))
        labels = group[subset].tolist()
        distance = table._subset(rows=subset)
        block = None if strata is None else [strata[i] for i in subset]
        try:
            if op == "permdisp":
                where = [np.flatnonzero(group[subset]==g) for g in (a,b)]
                _, members = blocks(block,distance,exchangeable,op)
                if all(len({labels[i] for i in slots}) == 1 for slots in members):
                    raise PalaeoError("no_alternative_allocation","Strata forbid every between-group rearrangement")
                mode, _, indices = sample_schedule(len(subset), requested, seed, members)
                if mode == "exact":
                    indices = indices[1:]
                z = dispersion[subset]
                between, within = _anova(z[None,:],where)
                statistic = float(_f_values(between,within,float(z@z),1,len(z)-2,True)[0])
                residual = z.copy()
                for cells in where:
                    residual[cells] -= z[cells].mean()
                extreme = 0
                for start,stop in _chunks(len(indices),len(z)):
                    bss,wss = _anova(residual[indices[start:stop]],where)
                    null = _f_values(bss,wss,float(within[0]),1,len(z)-2,False)
                    extreme += int(np.count_nonzero(null >= statistic - TIE_TOLERANCE))
                p = (extreme+1)/(len(indices)+1)
            else:
                kernel = (permanova if op=="permanova" else anosim).operation.kernel
                result = kernel(distance,labels,strata=block,permutations=requested,exchangeable=exchangeable,seed=seed)
                statistic,p = result.statistic,result.p_value
            status = "ok"
        except PalaeoError as error:
            if error.code not in ("no_alternative_allocation","undefined_observed_statistic","undefined_permutation_statistic",
                                  "zero_total_variation","zero_within_group_variation"):
                raise
            statistic,p,status = np.nan,np.nan,error.code
        rows.append((a,b,statistic,status))
        probabilities.append(p)
    p = np.asarray(probabilities)
    adjusted = _holm(np.where(np.isfinite(p),p,1.0))
    return Table({"group_a":[r[0] for r in rows],"group_b":[r[1] for r in rows],"statistic":[r[2] for r in rows],
                  "p_value":p,"p_holm":np.where(np.isfinite(p),adjusted,np.nan),"status":[r[3] for r in rows]})


@operation(domain="multivariate", summary="IndVal: Dufrene-Legendre indicator values of taxa for groups, with permutation p-values",
           keywords=("indval", "indicator species", "indicator taxa", "dufrene", "legendre", "specificity", "fidelity",
                     "characteristic taxa", "groups", "habitat", "zone", "indicspecies"),
           conventions=("A (specificity) = mean value of the taxon in the group / sum over groups of its group means "
                        "(Dufrene & Legendre 1997; indicspecies 'IndVal.g'); B (fidelity) = share of the group's samples "
                        "where it occurs",
                        "IndVal = A * B on the 0..1 scale; indicspecies reports sqrt(A * B), D&L report 100 * A * B",
                        "per taxon, the statistic tested is the maximum IndVal over groups; labels permuted within strata or freely; "
                        "p = b/M exact or (b+1)/(B+1) Monte Carlo",
                        "p-values are per taxon and unadjusted; p_holm is Holm's family-wise adjustment across taxa"))
def indval(x, groups, *, strata=None, permutations: int = 9999, exchangeable: bool = False, seed: int | None = None):
    """Indicator value of each taxon for each group (Dufrene & Legendre 1997), with permutation tests.

    `x` is an assemblage table (counts, abundances or occurrences); `groups` is one label per sample or
    a metadata column. Specificity A is the taxon's mean in a group divided by the sum of its group
    means (so unequal group sizes do not bias it); fidelity B is the share of the group's samples where
    it occurs; IndVal = A x B. Each taxon is assigned the group with the largest IndVal, and its p-value
    tests that maximum against random relabelling of the samples within `strata` when given. Testing many taxa inflates false
    positives: use `p_holm` (Holm's adjustment) to control the family-wise error rate.

    Fields: `table` (per taxon: `group`, `specificity`, `fidelity`, `indval`, `p_value`, `p_holm`),
    `indval_matrix`, `specificity_matrix` and `fidelity_matrix` (taxa by groups), `exact`,
    `permutations`, `permutation`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[5, 0, 1], [4, 1, 0], [6, 0, 2], [0, 3, 1], [1, 5, 2]], taxa=["a", "b", "c"])
    >>> r = pk.indval(c, ["X", "X", "X", "Y", "Y"])
    >>> r.table["group"].tolist(), r.table["indval"].round(3).tolist()
    (['X', 'Y', 'Y'], [0.909, 0.923, 0.6])
    """
    table = as_container(x, (Counts, Abundance, Occurrences), "indval")
    requested = check_permutations(permutations)
    values = np.asarray(table.values, dtype=np.float64)
    n = len(table.samples)
    empty = [taxon for taxon, total in zip(table.taxa, values.sum(axis=0)) if total == 0]
    if empty:
        raise PalaeoError("empty_taxa", "IndVal is undefined for taxa absent from every sample",
                          hint="Remove them explicitly: exclude_taxa(x, [...], reason='absent from all samples').", taxa=empty)
    labels, order, sizes, warnings = grouping(groups, table, n, minimum_size=1, op="indval")
    k = len(order)
    strata_labels, members = blocks(strata, table, exchangeable, "indval")
    mode, space, indices = allocation_schedule(labels, requested, seed, members)
    codes = np.asarray([order.index(label) for label in labels], dtype=np.int64)
    present = (values > 0).astype(np.float64)
    a, b = _indval_components(values, present, codes[None, :], k)
    iv = (a * b)[0]
    best = np.argmax(iv, axis=0)
    observed = iv.max(axis=0)
    extreme = np.zeros(values.shape[1], dtype=np.int64)
    for start, stop in _chunks(len(indices), k * (n + 2 * values.shape[1])):
        pa, pb = _indval_components(values, present, _relabel(indices[start:stop], codes), k)
        extreme += np.count_nonzero((pa * pb).max(axis=1) >= observed[None, :] - TIE_TOLERANCE, axis=0)
    p = extreme / space if mode == "exact" else (extreme + 1) / (requested + 1)
    ties = [taxon for taxon, column, top in zip(table.taxa, iv.T, observed) if np.count_nonzero(column == top) > 1]
    warnings = list(table.warnings) + warnings
    diagnostics = strata_notes(strata_labels, members, labels, table, exchangeable, "indval")
    diagnostics.append({"code": "multiplicity", "message": f"{values.shape[1]} taxa tested; p_value is unadjusted, p_holm controls "
                                                         "the family-wise error rate across taxa"})
    if ties:
        diagnostics.append({"code": "tied_best_group", "message": "Some taxa have equal maximum IndVal in several groups; the first is reported",
                            "details": {"taxa": ties}})
    groups_of = lambda matrix: Table({label: matrix[j] for j, label in enumerate(order)}, index=table.taxa, index_name="taxon")
    columns = np.arange(values.shape[1])
    return Result("indval", {
        "table": Table({"group": [order[j] for j in best], "specificity": a[0][best, columns], "fidelity": b[0][best, columns],
                        "indval": observed, "p_value": p, "p_holm": _holm(p), "count_extreme": extreme},
                       index=table.taxa, index_name="taxon"),
        "indval_matrix": groups_of(iv), "specificity_matrix": groups_of(a[0]), "fidelity_matrix": groups_of(b[0]),
        "exact": mode == "exact", "permutations": len(indices), "n": n, "groups": tuple(labels), "group_labels": tuple(order),
        "group_sizes": sizes, "strata": None if strata_labels is None else tuple(strata_labels),
        "permutation": {key: value for key, value in record(mode, requested, space, 0, space if mode == "exact" else requested + 1,
                                                            seed, strata_labels).items()
                        if key not in ("count_extreme", "tail_probability_interval", "interval_status", "monte_carlo_unresolved")}},
        warnings=warnings, diagnostics=diagnostics, headline=("table",))
