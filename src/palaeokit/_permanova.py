"""One-way PERMANOVA on a dissimilarity matrix, free or within strata. The ported, verified kernel."""

import math
from itertools import combinations

import numpy as np

from ._data import Distance, as_container, square_guard
from ._errors import PalaeoError
from ._permute import (TIE_TOLERANCE, allocation_schedule, blocks, check_permutations, grouping, record,
                       strata_notes, tail)
from ._registry import operation
from ._result import Result

CONVENTIONS = (
    "squared distances q: SS_total = sum_{i<j} q / n; SS_within = sum_groups sum_{i<j in group} q / n_g; "
    "SS_between = SS_total - SS_within (exactly rounded sums)",
    "pseudo-F = (SS_between/(G-1)) / (SS_within/(n-G)); R^2 = SS_between/SS_total; signed values kept for semimetrics",
    "exact enumeration of the M distinct group allocations (observed once, p = b/M) when M - 1 <= permutations "
    "and M <= 10,000; otherwise p = (b+1)/(B+1) from B seeded uniform permutations (PCG64)",
    "ties count as exceedances when F_perm >= F_obs - sqrt(machine epsilon) (vegan adonis2's tolerance)",
    "a permuted allocation with zero residual and positive between-group variation is F = +inf and counts as extreme",
    "strata: samples are permuted only within blocks; the statistic is unchanged",
    "dispersion: vegan betadisper centroid convention (bias.adjust=FALSE, sqrt.dist=FALSE, add=FALSE) over the full "
    "double-centred eigensystem, axes with |lambda| > max(sqrt(eps), sqrt(eps)*lambda_1); negative squared distances "
    "are truncated to zero",
)


def principal_axes(distances):
    """Full double-centred eigensystem: (eigenvalues descending, retained coordinates, axis signs, keep mask, threshold)."""
    squared = distances**2
    centred = -0.5 * (squared - squared.mean(axis=0)[None, :] - squared.mean(axis=1)[:, None] + squared.mean())
    try:
        eigenvalues, vectors = np.linalg.eigh(centred)
    except np.linalg.LinAlgError as exc:
        raise PalaeoError("dispersion_failed", "Dispersion eigendecomposition did not converge") from exc
    eigenvalues, vectors = eigenvalues[::-1], vectors[:, ::-1]
    threshold = float(max(TIE_TOLERANCE, TIE_TOLERANCE * eigenvalues[0]))
    keep = np.abs(eigenvalues) > threshold
    coordinates = vectors[:, keep] * np.sqrt(np.abs(eigenvalues[keep]))
    return eigenvalues, coordinates, np.sign(eigenvalues[keep]), keep, threshold


def signed_squares(coordinates, signs, groups, labels, centres=None):
    """Signed squared distance of each sample to its group centre (positive axes minus negative axes)."""
    signed = np.zeros(len(groups), dtype=np.float64)
    group_array = np.asarray(groups, dtype=object)
    for label in labels:
        selected = group_array == label
        centre = coordinates[selected].mean(axis=0) if centres is None else centres[label]
        residuals = coordinates[selected] - centre
        signed[selected] = np.sum(residuals**2 * signs, axis=1)
    return signed


def centroid_dispersion(distances, groups, labels, sample_ids):
    eigenvalues, coordinates, signs, keep, threshold = principal_axes(distances)
    signed = signed_squares(coordinates, signs, groups, labels)
    group_array = np.asarray(groups, dtype=object)
    truncated = signed < 0
    values = np.sqrt(np.maximum(signed, 0))
    return {"distances": values, "squared_distances": signed,
            "group_mean_distances": {label: float(values[group_array == label].mean()) for label in labels},
            "negative_squared_count": int(truncated.sum()),
            "truncated_sample_ids": tuple(sample for sample, flag in zip(sample_ids, truncated, strict=True) if flag),
            "threshold": threshold, "eigenvalues": eigenvalues, "discarded_eigenvalues": eigenvalues[~keep],
            "retained_positive_axes": int(np.sum(eigenvalues > threshold)),
            "retained_negative_axes": int(np.sum(eigenvalues < -threshold)),
            "type": "centroid", "bias_adjust": False, "sqrt_dist": False, "add": False}


def _pair_sum(squared, selected):
    block = squared[np.ix_(selected, selected)]
    return math.fsum(block[np.triu_indices(len(selected), k=1)].tolist())


def _statistic(total, within, between, n, number_groups, *, observed):
    tolerance = 64 * np.finfo(np.float64).eps * total
    if total == 0:
        raise PalaeoError("zero_total_variation", "PERMANOVA requires nonzero total distance variation",
                          hint="All samples are identical under this dissimilarity, so there is nothing to partition.")
    if within <= tolerance:
        if not observed and between > 0:
            return math.inf, "positive_infinity"
        raise PalaeoError("undefined_observed_statistic" if observed else "undefined_permutation_statistic",
                          "Residual variation does not support a finite pseudo-F", ss_total=total,
                          ss_within=within, residual_tolerance=tolerance)
    statistic = (between / (number_groups - 1)) / (within / (n - number_groups))
    if not math.isfinite(statistic):
        raise PalaeoError("undefined_observed_statistic" if observed else "undefined_permutation_statistic",
                          "PERMANOVA statistic is not finite")
    return float(statistic), "finite"


@operation(domain="multivariate",
           summary="One-way PERMANOVA: permutation pseudo-F test of group differences on a dissimilarity matrix",
           keywords=("permanova", "adonis", "npmanova", "anderson", "groups", "compare groups", "assemblage",
                     "community", "dissimilarity", "permutation", "pseudo-F", "strata", "blocks", "dispersion"),
           conventions=CONVENTIONS, variants=("pairwise",), plot="multivariate:null_distribution")
def permanova(x, groups, *, strata=None, permutations: int = 9999, exchangeable: bool = False, pairwise: bool = False,
              seed: int | None = None):
    """One-way permutational multivariate analysis of variance (Anderson 2001) on a `Distance`.

    `groups` is one label per sample, or the name of a metadata column carried by the `Distance`.
    Each group needs at least two samples. `strata` (labels or a metadata column) restricts
    permutations to within blocks, for example sites or cores; the pseudo-F is unchanged and only the
    reference distribution changes. Compose the dissimilarity yourself, for example
    `permanova(distance(relative(c), "bray_curtis"), "site")`.

    The test is exact when the number of distinct allocations M is small enough (`exact=True`,
    p = b/M with the observed allocation counted once); otherwise `permutations` seeded draws give
    p = (b+1)/(B+1) with a 95% Clopper-Pearson interval for the tail probability. It tests
    distance-based group association, which responds to differences in dispersion as well as in
    location, especially with unequal group sizes: read `dispersion` (descriptive centroid distances)
    or run `permdisp` before interpreting a small p as a shift in centroid. Ordered samples (positions)
    require `exchangeable=True` or `strata`.

    Fields: `statistic` (= `pseudo_f`), `r_squared`, `p_value`, `exact`, `permutations`, sums of
    squares and degrees of freedom, `groups`, `group_sizes`, `permuted` (the reference statistics,
    +inf for zero-residual allocations), `permutation` (schedule record) and `dispersion`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[8, 1, 0], [7, 2, 1], [9, 1, 1], [1, 8, 2], [2, 7, 1], [1, 9, 0]])
    >>> r = pk.permanova(pk.distance(c, "bray_curtis"), ["A", "A", "A", "B", "B", "B"])
    >>> round(r.pseudo_f, 4), r.exact, r.p_value
    (62.9568, True, 0.1)
    """
    table = as_container(x, (Distance,), "permanova", "Compute one with distance(x, method)")
    if not isinstance(pairwise, bool):
        raise PalaeoError("invalid_option", "pairwise must be True or False")
    requested = check_permutations(permutations)
    n = len(table.samples)
    square_guard(n, 3, "PERMANOVA squared distances")
    labels, order, sizes, warnings = grouping(groups, table, n, op="permanova")
    strata_labels, members = blocks(strata, table, exchangeable, "permanova")
    mode, space, indices = allocation_schedule(labels, requested, seed, members)
    distances = np.asarray(table.values, dtype=np.float64)
    squared = distances**2
    positions = [np.flatnonzero(np.asarray(labels, dtype=object) == label) for label in order]
    total = math.fsum(squared[np.triu_indices(n, k=1)].tolist()) / n
    within = math.fsum([_pair_sum(squared, where) / len(where) for where in positions])
    between = total - within
    statistic, _ = _statistic(total, within, between, n, len(order), observed=True)
    permuted = np.empty(len(indices))
    statuses = []
    for k, index in enumerate(indices):
        part = math.fsum([_pair_sum(squared, index[where]) / len(where) for where in positions])
        permuted[k], status = _statistic(total, part, total - part, n, len(order), observed=False)
        statuses.append(status)
    p_value, extreme, denominator = tail(permuted, statistic, mode, space, requested)
    dispersion = centroid_dispersion(distances, labels, order, table.samples)
    warnings = list(table.warnings) + warnings
    diagnostics = strata_notes(strata_labels, members, labels, table, exchangeable, "permanova")
    if len(set(sizes.values())) > 1:
        warnings.append({"code": "unequal_group_sizes", "message": "Unequal group sizes can complicate location-dispersion interpretation",
                         "details": {"group_sizes": sizes}})
    if dispersion["retained_negative_axes"]:
        warnings.append({"code": "negative_eigenvalues", "message": "Centroid dispersion retains signed negative-eigenvalue coordinates; no correction applied",
                         "details": {"threshold": dispersion["threshold"]}})
    if dispersion["negative_squared_count"]:
        warnings.append({"code": "negative_squared_dispersion", "message": "Negative signed squared centroid distances were truncated to zero for square roots",
                         "details": {"sample_ids": list(dispersion["truncated_sample_ids"])}})
    diagnostics.append({"code": "location_and_dispersion",
                        "message": "PERMANOVA responds to differences in dispersion as well as location; dispersion is descriptive here (see permdisp)"})
    statuses = tuple(statuses)
    permutation = {**record(mode, requested, space, extreme, denominator, seed, strata_labels),
                   "indices": indices, "statistics": permuted, "statuses": statuses,
                   "infinite_count": statuses.count("positive_infinity"),
                   "index_semantics": "distance_matrix_reordering_fixed_groups"}
    comparisons = None
    if pairwise:
        from ._mvtests import _distance_posthoc
        comparisons = _distance_posthoc("permanova", table, labels, order, strata_labels, requested, exchangeable, seed)
    return Result("permanova", {
        "pairwise": comparisons,
        "statistic": statistic, "pseudo_f": statistic, "r_squared": between / total, "p_value": p_value,
        "exact": mode == "exact", "permutations": len(indices), "n": n,
        "ss_total": total, "ss_within": within, "ss_between": between,
        "df_between": len(order) - 1, "df_within": n - len(order),
        "groups": tuple(labels), "group_labels": tuple(order), "group_sizes": sizes,
        "strata": None if strata_labels is None else tuple(strata_labels), "samples": table.samples,
        "metric": table.metric, "permuted": permuted, "permutation": permutation, "dispersion": dispersion},
        warnings=warnings, diagnostics=diagnostics, headline=("statistic", "r_squared", "p_value", "exact", "n"))
