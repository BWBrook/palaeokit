"""Individual-based rarefaction and sample coverage. The exact hypergeometric kernel is ported and verified."""

import math
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal, DivisionByZero, InvalidOperation, Overflow, localcontext
from typing import Literal

import numpy as np

from ._data import Counts, as_container, require_nonempty
from ._diversity import index_result
from ._errors import PalaeoError
from ._registry import operation
from ._result import Result, Table

MAX_PRODUCT_FACTORS = 200_000
MAX_PAIR_TERMS = 100_000
MAX_ESTIMATES = 100_000
DECIMAL_PRECISION = 50
BOUNDARY_NOTE = "The coverage estimator is at its upper boundary; this does not establish complete sampling."
UNAVAILABLE = "coverage_unavailable_single_specimen"
COUNTS_WHY = "Rarefaction subsamples observed specimens, which proportions or weights do not record"
COVERAGE_CONVENTION = ("coverage: Chao & Jost (2012) estimator (iNEXT Chat.Ind), 1 - f1/n * ((n-1) f1 / ((n-1) f1 + 2 f2)); "
                       "with f2 = 0 it uses (n-1)(f1-1) / ((n-1)(f1-1) + 2); f1 = 0 gives 1 (boundary, flagged); "
                       "unavailable for a single specimen")
LIMITATIONS = (
    "Richness variance and conditional SD describe subsampling without replacement of the observed counts, not "
    "between-population uncertainty or a confidence interval.",
    "Coverage estimates population abundance represented by observed taxa, not the fraction of taxa discovered.",
    "Equal specimen counts do not establish equal completeness, collecting effort, preservation or detectability.",
    "Interpolation only: no extrapolation, equal-coverage standardisation, or richness estimation.",
)


def decimal_context(precision):
    """A fully specified decimal context: results never depend on the caller's ambient decimal settings."""
    return Context(prec=precision, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX, capitals=1, clamp=0,
                   flags=[], traps=[InvalidOperation, DivisionByZero, Overflow])


def full_coverage(n, f1, f2):
    """(coverage or None, boundary flag, unavailable reason or None) of a whole sample."""
    if n == 1:
        return None, False, UNAVAILABLE
    if f1 == 0:
        return 1.0, True, None
    with localcontext(decimal_context(DECIMAL_PRECISION)):
        numerator = (n - 1) * (f1 if f2 else f1 - 1)
        denominator = numerator + (2 * f2 if f2 else 2)
        coverage = Decimal(1) - Decimal(f1) / Decimal(n) * Decimal(numerator) / Decimal(denominator)
    return float(coverage), f1 == 1 and f2 == 0, None


def _ratio_cost(n, x, m):
    return 0 if x == 0 or n - x < m else min(x, m)


def _absence(n, x, m):
    if x == 0:
        return Decimal(1)
    if n - x < m:
        return Decimal(0)
    # Symmetry exchanges sample size and excluded count, avoiding huge products. Decimal guard digits preserve
    # rare probabilities and cancelling covariances up to the accepted integer range; log-gamma subtraction does not.
    length, removed = min(x, m), max(x, m)
    probability = Decimal(1)
    for k in range(length):
        probability *= Decimal(n - k - removed) / Decimal(n - k)
    return probability


def _sum(values):
    total = Decimal(0)
    correction = Decimal(0)
    for value in values:
        adjusted = value - correction
        updated = total + adjusted
        correction = (updated - total) - adjusted
        total = updated
    return total


def _budget(sample_ids, rows, size_lists):
    """Refuse the whole call before any product is computed when it exceeds the bounded local budget."""
    estimates = sum(len(sizes) for sizes in size_lists)
    if estimates > MAX_ESTIMATES:
        raise PalaeoError("resource_limit", "Requested estimate count exceeds the bounded local budget",
                          estimates=estimates, limit=MAX_ESTIMATES)
    pairs = factors = 0
    for sample_id, row, sizes in zip(sample_ids, rows, size_lists):
        total, richness, distinct = sum(row), len(row), set(row)
        for m in sizes:
            if m not in (1, total) and richness not in (1, total):
                pairs += richness * (richness - 1) // 2
                if pairs > MAX_PAIR_TERMS:
                    raise PalaeoError("resource_limit", "Conditional variance pair terms exceed the bounded local budget",
                                      sample_id=sample_id, pair_terms=pairs, limit=MAX_PAIR_TERMS)
                excluded = set(distinct)
                excluded.update(row[i] + row[j] for i in range(richness) for j in range(i))
                factors += sum(_ratio_cost(total, x, m) for x in excluded)
            if m < total and richness not in (1, total):
                factors += sum(_ratio_cost(total - 1, x - 1, m) for x in distinct)
            if factors > MAX_PRODUCT_FACTORS:
                raise PalaeoError("resource_limit", "Stable binomial-ratio product factors exceed the bounded local budget",
                                  sample_id=sample_id, size=m, product_factors=factors, limit=MAX_PRODUCT_FACTORS,
                                  precision=DECIMAL_PRECISION)


def _estimate(row, m, coverage_full, n):
    richness = len(row)
    clamped = False
    with localcontext(decimal_context(DECIMAL_PRECISION)):
        if m in (1, n) or richness in (1, n):
            expected, variance = Decimal(min(m, richness)), Decimal(0)
        else:
            cache = {}

            def q(x):
                if x not in cache:
                    cache[x] = _absence(n, x, m)
                return cache[x]

            probabilities = [q(x) for x in row]
            expected = _sum(1 - value for value in probabilities)
            diagonal = _sum(value * (1 - value) for value in probabilities)
            covariance = _sum(q(row[i] + row[j]) - probabilities[i] * probabilities[j]
                              for i in range(richness) for j in range(i))
            variance = diagonal + 2 * covariance
            if variance < 0:
                tolerance = Decimal(64) * Decimal.from_float(math.ulp(1.0)) * expected**2
                if -variance > tolerance:
                    raise PalaeoError("numerical_failure", "Conditional variance is materially negative", size=m)
                variance, clamped = Decimal(0), True
        if m == n:
            coverage = coverage_full
        elif richness == n:
            coverage = 0.0
        elif richness == 1:
            coverage = 1.0
        else:
            coverage_cache = {x: _absence(n - 1, x - 1, m) for x in set(row)}
            coverage = float(1 - _sum(Decimal(x) / Decimal(n) * coverage_cache[x] for x in row))
        expected_float, variance_float = float(expected), float(variance)
        if not 1 <= expected_float <= min(m, richness) or (coverage is not None and not 0 <= coverage <= 1):
            raise PalaeoError("numerical_failure", "Rarefaction estimates exceed their mathematical bounds", size=m)
    return {"size": m, "expected_richness": expected_float, "variance": variance_float,
            "conditional_sd": math.sqrt(variance_float), "coverage": coverage, "variance_clamped": clamped}


def _sizes(sizes, totals, sample_ids, points):
    """Per-sample size lists: one shared resolved list, or a per-sample curve grid."""
    if isinstance(sizes, str):
        if sizes == "minimum_total":
            return [min(totals)], [[min(totals)]] * len(totals)
        if sizes == "curve":
            if isinstance(points, bool) or not isinstance(points, int) or points < 2:
                raise PalaeoError("invalid_option", "points must be an integer of at least 2 (sizes per curve)")
            grids = [sorted({int(v) for v in np.round(np.linspace(1, total, min(points, total)))}) for total in totals]
            return None, grids
        raise PalaeoError("invalid_sizes", "sizes must be 'minimum_total', 'curve' or distinct strict positive integers")
    if (not isinstance(sizes, (list, tuple, np.ndarray)) or not len(sizes)
            or any(isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 1 for size in sizes)
            or len(set(int(size) for size in sizes)) != len(sizes)):
        raise PalaeoError("invalid_sizes", "sizes must be 'minimum_total', 'curve' or distinct strict positive integers")
    resolved = sorted(int(size) for size in sizes)
    for sample_id, total in zip(sample_ids, totals):
        if resolved[-1] > total:
            raise PalaeoError("size_exceeds_total", "Subsample size exceeds a sample total; extrapolation is unsupported",
                              hint="Use sizes no larger than the smallest total, sizes='curve' for per-sample curves, "
                                   "or exclude the small sample explicitly.",
                              sample_id=sample_id, total=total, size=resolved[-1])
    return resolved, [resolved] * len(totals)


@operation(domain="diversity",
           summary="Individual-based rarefaction: exact expected richness, conditional SD and coverage at chosen sizes",
           keywords=("rarefaction", "rarefy", "rarefied richness", "subsample", "standardise", "sampling effort",
                     "hurlbert", "sanders", "expected species", "curve", "coverage"),
           conventions=("E[S_m] = sum_i 1 - C(n - x_i, m)/C(n, m) (Hurlbert 1971), exact hypergeometric, without replacement",
                        "variance conditional on the observed counts (Heck et al. 1975), from exact pairwise absence "
                        "probabilities in 50-digit decimal arithmetic; conditional_sd = sqrt(variance)",
                        "coverage at size m: 1 - sum_i x_i/n * C(n - x_i, m)/C(n - 1, m) (Chao & Jost 2012)",
                        COVERAGE_CONVENTION,
                        "sizes='minimum_total' resolves to the smallest sample total; sizes larger than any total are refused"),
           variants=("sizes",), plot="diversity:rarefaction")
def rarefy(x, sizes: Literal["minimum_total", "curve"] | tuple[int, ...] | list[int] = "minimum_total", *,
           points: int = 20, unconditional: bool = False, q: int = 0):
    """Exact individual-based rarefaction of each sample of specimen counts.

    For every sample and subsample size m, the expected number of taxa in m specimens drawn without
    replacement, its variance conditional on the observed counts, and the estimated coverage of the
    rarefied subsample. `sizes` is "minimum_total" (the smallest sample total, the usual standard),
    a list of distinct sizes applied to every sample (each at most the smallest total; larger sizes are
    refused because extrapolation is not supported), or "curve" for a per-sample grid of up to
    `points` sizes from 1 to that sample's total. Needs integer counts; proportions are refused.

    Fields: `estimates` (long table: sample, size, expected_richness, variance, conditional_sd,
    coverage, variance_clamped), `samples` (total, observed_richness, f1, f2, full_coverage,
    coverage_boundary), `sizes` (the resolved shared sizes, or None for curves) and, for one shared
    size, `values` (expected richness per sample). Coverage is NaN for a one-specimen sample, with
    a diagnostic. The SD is not a confidence interval for the population.

    >>> import palaeokit as pk
    >>> r = pk.rarefy(pk.counts([[3, 2, 1, 1], [5, 5, 2, 0]]), sizes=[2, 5])
    >>> r.estimates["expected_richness"].round(6).tolist()
    [1.809524, 3.380952, 1.681818, 2.628788]
    """
    table = as_container(x, (Counts,), "rarefy", COUNTS_WHY)
    require_nonempty(table, "rarefy")
    order = sorted(range(len(table.taxa)), key=lambda index: table.taxa[index])
    rows = [[int(counts[index]) for index in order if counts[index]] for counts in table.values]
    totals = [sum(row) for row in rows]
    resolved, size_lists = _sizes(sizes, totals, table.samples, points)
    _budget(table.samples, rows, size_lists)
    if q not in (0,1,2):
        raise PalaeoError("invalid_option","Rarefied Hill orders available are 0, 1 and 2")
    warnings, diagnostics = list(table.warnings), []
    sample_columns = {"total": [], "observed_richness": [], "f1": [], "f2": [], "full_coverage": [], "coverage_boundary": []}
    long = {"sample": [], "size": [], "expected_richness": [], "variance": [], "conditional_sd": [], "coverage": [],
            "variance_clamped": []}
    if q:
        long["hill"] = []
    if unconditional:
        long["unconditional_variance"] = []
    unavailable, boundary = [], []
    for sample_id, row, total, sample_sizes in zip(table.samples, rows, totals, size_lists):
        f1, f2 = row.count(1), row.count(2)
        full, at_boundary, reason = full_coverage(total, f1, f2)
        if reason:
            unavailable.append(sample_id)
        if at_boundary:
            boundary.append(sample_id)
        for key, value in zip(sample_columns, (total, len(row), f1, f2, math.nan if full is None else full, at_boundary)):
            sample_columns[key].append(value)
        for m in sample_sizes:
            estimate = _estimate(row, m, full, total)
            if unconditional:
                from ._diversity import _chao1_row
                inclusion = 1 - (1 - m/total)**np.asarray(row,dtype=float)
                s_est = _chao1_row(row,"classic")
                long["unconditional_variance"].append(max(0.,inclusion@inclusion-inclusion.sum()**2/s_est))
            if q == 1:
                from scipy.stats import hypergeom
                entropy = 0.
                for abundance in row:
                    bottom = max(1, m-total+abundance)
                    top = min(m, abundance)
                    if top-bottom > MAX_PRODUCT_FACTORS:
                        raise PalaeoError("resource_limit","Rarefied Shannon needs too many hypergeometric terms")
                    k = np.arange(bottom,top+1)
                    p = k/m
                    entropy -= np.sum(p*np.log(p)*hypergeom.pmf(k,total,abundance,m))
                long["hill"].append(math.exp(entropy))
            elif q == 2:
                same = sum(v*(v-1) for v in row)/(total*(total-1)) if total>1 else 0
                long["hill"].append(1/(1/m + (m-1)/m*same))
            if estimate["variance_clamped"]:
                warnings.append({"code": "variance_rounding_clamped", "message": "Rounding-scale negative conditional variance set to zero",
                                 "details": {"sample_id": sample_id, "size": m}})
            long["sample"].append(sample_id)
            for key in ("size", "expected_richness", "variance", "conditional_sd", "variance_clamped"):
                long[key].append(estimate[key])
            long["coverage"].append(math.nan if estimate["coverage"] is None else estimate["coverage"])
    if unavailable:
        diagnostics.append({"code": UNAVAILABLE, "message": "Coverage is unavailable for a sample of one specimen and is reported as NaN",
                            "details": {"sample_ids": unavailable}})
    if boundary:
        diagnostics.append({"code": "coverage_boundary", "message": BOUNDARY_NOTE, "details": {"sample_ids": boundary}})
    diagnostics.append({"code": "interpolation_only", "message": " ".join(LIMITATIONS), "details": {}})
    samples = Table(sample_columns, index=table.samples, index_name="sample")
    estimates = Table(long, index=long["sample"], index_name="sample")
    fields = {"sizes_requested": sizes if isinstance(sizes, str) else [int(size) for size in sizes], "sizes": resolved,
              "samples": samples, "estimates": estimates, "taxa": table.taxa, "sample_ids": table.samples}
    if q:
        fields["q"] = q
    headline = ("estimates",)
    if resolved is not None and len(resolved) == 1:
        fields["values"] = np.asarray(long["hill" if q else "expected_richness"])
        if len(table.samples) == 1:
            fields["value"] = fields["values"][0]
            headline = ("value",)
    return Result("rarefy", fields, warnings=warnings, diagnostics=diagnostics, headline=headline)


@operation(domain="diversity", summary="Estimated sample coverage of each sample (Chao-Jost improved Good-Turing estimator)",
           keywords=("coverage", "good", "turing", "completeness", "sample coverage", "singletons", "chao", "jost"),
           conventions=(COVERAGE_CONVENTION,
                        "the share of the assemblage's abundance belonging to observed taxa, not the fraction of taxa found"))
def coverage(x):
    """Estimated sample coverage of each sample of specimen counts.

    Coverage is the estimated share of the sampled assemblage's individuals that belong to taxa already
    observed: Good's (1953) 1 - f1/n with the Chao & Jost (2012) correction that also uses doubletons
    (as iNEXT `Chat.Ind`). It is not the fraction of taxa discovered. A sample with no singletons is
    at the estimator's upper boundary (1.0), flagged in `boundary`; that does not prove complete
    sampling. One-specimen samples get NaN with a diagnostic. Needs integer counts.

    Fields: `values`, `table` (total, coverage), `f1`, `f2`, `boundary`.

    >>> import palaeokit as pk
    >>> round(float(pk.coverage([3, 2, 1, 1])), 6)
    0.755102
    """
    table = as_container(x, (Counts,), "coverage", "Coverage counts singletons and doubletons of specimens")
    require_nonempty(table, "coverage")
    values, f1s, f2s, boundary, unavailable = [], [], [], [], []
    for sample_id, row in zip(table.samples, table.values):
        positive = [int(v) for v in row if v]
        n, f1, f2 = sum(positive), positive.count(1), positive.count(2)
        full, at_boundary, reason = full_coverage(n, f1, f2)
        values.append(math.nan if full is None else full)
        f1s.append(f1)
        f2s.append(f2)
        boundary.append(at_boundary)
        if reason:
            unavailable.append(sample_id)
    result = index_result("coverage", table, values, extra={"f1": np.asarray(f1s), "f2": np.asarray(f2s),
                                                            "boundary": np.asarray(boundary)})
    diagnostics = [item for item in result.diagnostics if item.code != "unstandardised_effort"]
    if unavailable:
        diagnostics.append({"code": UNAVAILABLE, "message": "Coverage is unavailable for a sample of one specimen and is reported as NaN",
                            "details": {"sample_ids": unavailable}})
    if any(boundary):
        diagnostics.append({"code": "coverage_boundary", "message": BOUNDARY_NOTE,
                            "details": {"sample_ids": [s for s, b in zip(table.samples, boundary) if b]}})
    return Result("coverage", result.fields, warnings=result.warnings, diagnostics=diagnostics, headline=result.headline)
