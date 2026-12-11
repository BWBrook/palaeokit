"""Sample-based accumulation, shareholder quorum subsampling and presence-absence beta diversity."""

import math
from fractions import Fraction
from typing import Literal

import numpy as np

from ._data import ASSEMBLAGE, Counts, Distance, as_container, require_nonempty, square_guard
from ._errors import PalaeoError, option
from ._registry import operation, used_seed
from ._result import Result, Table

BETA = ("whittaker", "cody", "routledge", "colwell_coddington", "harrison", "williams", "lennon_sim", "lennon_gl")
BETA_FORMULAS = {"whittaker": "(b+c)/(2a+b+c)", "cody": "(b+c)/2", "routledge": "2bc/((a+b+c)^2-2bc)",
                 "colwell_coddington": "(b+c)/(a+b+c)", "harrison": "min(b,c)/(max(b,c)+a)",
                 "williams": "min(b,c)/(a+b+c)", "lennon_sim": "min(b,c)/(min(b,c)+a)", "lennon_gl": "2|b-c|/(2a+b+c)"}
VEGAN_CODES = {"whittaker": "w", "cody": "c", "routledge": "r", "colwell_coddington": "cc", "harrison": "-2",
               "williams": "-3", "lennon_sim": "sim", "lennon_gl": "gl"}


def _incidence(x, op):
    table = as_container(x, ASSEMBLAGE, op, "presence is read from counts, abundances or occurrences")
    return table, np.asarray(table.values) > 0


@operation(domain="diversity", summary="Sample-based species accumulation (exact Mao Tau expectation, or random site orders)",
           keywords=("accumulation", "species accumulation", "collector curve", "sample-based rarefaction", "mao tau",
                     "specaccum", "incidence", "sites", "effort", "curve"),
           variants=("method",), plot="diversity:accumulation",
           conventions=("incidence only: a taxon is present in a sample when its value is positive",
                        "exact: E[S_k] = sum_i 1 - C(N - f_i, k)/C(N, k) for f_i samples containing taxon i (Mao Tau; Ugland "
                        "et al. 2003), as vegan::specaccum(method = 'exact')",
                        "exact sd: vegan's conditioned estimate sqrt(sum V_i + 2 sum_{i<j} r_ij sqrt(V_i V_j)), V_i = q_i(1 - q_i), "
                        "r_ij the Pearson correlation of incidences (0 when undefined); an approximation, not the exact variance",
                        "exact sd_exact: exact SD of richness over all subsets of k samples, from pairwise joint absence "
                        "probabilities C(N - f_i - f_j + f_ij, k)/C(N, k)",
                        "random: mean and N-1 standard deviation of richness over `permutations` random sample orders"))
def accumulation(x, method: Literal["exact", "random"] = "exact", *, permutations: int = 100, seed: int | None = None):
    """Species accumulation over samples: expected richness in k of the N samples, for k = 1..N.

    `method="exact"` gives the analytic expectation over all subsets of k samples (Mao Tau,
    sample-based rarefaction) and vegan's conditioned standard deviation, which treats the observed
    samples as the whole collection (an approximation built from incidence correlations).
    `method="random"` averages `permutations` random orders of the samples (seeded) and reports the
    mean and standard deviation across orders. Only presence is used; empty samples are allowed and
    simply add no taxa. Samples carrying stratigraphic positions are treated as exchangeable.

    Fields: `sites` (1..N), `richness`, `sd`, `table`, `method`; for "exact" also `sd_exact`, the
    exact standard deviation over all subsets of k samples, which vegan's `sd` approximates.

    >>> import palaeokit as pk
    >>> occ = pk.occurrences([[1, 1, 0], [1, 0, 0], [0, 1, 1]])
    >>> pk.accumulation(occ).richness.round(4).tolist()
    [1.6667, 2.6667, 3.0]
    """
    option(method, ("exact", "random"), "method")
    table, present = _incidence(x, "accumulation")
    present = present[:, present.any(axis=0)]
    n = len(present)
    diagnostics = []
    if n == 1:
        diagnostics.append({"code": "single_sample", "message": "One sample: no accumulation beyond k = 1", "details": {}})
    warnings = list(table.warnings)
    if table.positions is not None:
        diagnostics.append({"code": "ordered_samples_exchanged",
                            "message": f"Samples carry ordered positions ({table.positions.name}); accumulation treats them as "
                                       "exchangeable draws", "details": {}})
    fields = {"method": method}
    if method == "exact":
        frequency = present.sum(axis=0)
        sites = np.arange(1, n + 1)
        square_guard(len(frequency), 4, "Taxon-by-taxon incidence correlation and co-occurrence matrices")
        curves = {}

        def none_drawn(f):
            """P(no sample among f is drawn) for k = 1..n: C(n - f, k)/C(n, k) as a stable product."""
            if f not in curves:
                curves[f] = np.cumprod(np.clip((n - f - np.arange(n)) / (n - np.arange(n)), 0.0, None))
            return curves[f]

        absent = np.column_stack([none_drawn(int(f)) for f in frequency])
        richness = (1 - absent).sum(axis=1)
        variance = absent * (1 - absent)
        with np.errstate(invalid="ignore", divide="ignore"):
            correlation = np.corrcoef(present.T.astype(float)) if present.shape[1] > 1 else np.ones((1, 1))
        correlation = np.atleast_2d(np.nan_to_num(correlation, nan=0.0))
        lower = np.tril_indices(present.shape[1], -1)
        covariance = np.asarray([2 * np.sum(correlation[lower] * np.sqrt(np.outer(v, v))[lower]) for v in variance])
        total = variance.sum(axis=1) + covariance
        sd = np.sqrt(np.where(np.abs(total) < 1e-12 * np.maximum(1, richness**2), 0.0, total))
        incidence = present.astype(np.int64)
        union = frequency[:, None] + frequency[None, :] - incidence.T @ incidence
        sizes, multiplicity = np.unique(union[np.triu_indices(len(frequency), 1)], return_counts=True)
        joint = sum((m * none_drawn(int(u)) for u, m in zip(sizes, multiplicity)), np.zeros(n))
        products = (absent.sum(axis=1) ** 2 - (absent**2).sum(axis=1)) / 2
        exact = variance.sum(axis=1) + 2 * (joint - products)
        fields["sd_exact"] = np.sqrt(np.clip(exact, 0.0, None))
        if np.isnan(sd).any():
            warnings.append({"code": "negative_variance", "message": "vegan's correlation-based variance is negative at some k; "
                             "sd is NaN there", "details": {"sites": sites[np.isnan(sd)].tolist()}})
    else:
        if isinstance(permutations, bool) or not isinstance(permutations, int) or not 2 <= permutations <= 1_000_000:
            raise PalaeoError("invalid_option", "permutations must be an integer from 2 to 1000000")
        seed = used_seed(seed)
        rng = np.random.default_rng(seed)
        curves = np.empty((permutations, n))
        for p in range(permutations):
            curves[p] = np.count_nonzero(np.logical_or.accumulate(present[rng.permutation(n)], axis=0), axis=1)
        sites, richness, sd = np.arange(1, n + 1), curves.mean(axis=0), curves.std(axis=0, ddof=1)
        fields.update(permutations=permutations, seed=seed)
    fields.update(sites=sites, richness=richness, sd=sd,
                  table=Table({"sites": sites, "richness": richness, "sd": sd}, index=[str(k) for k in sites], index_name="sites"),
                  n_samples=n, n_taxa=int(present.shape[1]))
    return Result("accumulation", fields, warnings=warnings, diagnostics=diagnostics, headline=("table",))


def _quorums(quorum):
    values = [quorum] if isinstance(quorum, (int, float)) and not isinstance(quorum, bool) else (
        list(quorum) if isinstance(quorum, (list, tuple)) else None)
    if (not values or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1 for v in values)
            or len(set(values)) != len(values)):
        raise PalaeoError("invalid_option", "quorum must be a coverage target strictly between 0 and 1, or a sequence of "
                          "distinct targets")
    return sorted(float(v) for v in values)


@operation(domain="diversity",
           summary="Shareholder quorum subsampling (SQS): richness standardised to a common estimated coverage",
           keywords=("sqs", "shareholder quorum", "subsampling", "coverage", "alroy", "standardised richness", "quorum",
                     "fair sampling", "divdyn", "good's u"),
           variants=("approximation", "exclude_dominant", "ignore_singletons"), plot="diversity:sqs",
           conventions=("individual-based SQS of each sample (Alroy 2010), as divDyn::subtrialSQS with one bin, "
                        "singleton = 'occ', fcorr = 'good', excludeDominant = FALSE, largestColl = FALSE",
                        "share of taxon i = (x_i/N) * u with Good's u = 1 - f1/N (f1 = singleton taxa); no dominant-taxon exclusion",
                        "when exclusion is requested, share of taxon i = (x_i/N) * (N-f1-D)/(N-D), with D the abundance of the dominant "
                        "taxon; that taxon has zero share and can still contribute to richness",
                        "specimens drawn in random order without replacement; a taxon's share is added when it is first drawn",
                        "approximation='under': richness = number of taxa whose cumulative share is <= quorum (at least 1); "
                        "'over': one more, the taxon that crosses the quorum",
                        "a sample with u <= quorum cannot reach the quorum and is reported as NaN with a warning",
                        "comparisons are exact: integer specimen sums against quorum * N^2 / (N - f1), with the quorum read "
                        "as its decimal value, so a cumulative share equal to the quorum counts as within it (divDyn "
                        "compares floating-point sums, which can resolve such ties either way)",
                        "Monte Carlo over `trials` random orders; the order of first appearance is drawn exactly by sorting "
                        "Exp(1)/x_i keys (equivalent to shuffling specimens); every quorum uses the same draws"))
def sqs(x, quorum: float | tuple[float, ...] | list[float], *, approximation: Literal["under", "over"] = "under",
        trials: int = 1000, exclude_dominant: bool = False, ignore_singletons: bool = False, seed: int | None = None):
    """Shareholder quorum subsampling of each sample: richness at a common estimated coverage.

    Each taxon holds a "share" equal to its frequency times Good's coverage u = 1 - f1/N. Specimens are
    drawn in random order and a taxon's share is counted when it first appears, until the summed shares
    reach `quorum` (for example 0.5). Richness at that point is comparable between samples of unequal
    size better than richness at equal counts. With `approximation="under"` (divDyn's default) the
    taxon that would cross the quorum is not counted; with "over" it is. The value is the mean over
    `trials` random orders (seeded), with its standard deviation. Several quorums give an SQS curve.
    Samples whose coverage u does not exceed the quorum cannot be subsampled and are NaN, with a
    warning. Needs integer specimen counts. Ignoring singletons removes taxa observed once before
    drawing. Excluding the dominant taxon gives the first most abundant taxon zero share. It
    still contributes to richness if drawn. The effective coverage is the sum of drawable shares.

    Fields: `values` and `sd` (single quorum), `curve` (long table: sample, quorum, richness, sd),
    `samples` (total, f1, good_u, observed richness), `quorum`, `trials`.

    >>> import palaeokit as pk
    >>> r = pk.sqs(pk.counts([[20, 10, 5, 2, 1]]), 0.6, trials=2000, seed=1)
    >>> r.samples["good_u"].tolist()
    [0.9736842105263158]
    """
    option(approximation, ("under", "over"), "approximation")
    if not isinstance(exclude_dominant, bool) or not isinstance(ignore_singletons, bool):
        raise PalaeoError("invalid_option", "The SQS exclusion flags must be boolean")
    quorums = _quorums(quorum)
    if isinstance(trials, bool) or not isinstance(trials, int) or not 10 <= trials <= 1_000_000:
        raise PalaeoError("invalid_option", "trials must be an integer from 10 to 1000000")
    table = as_container(x, (Counts,), "sqs", "Good's u counts singleton specimens and the draw subsamples specimens")
    require_nonempty(table, "sqs")
    seed = used_seed(seed)
    rng = np.random.default_rng(seed)
    long = {"sample": [], "quorum": [], "richness": [], "sd": []}
    census = {"total": [], "f1": [], "good_u": [], "observed_richness": []}
    effective = {key: [] for key in census}
    failed = {}
    for sample_id, row in zip(table.samples, table.values):
        counts = np.asarray([v for v in row if v], dtype=np.int64)
        original_n = int(counts.sum())
        original_f1 = int(np.count_nonzero(counts == 1))
        for key, value in zip(census, (original_n, original_f1, 1 - original_f1 / original_n, len(counts))):
            census[key].append(value)
        if ignore_singletons:
            counts = counts[counts > 1]
        if not counts.size:
            raise PalaeoError("empty_samples", "Ignoring singletons removed all specimens", sample=sample_id)
        n, f1 = int(counts.sum()), int(np.count_nonzero(counts == 1))
        shares = counts.copy()
        dominant = 0
        if exclude_dominant:
            top = int(counts.argmax())
            dominant = int(counts[top])
            shares[top] = 0
        share_total = n - dominant
        covered = max(0, share_total - f1)
        u = covered / n
        limits = [math.floor(Fraction(repr(q)) * n * share_total / covered) if covered else share_total
                  for q in quorums]
        means = np.zeros(len(quorums))
        sums_of_squares = np.zeros(len(quorums))
        batch_size = max(1, 262144 // len(counts))
        for offset in range(0, trials, batch_size):
            batch = min(batch_size, trials - offset)
            order = np.argsort(rng.exponential(size=(batch, len(counts))) / counts, axis=1)
            cumulative = np.cumsum(shares[order], axis=1)
            for j, limit in enumerate(limits):
                if limit >= share_total:
                    continue
                taken = np.count_nonzero(cumulative <= limit, axis=1)
                taken = np.maximum(taken, 1) if approximation == "under" else taken + 1
                mean = taken.mean()
                delta = mean - means[j]
                sums_of_squares[j] += np.sum((taken - mean) ** 2) + delta ** 2 * offset * batch / (offset + batch)
                means[j] += delta * batch / (offset + batch) if offset else mean
        for j, q in enumerate(quorums):
            if limits[j] >= share_total:
                failed.setdefault(sample_id, []).append(q)
                richness, sd = math.nan, math.nan
            else:
                richness, sd = float(means[j]), math.sqrt(sums_of_squares[j] / (trials - 1))
            for key, value in zip(long, (sample_id, q, richness, sd)):
                long[key].append(value)
        for key, value in zip(effective, (n, f1, u, len(counts))):
            effective[key].append(value)
    warnings = list(table.warnings)
    if failed:
        coverage_name = "The available coverage" if exclude_dominant else "Good's coverage u"
        warnings.append({"code": "quorum_not_reached", "message": f"{coverage_name} of these samples does not exceed the quorum, "
                         "so they cannot be subsampled to it; reported as NaN", "details": {"samples": failed}})
    curve = Table(long, index=long["sample"], index_name="sample")
    if exclude_dominant or ignore_singletons:
        census.update({"effective_" + key: values for key, values in effective.items()})
    samples = Table(census, index=table.samples, index_name="sample")
    fields = {"quorum": quorums[0] if len(quorums) == 1 else tuple(quorums), "approximation": approximation, "trials": trials,
              "seed": seed, "curve": curve, "samples": samples, "sample_ids": table.samples}
    headline = ("curve",)
    if len(quorums) == 1:
        fields["values"], fields["sd"] = np.asarray(long["richness"]), np.asarray(long["sd"])
        if len(table.samples) == 1:
            fields["value"] = long["richness"][0]
            headline = ("value",)
        else:
            headline = ("values",)
    diagnostics = [{"code": "monte_carlo_mean", "message": f"Mean richness over {trials} random draw orders; the Monte Carlo "
                    "standard error of each value is sd / sqrt(trials)", "details": {}}]
    return Result("sqs", fields, warnings=warnings, diagnostics=diagnostics, headline=headline)


@operation(domain="diversity",
           summary="Presence-absence beta diversity: Whittaker's global beta and pairwise Koleff et al. (2003) indices",
           keywords=("beta diversity", "beta", "turnover", "whittaker", "koleff", "betadiver", "harrison", "lennon",
                     "simpson beta", "nestedness", "presence absence", "gamma", "compare samples"),
           variants=("index",), plot="diversity:beta",
           conventions=("global_whittaker = gamma / mean(alpha) - 1 over all samples (Whittaker 1960 as PAST)",
                        "pairwise with a = shared taxa, b and c = taxa unique to each sample (Koleff et al. 2003, vegan::betadiver "
                        "codes): " + "; ".join(f"{name} ({VEGAN_CODES[name]}) = {BETA_FORMULAS[name]}" for name in BETA),
                        "colwell_coddington equals the binary Jaccard dissimilarity; whittaker equals binary Sorensen dissimilarity"))
def beta_diversity(x, index: Literal["whittaker", "cody", "routledge", "colwell_coddington", "harrison", "williams",
                                     "lennon_sim", "lennon_gl","wilson_shmida","mourelle","harrison_1"] = "whittaker"):
    """Beta diversity from presence-absence: one global Whittaker value and a pairwise matrix of a chosen index.

    `global_whittaker` is gamma (total richness) over mean sample richness, minus one: 0 when every
    sample holds every taxon, up to N - 1 for N samples with nothing in common. The pairwise matrix
    uses Koleff et al.'s (2003) a/b/c notation for the chosen `index`: `whittaker` (b+c)/(2a+b+c),
    `cody` (b+c)/2, `routledge` 2bc/((a+b+c)^2-2bc), `colwell_coddington` (b+c)/(a+b+c), `harrison`
    min(b,c)/(max(b,c)+a), `williams` min(b,c)/(a+b+c), `lennon_sim` min(b,c)/(min(b,c)+a) (turnover
    without richness difference) and `lennon_gl` 2|b-c|/(2a+b+c) (richness difference). Only presence
    is used. Empty samples are refused.

    Fields: `global_whittaker`, `gamma`, `mean_alpha`, `pairwise` (a Distance that can be passed to
    `pcoa`, `hclust` or `permanova`), `index`.

    >>> import palaeokit as pk
    >>> occ = pk.occurrences([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], samples=["a", "b", "c"])
    >>> r = pk.beta_diversity(occ, index="lennon_sim")
    >>> r.global_whittaker, r.pairwise.values[0].tolist()
    (1.0, [0.0, 0.5, 1.0])
    """
    gradient = ("wilson_shmida","mourelle","harrison_1")
    option(index, (*BETA,*gradient), "index")
    table, present = _incidence(x, "beta_diversity")
    require_nonempty(table, "beta_diversity")
    if len(present) < 2:
        raise PalaeoError("insufficient_samples", "Beta diversity needs at least two samples", retained=len(present))
    if index in gradient:
        n = len(present)
        gamma = int(present.any(axis=0).sum())
        alpha = present.sum(axis=1).mean()
        changes = np.count_nonzero(present[:-1] != present[1:])
        value = (gamma/alpha-1)/(n-1) if index == "harrison_1" else changes/(2*alpha)
        if index == "mourelle":
            value /= n-1
        return Result("beta_diversity",{"index":index,"value":value,"gamma":gamma,"mean_alpha":alpha,
                      "global_whittaker":gamma/alpha-1,"samples":table.samples},warnings=table.warnings,headline=("value",))
    square_guard(len(present), 6, "Pairwise beta-diversity matrices")
    incidence = present.astype(np.int64)
    a = incidence @ incidence.T
    richness = np.diag(a)
    b = richness[:, None] - a
    c = richness[None, :] - a
    a, b, c = a.astype(float), b.astype(float), c.astype(float)
    if index in {"whittaker", "lennon_gl"}:
        top = b + c if index == "whittaker" else 2 * np.abs(b - c)
        matrix = top / (2 * a + b + c)
    elif index == "cody":
        matrix = (b + c) / 2
    elif index == "routledge":
        matrix = 2 * b * c / ((a + b + c) ** 2 - 2 * b * c)
    elif index == "colwell_coddington":
        matrix = (b + c) / (a + b + c)
    elif index == "harrison":
        matrix = np.minimum(b, c) / (np.maximum(b, c) + a)
    elif index == "williams":
        matrix = np.minimum(b, c) / (a + b + c)
    else:
        matrix = np.minimum(b, c) / (np.minimum(b, c) + a)
    np.fill_diagonal(matrix, 0.0)
    gamma = int(present.any(axis=0).sum())
    mean_alpha = float(richness.mean())
    pairwise = Distance(matrix, table.samples, table.samples, table.positions, table.metadata,
                        {"metric": f"beta_{index}", "source_kind": table.kind, "transforms": ()}, list(table.warnings))
    return Result("beta_diversity", {"index": index, "global_whittaker": gamma / mean_alpha - 1, "gamma": gamma,
                                     "mean_alpha": mean_alpha, "pairwise": pairwise, "samples": table.samples},
                  warnings=table.warnings, headline=("global_whittaker", "gamma", "mean_alpha"))
