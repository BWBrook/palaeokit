"""Pairwise dissimilarities between samples, with every convention named."""

from typing import Literal

import numpy as np

from ._data import (MAX_EXACT_COUNT, Abundance, Counts, Distance, Measurements, Occurrences, Transformed, as_container,
                    empty_sample_ids, square_guard)
from ._errors import PalaeoError, option
from ._registry import operation

METHOD = Literal["bray_curtis", "jaccard", "ruzicka", "sorensen", "kulczynski", "chord", "hellinger", "squared_chord",
                 "chi_square", "euclidean", "manhattan", "cosine", "canberra", "gower", "morisita_horn", "raup_crick",
                 "simpson", "ochiai", "mahalanobis", "correlation", "spearman", "morisita", "horn", "similarity_ratio"]
from typing import get_args

METHODS = get_args(METHOD)
BINARY = {"jaccard", "sorensen", "raup_crick", "simpson", "ochiai"}
SELF_STANDARDISING = {"chord", "hellinger", "squared_chord", "chi_square"}
ANY_SIGN = {"euclidean", "manhattan", "cosine", "canberra", "gower", "correlation", "spearman", "mahalanobis"}
NEEDS_TOTALS = {"bray_curtis", "jaccard", "ruzicka", "sorensen", "kulczynski", "chord", "hellinger", "squared_chord",
                "chi_square", "cosine", "morisita_horn", "raup_crick", "simpson", "ochiai", "morisita", "horn", "similarity_ratio"}
CONVENTIONS = (
    "bray_curtis: sum|a-b| / sum(a+b) on the values as given (no implicit standardisation)",
    "jaccard: binary, 1 - shared/union of taxa present; ruzicka is the quantitative form 1 - sum(min)/sum(max)",
    "sorensen: binary Dice, 1 - 2*shared/(n_a + n_b)",
    "kulczynski: 1 - (sum(min)/sum(a) + sum(min)/sum(b))/2",
    "chord: Euclidean distance between unit-length samples (0..sqrt 2)",
    "hellinger: Euclidean distance between square-rooted proportions (0..sqrt 2); squared_chord is its square (0..2)",
    "chi_square: Euclidean distance after x_ij*sqrt(N)/(row_i*sqrt(col_j)), taxa with zero total dropped",
    "canberra: mean over taxa present in either sample of |a-b|/(|a|+|b|) (vegan form, 0..1)",
    "gower: mean over variables of |a-b|/range, categorical mismatches counting 1; missing cells skipped pairwise",
    "morisita_horn: 1 - 2*sum(ab) / ((sum(a^2)/Na^2 + sum(b^2)/Nb^2) * Na*Nb)",
    "raup_crick: analytic hypergeometric form, 1 - P(shared < observed) given both richnesses and the pool of taxa observed in at least one sample",
    "distances are dissimilarities d; PAST reports similarities s = 1 - d for bounded indices",
    "Mahalanobis uses the square root of the sample covariance quadratic form",
    "integer Morisita uses factorial moments; negative complements are clamped to zero and counted",
    "Horn (1966) uses entropy overlap; similarity_ratio uses the quantitative Tanimoto coefficient",
)


def _pairwise(values, method, exact_bray_sums):
    if method == "bray_curtis" and exact_bray_sums:
        from scipy.spatial.distance import pdist, squareform
        return squareform(pdist(values, metric="braycurtis"))
    n = len(values)
    out = np.zeros((n, n), dtype=np.float64)
    if method in BINARY:
        present = values > 0
        richness = present.sum(axis=1)
    if method in {"hellinger", "squared_chord"}:
        work = np.sqrt(values / values.sum(axis=1)[:, None])
    elif method == "chord":
        work = values / np.sqrt((values**2).sum(axis=1))[:, None]
    elif method == "chi_square":
        column = values.sum(axis=0)
        keep = column > 0
        work = values[:, keep] * np.sqrt(values.sum()) / (values.sum(axis=1)[:, None] * np.sqrt(column[keep]))
    else:
        work = values
    sums = work.sum(axis=1)
    squares = (work**2).sum(axis=1)
    if method == "raup_crick":
        from scipy.stats import hypergeom
        pool = np.count_nonzero(np.any(present, axis=0))
    for i in range(1, n):
        a, b = work[i], work[:i]
        if method == "bray_curtis":
            d = np.abs(a - b).sum(axis=1) / (a + b).sum(axis=1)
        elif method == "jaccard":
            d = 1 - np.count_nonzero(present[i] & present[:i], axis=1) / np.count_nonzero(present[i] | present[:i], axis=1)
        elif method in {"simpson", "ochiai"}:
            shared = np.count_nonzero(present[i] & present[:i], axis=1)
            denominator = (np.minimum(richness[i], richness[:i]) if method == "simpson"
                           else np.sqrt(float(richness[i]) * richness[:i]))
            d = 1 - shared / denominator
        elif method == "sorensen":
            d = 1 - 2 * np.count_nonzero(present[i] & present[:i], axis=1) / (richness[i] + richness[:i])
        elif method == "raup_crick":
            shared = np.count_nonzero(present[i] & present[:i], axis=1)
            d = hypergeom.sf(shared - 1, pool, richness[i], richness[:i])
        elif method == "ruzicka":
            d = 1 - np.minimum(a, b).sum(axis=1) / np.maximum(a, b).sum(axis=1)
        elif method == "kulczynski":
            low = np.minimum(a, b).sum(axis=1)
            d = 1 - 0.5 * (low / sums[i] + low / sums[:i])
        elif method in {"chord", "hellinger", "chi_square", "euclidean"}:
            d = np.sqrt(((a - b) ** 2).sum(axis=1))
        elif method == "squared_chord":
            d = ((a - b) ** 2).sum(axis=1)
        elif method == "manhattan":
            d = np.abs(a - b).sum(axis=1)
        elif method == "cosine":
            d = 1 - (a * b).sum(axis=1) / np.sqrt(squares[i] * squares[:i])
            d = np.where(np.abs(d) < 4 * np.finfo(float).eps, 0.0, d)
        elif method == "canberra":
            top, bottom = np.abs(a - b), np.abs(a) + np.abs(b)
            used = bottom > 0
            terms = np.divide(top, bottom, out=np.zeros_like(top), where=used)
            counted = used.sum(axis=1)
            d = np.divide(terms.sum(axis=1), counted, out=np.zeros(i), where=counted > 0)
        elif method == "morisita_horn":
            d = 1 - 2 * (a * b).sum(axis=1) / ((squares[i] / sums[i]**2 + squares[:i] / sums[:i]**2) * sums[i] * sums[:i])
            d = np.where(np.abs(d) < 4 * np.finfo(float).eps, 0.0, d)
        elif method == "similarity_ratio":
            dot = b @ a
            d = 1 - dot / (squares[i] + squares[:i] - dot)
        elif method == "morisita":
            moments = (squares - sums) / (sums * (sums - 1))
            d = 1 - 2 * (b @ a) / ((moments[i] + moments[:i]) * sums[i] * sums[:i])
        elif method == "horn":
            from scipy.special import entr
            total = sums[i] + sums[:i]
            u, v = a / total[:, None], b / total[:, None]
            mixture_entropy = entr(sums[i] / total) + entr(sums[:i] / total)
            overlap = np.sum(entr(u) + entr(v) - entr(u + v), axis=1)
            d = np.clip(1 - overlap / mixture_entropy, 0, 1)
        out[i, :i] = d
        out[:i, i] = d
    return out


def _gower(values, categories):
    n = len(values)
    spans = np.nanmax(values, axis=0) - np.nanmin(values, axis=0) if values.shape[1] else np.empty(0)
    use = spans > 0
    scaled = values[:, use] / spans[use]
    out = np.zeros((n, n))
    codes = np.column_stack([np.unique(np.asarray(column, dtype=object).astype(str), return_inverse=True)[1]
                             for column in categories]) if categories else np.empty((n, 0), dtype=int)
    constant = int((~use).sum())
    for i in range(1, n):
        differences = np.abs(scaled[i] - scaled[:i])
        observed = ~np.isnan(differences)
        total = np.where(observed, differences, 0.0).sum(axis=1) + (codes[i] != codes[:i]).sum(axis=1)
        weight = observed.sum(axis=1) + codes.shape[1] + constant
        if (weight == 0).any():
            raise PalaeoError("undefined_distance", "Two samples share no observed variable, so their Gower distance is undefined")
        d = total / weight
        out[i, :i] = d
        out[:i, i] = d
    return out


@operation(domain="data", summary="Pairwise dissimilarity matrix between samples (24 named indices)",
           keywords=("distance", "dissimilarity", "similarity", "bray", "curtis", "jaccard", "dice", "sorensen", "euclidean",
                     "manhattan", "gower", "morisita", "horn", "raup", "crick", "chord", "hellinger", "cosine", "canberra",
                     "kulczynski", "chi-square", "beta diversity", "compare samples"),
           conventions=CONVENTIONS, variants=("method",), plot="data:heatmap")
def distance(x, method: METHOD, *, categorical: tuple = ()):
    """Pairwise dissimilarities between the samples of a table.

    `method` is one of `bray_curtis`, `jaccard` (binary), `ruzicka` (quantitative Jaccard), `sorensen`
    (Dice), `kulczynski`, `chord`, `hellinger`, `squared_chord`, `chi_square`, `euclidean`,
    `manhattan`, `cosine`, `canberra`, `gower`, `morisita_horn`, `raup_crick`.

    No standardisation is applied implicitly: `distance(c, "bray_curtis")` uses raw counts, and
    `distance(relative(c), "bray_curtis")` uses proportions. Binary indices use presence only. Indices
    that divide by sample totals refuse empty samples. `gower` accepts measurements with missing
    cells, and `categorical` names metadata columns to include as categorical variables.

    Returns a `Distance` container; pass it to `pcoa`, `nmds`, `hclust`, `permanova`, `anosim`,
    `mantel` and the like. PAST reports similarity 1 - d for the bounded indices.

    >>> import palaeokit as pk
    >>> c = pk.counts([[6, 4, 0], [3, 2, 0], [0, 1, 9]], samples=["a", "b", "c"])
    >>> pk.distance(c, "bray_curtis").values.round(3).tolist()
    [[0.0, 0.333, 0.9], [0.333, 0.0, 0.867], [0.9, 0.867, 0.0]]
    >>> float(pk.distance(pk.relative(c), "bray_curtis").values[0, 1])
    0.0
    """
    option(method, METHODS, "method")
    table = as_container(x, (Counts, Abundance, Occurrences, Transformed, Measurements), "distance")
    values = table.values.astype(np.float64)
    n = len(values)
    if n < 2:
        raise PalaeoError("insufficient_samples", "A dissimilarity matrix needs at least two samples", retained=n)
    square_guard(n, 3, "The dissimilarity matrix")
    warnings = list(table.warnings)
    if method != "gower" and np.isnan(values).any():
        raise PalaeoError("missing_values", f"{method} is undefined with missing cells",
                          hint="Use method='gower', which skips missing cells pairwise, or remove incomplete rows.")
    if categorical and method != "gower":
        raise PalaeoError("invalid_option", "categorical variables are only used by method='gower'")
    if method not in ANY_SIGN and (values < 0).any():
        raise PalaeoError("negative_values", f"{method} is defined for non-negative abundances; this table has negative values",
                          hint="Use euclidean or manhattan for centred or log-ratio data.")
    if method in NEEDS_TOTALS:
        empty = empty_sample_ids(table) if method != "cosine" else [s for s, row in zip(table.samples, values) if not row.any()]
        if empty:
            raise PalaeoError("empty_samples", f"{method} is undefined for samples with zero total",
                              hint="Remove them explicitly: exclude(x, empty=True, reason='...').",
                              excluded=[{"sample_id": name, "reason": "empty_sample"} for name in empty])
        if not np.all(values.sum(axis=1) <= np.finfo(np.float64).max / 4):
            raise PalaeoError("abundance_range", "Row sums exceed the supported float64 range for pairwise dissimilarities")
    if method in SELF_STANDARDISING and isinstance(table, Transformed):
        warnings.append({"code": "double_transform",
                         "message": f"{method} standardises internally, and this table is already {table.attrs.get('transform')}-transformed",
                         "details": {"transforms": list(table.attrs.get("transforms", ()))}})
    if method in BINARY and table.attrs.get("transforms"):
        raise PalaeoError("unsupported_combination",
                          f"{method} uses presence or absence only, so the {'/'.join(table.attrs['transforms'])} transform applied "
                          "before it cannot affect the result",
                          hint="Pass the untransformed table (or occurrences(x)), or choose a quantitative index such as "
                               "bray_curtis or ruzicka.", transforms=list(table.attrs["transforms"]))
    if method == "morisita" and not isinstance(table, Counts):
        raise PalaeoError("counts_required", "Integer Morisita requires specimen counts")
    if method in {"correlation", "spearman", "mahalanobis"}:
        from scipy.spatial.distance import pdist, squareform
        from scipy.stats import rankdata
        if method == "mahalanobis":
            square_guard(values.shape[1], 3, "Sample covariance")
            if n <= values.shape[1]:
                raise PalaeoError("rank_deficient", "Mahalanobis needs a full-rank sample covariance")
            centered = values - values.mean(axis=0)
            left, singular, _ = np.linalg.svd(centered, full_matrices=False)
            if singular[-1] <= singular[0] * max(centered.shape) * np.finfo(float).eps:
                raise PalaeoError("rank_deficient", "Mahalanobis needs a full-rank sample covariance")
            # Whitening acts directly on the design without squaring its condition number.
            matrix = squareform(pdist(left)) * np.sqrt(n - 1)
        else:
            if values.shape[1] < 2 or np.any(np.ptp(values, axis=1) == 0):
                raise PalaeoError("undefined_distance", "Correlation requires nonconstant profiles in each sample")
            work = rankdata(values, axis=1) if method == "spearman" else values
            matrix = squareform(pdist(work, metric="correlation"))
    elif method == "gower":
        columns = [table.meta(name) for name in categorical]
        matrix = _gower(values, columns)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            exact_bray_sums = (method == "bray_curtis" and isinstance(table, (Counts, Occurrences))
                               and values.sum(axis=1).max() <= MAX_EXACT_COUNT // 2)
            matrix = _pairwise(values, method, exact_bray_sums)
        if not np.isfinite(matrix).all():
            raise PalaeoError("undefined_distance", f"{method} is undefined for at least one pair of samples")
        if method == "morisita" and matrix.min() < 0:
            warnings.append({"code": "morisita_clamped", "message": "Integer Morisita similarity exceeded one",
                             "details": {"pairs": int(np.count_nonzero(matrix < 0)) // 2,
                                         "minimum_raw_distance": float(matrix.min())}})
            np.maximum(matrix, 0, out=matrix)
    attrs = {"metric": method, "source_kind": table.attrs.get("source_kind", table.kind),
             "transforms": table.attrs.get("transforms", ())}
    return Distance(matrix, table.samples, table.samples, table.positions, table.metadata, attrs, warnings)
