"""Clustering and seriation: agglomerative hierarchical clustering, k-means and presence/absence seriation."""

from typing import Literal

import numpy as np

from ._data import Abundance, Counts, Distance, Measurements, Occurrences, Transformed, as_container, square_guard
from ._distances import METHOD, distance
from ._errors import PalaeoError, guard_bytes, option
from ._ordination import linear_table
from ._registry import operation, used_seed
from ._result import Result, Table

LINKAGE = {"average": "average", "ward": "ward", "complete": "complete", "single": "single"}
EUCLIDEAN_METRICS = {"euclidean", "chord", "hellinger", "chi_square"}
MAX_BOOTSTRAP = 100_000


def _cut(merge, n, k):
    """Cluster labels 1..k after undoing the last k - 1 merges, numbered by first appearance (as stats::cutree)."""
    parent = list(range(2 * n - 1))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for step, (a, b) in enumerate(merge[: n - k]):
        parent[root(int(a))] = n + step
        parent[root(int(b))] = n + step
    labels, out = {}, []
    for i in range(n):
        out.append(labels.setdefault(root(i), len(labels) + 1))
    return np.asarray(out, dtype=np.int64)


def _clusters(merge, n):
    """Leaf-set bitmask of every merge node, in merge order."""
    masks = [1 << i for i in range(n)]
    for a, b in merge:
        masks.append(masks[int(a)] | masks[int(b)])
    return masks[n:]


def _linkage(condensed, method):
    from scipy.cluster.hierarchy import linkage
    return linkage(condensed, method=LINKAGE[method])


@operation(domain="ordination", summary="Agglomerative hierarchical clustering (UPGMA, Ward, complete, single) with optional bootstrap",
           keywords=("cluster", "clustering", "hierarchical", "dendrogram", "upgma", "average", "ward", "complete", "single",
                     "linkage", "cophenetic", "bootstrap", "hclust", "classification", "groups"),
           conventions=("method='average' is UPGMA; 'ward' is Ward's minimum-variance method applied to the distances as given "
                        "(R hclust 'ward.D2'): same merges as 'ward.D' on squared distances, heights are their square roots",
                        "merge table in SciPy convention: leaves 0..n-1, the node made at row i is n + i",
                        "membership by cutting at k clusters (undoing the last k - 1 merges), numbered by first appearance in sample "
                        "order, as stats::cutree",
                        "cophenetic correlation is Pearson's r between cophenetic and input dissimilarities",
                        "bootstrap resamples taxa (columns) with replacement; support is the percentage of valid replicates whose "
                        "tree contains the node's exact leaf set",
                        "tied dissimilarities are merged in the order SciPy's linkage meets them",
                        "constrained=True limits candidates to adjacent clusters and resolves ties from the first sample"),
           variants=("method", "constrained"), plot="ordination:dendrogram")
def hclust(x, method: Literal["average", "ward", "complete", "single"], *, metric: METHOD | None = None,
           k: int | None = None, bootstrap: int = 0, constrained: bool = False, seed: int | None = None):
    """Agglomerative hierarchical clustering of samples.

    `x` is a `Distance`, or a table (counts, abundances, occurrences, measurements or a transformed table)
    together with `metric=` naming a `distance()` index. Pass the table form when you want `bootstrap`
    node support, because resampling taxa needs the original columns. `method` is "average" (UPGMA),
    "ward" (minimum variance; meaningful for Euclidean-type distances), "complete" or "single".

    With constrained=True only adjacent clusters in the supplied sample order may join.
    The leftmost eligible pair wins a tie. A cut with k >= 2 also reports silhouette widths.

    Fields: `merge` (n - 1 rows of the two joined nodes, SciPy numbering), `heights`, `sizes`,
    `leaf_order` (sample labels left to right in the dendrogram), `cophenetic` (matrix),
    `cophenetic_correlation`, `membership` (a table of cluster numbers when `k` is given), and with
    `bootstrap` > 0, `support` (percent per merge row).

    >>> import palaeokit as pk
    >>> d = pk.as_distance([[0, 1, 4, 5], [1, 0, 4, 5], [4, 4, 0, 2], [5, 5, 2, 0]], samples=["a", "b", "c", "d"])
    >>> r = pk.hclust(d, "average", k=2)
    >>> r.heights.tolist(), r.membership["cluster"].tolist()
    ([1.0, 2.0, 4.5], [1, 1, 2, 2])
    """
    option(method, tuple(LINKAGE), "method")
    if not isinstance(bootstrap, int) or isinstance(bootstrap, bool) or not 0 <= bootstrap <= MAX_BOOTSTRAP:
        raise PalaeoError("invalid_option", f"bootstrap must be an integer from 0 to {MAX_BOOTSTRAP}")
    if isinstance(x, Distance):
        if metric is not None:
            raise PalaeoError("invalid_option", "metric= is used only when clustering a table; this is already a Distance")
        if bootstrap:
            raise PalaeoError("bootstrap_needs_table", "Bootstrap support resamples taxa, so it needs the original table",
                              hint="Pass the table and a metric: hclust(table, method, metric='bray_curtis', bootstrap=100).")
        table, dist = None, x
    else:
        table = as_container(x, (Counts, Abundance, Occurrences, Transformed, Measurements), "hclust",
                             "Pass a Distance, or a declared table with metric=")
        if metric is None:
            raise PalaeoError("missing_metric", "Clustering a table needs metric= naming a dissimilarity index",
                              hint="For example hclust(table, 'average', metric='bray_curtis'), or pass distance(table, ...).")
        dist = distance.operation.kernel(table, metric)
    labels = dist.samples
    n = len(labels)
    square_guard(n, 4, "Hierarchical clustering matrices")
    if k is not None and (not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= n):
        raise PalaeoError("invalid_option", f"k must be an integer from 1 to the number of samples ({n})")
    condensed = dist.condensed()
    from scipy.cluster.hierarchy import cophenet, leaves_list
    if type(constrained) is not bool:
        raise PalaeoError("invalid_option", "constrained must be a boolean")
    from ._cluster_extensions import adjacent_linkage, silhouette_fields
    Z = adjacent_linkage(dist.values, method) if constrained else _linkage(condensed, method)
    merge = Z[:, :2].astype(np.int64)
    heights = Z[:, 2].copy()
    coph = cophenet(Z)
    warnings, diagnostics = list(dist.warnings), []
    if np.ptp(condensed) == 0:
        correlation = None
        diagnostics.append({"code": "constant_dissimilarities", "message": "All dissimilarities are equal; the tree is arbitrary and the cophenetic correlation undefined",
                            "details": {}})
    else:
        correlation = float(np.corrcoef(coph, condensed)[0, 1]) if np.ptp(coph) > 0 else None
        if correlation is None:
            diagnostics.append({"code": "constant_cophenetic", "message": "All cophenetic distances are equal, so their correlation with the "
                                "dissimilarities is undefined", "details": {}})
    if len(np.unique(condensed)) < len(condensed):
        diagnostics.append({"code": "tied_dissimilarities", "message": "Tied dissimilarities: merge order among ties follows SciPy's algorithm and other programs may differ",
                            "details": {"distinct": int(len(np.unique(condensed))), "pairs": int(len(condensed))}})
    if method == "ward" and dist.metric not in EUCLIDEAN_METRICS:
        item = {"code": "ward_non_euclidean", "message": f"Ward's method assumes Euclidean distances; these are {dist.metric}",
                "details": {"metric": dist.metric}}
        (diagnostics if dist.metric == "precomputed" else warnings).append(item)
    from scipy.spatial.distance import squareform
    fields = {"merge": merge, "heights": heights, "sizes": Z[:, 3].astype(np.int64),
              "leaf_order": tuple(labels[i] for i in leaves_list(Z)), "cophenetic": squareform(coph),
              "cophenetic_correlation": correlation, "method": method, "metric": dist.metric, "samples": labels,
              "metadata": dist.metadata}
    if k is not None:
        membership = _cut(merge, n, k)
        fields["membership"] = Table({"cluster": membership}, index=labels, index_name="sample")
        fields.update(silhouette_fields(dist.values, membership, labels))
        fields["k"] = k
    if bootstrap:
        rng = np.random.default_rng(used_seed(seed))
        values = table.values
        p = values.shape[1]
        targets = _clusters(merge, n)
        hits, valid = np.zeros(n - 1), 0
        for _ in range(bootstrap):
            columns = rng.integers(0, p, size=p)
            sample = type(table)(values[:, columns], table.samples, [f"c{j}" for j in range(p)], attrs=table.attrs)
            try:
                replicate = distance.operation.kernel(sample, metric)
            except PalaeoError:
                continue
            merged = adjacent_linkage(replicate.values, method) if constrained else _linkage(replicate.condensed(), method)
            found = set(_clusters(merged[:, :2].astype(np.int64), n))
            hits += [mask in found for mask in targets]
            valid += 1
        if valid < bootstrap:
            warnings.append({"code": "bootstrap_failed_replicates", "message": f"{bootstrap - valid} of {bootstrap} replicates gave an undefined dissimilarity "
                             "(for example an empty sample) and were left out of the support denominator",
                             "details": {"failed": bootstrap - valid, "valid": valid}})
        fields.update({"support": 100 * hits / valid if valid else np.full(n - 1, np.nan), "bootstrap": bootstrap,
                       "bootstrap_valid": valid})
    fields["constrained"] = constrained
    return Result("hclust", fields, warnings=warnings, diagnostics=diagnostics, headline=("cophenetic_correlation",))


# ---------------------------------------------------------------------------------------------------------------------
# k-means

def _lloyd(X, centres, max_iter):
    """Lloyd's algorithm as stats::kmeans(algorithm = "Lloyd"): (labels, centres, passes, converged, empty)."""
    labels = np.full(len(X), -1)
    k = len(centres)
    for passes in range(1, max_iter + 1):
        squared = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new = np.argmin(squared, axis=1)
        if np.array_equal(new, labels):
            return labels, centres, passes, True, False
        labels = new
        counts = np.bincount(labels, minlength=k)
        if (counts == 0).any():
            return labels, centres, passes, False, True
        centres = np.vstack([X[labels == j].mean(axis=0) for j in range(k)])
    return labels, centres, max_iter, False, False


def _kmeans_pp(X, k, rng):
    first = int(rng.integers(len(X)))
    centres = [X[first]]
    nearest = ((X - X[first]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = nearest.sum()
        pick = int(rng.choice(len(X), p=nearest / total)) if total > 0 else int(rng.integers(len(X)))
        centres.append(X[pick])
        nearest = np.minimum(nearest, ((X - X[pick]) ** 2).sum(axis=1))
    return np.vstack(centres)


@operation(domain="ordination", summary="k-means clustering by Lloyd's algorithm with seeded k-means++ multi-start",
           keywords=("kmeans", "k-means", "partition", "cluster", "clustering", "lloyd", "centroid", "groups"),
           conventions=("Lloyd's algorithm: assign to the nearest centre (lowest index on ties), recompute means, stop when no "
                        "assignment changes; iterations count assignment passes as stats::kmeans(algorithm = 'Lloyd') reports iter",
                        "starting centres by k-means++ (seeded), best of `starts` by total within-cluster sum of squares; with init= the "
                        "given centres are the only start and keep their order",
                        "k-means++ solutions are numbered by first appearance in sample order"),
           variants=("silhouette",), plot=None)
def kmeans(x, k: int, *, starts: int | None = None, init=None, max_iter: int = 100, counts_reason: str | None = None,
           silhouette: bool = False, seed: int | None = None):
    """Partition samples into `k` clusters minimising the within-cluster sum of squares.

    Accepts the same tables as `pca` (raw counts need `counts_reason`; transform assemblages first, for
    example with `hellinger()`). `starts` k-means++ starts are run (default 10) and the best kept; or give
    `init`, a k-by-variables array of starting centres, for a single reproducible run. k-means finds a
    local optimum of a criterion that favours compact, similar-sized spherical clusters.

    Set silhouette=True for Euclidean silhouette widths and their mean.

    Fields: `membership` (table of cluster numbers), `centres` (table), `within_ss` (per cluster),
    `total_within_ss`, `between_ss`, `total_ss`, `sizes`, `iterations`, `converged`, `starts`.

    >>> import palaeokit as pk
    >>> m = pk.measurements([[0.0, 0.0], [0.1, 0.2], [5.0, 5.0], [5.2, 4.9]])
    >>> r = pk.kmeans(m, 2, seed=1)
    >>> r.membership["cluster"].tolist(), round(r.total_within_ss, 3)
    ([1, 1, 2, 2], 0.05)
    """
    table, X, diagnostics = linear_table(x, "kmeans", counts_reason)
    n, p = X.shape
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise PalaeoError("invalid_option", "k must be a positive integer")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise PalaeoError("invalid_option", "max_iter must be a positive integer")
    distinct = len(np.unique(X, axis=0))
    if k > distinct:
        raise PalaeoError("too_many_clusters", f"k = {k} exceeds the {distinct} distinct samples", k=k, distinct=distinct)
    guard_bytes(8 * n * k * p * 2, "k-means distance array")
    if init is not None:
        if starts not in (None, 1):
            raise PalaeoError("invalid_option", "With init= there is a single start; leave starts unset")
        try:
            centres0 = np.array(init, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise PalaeoError("invalid_init", "init must be a numeric k-by-variables array") from exc
        if centres0.shape != (k, p) or not np.isfinite(centres0).all():
            raise PalaeoError("invalid_init", "init must be a finite k-by-variables array", expected=[k, p], got=list(centres0.shape))
        if len(np.unique(centres0, axis=0)) < k:
            raise PalaeoError("invalid_init", "init centres must be distinct")
        starts = 1
        labels, centres, passes, converged, empty = _lloyd(X, centres0, max_iter)
        if empty:
            raise PalaeoError("empty_cluster", "A cluster became empty during Lloyd's iterations from these centres",
                              hint="Choose other starting centres, or let k-means++ choose them (omit init).")
    else:
        starts = 10 if starts is None else starts
        if not isinstance(starts, int) or isinstance(starts, bool) or starts < 1:
            raise PalaeoError("invalid_option", "starts must be a positive integer")
        rng = np.random.default_rng(used_seed(seed))
        best = None
        for _ in range(starts):
            out = _lloyd(X, _kmeans_pp(X, k, rng), max_iter)
            if out[4]:
                continue
            wss = sum(((X[out[0] == j] - out[1][j]) ** 2).sum() for j in range(k))
            if best is None or wss < best[0]:
                best = (wss, out)
        if best is None:
            raise PalaeoError("empty_cluster", "Every k-means++ start produced an empty cluster", hint="Use fewer clusters.")
        labels, centres, passes, converged, _ = best[1]
        order = list(dict.fromkeys(labels.tolist()))
        relabel = np.empty(k, dtype=np.int64)
        relabel[order] = np.arange(k)
        labels, centres = relabel[labels], centres[order]
    within = np.array([((X[labels == j] - centres[j]) ** 2).sum() for j in range(k)])
    total = float(((X - X.mean(axis=0)) ** 2).sum())
    warnings = list(table.warnings)
    if not converged:
        warnings.append({"code": "not_converged", "message": f"Lloyd's algorithm did not converge within max_iter={max_iter}",
                         "details": {"iterations": passes}})
    role = "variable" if isinstance(table, Measurements) else "taxon"
    if type(silhouette) is not bool:
        raise PalaeoError("invalid_option", "silhouette must be a boolean")
    extras = {}
    if silhouette:
        from scipy.spatial.distance import cdist
        from ._cluster_extensions import silhouette_fields
        square_guard(n, 3, "K-means silhouette distances")
        extras = silhouette_fields(cdist(X, X), labels + 1, table.samples)
    return Result("kmeans", {**extras,
        "membership": Table({"cluster": labels + 1}, index=table.samples, index_name="sample"),
        "centres": Table({name: centres[:, j] for j, name in enumerate(table.columns)}, index=list(range(1, k + 1)), index_name="cluster"),
        "within_ss": within, "total_within_ss": float(within.sum()), "between_ss": total - float(within.sum()), "total_ss": total,
        "sizes": np.bincount(labels, minlength=k), "iterations": int(passes), "converged": bool(converged), "k": k,
        "starts": starts, "column_role": role, "samples": table.samples, "metadata": table.metadata},
        warnings=warnings, diagnostics=diagnostics, headline=("total_within_ss",))


# ---------------------------------------------------------------------------------------------------------------------
# Seriation

EXACT_SERIATION_LIMIT = 8
MAX_SERIATION_PASSES = 1_000


def _gaps(M, orders):
    """Embedded absences along the rows of M (zeros between a row's first and last presence) for each column order."""
    orders = np.atleast_2d(np.asarray(orders, dtype=np.int64))
    count, p = orders.shape
    pos = np.empty_like(orders)
    pos[np.arange(count)[:, None], orders] = np.arange(p)[None, :]
    total = np.zeros(count, dtype=np.int64)
    for row in M:
        k = int(row.sum())
        if k >= 2:
            chosen = pos[:, row]
            total += chosen.max(axis=1) - chosen.min(axis=1) + 1 - k
    return total


def _diagonal_misfit(M, row_order, orders):
    """Secondary criterion: squared distance of presences from the main diagonal (rank-scaled positions)."""
    n, p = M.shape
    rpos = np.empty(n)
    rpos[row_order] = np.arange(n) / max(n - 1, 1)
    orders = np.atleast_2d(orders)
    cpos = np.empty(orders.shape)
    cpos[np.arange(len(orders))[:, None], orders] = np.arange(p)[None, :] / max(p - 1, 1)
    i, j = np.nonzero(M)
    return ((cpos[:, j] - rpos[i]) ** 2).sum(axis=1)


def _mean_order(M, row_order):
    """Columns sorted by the mean (current) row position of their presences; empty columns last."""
    rank = np.empty(len(row_order))
    rank[row_order] = np.arange(len(row_order))
    totals = M.sum(axis=0)
    means = np.where(totals > 0, (M * rank[:, None]).sum(axis=0) / np.maximum(totals, 1), np.inf)
    return list(np.argsort(means, kind="stable"))


def _order_columns(M, row_order, start_orders):
    """(column order minimising row embedded absences, minimum, exact?) with a diagonal tie-break."""
    p = M.shape[1]
    if p <= EXACT_SERIATION_LIMIT:
        import itertools
        perms = np.array(list(itertools.permutations(range(p))), dtype=np.int64)
        values = _gaps(M, perms)
        best = perms[values == values.min()]
        pick = best[int(np.argmin(_diagonal_misfit(M, row_order, best)))]
        return [int(v) for v in pick], int(values.min()), True
    best = None
    for start in start_orders:
        order = list(start)
        value = int(_gaps(M, order)[0])
        for _ in range(MAX_SERIATION_PASSES):
            candidates = []
            for a in range(p):
                for b in range(p):
                    if a != b:
                        moved = order[:a] + order[a + 1:]
                        candidates.append(moved[:b] + [order[a]] + moved[b:])
            candidates += [order[:a] + order[a:b][::-1] + order[b:] for a in range(p) for b in range(a + 2, p + 1)]
            values = _gaps(M, candidates)
            top = int(np.argmin(values))
            if values[top] >= value:
                break
            order, value = candidates[top], int(values[top])
        if best is None or value < best[1] or (value == best[1] and
                                               _diagonal_misfit(M, row_order, order)[0] < _diagonal_misfit(M, row_order, best[0])[0]):
            best = (order, value)
    return best[0], best[1], False


@operation(domain="ordination", summary="Presence/absence seriation (Brower & Kile style): reorder taxa and samples towards a diagonal",
           keywords=("seriation", "seriate", "ordering", "range chart", "biostratigraphy", "presence", "absence", "incidence",
                     "brower", "kile", "consecutive", "diagonal", "unconstrained", "constrained"),
           conventions=("criterion = embedded absences: zeros lying between the first and last presence of a sample (row) or a "
                        "taxon (column); 0 means every sample and taxon occupies one unbroken run",
                        "taxon order changes only the sample embedded absences and sample order only the taxon ones, so each order "
                        "is optimised separately; mode='constrained' keeps the samples in their given (stratigraphic) order",
                        "exact by enumeration when an order has at most 8 items, otherwise reciprocal-averaging and first/last-"
                        "appearance starts improved by insertion and reversal moves (a local optimum)",
                        "ties between optimal orders broken by closeness of presences to the main diagonal; orientation puts the "
                        "first sample's presences towards the left (unconstrained) and the presences on a descending diagonal"),
           variants=("mode",), plot="ordination:seriation")
def seriate(x, mode: Literal["unconstrained", "constrained"] = "unconstrained"):
    """Seriation of a presence/absence table: reorder taxa (and samples) so presences form a diagonal band.

    PAST applies Brower & Kile (1988) seriation to taxa in rows; palaeokit tables have samples in rows,
    so PAST's constrained mode (only taxa move) is `mode="constrained"` here, with samples kept in their
    given order (normally stratigraphic). `mode="unconstrained"` reorders both. Accepts `Occurrences`
    only: reduce counts or abundances explicitly with `occurrences(x)`.

    The criterion minimised is the number of embedded absences (see conventions). It is exact for orders
    of up to 8 items and a local optimum beyond; `exact` says which. PAST's own criterion and its Monte
    Carlo comparison for constrained mode are not reproduced.

    Fields: `row_order` (sample labels), `column_order` (taxon labels), `matrix` (reordered 0/1 array),
    `criterion` (total embedded absences after), `sample_absences` and `taxon_absences` (its two parts),
    `criterion_initial`, `seriated` (criterion 0), `exact` (both orders proven optimal).

    >>> import palaeokit as pk
    >>> o = pk.occurrences([[0, 1, 1], [1, 1, 0], [1, 0, 0]], taxa=["a", "b", "c"])
    >>> r = pk.seriate(o)
    >>> r.criterion, r.column_order
    (0, ('c', 'b', 'a'))
    """
    option(mode, ("unconstrained", "constrained"), "mode")
    table = as_container(x, (Occurrences,), "seriate", "Seriation uses presence/absence; reduce counts with occurrences(x)")
    M = np.asarray(table.values, dtype=bool)
    n, p = M.shape
    if n < 2 or p < 2:
        raise PalaeoError("insufficient_data", "Seriation needs at least two samples and two taxa", shape=[n, p])
    guard_bytes(8 * 6 * max(n, p) ** 3, "Seriation move evaluation")
    initial = int(_gaps(M, list(range(p)))[0] + _gaps(M.T, list(range(n)))[0])
    warnings, diagnostics = list(table.warnings), []
    empty_rows, empty_cols = (~M.any(axis=1)).sum(), (~M.any(axis=0)).sum()
    if empty_rows or empty_cols:
        diagnostics.append({"code": "empty_lines", "message": "Samples or taxa without presences cannot be placed meaningfully; their positions are arbitrary",
                            "details": {"empty_samples": int(empty_rows), "empty_taxa": int(empty_cols)}})
    rows = list(range(n))
    if mode == "unconstrained":
        columns = _mean_order(M, rows)
        for _ in range(50):
            new_rows = _mean_order(M.T, columns)
            new_columns = _mean_order(M, new_rows)
            if new_rows == rows and new_columns == columns:
                break
            rows, columns = new_rows, new_columns
        first = np.where(M.any(axis=1), np.argmax(M, axis=1), p)
        last = np.where(M.any(axis=1), p - 1 - np.argmax(M[:, ::-1], axis=1), p)
        rows, row_value, row_exact = _order_columns(M.T, columns, [rows, list(range(n)), list(np.lexsort((last, first)))])
    else:
        row_value, row_exact = int(_gaps(M.T, rows)[0]), True
    first = np.where(M.any(axis=0), np.argmax(M[rows], axis=0), n)
    last = np.where(M.any(axis=0), n - 1 - np.argmax(M[rows][::-1], axis=0), n)
    starts = [_mean_order(M, rows), list(range(p)), [int(j) for j in np.lexsort((last, first))]]
    columns, column_value, column_exact = _order_columns(M, rows, starts)
    if mode == "unconstrained":
        centre = lambda line: np.flatnonzero(line).mean() if line.any() else np.inf
        if centre(M[rows[0]][columns]) > centre(M[rows[-1]][columns]):
            rows = rows[::-1]
    i, j = np.nonzero(M[np.ix_(rows, columns)])
    if len(i) > 1 and np.std(i) > 0 and np.std(j) > 0 and np.corrcoef(i, j)[0, 1] < 0:
        columns = columns[::-1]
    criterion = column_value + row_value
    if not (row_exact and column_exact):
        diagnostics.append({"code": "local_optimum", "message": "Orders longer than 8 items were improved to a local optimum of the criterion, not proven optimal",
                            "details": {"samples": n, "taxa": p}})
    return Result("seriate", {
        "row_order": tuple(table.samples[i] for i in rows), "column_order": tuple(table.columns[j] for j in columns),
        "matrix": M[np.ix_(rows, columns)].astype(np.int64), "criterion": int(criterion),
        "sample_absences": int(column_value), "taxon_absences": int(row_value), "criterion_initial": initial,
        "seriated": criterion == 0, "exact": bool(row_exact and column_exact), "mode": mode},
        warnings=warnings, diagnostics=diagnostics, headline=("criterion",))
