"""Medoid partitions, silhouettes, ordered linkage and distance-based phylogenies."""

import numpy as np

from ._data import Distance, as_container, square_guard
from ._distances import METHOD, distance
from ._errors import PalaeoError
from ._registry import operation
from ._result import Result, Table
from ._tree import Tree


def silhouette_fields(D, groups, samples):
    levels = np.unique(groups)
    if len(levels) == 1:
        return {"silhouette": None, "mean_silhouette": None}
    own = np.searchsorted(levels, groups)
    size = np.bincount(own)[own]
    a = np.zeros(len(D))
    b = np.full(len(D), np.inf)
    nearest = np.zeros(len(D), dtype=int)
    for j in range(len(levels)):
        members = np.flatnonzero(own == j)
        totals = np.zeros(len(D))
        for start in range(0, len(members), 64):
            totals += D[members[start:start + 64]].sum(axis=0)
        if len(members) > 1:
            a[members] = totals[members] / (len(members) - 1)
        means = totals / len(members)
        closer = (own != j) & (means < b)
        b[closer], nearest[closer] = means[closer], j
    width = np.divide(b - a, np.maximum(a, b), out=np.zeros(len(D)),
                      where=(size > 1) & (np.maximum(a, b) > 0))
    return {"silhouette": Table({"cluster": groups, "neighbor": levels[nearest], "a": a, "b": b,
                                 "width": width}, index=samples, index_name="sample"),
            "mean_silhouette": float(np.mean(width))}


@operation(domain="ordination", summary="Partition a dissimilarity matrix around observed medoids using PAM BUILD and SWAP",
           keywords=("kmedoids", "pam", "partitioning around medoids", "clustering", "silhouette"),
           conventions=("deterministic PAM BUILD followed by the steepest improving single-medoid SWAP",
                        "objective is total dissimilarity to the closest medoid; equal choices use input order",
                        "silhouette width is zero for singletons and for a=b=0"),
           plot="phylogenetics:silhouette")
def kmedoids(x, k: int, *, metric: METHOD | None = None) -> Result:
    """Partition a Distance or a table with an explicit metric around k observed medoids. BUILD minimizes the initial total distance,
    then chooses each remaining medoid by maximum reduction. SWAP continues until no single
    exchange improves the objective. Medoids retain themselves on ties. The objective is a
    local optimum. The output includes labelled assignments, medoids and silhouette widths.

    >>> import palaeokit as pk
    >>> d = pk.as_distance([[0, 1, 5, 6], [1, 0, 4, 5], [5, 4, 0, 1], [6, 5, 1, 0]])
    >>> float(pk.kmedoids(d, 2).objective)
    2.0
    """
    if isinstance(x, Distance):
        if metric is not None:
            raise PalaeoError("invalid_option", "metric applies only to tables")
        table = x
    else:
        if metric is None:
            raise PalaeoError("missing_metric", "Supply a Distance or a table with a metric")
        table = distance.operation.kernel(x, metric)
    D = table.values
    n = len(table)
    if type(k) is not int or not 1 <= k <= n:
        raise PalaeoError("invalid_option", "k must be an integer from 1 to the number of observations")
    square_guard(n, 4, "PAM dissimilarities and swap work")
    chosen = [int(np.argmin(D.sum(axis=0)))]
    closest = D[:, chosen[0]].copy()
    for _ in range(1, k):
        gains = np.empty(n)
        for start in range(0, n, 64):
            tile = D[start:start + 64]
            gains[start:start + len(tile)] = np.maximum(closest - tile, 0).sum(axis=1)
        gains[chosen] = -np.inf
        selected = int(np.argmax(gains))
        chosen.append(selected)
        closest = np.minimum(closest, D[:, selected])
    build = float(closest.sum())
    swaps = 0
    while k < n:
        owner = np.zeros(n, dtype=int)
        nearest = D[chosen[0]].copy()
        second = np.full(n, np.inf)
        for j, medoid in enumerate(chosen[1:], start=1):
            candidate = D[medoid]
            better = candidate < nearest
            second = np.minimum(second, np.maximum(nearest, candidate))
            nearest = np.minimum(nearest, candidate)
            owner[better] = j
        best, exchange = 0.0, None
        for h in np.setdiff1d(np.arange(n), chosen):
            with_h = np.minimum(nearest, D[:, h])
            removing_owner = np.minimum(second, D[:, h]) - with_h
            delta = np.sum(with_h - nearest) + np.bincount(owner, removing_owner, minlength=k)
            m = int(np.argmin(delta))
            if delta[m] < best:
                best, exchange = delta[m], (m, int(h))
        if best >= -8 * np.finfo(float).eps * max(np.finfo(float).tiny, nearest.sum()):
            break
        chosen[exchange[0]] = exchange[1]
        swaps += 1
    chosen.sort()
    assigned = np.empty(n, dtype=int)
    for start in range(0, n, 64):
        assigned[start:start + 64] = np.argmin(D[start:start + 64, chosen], axis=1)
    assigned[chosen] = np.arange(k)
    nearest = D[np.arange(n), np.asarray(chosen)[assigned]]
    return Result("kmedoids", {"k": k, "medoids": tuple(table.samples[i] for i in chosen),
                               "medoid_indices": chosen, "membership": Table({"cluster": assigned + 1,
                               "distance": nearest}, table.samples, "sample"), "build_objective": build,
                               "objective": float(nearest.sum()), "mean_dissimilarity": float(nearest.mean()), "swaps": swaps,
                               **silhouette_fields(D, assigned + 1, table.samples)},
                  warnings=table.warnings, headline=("medoids", "objective", "mean_silhouette"))


def adjacent_linkage(distances, method):
    D = distances.copy()
    n = len(D)
    active = list(range(n))
    ids = np.arange(n)
    size = np.ones(n, dtype=int)
    linkage = []
    while len(active) > 1:
        index = int(np.argmin(D[active[:-1], active[1:]]))
        left, right = active[index:index+2]
        height = D[left, right]
        a, b = size[left], size[right]
        linkage.append((ids[left], ids[right], height, a+b))
        dl, dr = D[left], D[right]
        if method == "single":
            merged = np.minimum(dl, dr)
        elif method == "complete":
            merged = np.maximum(dl, dr)
        elif method == "average":
            merged = (a * dl + b * dr) / (a + b)
        else:
            merged = np.sqrt(np.maximum(((size+a)*dl**2 + (size+b)*dr**2 - size*height**2)/(size+a+b), 0))
        D[left] = D[:, left] = merged
        D[left, left] = 0
        size[left], ids[left] = a + b, n + len(linkage) - 1
        active.pop(index+1)
    return np.array(linkage)


@operation(domain="ordination", summary="Construct an unrooted neighbor-joining tree from a labelled dissimilarity matrix",
           keywords=("neighbor joining", "neighbour joining", "phylogeny", "Saitou Nei", "NJ", "distance tree"),
           conventions=("Saitou-Nei Q; canonical tip-label order resolves ties; the output is unrooted",
                        "a negative limb is transferred to its sister up to their available total distance"),
           plot="phylogenetics:tree")
def neighbor_joining(x: Distance) -> Tree:
    """Join neighbors using Saitou and Nei's minimum Q criterion.

    Return an unrooted Tree with nonnegative branches. Kuhner-Felsenstein correction transfers
    a negative limb to its sister. A negative terminal inter-cluster distance is set to zero
    and reported. Tied joins are deterministic in sorted tip-label order.

    >>> import palaeokit as pk
    >>> d = pk.as_distance([[0, 3, 4], [3, 0, 5], [4, 5, 0]], samples=list("ABC"))
    >>> pk.neighbor_joining(d).edges
    ((3, 0, 1.0), (3, 1, 2.0), (3, 2, 3.0))
    """
    table = as_container(x, (Distance,), "neighbor_joining", "Supply pairwise dissimilarities")
    n = len(table)
    square_guard(n, 5, "Neighbor-joining distance and Q matrices")
    order = np.argsort(table.samples)
    tips = tuple(table.samples[i] for i in order)
    D = table.values[np.ix_(order, order)]
    labels = list(range(n))
    edges, adjustments = [], []
    new = n
    while len(labels) > 2:
        m = len(labels)
        totals = D.sum(axis=0)
        Q = (m - 2)*D - totals[:, None] - totals
        upper = np.triu_indices(m, 1)
        first = int(np.argmin(Q[upper]))
        i, j = upper[0][first], upper[1][first]
        if m == 3:
            other = 3-i-j
            if D[i,other]+D[j,other] < D[i,j]:
                # Transfer the terminal negative limb to its sister before the last join.
                j = other
        dij = D[i, j]
        left = (dij + (totals[i]-totals[j])/(m-2))/2
        right = dij - left
        if left < 0 or right < 0:
            adjustments.append((labels[i], labels[j], float(left), float(right)))
            left = np.clip(left, 0, max(dij, 0))
            right = max(dij-left, 0)
        edges.extend([(new, labels[i], left), (new, labels[j], right)])
        others = [k for k in range(m) if k not in (i, j)]
        decreased = (D[i, others] + D[j, others] - dij)/2
        D = np.block([[D[np.ix_(others, others)], decreased[:, None]],
                      [decreased[None, :], np.zeros((1,1))]])
        labels = [labels[k] for k in others] + [new]
        new += 1
    end = D[0,1]
    if end < 0:
        adjustments.append((labels[0], labels[1], float(end), None))
    edges.append((labels[0], labels[1], max(end, 0)))
    diagnostics = [{"code": "negative_limbs_clamped", "message": "Negative NJ lengths required correction",
                    "details": {"adjustments": adjustments}}] if adjustments else []
    return Tree(tips, edges, rooted=False, warnings=table.warnings, diagnostics=diagnostics)
