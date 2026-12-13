"""Ranking, scaling and correlation after Hay (1972), Agterberg & Nel (1982),
Agterberg & Gradstein (1999), GSC Open File 922 pp. 6–20, Hammer PAST 5.4
pp. 287–288, and Shaw (1964), Time in Stratigraphy.
"""

from typing import Literal

import numpy as np
from scipy.special import ndtri

from ._associations import _cycles
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._registry import operation
from ._result import Result, Table
from ._sections import Sections, _events, require_sections
from ._specialist_data import _number


def event_data(x):
    require_sections(x)
    if x.layout == "occurrences":
        x = _events(x)
    labels = [f"{tag} {taxon}" for taxon in x.taxa for tag in ("FAD", "LAD")]
    return x, labels, np.asarray(x.values, dtype=float)


def _hay(score, support, threshold, tolerance, labels):
    p = len(labels)
    margin = score - score.T
    active = support >= threshold
    degree = (support > 0).sum(axis=1)
    if np.any(degree == 0):
        raise PalaeoError("disconnected_events", "Every retained event needs a qualifying pair")
    winning = ((margin > 0) + 0.5 * (margin == 0)) * (support > 0)
    numbers = (p - 1) * winning.sum(axis=1) / degree
    presorted = sorted(range(p), key=lambda i: (-numbers[i], labels[i]))
    graph = {i: set(np.flatnonzero(active[i] & (margin[i] > tolerance)).tolist()) for i in presorted}
    removals = []
    components = _cycles(graph)
    while components:
        guard_work((len(removals) + 1) * p * p, "work_units", "Hay cycle resolution")
        for cycle in components:
            group = set(cycle)
            i, j = min(
                ((a, b) for a in cycle for b in graph[a] & group),
                key=lambda edge: (margin[edge], margin[edge] / support[edge], labels[edge[0]], labels[edge[1]]),
            )
            graph[i].remove(j)
            removals.append((labels[i], labels[j], float(margin[i, j])))
        components = _cycles(graph)
    # Hay's simultaneous row/column interchanges, represented by one
    # permutation. At a fixed position each swap walks to a predecessor
    # in an acyclic graph, so that at most p-1 interchanges are needed.
    order, swaps = presorted.copy(), []
    parents = {j: {i for i in graph if j in graph[i]} for j in graph}
    for i in range(p - 1):
        while True:
            j = next((k for k in range(i + 1, p) if order[k] in parents[order[i]]), None)
            if j is None:
                break
            swaps.append((labels[order[i]], labels[order[j]]))
            order[i], order[j] = order[j], order[i]
    earlier, later = {}, {}
    for i in order:
        earlier[i] = parents[i] | set().union(*(earlier[j] for j in parents[i]))
    for i in reversed(order):
        later[i] = graph[i] | set().union(*(later[j] for j in graph[i]))
    table = Table(
        {
            "presort": numbers[order],
            "earliest": [len(earlier[i]) + 1 for i in order],
            "latest": [p - len(later[i]) for i in order],
        },
        [labels[i] for i in order],
        "event",
    )
    return order, table, removals, swaps


def _scale(score, support, threshold, order, cutoff):
    valid = support >= threshold
    probability = np.divide(score, support, out=np.full_like(score, 0.5), where=valid)
    raw = ndtri(probability)
    z = np.clip(raw, -cutoff, cutoff)
    # Inverse delta-method variance of the probit. Censored distances
    # provide ordering but do not enter a local indirect estimate.
    included = valid & (np.abs(raw) < cutoff)
    weights = np.divide(
        support * np.exp(-z * z), 2 * np.pi * probability * (1 - probability), out=np.zeros_like(score), where=included
    )
    p = len(order)
    distances = np.zeros_like(score)
    se = np.full_like(score, np.nan)
    fallback = np.zeros_like(valid)
    # A weighted graph fit also provides distances when events have no
    # common neighbour but a longer chain of comparisons connects them.
    links = np.where(included, weights, valid * support * np.exp(-(cutoff**2)))
    laplacian = np.diag(links.sum(axis=1)) - links
    try:
        coord = np.r_[0.0, np.linalg.solve(laplacian[1:, 1:], -(links * z).sum(axis=1)[1:])]
    except np.linalg.LinAlgError as exc:
        raise PalaeoError("disconnected_events", "The scaling graph must connect all retained events") from exc
    if np.linalg.matrix_rank(laplacian) != p - 1:
        raise PalaeoError("disconnected_events", "The scaling graph must connect all retained events")
    for i in range(p):
        for j in range(i):
            total = weights[i] + weights[j]
            indirect = np.divide(weights[i] * weights[j], total, out=np.zeros(p), where=total > 0)
            precision = weights[i, j] + indirect.sum()
            if precision:
                d = (weights[i, j] * z[i, j] + indirect @ (z[i] - z[j])) / precision
                se[i, j] = se[j, i] = 1 / np.sqrt(precision)
            else:
                fallback[i, j] = fallback[j, i] = True
                d = z[i, j] if valid[i, j] else coord[j] - coord[i]
            distances[i, j], distances[j, i] = d, -d
    ranked = list(order)
    # Reorder inverted neighbours. Adjacent swaps remove one inversion
    # without changing any other relative order, even in a cyclic tournament.
    for _ in range(p):
        for k in range(p - 1):
            i, j = ranked[k : k + 2]
            if distances[i, j] < -1e-12:
                ranked[k : k + 2] = [j, i]
    intervals = [max(0.0, float(distances[i, j])) for i, j in zip(ranked, ranked[1:])]
    errors = [float(se[i, j]) if np.isfinite(se[i, j]) else None for i, j in zip(ranked, ranked[1:])]
    imputed = [bool(fallback[i, j]) for i, j in zip(ranked, ranked[1:])]
    return ranked, intervals, errors, imputed, np.where(valid, z, np.nan), distances


@operation(
    domain="stratigraphy",
    summary="Rank and scale stratigraphic events by presorting and modified Hay ranking",
    keywords=("RASC", "modified Hay ranking", "inter-event normal distances", "rank and scale stratigraphic events"),
    conventions=(
        "one half vote for coeval events",
        "weakest majority cycle removal",
        "probit distances with inverse-variance indirect estimates",
    ),
    variants=("events",),
)
def rasc(
    x: Sections,
    *,
    events: Literal["both", "fad", "lad"] = "both",
    well_threshold: int = 1,
    pair_threshold: int = 1,
    scaling_threshold: int = 1,
    tolerance: float = 0.0,
    cutoff: float = 1.645,
):
    """Rank and scale appearances across wells from low to high.

    Supply occurrences or paired events. Thresholds count wells, tolerance
    is a vote margin. Scaling pools direct and third-event probit contrasts.
    Inspect rank intervals, censored distances and reordering before CASC.

    >>> import palaeokit as pk
    >>> x = pk.sections([[0,2,1,3]], ["w"], ["a","b"], layout="events", direction="bottom_up")
    >>> pk.rasc(x, events="fad").order
    ('FAD a', 'FAD b')
    """
    option(events, ("both", "fad", "lad"), "events")
    if any(type(t) is not int or t < 1 for t in (well_threshold, pair_threshold, scaling_threshold)):
        raise PalaeoError("invalid_threshold", "Well counts must be positive integers")
    tolerance, cutoff = _number(tolerance, "tolerance"), _number(cutoff, "cutoff")
    if tolerance < 0 or cutoff <= 0:
        raise PalaeoError("invalid_threshold", "Use nonnegative tolerance and positive probit cutoff")
    data, labels, matrix = event_data(x)
    selected = [
        i
        for i, n in enumerate(np.isfinite(matrix).sum(axis=0))
        if n >= well_threshold and events in ("both", ("fad", "lad")[i % 2])
    ]
    names = [labels[i] for i in selected]
    p = len(names)
    if p < 2:
        raise PalaeoError("insufficient_events", "At least two events must pass the well threshold")
    guard_bytes(640 * p * p + 48 * p * len(matrix), "ranking and scaling")
    guard_work(p * p * (p + len(matrix)), "work_units", "pairwise normal distances")
    z = matrix[:, selected]
    score = np.zeros((p, p))
    for row in z:
        score += (row[:, None] < row) + 0.5 * (row[:, None] == row)
    np.fill_diagonal(score, 0)
    support = score + score.T
    ranked, ranks, cuts, swaps = _hay(score, support, pair_threshold, tolerance, names)
    scaled, intervals, se, fallback, direct, pooled = _scale(score, support, scaling_threshold, ranked, cutoff)
    order = [names[i] for i in scaled]
    scale = np.cumsum([0.0, *intervals])
    table = Table(
        {
            "position": scale,
            "interval": [0.0, *intervals],
            "se": [None, *se],
            "fallback": [False, *fallback],
            "wells": np.isfinite(z[:, scaled]).sum(axis=0),
        },
        order,
        "event",
    )

    def square(a):
        return Table({label: a[:, j] for j, label in enumerate(names)}, names, "event")

    notes = []
    if any(fallback):
        notes.append(Diagnostic("limited_scaling", "Some intervals lack an uncensored direct or indirect estimate"))
    return Result(
        "rasc",
        dict(
            order=order,
            scale=scale,
            scaling=table,
            ranking=ranks,
            removed=cuts,
            permutations=swaps,
            reordered=ranked != scaled,
            scores=square(score),
            support=square(support),
            direct=square(direct),
            distances=square(pooled),
            heights=Table(dict(zip(data.sections, z[:, scaled])), order, "event"),
        ),
        diagnostics=notes,
        headline=("scaling",),
    )


def _line(a, b, method):
    if len(a) < 2 or not np.ptp(a) or not np.ptp(b):
        raise PalaeoError("undefined_correlation", "Need two or more nonconstant shared event coordinates")
    x, y = a - a.mean(), b - b.mean()
    if x @ y <= 0:
        raise PalaeoError("nonmonotone_line", "The line of correlation must ascend with stratigraphic height")
    slope = (x @ y) / (x @ x) if method == "linear" else np.linalg.norm(y) / np.linalg.norm(x)
    return b.mean() - slope * a.mean(), slope, (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))


@operation(
    domain="stratigraphy",
    summary="Correlate wells against RASC using linear or reduced major axis lines",
    keywords=("CASC", "fit well correlation lines", "correlate wells against RASC"),
    conventions=("regress local height on composite position", "positive slopes"),
    variants=("method",),
)
def casc(fit: Result, *, method: Literal["linear", "rma"] = "linear"):
    """Fit deterministic well correlations to a RASC composite scale.

    Return line coefficients, predicted event levels and observed residuals.
    Wells without a positive estimable relation are explicitly flagged.

    >>> import palaeokit as pk
    >>> x = pk.sections([[1,2]], ["w"], ["a"], layout="events", direction="bottom_up")
    >>> pk.casc(pk.rasc(x)).lines["r"].round(6).tolist()
    [1.0]
    """
    option(method, ("linear", "rma"), "method")
    if not isinstance(fit, Result) or fit.operation != "rasc":
        raise PalaeoError("invalid_ranking", "Pass the result of rasc()")
    predicted, residuals, lines = {}, {}, []
    for s, y in fit.heights.columns.items():
        mask = np.isfinite(y)
        try:
            a, b, r = _line(fit.scale[mask], y[mask], method)
        except PalaeoError as error:
            lines.append((None, None, None, int(mask.sum()), error.code))
            continue
        predicted[s] = a + b * fit.scale
        residuals[s] = y - predicted[s]
        lines.append((a, b, r, int(mask.sum()), "ok"))
    if not predicted:
        raise PalaeoError("no_correlations", "No well has a positive estimable correlation")
    rows = Table(dict(zip(("intercept", "slope", "r", "n", "status"), zip(*lines))), fit.heights.names, "section")
    return Result(
        "casc",
        dict(
            lines=rows,
            predicted=Table(predicted, fit.order, "event"),
            residuals=Table(residuals, fit.order, "event"),
            method=method,
        ),
        headline=("lines",),
    )


def _project(points, x, y):
    left = np.clip(np.searchsorted(x, points) - 1, 0, len(x) - 2)
    return y[left] + (points - x[left]) * (y[left + 1] - y[left]) / (x[left + 1] - x[left])


@operation(
    domain="stratigraphy",
    summary="Graphic correlation of two sections by a Shaw line of correlation",
    keywords=("Shaw line of correlation", "graphic correlation of two sections", "LOC tie points"),
    conventions=("project onto reference height", "linear end extrapolation", "range extension only"),
    variants=("method",),
)
def graphic_correlation(
    x: Sections,
    reference: str,
    section: str,
    *,
    method: Literal["anchors", "linear", "rma"] = "anchors",
    anchors: object = None,
):
    """Project one section onto another by a strictly increasing line of correlation.

    Choose geological anchors (pairs of reference, local heights) for a
    piecewise linear LOC. Automatic straight lines need positive covariation.
    The composite extends ranges using the inverse projection.

    >>> import palaeokit as pk
    >>> x = pk.sections([[0,1],[1,3]], ["a","b"], ["X"], direction="top_down", layout="events")
    >>> pk.graphic_correlation(x, "a", "b", anchors=[[0,1],[1,3]]).composite
    (0.0, 1.0)
    """
    option(method, ("anchors", "linear", "rma"), "method")
    data, names, z = event_data(x)
    if section == reference or section not in data.sections or reference not in data.sections:
        raise PalaeoError("invalid_section", "Specify two distinct section IDs")
    a, b = z[data.sections.index(reference)], z[data.sections.index(section)]
    observed = np.isfinite(a) & np.isfinite(b)
    if method == "anchors":
        try:
            loc = np.asarray(anchors, float)
        except (ValueError, TypeError) as exc:
            raise PalaeoError("invalid_anchors", "Supply pairs of heights") from exc
        if (
            loc.ndim != 2
            or loc.shape[1] != 2
            or len(loc) < 2
            or not np.isfinite(loc).all()
            or np.any(np.diff(loc, axis=0) <= 0)
        ):
            raise PalaeoError("invalid_anchors", "Supply strictly increasing reference and local heights")
        ref, local = loc.T
    else:
        if anchors is not None:
            raise PalaeoError("unexpected_anchors", "Use method='anchors' for geological ties")
        intercept, slope, _ = _line(a[observed], b[observed], method)
        ref = np.array([min(a[observed]), max(a[observed])])
        local = intercept + slope * ref
    mapped = _project(b, local, ref)
    joint = np.where(np.arange(len(a)) % 2, np.fmax(a, mapped), np.fmin(a, mapped))
    events = Table(
        {
            "reference": a,
            "section": b,
            "predicted": _project(a, ref, local),
            "projected": mapped,
            "residual": b - _project(a, ref, local),
            "extrapolated": (b < local[0]) | (b > local[-1]),
        },
        names,
        "event",
    )
    return Result(
        "graphic_correlation",
        dict(
            events=events,
            reference=reference,
            section=section,
            line=Table({"reference": ref, "section": local}),
            n_shared=int(observed.sum()),
            composite=[float(v) if np.isfinite(v) else None for v in joint],
        ),
        headline=("n_shared", "line"),
    )
