"""Sequence slotting from Gordon, Clark & Thompson (combined path length,
eqs. 2–7), Clark (1985) and Hammer, PAST 5.4 p. 292. Standardised discordance
after Thompson & Clark (1989), also Hounslow et al. (2015), supplement.
"""

from typing import Literal

import numpy as np
from scipy.spatial.distance import cdist

from ._data import Container, Measurements, as_container, vector
from ._errors import PalaeoError, guard_bytes, guard_work, option
from ._registry import operation
from ._result import Result, Table


# (name, required indices) in the order of the 12 PAST codes.
RULES = {
    "near_neighbors": "ab",
    "adjacent": "ab",
    "a_before_b": "ab",
    "a_after_b": "ab",
    "a_b_a": "ab",
    "b_a_b": "ab",
    "start_a": "",
    "start_b": "",
    "end_a": "",
    "end_b": "",
    "no_b_between_a": "a",
    "no_a_between_b": "b",
}


def _parse(constraints, m, n):
    if constraints is None:
        return []
    if not isinstance(constraints, (list, tuple)):
        raise PalaeoError("invalid_constraint", "Supply a list of named constraint records")
    specs = []
    for row in constraints:
        name = row.get("type") if isinstance(row, dict) else None
        if not isinstance(name, str) or name not in RULES or set(row) != {"type", *RULES[name]}:
            raise PalaeoError("invalid_constraint", "Use a named constraint and its one-based indices", rules=RULES)
        a, b = row.get("a"), row.get("b")
        for key, length in (("a", m), ("b", n)):
            if key in row:
                i = row[key]
                if type(i) is not int or i < 1 or i > length:
                    raise PalaeoError("invalid_constraint", f"Use a one-based index for {key}")
        if (name in ("a_b_a", "no_b_between_a") and a == m) or (name in ("b_a_b", "no_a_between_b") and b == n):
            raise PalaeoError("invalid_constraint", "The constrained successor must exist")
        if name == "a_b_a":
            specs.extend([("adjacent", a, b), ("adjacent", a + 1, b)])
        elif name == "b_a_b":
            specs.extend([("adjacent", a, b), ("adjacent", a, b + 1)])
        else:
            specs.append((name, a, b))
    return specs


def _allowed(specs, i, j, prev, last, k, end):
    # States record the last two sequence identities. For an open
    # neighbourhood constraint the first member must still be in that window.
    ok = np.ones(len(i), dtype=bool)
    for name, s, t in specs:
        if name in ("adjacent", "near_neighbors"):
            pending_a = (i >= s) & (j < t)
            pending_b = (j >= t) & (i < s)
            recent_a = (last == 0) & (i == s)
            recent_b = (last == 1) & (j == t)
            if name == "near_neighbors" and k > 1:
                recent_a |= (prev == 0) & (i - (last == 0) == s)
                recent_b |= (prev == 1) & (j - (last == 1) == t)
            ok &= (~pending_a | recent_a) & (~pending_b | recent_b)
        elif name == "a_before_b":
            ok &= (i >= s) | (j < t)
        elif name == "a_after_b":
            ok &= (j >= t) | (i < s)
        elif name == "no_b_between_a" and last == 1:
            ok &= i != s
        elif name == "no_a_between_b" and last == 0:
            ok &= j != t
        elif (k == 1 and name.startswith("start_")) or (k == end and name.startswith("end_")):
            ok &= last == int(name.endswith("_b"))
    return ok


def _matrix(x):
    if isinstance(x, Container):
        return as_container(x, (Measurements,), "sequence_slotting").values
    try:
        data = np.asarray(x)
    except ValueError as exc:
        raise PalaeoError("invalid_matrix", "Supply a rectangular numeric sequence") from exc
    if data.ndim == 1:
        return vector(x)[:, None]
    return as_container(x, (Measurements,), "sequence_slotting").values


def _adjacent(seq, method):
    if method == "euclidean":
        return np.linalg.norm(np.diff(seq, axis=0), axis=1)
    return np.abs(np.diff(seq, axis=0)).sum(axis=1)


def _dynamic(a, b, specs, metric):
    m, n = len(a), len(b)
    lengths = _adjacent(a, metric), _adjacent(b, metric)
    cross = cdist(a, b, metric=metric)
    if not all(np.isfinite(item).all() for item in (*lengths, cross)):
        raise PalaeoError("invalid_distance", "Rescale to avoid distance overflow")
    # State 2*previous + last, where A=0 and B=1. Diagonal traversal
    # updates all prefixes of the same combined length in parallel.
    cost = np.full((m + 1, n + 1, 4), np.inf)
    back = np.full(cost.shape, -1, np.int8)
    tied = np.zeros(cost.shape, bool)
    eps = 16 * np.finfo(float).eps
    for k in range(1, m + n + 1):
        for state in range(4):
            prev, last = divmod(state, 2)
            if k == 1 and last != prev:
                continue
            need_a = int(last == 0) + int(k > 1 and prev == 0)
            need_b = min(2, k) - need_a
            i = np.arange(max(need_a, k - n), min(m, k - need_b) + 1)
            if specs:
                i = i[_allowed(specs, i, k - i, prev, last, k, m + n)]
            j = k - i
            if k == 1:
                cost[i, j, state] = 0
                continue
            u, v = i - (last == 0), j - (last == 1)
            left, right = cost[u, v, prev], cost[u, v, prev + 2]
            p = np.where(left <= right, prev, prev + 2)
            if prev == last:
                length = lengths[last][(i if last == 0 else j) - 2]
            else:
                length = cross[i - 1, j - 1]
            cost[i, j, state] = np.minimum(left, right) + length
            back[i, j, state] = p
            tied[i, j, state] = tied[u, v, p] | np.isclose(left, right, rtol=eps, atol=0)
    state = int(cost[m, n].argmin())
    best = cost[m, n, state]
    if not np.isfinite(best):
        raise PalaeoError("infeasible_constraints", "No interleaving satisfies all constraints")
    if tied[m, n, state] or np.isclose(cost[m, n], best, rtol=eps, atol=0).sum() > 1:
        raise PalaeoError(
            "ambiguous_slotting",
            "Multiple minimum paths tie",
            hint="Add independently justified endpoint or horizon constraints.",
        )
    i, j = m, n
    path = []
    while i + j:
        last = state % 2
        path.append(("AB"[last], j if last else i))
        state = back[i, j, state]
        i, j = i - (last == 0), j - (last == 1)
    return path[::-1], float(best), tuple(float(y.sum()) for y in lengths)


@operation(
    domain="stratigraphy",
    summary="Interleave two sequences by minimum path length under geological constraints",
    keywords=("constrained sequence slotting", "interleave two sequences", "Clark Gordon", "discordance"),
    conventions=(
        "PAST 12 named one-based constraints",
        "near within two positions",
        "unique optimal path",
        "delta = 2 CPL / (APL + BPL) - 1",
    ),
    variants=("metric",),
)
def sequence_slotting(
    a: object, b: object, *, constraints: list | None = None, metric: Literal["euclidean", "cityblock"] = "euclidean"
):
    """Interleave ordered vectors or measurement rows without reversing either sequence.

    Constraints are records with type and any required one-based a and b
    indices. See docs/conventions.md for the 12 names. Inputs must already
    share units and variable order. Infeasible or tied optima are refused.

    >>> import palaeokit as pk
    >>> pk.sequence_slotting([0, 2], [1, 3]).order
    ('A1', 'B1', 'A2', 'B2')
    """
    option(metric, ("euclidean", "cityblock"), "metric")
    x, y = _matrix(a), _matrix(b)
    if isinstance(a, Container) and isinstance(b, Container) and a.columns != b.columns:
        raise PalaeoError("variable_mismatch", "Use identical variable labels and order")
    if not len(x) or not len(y) or x.shape[1] != y.shape[1] or not all(np.isfinite(v).all() for v in (x, y)):
        raise PalaeoError("invalid_sequences", "Use nonempty finite sequences with matching dimensions")
    m, n = len(x), len(y)
    specs = _parse(constraints, m, n)
    guard_bytes(80 * (m + 1) * (n + 1) + 200 * (m + n), "sequence slotting")
    guard_work(m * n * (x.shape[1] + 4 * len(specs) + 1), "work_units", "sequence slotting")
    path, best, (u, v) = _dynamic(x, y, specs, metric)
    if not u + v:
        raise PalaeoError("undefined_delta", "Both individual paths have zero length")
    return Result(
        "sequence_slotting",
        dict(
            order=[f"{s}{i}" for s, i in path],
            cpl=best,
            apl=u,
            bpl=v,
            delta=2 * best / (u + v) - 1,
            metric=metric,
            path=Table(dict(zip(("sequence", "row"), zip(*path))), index_name="position"),
        ),
        headline=("cpl", "delta"),
    )
