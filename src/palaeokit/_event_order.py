"""Composite events from Kemple, Sadler & Strauss (1989), Sadler (2010)
CONOP course notes p. 26, Hammer PAST 5.4 p. 289, and Alroy (1994),
Paleobiology 20:191–207. The Alroy parsimony criterion is also solved by
an independent subset recursion on small problems.
"""

import math
from typing import Literal

import numpy as np
from scipy.stats import rankdata

from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._ranking import event_data
from ._registry import operation, used_seed
from ._result import Result, Table
from ._sections import Sections
from ._specialist_data import _number


def _relations(x):
    data, labels, z = event_data(x)
    w, n = z.shape
    guard_bytes(128 * w * n + 80 * n * n, "appearance relations")
    guard_work(w * n * n, "work_units", "appearance relations")
    if not np.array_equal(np.isfinite(z[:, ::2]), np.isfinite(z[:, 1::2])):
        raise PalaeoError("incomplete_range", "Each local range needs both endpoints")
    if not np.isfinite(z).any(axis=0).all():
        raise PalaeoError("absent_taxon", "Every taxon needs an observed range")
    # A first precedes any last observed at or above it, in any section.
    precedes = np.zeros((n // 2, n // 2), bool)
    for row in z:
        precedes |= row[::2, None] <= row[None, 1::2]
    return data, labels, z, precedes


def _ranges(taxa, order):
    rank = np.argsort(order) + 1
    return Table({"first": rank[::2], "last": rank[1::2]}, taxa, "taxon")


def _units(z, penalty):
    if penalty == "interval":
        return z
    return rankdata(z, axis=1, method="average" if penalty == "event" else "dense", nan_policy="omit")


def _losses(z, penalty):
    """Cost for every event, well and target level. Only outward moves are legal."""
    units = _units(z, penalty)
    targets = np.sort(units, axis=1)
    change = targets[None, :, :] - units.T[:, :, None]
    change[::2] *= -1
    return np.where(np.isnan(units.T[:, :, None]), 0.0, np.where(change >= 0, change, np.inf))


def _place(loss, order, z=None):
    # D[i,w,h] = cost of placing event i at h after any prefix ending
    # at or below h in well w. A first can move down or a last up to
    # reconcile incompatible local ranges. Both may move on one path.
    current = loss[order[0]].copy()
    trace = [current.copy()] if z is not None else None
    for event in order[1:]:
        np.minimum.accumulate(current, axis=1, out=current)
        current += loss[event]
        if trace is not None:
            trace.append(current.copy())
    if trace is None:
        return float(current.min(axis=1).sum())
    heights, indices = np.sort(z, axis=1), np.empty(z.shape, int)
    for w in range(len(z)):
        end = len(order)
        for i in range(len(order) - 1, -1, -1):
            idx = int(trace[i][w, :end].argmin())
            indices[w, i] = idx
            end = idx + 1
    placed = np.take_along_axis(heights, indices, axis=1)
    cost = loss[order, np.arange(len(z))[:, None], indices]
    missing = ~np.isfinite(z[:, order])
    placed[missing] = np.nan
    cost[missing] = np.nan
    return placed, cost


def _anneal(z, precedes, temperatures, trials, rng):
    n = z.shape[0]
    # A random linear extension starts with a shuffled FAD order and
    # inserts each LAD in its allowed suffix.
    initial = list(2 * rng.permutation(n // 2))
    for j in rng.permutation(n // 2):
        last = max(i for i, a in enumerate(initial) if a % 2 == 0 and precedes[a // 2, j])
        initial.insert(int(rng.integers(last + 1, len(initial) + 1)), 2 * j + 1)
    current = np.array(initial, dtype=int)

    def cost(order):
        return _place(z, order)

    score = optimum = cost(current)
    if not np.isfinite(score):
        raise PalaeoError("invalid_value", "Rescale large event heights")
    history = []
    best = current.copy()
    accepted = attempted = 0
    for temperature in temperatures:
        ok = proposed = 0
        for _ in range(trials):
            # Uniformly choose one event and a different admissible gap.
            # The gap set of the remainder is identical for the reverse move.
            i = int(rng.integers(n))
            key = current[i]
            rest = np.delete(current, i)
            if key % 2:
                mask = (rest % 2 == 0) & precedes[rest // 2, key // 2]
                low, high = int(np.flatnonzero(mask)[-1]) + 1, n - 1
            else:
                mask = (rest % 2 == 1) & precedes[key // 2, rest // 2]
                low, high = 0, int(np.flatnonzero(mask)[0])
            if high == low:
                continue
            dest = int(rng.integers(low, high))
            candidate = np.insert(rest, dest + (dest >= i), key)
            value = cost(candidate)
            proposed += 1
            if value <= score or rng.random() < math.exp((score - value) / temperature):
                current, score = candidate, value
                ok += 1
                if score < optimum:
                    best, optimum = current.copy(), score
        accepted += ok
        attempted += proposed
        history.append((temperature, score, optimum, proposed, ok))
    return best, optimum, history, accepted, attempted


@operation(
    domain="stratigraphy",
    summary="Anneal a composite sequence to minimise local fossil range extensions",
    keywords=("CONOP", "optimize range extensions", "anneal a composite sequence", "simulated annealing",
              "constrained optimization", "biostratigraphy"),
    conventions=(
        "preserve all observed FAD before LAD pairs",
        "expand ranges only",
        "geometric cooling",
        "event distance uses tied midranks",
    ),
    variants=("penalty",),
    plot="stratigraphy:association_chart",
)
def conop(
    x: Sections,
    *,
    penalty: Literal["level", "event", "interval"] = "level",
    temperature: float = 5.0,
    cooling: float = 0.9,
    steps: int = 50,
    trials: int = 50,
    seed: int | None = None,
):
    """Optimise a composite event order by constrained simulated annealing.

    Local range ends may only move outwards. Use level for occupied horizon
    counts, event for event ranks, interval for physical height. Examine the
    history and repeat seeds. A best-found order has no optimality guarantee.

    >>> import palaeokit as pk
    >>> x = pk.sections([[0,2]], ["w"], ["a"], direction="bottom_up", layout="events")
    >>> pk.conop(x, steps=2, trials=5, seed=7).best_penalty
    0.0
    """
    option(penalty, ("level", "event", "interval"), "penalty")
    if any(type(i) is not int or i < 1 for i in (steps, trials)):
        raise PalaeoError("invalid_schedule", "Steps and trials must be positive integers")
    temperature, cooling = _number(temperature, "temperature"), _number(cooling, "cooling")
    if not 0 < cooling < 1 or temperature <= 0:
        raise PalaeoError("invalid_schedule", "Use positive temperature and cooling between zero and one")
    guard_work(steps * trials, "annealing_trials", "temperature schedule")
    data, labels, z, precedes = _relations(x)
    guard_work(steps * trials * z.size * z.shape[1], "work_units", "range placements")
    guard_bytes(steps * 512 + z.size * (160 + 40 * z.shape[1]), "CONOP history and placements")
    temperatures = temperature * np.power(cooling, np.arange(steps))
    if temperatures[-1] < np.finfo(float).tiny:
        raise PalaeoError("invalid_schedule", "Final temperature underflows")
    rng = np.random.Generator(np.random.PCG64(used_seed(seed)))
    loss = _losses(z, penalty)
    order, value, trace, accepted, attempted = _anneal(loss, precedes, temperatures, trials, rng)
    history = Table(
        dict(zip(("temperature", "current", "best", "proposed", "accepted"), zip(*trace))), index_name="cooling_step"
    )
    names = [labels[i] for i in order]

    def table(a):
        return Table(dict(zip(data.sections, a)), names, "event")

    placed, delta = _place(loss, order, z)
    return Result(
        "conop",
        dict(
            best_penalty=value,
            current_penalty=trace[-1][1],
            penalty=penalty,
            order=names,
            ranges=_ranges(data.taxa, order),
            placements=table(placed),
            extensions=table(delta),
            observed=table(z[:, order]),
            history=history,
            acceptance_rate=accepted / attempted if attempted else None,
            moves=accepted,
            proposed=attempted,
            trials=steps * trials,
            truncated=False,
            exact=False,
        ),
        diagnostics=[Diagnostic("heuristic_search", "Finite annealing schedule. Optimality unproved.")],
        headline=("best_penalty", "current_penalty", "moves"),
    )


def _subset_order(precedes):
    """At prefix S, a last can close iff all its required firsts are in S.

    Every still-open column must see the next first, costing one incidence.
    The recurrence therefore minimises the sum of earliest closure ranks.
    """
    p = len(precedes)
    size = 1 << p
    guard_bytes(160 * size, "appearance order subsets")
    guard_work(p * size, "search_nodes", "appearance order subsets")
    needed = [sum(1 << int(i) for i in np.flatnonzero(row)) for row in precedes.T]
    score = [0] * size
    count = [1] * size
    choice = [0] * size
    for mask in range(size - 2, -1, -1):
        increment = sum(bool(required & ~mask) for required in needed)
        minimum, ways = p * p + 1, 0
        for i in range(p):
            bit = 1 << i
            if not (mask & bit):
                total = score[mask | bit] + increment
                if total < minimum:
                    minimum, ways, choice[mask] = total, 0, i
                if total == minimum:
                    ways += count[mask | bit]
        score[mask], count[mask] = minimum, ways
    mask, order = 0, []
    while mask < size - 1:
        order.append(choice[mask])
        mask |= 1 << choice[mask]
    return order, count[0]


def _alternating(precedes, iterations):
    # For fixed firsts close each last immediately. For these last ranks
    # push each first as late as all its observed relationships permit.
    p = len(precedes)
    order = np.argsort(-precedes.sum(axis=1), kind="stable")
    for i in range(iterations):
        close = np.max(np.where(precedes, np.argsort(order)[:, None], -1), axis=0)
        last = np.lexsort((precedes.sum(axis=0), close))
        first = np.min(np.where(precedes, np.argsort(last), p), axis=1)
        candidate = order[np.argsort(first[order], kind="stable")]
        if np.array_equal(candidate, order):
            return order.tolist(), i + 1, True
        order = candidate
    return order.tolist(), iterations, False


@operation(
    domain="stratigraphy",
    summary="Appearance event ordination of taxonomic lists and ordered fossil samples",
    keywords=("Alroy AEO", "appearance event ordination", "first last appearances"),
    conventions=(
        "Alroy FAE before LAE parsimony",
        "close each last at earliest feasible rank",
        "exact subset search through 16 taxa, alternating endpoint ranks above",
    ),
)
def appearance_event_ordination(x: Sections, *, max_iterations: int = 200):
    """Order first and last appearances minimising unobserved implied relationships.

    A list without stratigraphic context is a one-horizon section. Reports
    required relationships, additional statements and endpoint ranks.
    Inspect exact and converged before interpreting ordering uncertainty.

    >>> import palaeokit as pk
    >>> s = pk.sections([[1,0],[0,1]], ["w","w"], ["a","b"], direction="bottom_up")
    >>> pk.appearance_event_ordination(s).extra
    0
    """
    if type(max_iterations) is not int or max_iterations <= 0:
        raise PalaeoError("invalid_option", "max_iterations must be positive")
    data, labels, _, precedes = _relations(x)
    p = len(data.taxa)
    guard_work(max_iterations * p * p, "work_units", "alternating appearance scores")
    sequence, iterations, converged = _alternating(precedes, max_iterations)
    exact = p <= 16
    count = None
    if exact:
        sequence, count = _subset_order(precedes)
    close = np.max(np.where(precedes, np.argsort(sequence)[:, None], -1), axis=0)
    order = []
    for i, t in enumerate(sequence):
        order.append(2 * t)
        order.extend(2 * j + 1 for j in np.flatnonzero(close == i).tolist())
    ranking = _ranges(data.taxa, order)
    implied = ranking["first"][:, None] < ranking["last"]
    extra = implied & ~precedes
    notes = []
    if not exact:
        notes.append(Diagnostic("local_solution", "Alternating appearance ranks have no optimality guarantee"))
    return Result(
        "appearance_event_ordination",
        dict(
            order=[labels[j] for j in order],
            ranges=ranking,
            required=precedes,
            added=extra,
            extra=int(extra.sum()),
            exact=exact,
            optimal_first_orders=count,
            iterations=iterations,
            converged=converged,
            truncated=not converged and not exact,
        ),
        diagnostics=notes,
        headline=("extra", "exact"),
    )
