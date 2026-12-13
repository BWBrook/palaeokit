"""Guex (1991), Biochronological Correlations, steps 1–9.

See also Monnet (2016), habilitation, fig. 2, Hammer, PAST 5.4 pp. 282–285,
Bron & Kerbosch (1973) for maximal sets and Tarjan (1972) for SCCs.
The tie, conflict and path conventions are specified in docs/conventions.md.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations, product

import numpy as np

from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work
from ._registry import operation
from ._result import Result, Table
from ._sections import Sections, require_sections


def _names(group):
    return tuple(sorted(group))


def _maxima(rows):
    unique = sorted(set(rows), key=lambda c: (-len(c), _names(c)))
    out = []
    for row in unique:
        if row and not any(row < c for c in out):
            out.append(row)
    return out


def _taxon_graph(x, samples):
    through = list(samples)
    counts, seen = Counter(), set()
    for _, indices in x.blocks():
        present = set()
        for i in indices:
            present.update(samples[i])
            through[i] = frozenset(present)
        present.clear()
        for i in reversed(indices):
            present.update(samples[i])
            through[i] &= present
        # A section casts at most one vote per disjoint pair. Remove nested
        # samples locally before counting, retaining order of all maximal beds.
        maxima = set(_maxima(through[i] for i in indices))
        rows = [through[i] for i in indices if through[i] in maxima]
        below = set()
        casts = set()
        for row in rows:
            seen.update(combinations(sorted(row), 2))
            casts.update(product(below - row, row))
            below.update(row)
        counts.update(casts)
    virtual = {(a, b) for a, b in counts if a < b and (b, a) in counts} - seen
    directed = {(a, b): n for (a, b), n in counts.items() if (b, a) not in counts and _names((a, b)) not in seen}
    return through, seen, virtual, directed


def _cliques(vertices, edges):
    """Iterative pivoted Bron–Kerbosch. Count every candidate before anchoring."""
    neighbours = {i: set() for i in vertices}
    for i, j in edges:
        neighbours[i].add(j)
        neighbours[j].add(i)
    stack = [(frozenset(), set(vertices), set())]
    found = []
    visited = 0
    while stack:
        chosen, free, excluded = stack.pop()
        visited += 1
        guard_work(visited, "search_nodes", "clique search")
        if not free:
            if not excluded:
                guard_work(len(found) + 1, "cliques", "maximal cliques")
                found.append(chosen)
            continue
        pivot = min(free | excluded, key=lambda i: (-len(neighbours[i] & free), i))
        for i in sorted(free - neighbours[pivot]):
            stack.append((chosen | {i}, free & neighbours[i], excluded & neighbours[i]))
            free.remove(i)
            excluded.add(i)
    return sorted(found, key=_names)


def _cycles(graph):
    """Tarjan's depth-first low links, retaining nontrivial components only."""
    number, low, active, path, cycles = {}, {}, set(), [], []
    for start in graph:
        if start in number:
            continue
        stack = [(start, iter(sorted(graph[start])))]
        while stack:
            v, outgoing = stack[-1]
            if v not in number:
                number[v] = low[v] = len(number)
                path.append(v)
                active.add(v)
            w = next(outgoing, None)
            if w is not None:
                if w not in number:
                    stack.append((w, iter(sorted(graph[w]))))
                elif w in active:
                    low[v] = min(low[v], number[w])
                continue
            stack.pop()
            if stack:
                parent = stack[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == number[v]:
                component = set()
                while v not in component:
                    member = path.pop()
                    active.remove(member)
                    component.add(member)
                if len(component) > 1:
                    cycles.append(_names(component))
    return sorted(cycles)


def _clique_graph(cliques, directed):
    graph = {i: set() for i in range(len(cliques))}
    strengths, conflicts, evidence = {}, [], []

    def support(a, b):
        return sum(1 + directed[p] for p in product(cliques[a], cliques[b]) if p in directed)

    for a, b in combinations(graph, 2):
        forward, reverse = support(a, b), support(b, a)
        row = (a, b, forward, reverse)
        evidence.append(row)
        if forward and reverse:
            conflicts.append(row)
        if forward != reverse:
            i, j = (a, b) if forward > reverse else (b, a)
            graph[i].add(j)
            winner = max(forward, reverse)
            strengths[i, j] = (Fraction(winner, forward + reverse), winner)
    initial = components = _cycles(graph)
    removed = []
    while components:
        guard_work((1 + len(removed)) * len(graph) ** 2, "work_units", "cycle repair")
        for group in components:
            members = set(group)
            a, b = min(((i, j) for i in group for j in graph[i] & members), key=lambda p: (*strengths[p], p))
            graph[a].remove(b)
            removed.append((a, b, float(strengths[a, b][0])))
        components = _cycles(graph)
    return graph, evidence, conflicts, initial, removed


def _longest(graph, cliques):
    incoming = {v: set() for v in graph}
    for u, neighbours in graph.items():
        for v in neighbours:
            incoming[v].add(u)
    pending = {v: len(parents) for v, parents in incoming.items()}
    ranks, best, count, layers = {}, {}, {}, []
    ready = [v for v in graph if not incoming[v]]
    while ready:
        level, ready = sorted(ready), []
        layers.append(level)
        for v in level:
            ranks[v] = len(layers)
            best[v] = sorted(u for u in incoming[v] if ranks[u] == len(layers) - 1)
            count[v] = sum(count[u] for u in best[v]) or 1
            for w in graph[v]:
                pending[w] -= 1
                if not pending[w]:
                    ready.append(w)
    path = [layers[-1][0]]
    while best[path[-1]]:
        path.append(best[path[-1]][0])
    path.reverse()
    # Bracket each off-path clique between its ancestors and descendants.
    # Bound from above in reverse topological order, then honour earlier
    # merges when selecting the best Jaccard match along the backbone.
    latest, placed = {}, {}
    for layer in reversed(layers):
        for v in layer:
            latest[v] = min((latest[w] - 1 for w in graph[v]), default=len(path) - 1)
    merged = [[] for _ in path]
    for layer in layers:
        for v in layer:
            first = max((placed[u] + 1 for u in incoming[v]), default=0)
            a = cliques[v]

            def match(i, a=a):
                b = cliques[path[i]]
                return len(a & b) / len(a | b)

            slot = max(range(first, latest[v] + 1), key=match)
            merged[slot].append(v)
            placed[v] = slot
    # The predecessor lists encode *all* longest paths without expanding them.
    return merged, path, [best[v] for v in graph], sum(count[v] for v in layers[-1])


def _compact(cliques, layers, virtual, directed):
    rows = [set().union(*(cliques[j] for j in level)) for level in layers]
    lo, hi = {}, {}
    for i, row in enumerate(rows):
        for t in row:
            lo.setdefault(t, i)
            hi[t] = i
    # Residual virtual pairs must meet. A superposition contradicted even
    # by disjoint ranges is reconciled as a virtual co-occurrence.
    repairs = []
    for a, b in sorted(virtual | {(b, a) for (a, b) in directed if hi[b] < lo[a]}):
        if hi[b] < lo[a]:
            a, b = b, a
        if hi[a] < lo[b]:
            mid = (hi[a] + lo[b]) // 2
            hi[a] = lo[b] = mid
            repairs.append((a, b, mid + 1))
    for t in lo:
        for i in range(lo[t], hi[t] + 1):
            rows[i].add(t)
    # Removing a dominated level can make the previous neighbour redundant too.
    keep = []
    for row in rows:
        if keep and row <= keep[-1]:
            continue
        while keep and keep[-1] < row:
            keep.pop()
        keep.append(row)
    return keep, repairs


def _correlate(x, samples, uas):
    lows, highs, status = [], [], np.zeros((len(uas), len(x.sections)), int)
    for s, (_, indices) in enumerate(x.blocks()):
        for i in indices:
            candidates = [j for j, ua in enumerate(uas) if samples[i] and samples[i] <= ua]
            if candidates:
                status[candidates, s] = np.maximum(status[candidates, s], 2 if len(candidates) == 1 else 1)
            lows.append((i, candidates[0] + 1 if candidates else None))
            highs.append((i, candidates[-1] + 1 if candidates else None))
    correlation = Table(
        {
            "section": x.section_ids,
            "height": x.levels,
            "first": [h for _, h in sorted(lows)],
            "last": [h for _, h in sorted(highs)],
        },
        x.horizons,
        "horizon",
    )
    matrix = Table(dict(zip(x.sections, status.T)), index_name="UA")
    return correlation, matrix, (status == 2).sum(axis=1)


@operation(
    domain="stratigraphy",
    summary="Unitary associations for biostratigraphy and inter-section correlation",
    keywords=("Guex BioGraph", "maximal cliques and contradictions", "UA range through reproducibility"),
    conventions=(
        "observed plus virtual pairs",
        "residual horizon anchors",
        "weakest majority fraction",
        "longest path layers",
        "unique identification from original occurrences",
    ),
    plot="stratigraphy:association_chart",
)
def unitary_associations(x: Sections):
    """Construct and correlate Guex unitary associations from ordered fossil samples.

    Reports taxon and clique graphs, contradictions and cycles before repair,
    deleted links, a longest path, compacted memberships (oldest first),
    sample ranges and reproducibility (2 unique, 1 possible, 0 unsupported).
    Do not interpret an inferred co-occurrence as a direct observation.

    >>> import palaeokit as pk
    >>> s = pk.sections([[1,0],[0,1]], ["a","a"], ["f","g"], direction="top_down")
    >>> pk.unitary_associations(s).uas
    (('g',), ('f',))
    """
    require_sections(x, "occurrences")
    n, p = x.shape
    guard_bytes(768 * p * p + 160 * n * p, "UA incidence and taxon graphs")
    guard_work(n * p * (n + p), "work_units", "residual horizons")
    samples = [frozenset(t for t, v in zip(x.taxa, row) if v) for row in x.values]
    if not any(samples):
        raise PalaeoError("empty_sections", "No taxon is present")
    through, seen, virtual, directed = _taxon_graph(x, samples)
    residual = _maxima(through)
    candidates = _cliques(set().union(*samples), seen | virtual)
    cliques = [c for c in candidates if any(r <= c for r in residual)]
    k = len(cliques)
    guard_bytes(512 * k * k + 100 * k * (p + n), "UA clique graph and correlations")
    guard_work(sum(map(len, cliques)) ** 2 + n * k * p, "work_units", "UA votes and correlations")
    graph, votes, conflicts, cycles, removed = _clique_graph(cliques, directed)
    layers, path, predecessors, count = _longest(graph, cliques)
    uas, repairs = _compact(cliques, layers, virtual, directed)
    correlation, matrix, identified = _correlate(x, samples, uas)
    difference = [len(a - b) / len(a) + len(b - a) / len(b) for a, b in zip(uas, uas[1:])]
    spans = [[i + 1 for i, row in enumerate(uas) if t in row] for t in x.taxa]
    ranges = Table(
        {"first": [s[0] if s else None for s in spans], "last": [s[-1] if s else None for s in spans]}, x.taxa, "taxon"
    )
    notes = []
    if count > 1:
        notes.append(Diagnostic("multiple_paths", "Off-path cliques merged by bracketed Jaccard similarity"))
    if x.inferred:
        notes.append(Diagnostic("reconstructed", "Input incidences were inferred from ranges"))
    return Result(
        "unitary_associations",
        dict(
            n_uas=len(uas),
            uas=list(map(_names, uas)),
            ranges=ranges,
            difference=difference,
            correlation=correlation,
            reproducibility=matrix,
            identified=identified,
            range_through=list(map(_names, through)),
            residual_horizons=[h for h, row in zip(x.horizons, through) if row in residual],
            observed=sorted(seen),
            virtual=sorted(virtual),
            superpositions=[(*e, directed[e]) for e in sorted(directed)],
            maximal_cliques=list(map(_names, candidates)),
            cliques=list(map(_names, cliques)),
            votes=votes,
            contradictions=conflicts,
            n_contradictions=len(conflicts),
            cycles=cycles,
            n_cycles=len(cycles),
            removed=removed,
            resolved_edges=sorted((i, j) for i in graph for j in graph[i]),
            longest_path=path,
            longest_predecessors=predecessors,
            n_longest_paths=count,
            layers=layers,
            reinstated=repairs,
        ),
        diagnostics=notes,
        headline=("n_uas", "n_contradictions", "n_cycles"),
    )
