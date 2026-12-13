"""Maximum-parsimony kernels from Fitch (1971), Farris (1970, 1989),
Sankoff (1975) and Felsenstein (2004), Inferring Phylogenies, chs. 1–5.

A topology is a pair of nested subtrees or an integer tip. Holding out one
terminal leaves a rooted binary ingroup. Its stem is a valid insertion edge.
"""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
import math

import numpy as np

from ._errors import LIMITS, PalaeoError, guard_bytes, guard_work, option
from ._specialist_data import Characters, state_set
from ._tree import Tree


EXACT = ("exhaustive", "branch_and_bound")
HEURISTIC = ("nni", "spr", "tbr")


def positive(value, role):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise PalaeoError("invalid_option", f"{role} must be a positive integer")
    return int(value)


def _first(t):
    while isinstance(t, tuple):
        t = t[0]
    return t


def _join(a, b):
    return (a, b) if _first(a) < _first(b) else (b, a)


def _insert(t, item):
    yield _join(t, item)
    if isinstance(t, tuple):
        a, b = t
        for sub in _insert(a, item):
            yield _join(sub, b)
        for sub in _insert(b, item):
            yield _join(a, sub)


def _all(t, remaining):
    if not remaining:
        yield t
    else:
        for u in _insert(t, remaining[0]):
            yield from _all(u, remaining[1:])


def _nni(t):
    if isinstance(t, tuple):
        for x, y in (t, t[::-1]):
            if isinstance(x, tuple):
                a, b = x
                yield _join(a, _join(b, y))
                yield _join(b, _join(a, y))
                for swapped in _nni(x):
                    yield _join(swapped, y)


def _cuts(t):
    """Subtree, remainder, and a function reconnecting at the original edge."""
    if isinstance(t, tuple):
        for branch, other in (t, t[::-1]):
            yield branch, other, lambda x, b=other: _join(x, b)
            for sub, rem, reconnect in _cuts(branch):
                yield sub, _join(rem, other), lambda x, f=reconnect, b=other: _join(f(x), b)


def _reroots(t):
    """Every root position on the unrooted component after degree-two suppression."""
    yield t

    def move(branch, other):
        if isinstance(branch, tuple):
            for x, y in (branch, branch[::-1]):
                rest = _join(y, other)
                yield _join(x, rest)
                yield from move(x, rest)

    if isinstance(t, tuple):
        yield from move(*t)
        yield from move(*t[::-1])


def neighbours(t, method):
    if method == "nni":
        yield from _nni(t)
        return
    # Cut the outgroup edge, then every other edge. For SPR, only one
    # component changes its attachment. TBR can change both attachments.
    yield from _reroots(t)
    for branch, rest, reconnect in _cuts(t):
        for u in _reroots(branch):
            if method == "spr" and u != branch:
                yield reconnect(u)
            else:
                yield from _insert(rest, u)


def _cost(i, j, ordered):
    return abs(i - j) if ordered else int(i != j)


def _inside(t, allowed, k, ordered):
    if isinstance(t, int):
        return [0 if j in allowed[t] else math.inf for j in range(k)]
    a, b = (_inside(x, allowed, k, ordered) for x in t)
    return [
        min(v + _cost(i, j, ordered) for j, v in enumerate(a)) + min(v + _cost(i, j, ordered) for j, v in enumerate(b))
        for i in range(k)
    ]


def _bounds(column, k, ordered):
    """Attainable minimum and maximum on resolved trees, ignoring free leaves."""
    active = [states for states in column if len(states) < k]
    if not active:
        return 0, 0
    if any(len(s) > 1 for s in active):
        # The star bound need not be attainable under arbitrary set coding.
        n = len(active)
        guard_work(n, "exhaustive_taxa", "exact state-set bounds")
        trees = math.prod(range(1, 2 * n - 4, 2))
        guard_work(trees, "search_nodes", "exact state-set bounds")
        guard_work(trees * n * k * k, "work_units", "exact state-set bounds")
        if n < 2:
            return 0, 0
        m, g = math.inf, 0
        for t in _all(1, list(range(2, n))):
            v = min(_inside((0, t), active, k, ordered))
            m, g = min(m, v), max(g, v)
        return m, g
    states = sorted(next(iter(s)) for s in active)
    if ordered:
        median = states[len(states) // 2]
        return states[-1] - states[0], sum(abs(s - median) for s in states)
    return len(set(states)) - 1, len(states) - max(Counter(states).values())


def character_columns(x, model):
    if not isinstance(x, Characters):
        raise PalaeoError("invalid_characters", "Supply a Characters matrix")
    option(model, ("matrix", "fitch", "wagner"), "model")
    if len(x) < 3:
        raise PalaeoError("too_few_taxa", "A cladogram needs at least three taxa")
    if len(x) > 300:
        raise PalaeoError("resource_limit", "Nested tree searches support up to 300 tips")
    columns = []
    for j, cells in enumerate(zip(*x.values)):
        ordered = x.ordered[j] if model == "matrix" else model == "wagner"
        alphabet = x.alphabets[j] + (("-",) if x.gap == "extra_state" and "-" in cells else ())
        lookup = {v: i for i, v in enumerate(alphabet)}
        full = frozenset(range(len(alphabet)))
        allowed = []
        for cell in cells:
            if cell.startswith("("):
                raise PalaeoError(
                    "polymorphism",
                    "Polymorphic tips require a biological coding decision",
                    hint="Recode explicitly before scoring. Braces mean uncertainty.",
                )
            symbols = (cell,) if cell == "-" and cell in lookup else state_set(cell)
            allowed.append(frozenset(lookup[s] for s in symbols) if symbols else full)
        columns.append((alphabet, ordered, allowed))
    guard_bytes(len(x) * sum(len(a) ** 2 for a, _, _ in columns) * 32, "character costs")
    return columns


def scaled_length(score, scale):
    """Preserve integral results too large for a binary64 display value."""
    if score < (1 << 53) * scale:
        return score / scale
    whole, remainder = divmod(score, scale)
    return Fraction(score, scale) if remainder else whole


class Scorer:
    """Bit-parallel Fitch with binary thresholds for additive contiguous states.

    Under unit step costs an ordered interval decomposes into nested binary
    cuts. Intersection or union can be done for every cut in one bit plane.
    Non-contiguous ordered uncertainty goes through a separate Sankoff DP.
    """

    def __init__(self, x, columns, multiplicities=None):
        self.x, self.columns = x, columns
        self.anchor = x.taxa.index(x.outgroup) if x.outgroup is not None else 0
        self.ingroup = [i for i in range(len(x)) if i != self.anchor]
        weights = [Fraction(str(w)) if isinstance(w, float) else w for w in x.weights]
        self.scale = math.lcm(*(v.denominator for v in weights))
        self.weights = [
            int(w * self.scale) * (1 if multiplicities is None else int(multiplicities[i]))
            for i, w in enumerate(weights)
        ]
        width = max(2, max((len(a) for a, ordered, _ in columns if not ordered), default=0))
        total = sum(len(a) - 1 if ordered else 1 for a, ordered, _ in columns)
        guard_bytes(128 * len(x) * width + len(x) * width * total // 4, "Fitch masks")
        tips = [[0] * width for _ in x.taxa]
        groups, slow, bit = {}, [], 1
        for (alphabet, ordered, allowed), weight in zip(columns, self.weights):
            if not weight:
                continue
            k = len(alphabet)
            if ordered and any(max(s) - min(s) + 1 != len(s) for s in allowed):
                slow.append((allowed, k, weight))
                continue
            for threshold in range(k - 1 if ordered else 1):
                groups[weight] = groups.get(weight, 0) | bit
                for masks, states in zip(tips, allowed):
                    if ordered:
                        if min(states) <= threshold:
                            masks[0] |= bit
                        if max(states) > threshold:
                            masks[1] |= bit
                    else:
                        for state in states:
                            masks[state] |= bit
                bit <<= 1
        all_bits = bit - 1
        leaves = [(tuple(m), 0) for m in tips]
        uniform = next(iter(groups)) if len(groups) == 1 else None
        cache_size = min(65_536, LIMITS["matrix_bytes"] // (8 * (256 + (48 + total // 8) * width)))

        @lru_cache(maxsize=cache_size)
        def inside(t):
            if isinstance(t, int):
                return leaves[t]
            left, right = t
            a, ca = inside(left)
            b, cb = inside(right)
            if width == 2:
                i, j = a[0] & b[0], a[1] & b[1]
                step = all_bits ^ (i | j)
                union = i | (a[0] | b[0]) & step, j | (a[1] | b[1]) & step
            else:
                common = [u & v for u, v in zip(a, b)]
                step = all_bits
                for common_bits in common:
                    step &= ~common_bits
                union = tuple(i | (u | v) & step for i, u, v in zip(common, a, b))
            change = (
                uniform * step.bit_count()
                if uniform is not None
                else sum(w * (step & mask).bit_count() for w, mask in groups.items())
            )
            return union, ca + cb + change

        self.inside, self.slow = inside, slow
        self.visited = 0

    def score(self, ingroup):
        self.visited += 1
        guard_work(self.visited, "search_nodes", "tree evaluations")
        t = (self.anchor, ingroup)
        length = self.inside(t)[1]
        for allowed, k, weight in self.slow:
            length += weight * min(_inside(t, allowed, k, True))
        return length

    def indices(self, ingroup):
        t = (self.anchor, ingroup)
        stats = []
        for alphabet, ordered, allowed in self.columns:
            k = len(alphabet)
            s = min(_inside(t, allowed, k, ordered))
            m, g = _bounds(allowed, k, ordered)
            stats.append((s, m, g))
        steps, minima, maxima = zip(*stats)
        w = self.weights
        s, m, g = [sum(a * b for a, b in zip(v, w)) for v in (steps, minima, maxima)]
        active = [i for i, (_, lo, hi) in enumerate(stats) if hi > lo]
        informative = sum(steps[i] * w[i] for i in active)
        ci = m / s if s else None
        ri = (g - s) / (g - m) if g > m else None
        return dict(
            ci=ci,
            ri=ri,
            rc=None if ri is None or ci is None else ci * ri,
            ci_informative=(sum(minima[i] * w[i] for i in active) / informative if informative else None),
            minimum=scaled_length(m, self.scale),
            maximum=scaled_length(g, self.scale),
            character_steps=stats,
        )


def split_masks(t):
    masks = []

    def visit(sub):
        if isinstance(sub, int):
            return 1 << sub
        mask = visit(sub[0]) | visit(sub[1])
        masks.append(mask)
        return mask

    visit(t)
    return masks


def tree_of(ingroup, x, anchor):
    edges = []
    counter = len(x)

    def visit(t):
        nonlocal counter
        if isinstance(t, int):
            return t
        u = counter
        counter += 1
        for child in t:
            edges.append((u, visit(child), None))
        return u

    root = visit((anchor, ingroup))
    return Tree(x.taxa, edges, rooted=True, root=root)


def _greedy(sc, order, rng=None):
    t = order[0]
    for leaf in order[1:]:
        candidates = list(_insert(t, leaf))
        scores = list(map(sc.score, candidates))
        optimum = min(scores)
        choices = [v for v, score in zip(candidates, scores) if score == optimum]
        t = choices[0] if rng is None else choices[int(rng.integers(len(choices)))]
    return t


def exact_search(sc, method, exclude=None):
    n, order = len(sc.x), sc.ingroup
    exhaustive = method == "exhaustive"
    if exhaustive:
        guard_work(n, "exhaustive_taxa", "exhaustive parsimony")
        guard_work(math.prod(range(1, 2 * n - 4, 2)), "search_nodes", "exhaustive parsimony")
    if n > 20:
        raise PalaeoError("resource_limit", "Exact tree search is restricted to at most 20 taxa")
    best = math.inf
    if not exhaustive and exclude is None:
        best = sc.score(_greedy(sc, order))
    saved, lengths, finished, pruned = [], Counter(), 0, 0

    def visit(t, i):
        nonlocal best, finished, pruned
        complete = i == len(order)
        # Subdividing an edge and adding a leaf cannot reduce a metric
        # character length. Keep equality to enumerate every optimal tree.
        if complete or not exhaustive:
            score = sc.score(t)
            if not exhaustive and (score > best or (exclude is not None and score == best)):
                pruned += 1
                return
            if complete:
                finished += 1
                if exhaustive:
                    lengths[score] += 1
                if exclude is not None and exclude in split_masks(t):
                    return
                if score < best:
                    best = score
                    saved.clear()
                if score == best:
                    saved.append(t)
                    guard_work(len(saved), "retained_trees", "retained optimal trees")
                    guard_bytes(len(saved) * n * 1024, "retained optimal trees")
                return
        for u in _insert(t, order[i]):
            visit(u, i + 1)

    visit(order[0], 1)
    if not saved:
        raise PalaeoError("no_feasible_tree", "The constraint excludes every topology")
    return (
        best,
        saved,
        dict(
            evaluated=finished,
            pruned=pruned,
            lengths=lengths,
            truncated=False,
            moves=0,
            replicates=0,
            replicate_lengths=[],
        ),
    )


def heuristic_search(sc, method, replicates, max_moves, rng):
    order = sc.ingroup
    n = len(sc.x)
    guard_work(replicates * (n - 2) ** 2, "search_nodes", "random addition")
    guard_bytes(n**2 * 128, "tree neighbourhood")
    saved, rep_scores, moves, visited, truncated = set(), [], 0, 0, False
    best = math.inf
    for _ in range(replicates):
        t = _greedy(sc, rng.permutation(order).tolist(), rng)
        current, ties = sc.score(t), [t]
        for iteration in range(max_moves):
            seen = {t}
            fits, better = [t], current
            for candidate in neighbours(t, method):
                if candidate in seen:
                    continue
                seen.add(candidate)
                guard_bytes(len(seen) * n * 104, "distinct neighbours")
                length = sc.score(candidate)
                visited += 1
                if length < better:
                    better, fits = length, []
                if length == better:
                    fits.append(candidate)
            if better == current:
                ties = fits
                break
            current = better
            t = fits[int(rng.integers(len(fits)))]
            moves += 1
            ties = [t]
        else:
            truncated = True
        rep_scores.append(scaled_length(current, sc.scale))
        if current < best:
            saved.clear()
            best = current
        if current == best:
            saved.update(ties)
            guard_work(len(saved), "retained_trees", "retained heuristic ties")
            guard_bytes(len(saved) * n * 1024, "retained heuristic trees")
    return (
        best,
        sorted(saved, key=lambda t: sorted(split_masks(t))),
        dict(
            evaluated=visited + replicates,
            pruned=0,
            lengths=None,
            truncated=truncated,
            moves=moves,
            replicates=replicates,
            replicate_lengths=rep_scores,
        ),
    )
