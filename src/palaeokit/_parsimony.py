"""Fitch (1971), Farris (1970, 1989), Swofford & Maddison (1987) ACCTRAN,
Bremer (1988, 1994), Felsenstein (1985, 2004) and PAST 5.4 pp. 136–138.

Resolved, rooted displays of unrooted binary searches. Store clade evidence
beside the trees, so scientific branch support never changes a Tree hash.
"""

from collections import Counter
import json
import math
from typing import Literal

import numpy as np

from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._permute import check_permutations
from ._registry import operation, used_seed
from ._result import Result, Table
from ._specialist_data import Characters
from ._tree import Tree
from ._tree_search import (
    EXACT,
    HEURISTIC,
    Scorer,
    character_columns,
    exact_search,
    heuristic_search,
    positive,
    scaled_length,
    split_masks,
    tree_of,
)


Search = Literal["exhaustive", "branch_and_bound", "nni", "spr", "tbr"]
Model = Literal["matrix", "fitch", "wagner"]


def _names(mask, x):
    return tuple(sorted(v for j, v in enumerate(x.taxa) if mask & (1 << j)))


def _score_column(values):
    # NumPy can otherwise promote a mix of large integers and floats to
    # binary64, merging adjacent bins or erasing a step of support.
    return values if all(isinstance(v, float) for v in values) else np.asarray(values, dtype=object)


def _clades(counts, n, x, **extra):
    masks = sorted(counts, key=lambda m: (m.bit_count(), _names(m, x)))
    members = [_names(m, x) for m in masks]
    labels = [json.dumps(group, ensure_ascii=False, separators=(",", ":")) for group in members]
    table = Table(
        {
            "tips": [len(group) for group in members],
            "count": [counts[m] for m in masks],
            "frequency": [counts[m] / n for m in masks],
            **{key: _score_column([data[m] for m in masks]) for key, data in extra.items()},
        },
        labels,
        "clade",
    )
    return dict(clades=table, members=members)


def _search(sc, method, replicates, max_moves, rng):
    try:
        if method in EXACT:
            return exact_search(sc, method)
        return heuristic_search(sc, method, positive(replicates, "replicates"), positive(max_moves, "max_moves"), rng)
    finally:
        sc.inside.cache_clear()


def _histogram(counter, scale):
    if not counter:
        return None, None
    values = sorted(counter)
    n = sum(counter.values())
    # Central moments of the complete population of resolved topologies.
    total = sum(x * counter[x] for x in values)
    m2, m3 = [sum((n * x - total) ** i * counter[x] for x in values) for i in (2, 3)]
    skew = math.copysign(math.sqrt((n * m3 * m3) / (m2**3)), 1 if m3 >= 0 else -1) if m2 else None
    lengths = _score_column([scaled_length(x, scale) for x in values])
    return Table({"length": lengths, "count": [counter[x] for x in values]}, index_name="bin"), skew


def _tree_statistics(sc, best, t):
    result = sc.indices(t)
    stats = result.pop("character_steps")
    if sum(w * s for w, (s, _, _) in zip(sc.weights, stats)) != best:
        raise PalaeoError("inconsistent_score", "Tree length disagrees with independent state reconstruction")
    result["characters"] = Table(
        {
            "steps": [s for s, _, _ in stats],
            "minimum": [m for _, m, _ in stats],
            "maximum": [g for _, _, g in stats],
            "informative": [g > m for _, m, g in stats],
            "ci": [m / s if s else None for s, m, _ in stats],
            "ri": [(g - s) / (g - m) if g > m else None for s, m, g in stats],
        },
        sc.x.names,
        "character",
    )
    return result


@operation(
    domain="phylogenetics",
    summary="Find shortest cladograms by exact or heuristic maximum parsimony",
    keywords=("Fitch Wagner maximum parsimony", "branch and bound", "NNI SPR TBR", "retention index"),
    conventions=(
        "resolved trees including zero-change edges",
        "root at outgroup or first tip",
        "Farris bounds",
        "population g1",
        "random-addition steepest descent",
    ),
    variants=("method", "model"),
    plot="phylogenetics:tree",
)
def parsimony(
    x: Characters,
    *,
    method: Search = "branch_and_bound",
    model: Model = "matrix",
    replicates: int = 5,
    max_moves: int = 100,
    seed: int | None = None,
):
    """Search reversible character trees keeping each resolved best topology.

    Matrix mode respects character order flags. Fitch and Wagner override all
    flags. All modes honour weights. Only exhaustive search yields a length
    histogram. Branch-and-bound also proves optimality. NNI, SPR and TBR
    report the best trees encountered over independent random additions.
    Character summaries and indices describe the first tree. Undefined
    ratios are null. Pass the whole result to consensus or reconstruction.

    >>> import palaeokit as pk
    >>> c = pk.characters([[0], [0], [1], [1]], list("abcd"))
    >>> pk.parsimony(c).best_length
    1.0
    """
    option(method, (*EXACT, *HEURISTIC), "method")
    sc = Scorer(x, character_columns(x, model))
    rng = np.random.Generator(np.random.PCG64(used_seed(seed))) if method in HEURISTIC else None
    best, trees, info = _search(sc, method, replicates, max_moves, rng)
    counts = Counter(mask for t in trees for mask in split_masks(t))
    hist, skew = _histogram(info.pop("lengths"), sc.scale)
    support = _clades(counts, len(trees), x)
    stats = _tree_statistics(sc, best, trees[0])
    notes = []
    if method in HEURISTIC:
        notes.append(Diagnostic("heuristic_search", "Optimality and completeness of tied trees are unproved"))
    if info["truncated"]:
        notes.append(Diagnostic("move_limit", "At least one replicate reached its move limit"))
    results = [tree_of(t, x, sc.anchor) for t in trees]
    return Result(
        "parsimony",
        dict(
            x=x,
            outgroup=x.taxa[sc.anchor],
            method=method,
            model=model,
            exact=method in EXACT,
            best_length=scaled_length(best, sc.scale),
            length=scaled_length(best, sc.scale),
            trees=results,
            tree=results[0],
            n_trees=len(trees),
            nodes=sc.visited,
            distribution=hist,
            g1=skew,
            **info,
            **stats,
            **support,
        ),
        diagnostics=notes,
        headline=("best_length", "n_trees", "exact"),
    )


def _require_fit(fit):
    if not isinstance(fit, Result) or fit.operation != "parsimony":
        raise PalaeoError("invalid_parsimony", "Pass a complete parsimony result")


def _consensus_tree(x, members):
    clades = [frozenset(v) for v in members]
    full = frozenset(x.taxa)
    clusters = sorted(set(clades) | {full}, key=lambda s: (len(s), sorted(s)))
    ids = {frozenset([v]): i for i, v in enumerate(x.taxa)}
    edges = []
    for group in clusters:
        sub = [key for key in ids if key < group]
        if not sub or frozenset().union(*sub) != group:
            raise PalaeoError("incompatible_clades", "Tree splits are incompatible")
        parent = len(x) + len(edges)
        for child in sub:
            edges.append((parent, ids.pop(child), None))
        ids[group] = parent
    return Tree(x.taxa, edges, rooted=True)


@operation(
    domain="phylogenetics",
    summary="Build a strict consensus tree or majority-rule clades from parsimony",
    keywords=("majority rule clades", "strict consensus tree", "split frequencies"),
    conventions=("strict requires unanimity", "majority strictly exceeds half"),
    variants=("rule",),
    plot="phylogenetics:tree",
)
def consensus(fit: Result, *, rule: Literal["strict", "majority"] = "strict"):
    """Summarise clades shared across the retained shortest trees.

    The tree can be multifurcating. Support is conditional on the search.
    The clades table includes rejected splits and their observed frequencies.

    >>> import palaeokit as pk
    >>> c = pk.characters([[0], [0], [1], [1]], list("abcd"))
    >>> pk.consensus(pk.parsimony(c)).accepted[0]
    ('c', 'd')
    """
    _require_fit(fit)
    option(rule, ("strict", "majority"), "rule")
    keep = [n == fit.n_trees if rule == "strict" else 2 * n > fit.n_trees for n in fit.clades["count"]]
    accepted = [group for group, use in zip(fit.members, keep) if use]
    tree = _consensus_tree(fit.x, accepted)
    table = Table({**fit.clades.columns, "accepted": keep}, fit.clades.index, "clade")
    return Result(
        "consensus",
        dict(
            rule=rule,
            tree=tree,
            accepted=accepted,
            clades=table,
            members=fit.members,
            n_trees=fit.n_trees,
            exact=fit.exact,
        ),
        diagnostics=fit.diagnostics,
        headline=("rule", "n_trees"),
    )


def _reconstruct(tree, x, alphabet, ordered, allowed, outgroup):
    size = len(tree.edges) + 1
    k = len(alphabet)
    levels = np.arange(k)
    cost = np.abs(levels[:, None] - levels) if ordered else np.not_equal.outer(levels, levels).astype(int)
    inside = np.zeros((size, k), dtype=np.int64)
    for j, label in enumerate(tree.tip_labels):
        inside[j] = [0 if i in allowed[x.taxa.index(label)] else size * k + 1 for i in range(k)]
    for parent, child, _ in reversed(tree.edges):
        inside[parent] += (inside[child] + cost).min(axis=1)
    root = tree.root
    feasible = {root: set(np.flatnonzero(inside[root] == inside[root].min()).tolist())}
    chosen = {root: min(feasible[root], key=lambda i: (i not in allowed[x.taxa.index(outgroup)], i))}
    changes = []
    for parent, child, _ in tree.edges:
        # Propagate every globally feasible state conditional on each possible
        # parent. A separate trace places optimal changes as early as possible.
        options = cost + inside[child]
        best = options == options.min(axis=1, keepdims=True)
        feasible[child] = set(np.flatnonzero(best[list(feasible[parent])].any(axis=0)).tolist())
        p = chosen[parent]
        q = min(np.flatnonzero(best[p]).tolist(), key=lambda j: (-cost[p, j], j))
        chosen[child] = q
        if q != p:
            changes.append(
                dict(
                    parent=parent,
                    child=child,
                    ancestral=alphabet[p],
                    derived=alphabet[q],
                    steps=int(cost[p, q]),
                    ambiguous=len(feasible[parent]) * len(feasible[child]) > 1,
                )
            )
    states = [alphabet[chosen[i]] for i in range(size)]
    possible = [tuple(alphabet[j] for j in sorted(feasible[i])) for i in range(size)]
    return states, possible, changes


@operation(
    domain="phylogenetics",
    summary="Reconstruct ancestral character states and ACCTRAN apomorphies",
    keywords=("ancestral states", "ACCTRAN apomorphies", "ambiguity", "homoplasy"),
    conventions=("accelerate conditional optimal changes", "prefer observed outgroup at root"),
)
def ancestral_states(fit: Result, *, character: str | None = None, tree_index: int = 0):
    """Infer accelerated changes and all globally optimal states by node.

    Pick one fitted topology by zero-based index. The table indexes canonical
    Tree node numbers. Ambiguity is assessed over all optimal assignments,
    independently of the accelerated tie rule. Steps are unweighted.

    >>> import palaeokit as pk
    >>> c = pk.characters([[0], [0], [1], [1]], list("abcd"))
    >>> pk.ancestral_states(pk.parsimony(c)).apomorphies[0].derived
    '1'
    """
    _require_fit(fit)
    if type(tree_index) is not int or not 0 <= tree_index < fit.n_trees:
        raise PalaeoError("invalid_tree_index", "Choose a retained tree by zero-based index")
    x, tree = fit.x, fit.trees[tree_index]
    if character is not None and character not in x.names:
        raise PalaeoError("unknown_character", "Select a character by its label")
    states, ambiguous, possible, changes = {}, {}, {}, []
    for name, column in zip(x.names, character_columns(x, fit.model)):
        if character is None or name == character:
            state, sets, events = _reconstruct(tree, x, *column, fit.outgroup)
            states[name], possible[name] = state, sets
            ambiguous[name] = [len(v) > 1 for v in sets]
            changes.extend(dict(character=name, **item) for item in events)
    labels = tuple(range(len(tree.edges) + 1))
    return Result(
        "ancestral_states",
        dict(
            tree=tree,
            states=Table(states, labels, "node"),
            ambiguous=Table(ambiguous, labels, "node"),
            possible=possible,
            apomorphies=changes,
            steps=sum(item["steps"] for item in changes),
        ),
        headline=("steps",),
    )


@operation(
    domain="phylogenetics",
    summary="Measure bootstrap clade support by resampling characters on trees",
    name_terms=("character",),
    keywords=("resample characters on trees", "bootstrap clade support", "majority vote"),
    conventions=("resample columns with replacement", "one majority consensus vote per replicate"),
    variants=("method", "model"),
    plot="phylogenetics:tree",
)
def character_bootstrap(
    x: Characters,
    *,
    replicates: int,
    method: Search = "branch_and_bound",
    model: Model = "matrix",
    starts: int = 3,
    max_moves: int = 100,
    seed: int | None = None,
):
    """Estimate clade percentages across bootstrap matrices.

    Each sampled column retains its original weight. Each replicate votes
    once per strict-majority clade regardless of its number of shortest trees.
    The displayed tree retains clades present in more than half the replicates.

    >>> import palaeokit as pk
    >>> c = pk.characters([[0], [0], [1], [1]], list("abcd"))
    >>> pk.character_bootstrap(c, replicates=4, seed=171).clades["percent"].tolist()
    [100.0, 100.0]
    """
    option(method, (*EXACT, *HEURISTIC), "method")
    replicates = check_permutations(replicates)
    columns = character_columns(x, model)
    guard_bytes(replicates * (128 + len(x) * 32), "character bootstrap")
    guard_work(replicates * len(columns) * len(x), "work_units", "character bootstrap")
    rng = np.random.Generator(np.random.PCG64(used_seed(seed)))
    p = len(columns)
    votes, scores, mpts = Counter(), [], []
    nodes = moves = 0
    truncated = False
    for _ in range(replicates):
        counts = np.bincount(rng.integers(p, size=p), minlength=p)
        sc = Scorer(x, columns, counts)
        best, trees, info = _search(sc, method, starts, max_moves, rng)
        nodes += sc.visited
        moves += info["moves"]
        guard_work(nodes, "search_nodes", "cumulative bootstrap trees")
        truncated |= info["truncated"]
        splits = Counter(mask for t in trees for mask in split_masks(t))
        votes.update(mask for mask, n in splits.items() if 2 * n > len(trees))
        scores.append(scaled_length(best, sc.scale))
        mpts.append(len(trees))
    percentages = {m: 100 * v / replicates for m, v in votes.items()}
    accepted = [_names(m, x) for m in votes if 2 * votes[m] > replicates]
    return Result(
        "character_bootstrap",
        dict(
            replicates=replicates,
            method=method,
            model=model,
            tree=_consensus_tree(x, accepted),
            replicate_lengths=scores,
            tree_counts=mpts,
            moves=moves,
            nodes=nodes,
            truncated=truncated,
            exact_search=method in EXACT,
            **_clades(votes, replicates, x, percent=percentages),
        ),
        headline=("replicates", "clades"),
    )


@operation(
    domain="phylogenetics",
    summary="Calculate exact Bremer decay indices by constrained branch-and-bound",
    keywords=("Bremer decay index", "extra steps to lose a clade", "branch support"),
    conventions=("exclude one nontrivial clade per search", "unresolved support zero"),
    plot="phylogenetics:tree",
)
def bremer_support(fit: Result):
    """Find the minimum extra length needed to exclude each observed nontrivial split.

    Requires a complete exact fit. A clade missing from any optimal tree has
    zero support. Excludes the obligatory ingroup split. Budget exhaustion
    refuses the calculation as a whole.

    >>> import palaeokit as pk
    >>> c = pk.characters([[0], [0], [1], [1]], list("abcd"))
    >>> pk.bremer_support(pk.parsimony(c)).clades["decay"].tolist()
    [1.0]
    """
    _require_fit(fit)
    if not fit.exact:
        raise PalaeoError("exact_fit_required", "Bremer support requires an exact parsimony fit")
    x = fit.x
    sc = Scorer(x, character_columns(x, fit.model))
    # Both lengths may round to the same binary64 value even when an
    # informative site costs a step. Subtract in the search's exact units.
    optimum = sum(w * int(s) for w, s in zip(sc.weights, fit.characters["steps"]))
    counts, decay, lengths = {}, {}, {}
    try:
        for group, n in zip(fit.members, fit.clades["count"]):
            if len(group) == len(x) - 1:
                continue
            mask = sum(1 << x.taxa.index(t) for t in group)
            counts[mask] = int(n)
            length = optimum
            if n == fit.n_trees:
                length = exact_search(sc, "branch_and_bound", exclude=mask)[0]
            lengths[mask] = scaled_length(length, sc.scale)
            decay[mask] = scaled_length(length - optimum, sc.scale)
    finally:
        sc.inside.cache_clear()
    return Result(
        "bremer_support",
        dict(
            tree=fit.tree,
            nodes=sc.visited,
            exact=True,
            best_length=fit.best_length,
            **_clades(counts, fit.n_trees, x, decay=decay, constrained_length=lengths),
        ),
        headline=("clades",),
    )
