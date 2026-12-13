"""Ghost ranges and node consistency after Huelsenbeck (1994), Wills (1999)
and Pol & Norell (2001). See Pol, Norell & Siddall (2004), Cladistics 20,
doi:10.1111/j.1096-0031.2003.00002.x, for the joint definitions.
"""

import math

import numpy as np

from ._errors import Diagnostic, PalaeoError, guard_work
from ._permute import allocation_schedule, check_permutations, monte_carlo_fields, tail
from ._registry import operation
from ._result import Result, Table
from ._specialist_data import _number
from ._tree import Tree


@operation(
    domain="phylogenetics",
    summary="Measure stratigraphic congruence of a rooted tree and fossil first appearances",
    keywords=("ghost lineages and gap excess", "SCI GER MIG MSM", "stratigraphic congruence"),
    conventions=("older ages larger", "irreversible age character", "lower tail of total ghost range"),
)
def stratigraphic_congruence(tree: Tree, first: dict, *, permutations: int = 0, seed: int | None = None):
    """Measure ghost time and consistency of a rooted binary phylogeny.

    Map each tip to its oldest known age before present. MIG sums implied
    gaps, SCI scores internal nodes except the root. GER and MSM* scale
    ghost time relative to its possible range. A permutation test assumes
    exchangeable tip ages. Zero permutations requests descriptive results.

    >>> import palaeokit as pk
    >>> t = pk.read_newick("(a,(b,c));", rooted=True)
    >>> pk.stratigraphic_congruence(t, {"a": 7, "b": 5, "c": 2}).mig
    5.0
    """
    if not isinstance(tree, Tree) or not tree.rooted or len(tree) < 3:
        raise PalaeoError("invalid_phylogeny", "Supply a rooted binary tree with at least three tips")
    if not isinstance(first, dict) or set(first) != set(tree.tip_labels):
        raise PalaeoError("tip_mismatch", "Map every tip exactly once to its first appearance age")
    ages = [_number(first[label], "ages") for label in tree.tip_labels]
    n = len(ages)
    children = [[] for _ in range(len(tree.edges) + 1)]
    for parent, child, _ in tree.edges:
        children[parent].append(child)
    if any(len(kids) != 2 for kids in children[n:]):
        raise PalaeoError("unresolved_tree", "Resolve polytomies before calculating stratigraphic fit")
    pairs = list(reversed(children[n:]))

    def score(values, detail=False):
        height = list(values) + [0.0] * (n - 1)
        gaps, consistent = [], []
        for i, (a, b) in enumerate(pairs):
            height[2 * n - 2 - i] = max(height[a], height[b])
            gaps.append(abs(height[a] - height[b]))
            if detail:
                for u, v in ((a, b), (b, a)):
                    if u >= n:
                        consistent.append((u, height[u] <= height[v]))
        return math.fsum(gaps), height, sorted(consistent)

    gmin = max(ages) - min(ages)
    if not math.isfinite(n * gmin):
        raise PalaeoError("invalid_value", "Rescale the ages to avoid overflow")
    oldest = max(ages)
    gmax = math.fsum(oldest - v for v in ages)
    mig, heights, nodes = score(ages, True)
    sci = sum(c for _, c in nodes) / len(nodes)
    ger = (gmax - mig) / (gmax - gmin) if gmax > gmin else None
    msm = gmin / mig if mig else None
    nodes_table = Table(
        {"oldest": [heights[i] for i, _ in nodes], "consistent": [c for _, c in nodes]}, [i for i, _ in nodes], "node"
    )
    notes = []
    if ger is None or msm is None:
        notes.append(Diagnostic("degenerate_ages", "Ratios with zero denominator are undefined"))
    test = dict(p_value=None, exact=None, permutations=0)
    if permutations != 0 or type(permutations) is not int:
        requested = check_permutations(permutations)
        guard_work(requested * n, "work_units", "tip-age permutations")
        mode, space, order = allocation_schedule(ages, requested, seed, [np.arange(n)])
        # The schedule maps each *age slot* to a tip. Its inverse is
        # essential with tied ages, since each distinct age allocation
        # has just one representative in the exact schedule.
        assigned = np.empty(n)
        null = np.empty(len(order))
        for i, indices in enumerate(order):
            assigned[indices] = ages
            null[i] = score(assigned)[0]
        # gmax is positive here (an all-tied schedule has no alternative).
        p, count, _ = tail(-null / gmax, -mig / gmax, mode, space, requested)
        test = dict(
            p_value=p,
            exact=mode == "exact",
            permutations=len(order),
            null_mig=null,
            **monte_carlo_fields(mode, count, requested),
        )
    return Result(
        "stratigraphic_congruence",
        dict(
            n=n, statistic=mig, mig=mig, sci=sci, ger=ger, msm_star=msm, gmin=gmin, gmax=gmax, nodes=nodes_table, **test
        ),
        diagnostics=notes,
        headline=("mig", "sci", "ger", "msm_star"),
    )
