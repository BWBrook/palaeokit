"""Complete four-tip state and split enumeration, independent of Fitch/Sankoff recurrences.

References: Fitch (1971), Farris (1989), Huelsenbeck (1994), Wills (1999),
Pol & Norell (2001), and PAST 5.4 pp. 136–138.
"""

from collections import Counter
from itertools import permutations, product
from math import sqrt

from _reference3 import batch, case, close, exact, refusal, step


def quartets(values, order):
    # Unrooted quartets are exactly the three possible partners of a.
    scores = []
    for partner in range(1, 4):
        left = {0, partner}
        costs = []
        for x, ordered in zip(zip(*values), order):

            def distance(i, j, ordered=ordered):
                return abs(i - j) if ordered else int(i != j)

            # Try all labels of both internal vertices.
            costs.append(
                min(
                    distance(p, q) + sum(distance(t, p if i in left else q) for i, t in enumerate(x))
                    for p, q in product(range(max(x) + 1), repeat=2)
                )
            )
        scores.append(costs)
    return scores


def bootstrap_cases():
    # Two copies of ab|cd and one of each competing split. Score all
    # labelled draws separately, including those with tied shortest trees.
    values = [[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]
    scores = quartets(values, [False] * 4)
    clades = [list("cd"), list("bd"), list("bc")]
    wins = Counter()
    for draw in product(range(4), repeat=4):
        lengths = [sum(sites[i] for i in draw) for sites in scores]
        if lengths.count(min(lengths)) == 1:
            wins[lengths.index(min(lengths))] += 1
    members = sorted(clades)
    checks = [exact("out.members", members + [list("bcd")])]
    repetitions = 512
    for i, group in enumerate(members):
        p = wins[clades.index(group)] / 4**4
        checks.append(dict(path=f"out.clades.frequency.{i}",value=p,rtol=0,atol=5*sqrt(p*(1-p)/repetitions),
                           reason="Five individual binomial SEs against all 256 ordered column draws"))
    checks.append(exact("out.clades.frequency.3", 1))
    data = step("characters", "x", values=values, taxa=list("abcd"))
    for model in ("matrix", "fitch", "wagner"):
        for method in ("exhaustive", "branch_and_bound", "nni", "spr", "tbr"):
            boot = step("character_bootstrap", x="@x", replicates=repetitions, method=method,
                        model=model, starts=1, seed=891)
            yield case("quartet-votes-" + method + "-" + model, [data, boot], *checks)


def main():
    good = []
    for gap in ("missing", "extra_state"):
        rows = [["0", "?", "-"], ["{0,1}", "(0,1)", "1"]]
        chars = step("characters", values=[[0, "?", "-"], ["{10}", "(01)", 1]], taxa=["a", "b"], gap=gap)
        good.append(case("distinct-" + gap, [chars], exact("out.values", rows), exact("out.gap", gap)))
        texts = {
            "nexus": (
                "#NEXUS\nBEGIN TAXA; DIMENSIONS NTAX=2; TAXLABELS 'sp a' b; END;\n"
                'BEGIN CHARACTERS; DIMENSIONS NCHAR=3; FORMAT MISSING=N GAP=~ SYMBOLS="0 1" INTERLEAVE;\n'
                "MATRIX\n'sp a' 0N\nb {01}(10)\n'sp a' ~\nb 1\n;\nEND;"
            ),
            "tnt": "xread 'Discrete' 3 2\n'sp a' 0?-\nb 1[01]1\n;",
        }
        for fmt, text in texts.items():
            read = step("read_characters", source=text, format=fmt, gap=gap)
            good.append(
                case(
                    "interchange-" + fmt + gap,
                    [read],
                    exact("out.values", rows if fmt == "nexus" else [rows[0], ["1", "(0,1)", "1"]]),
                    exact("out.taxa", ["sp a", "b"]),
                    exact("out.names", list("ABC")),
                )
            )
    # Third character opposes the first two and is downweighted.
    mat = [[0, 0, 0], [0, 1, 1], [1, 2, 0], [1, 2, 1]]
    weights = [2, 1, 0.5]
    data = step("characters", "x", values=mat, taxa=list("abcd"), ordered=[False, True, False], weights=weights)
    binary = step("characters", "x", values=[[0], [0], [1], [1]], taxa=list("abcd"))
    fit = step("parsimony", "f", x="@x")
    for model in ("matrix", "fitch", "wagner"):
        flags = [False, True, False] if model == "matrix" else [model == "wagner"] * 3
        all_scores = quartets(mat, flags)
        lengths = [sum(v * w for v, w in zip(scores, weights)) for scores in all_scores]
        low, high = (sum(func(col) * w for col, w in zip(zip(*all_scores), weights)) for func in (min, max))
        opt = min(lengths)
        hist = Counter(lengths)
        mean = sum(lengths) / 3
        var = sum((v - mean) ** 2 for v in lengths) / 3
        g1 = sum((v - mean) ** 3 for v in lengths) / (3 * var * sqrt(var))
        for method in ("exhaustive", "branch_and_bound", "nni", "spr", "tbr"):
            options = dict(method=method, model=model, seed=891)
            search = step("parsimony", x="@x", **options)
            checks = [
                exact("out.best_length", opt),
                exact("out.n_trees", lengths.count(opt)),
                exact("out.minimum", low),
                exact("out.maximum", high),
                close("out.ci", low / opt),
                close("out.ri", (high - opt) / (high - low)),
            ]
            if method == "exhaustive":
                checks.extend(
                    [
                        exact("out.distribution.length", sorted(hist)),
                        exact("out.distribution.count", [hist[k] for k in sorted(hist)]),
                        close("out.g1", g1),
                    ]
                )
            good.append(case(method + "-" + model, [data, search], *checks))
            boot = step("character_bootstrap", x="@x", replicates=5, **options)
            good.append(
                case(
                    "one-site-" + method + "-" + model,
                    [binary, boot],
                    exact("out.members", [["c", "d"], ["b", "c", "d"]]),
                    exact("out.clades.percent", [100, 100]),
                    exact("out.replicate_lengths", [1] * 5),
                )
            )
    good.extend(bootstrap_cases())
    for rule in ("strict", "majority"):
        good.append(
            case(
                rule,
                [binary, fit, step("consensus", fit="@f", rule=rule)],
                exact("out.accepted", [["c", "d"], ["b", "c", "d"]]),
            )
        )
    good.append(
        case(
            "decay",
            [binary, fit, step("bremer_support", fit="@f")],
            exact("out.clades.decay", [1]),
            exact("out.clades.constrained_length", [2]),
        )
    )

    # Three internal states: displayed root, bcd and cd.
    def changes(r, u, v):
        return r + (r != u) + u + (u != v) + 2 * (1 - v)

    best = [v for v in product(range(2), repeat=3) if changes(*v) == 1]
    assert best == [(0, 0, 1)]
    good.append(
        case(
            "ancestral",
            [binary, fit, step("ancestral_states", fit="@f")],
            exact("out.states.1", list("0011001")),
            exact("out.ambiguous.1", [False] * 7),
            exact("out.steps", 1),
        )
    )
    # Root has children ab and cd. Their oldest ages are 8 and 6.
    tree = step("read_newick", "t", source="((a,b),(c,d));")
    first = dict(a=8, b=1, c=6, d=4)

    def total(a, b, c, d):
        return abs(a - b) + abs(c - d) + abs(max(a, b) - max(c, d))

    null = [total(*v) for v in permutations(first.values())]
    mig = total(*first.values())
    good.append(
        case(
            "tip-ages",
            [tree, step("stratigraphic_congruence", tree="@t", first=first, permutations=24)],
            exact("out.sci", 0.5),
            exact("out.mig", mig),
            close("out.ger", (13 - mig) / 6),
            close("out.msm_star", 7 / mig),
            close("out.p_value", sum(n <= mig for n in null) / 24),
            exact("out.exact", True),
        )
    )
    bad = [
        refusal("missing-outgroup", [step("characters", values=[[1]], taxa=["X"], outgroup="Y")], "unknown_outgroup"),
        refusal(
            "nchar", [step("read_characters", source="xread 2 2\na 0\nb 1;", format="tnt")], "invalid_character_file"
        ),
        refusal(
            "polymorphism",
            [step("characters", "x", values=[["(01)"], [0], [1]], taxa=list("abc")), fit],
            "polymorphism",
        ),
        refusal("typo", [binary, fit, step("ancestral_states", fit="@f", character="none")], "unknown_character"),
        refusal("need-fit", [binary, step("consensus", fit="@x")], "invalid_parsimony"),
        refusal("bootstrap-count", [binary, step("character_bootstrap", x="@x", replicates=0)], "invalid_permutations"),
        refusal(
            "heuristic",
            [binary, step("parsimony", "f", x="@x", method="nni", seed=5), step("bremer_support", fit="@f")],
            "exact_fit_required",
        ),
        refusal("mismatch", [tree, step("stratigraphic_congruence", tree="@t", first={"z": 100})], "tip_mismatch"),
    ]
    batch(
        __file__,
        "phylogenetics",
        "cladistics",
        good,
        bad,
        "Enumerate all four-tip splits, all internal assignments, and every ordered resample of four conflicting "
        "characters. Enumerate all age allocations to a balanced quartet. Hand-read character tokens.",
    )


if __name__ == "__main__":
    main()
