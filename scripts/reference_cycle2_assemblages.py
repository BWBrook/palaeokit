"""Elementary count, hierarchy and finite-population examples for Cycle 2 diversity."""

import math

from reference_cycle2_data import reference, table, write


def main():
    cases, edges = [], []

    def add(name, tag, x, args, expected, **kwargs):
        cases.append(reference(name, tag, {"x": "@x", **args}, expected, prepare=table(x, "counts", **kwargs)))

    add(
        "incidence_richness",
        "three-quadrats",
        [[1, 1, 0], [1, 0, 1], [1, 0, 0]],
        {},
        {"observed": 3, "chao2": 11 / 3, "jack1": 13 / 3, "jack2": 5, "bootstrap": 3 + 16 / 27},
    )
    add(
        "she",
        "cumulative-frequencies",
        [[2, 0, 0], [0, 1, 1]],
        {},
        {
            "table.richness": [1, 3],
            "table.shannon": [0, 1.5 * math.log(2)],
            "table.ln_e": [0, 1.5 * math.log(2) - math.log(3)],
        },
    )
    add(
        "taxonomic_distinctness",
        "three-taxon-tree",
        [[2, 1, 1]],
        {"taxonomy": {"a": ["G", "F"], "b": ["G", "F"], "c": ["H", "F"]}},
        {
            "table.delta": [4 / 3],
            "table.delta_star": [8 / 5],
            "table.delta_plus": [5 / 3],
            "table.lambda_plus": [2 / 9],
        },
        taxa=["a", "b", "c"],
    )
    for method, stat, var in [
        ("hutcheson", (0.125 - math.log(2)) * math.sqrt(32), 1 / 32),
        ("brower", math.sqrt(6), 1 / 24),
    ]:
        add(
            "diversity_test",
            "monospecific-" + method,
            [[4, 0], [2, 2]],
            {"method": method},
            {"statistic": stat, "df": 4, "variances": [0, var]},
        )
    # Of C(8,4)=70 equally likely allocations, 30 put both rare individuals in the same sample.
    add(
        "diversity_test",
        "exact-fixed-margins",
        [[4, 0], [2, 2]],
        {"method": "permutation", "permutations": 99},
        {"p_value": 30 / 70, "permutations": 70},
    )
    add(
        "sad_fit",
        "geometric-exact",
        [[8, 4, 2, 1]],
        {"model": "geometric"},
        {"parameters.ratio": 0.5, "table.expected": [8, 4, 2, 1]},
    )
    add(
        "sad_fit",
        "macarthur-third",
        [[3, 2, 1]],
        {"model": "broken_stick"},
        {"table.expected": [11 / 3, 5 / 3, 2 / 3]},
    )
    add(
        "sad_fit",
        "three-octaves",
        [[1, 2, 4]],
        {"model": "lognormal"},
        {"parameters.mean_log2": 1, "table.expected.0": 1.5},
    )
    add("simpson", "unbiased-pairs", [[2, 2]], {"form": "unbiased"}, {"value": 2 / 3})
    names = ["squares", "ichao1", "margalef", "menhinick", "pielou_j", "buzas_gibson", "brillouin", "chao_shen"]
    n = 6
    p = [1 / 6, 2 / 6, 3 / 6]
    h = -sum(pi * math.log(pi) for pi in p)
    covp = [pi * (1 - 1 / n) for pi in p]
    vals = [
        3 + 14 / 33,
        3 + 5 / 12 + 1 / 8 * 0.7,
        2 / math.log(6),
        3 / math.sqrt(6),
        h / math.log(3),
        math.exp(h) / 3,
        math.log(60) / 6,
        -sum(z * math.log(z) / (1 - (1 - z) ** 6) for z in covp),
    ]
    add(
        "diversity",
        "eight-alpha-indices",
        [[1, 2, 3]],
        {"indices": names},
        {"table." + k: [v] for k, v in zip(names, vals)},
    )
    add(
        "diversity",
        "analytical-90",
        [[2, 2]],
        {"indices": ["shannon"], "ci": 0.9, "interval": "analytical"},
        {"table.shannon_lower": [math.log(2) - 1.6448536269514722 / math.sqrt(32)]},
    )
    for q, v in [(1, 2 ** (2 / 3)), (2, 1.5)]:
        add("rarefy", f"hill-order-{q}", [[2, 2]], {"sizes": [2], "q": q}, {"estimates.hill": [v], "value": v})
    # At the reference endpoint all three species have inclusion probability one.
    add(
        "rarefy",
        "coleman-unconditional",
        [[1, 1, 2]],
        {"sizes": [4], "unconditional": True},
        {"estimates.unconditional_variance": [3 - 9 / 4.5]},
    )
    for name, v in [("wilson_shmida", 2), ("mourelle", 1), ("harrison_1", 1)]:
        add(
            "beta_diversity",
            "disjoint-gradient-" + name,
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            {"index": name},
            {"value": v},
        )
    add(
        "hill",
        "one-taxon-bootstrap",
        [[6]],
        {"q": 1, "ci": 0.95, "n_boot": 12, "seed": 17},
        {"value": 1, "lower": [[1]], "upper": [[1]]},
    )
    for name, x, args, code in [
        ("incidence_richness", [[1, 1]], {}, "insufficient_samples"),
        ("she", [[0, 0], [1, 1]], {}, "empty_samples"),
        ("sad_fit", [[0, 3]], {}, "insufficient_taxa"),
        ("diversity_test", [[1, 2]], {}, "sample_count"),
        ("taxonomic_distinctness", [[1, 2]], {"taxonomy": {}}, "taxon_mismatch"),
    ]:
        edges.append(reference(name, code, {"x": "@x", **args}, prepare=table(x, "counts"), raises=code))
    write(
        "diversity",
        "cycle2-assemblages",
        "exact",
        {
            "generator": "scripts/reference_cycle2_assemblages.py",
            "kind": "finite counts and closed forms",
            "note": "Three quadrats, a three-tip taxonomic hierarchy, all 70 fixed-margin allocations and enumerated hypergeometric draws of two from four.",
        },
        cases,
    )
    write("diversity", "cycle2-assemblages", "edge", {"kind": "domain and taxon alignment refusals"}, edges)


if __name__ == "__main__":
    main()
