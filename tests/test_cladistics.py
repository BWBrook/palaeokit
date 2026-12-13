"""Tree, support and ancestral calculations under alternative state codings."""

import json
from itertools import permutations, product

import numpy as np
import pytest

import palaeokit as pk
from palaeokit._tree_search import HEURISTIC, neighbours


def test_topological_neighbourhoods_and_complete_quartet():
    # Unrooted, n=7: 2(n-3) distinct NNI, 2(n-3)(2n-7) SPR.
    t = (((1, 2), 3), (4, (5, 6)))
    nni, spr, tbr = (set(neighbours(t, k)) - {t} for k in HEURISTIC)
    assert nni < spr < tbr
    assert (len(nni), len(spr)) == (8, 56)
    assert all(len(set(neighbours(((1, 2), 3), k)) - {((1, 2), 3)}) == 2 for k in HEURISTIC)


def test_ordered_g_noncontiguous_uncertainty_and_gap():
    # Unordered star bound 4, ordered median cost 9. Missing imposes no step.
    c = pk.characters([[v] for v in [0, 0, 1, 3, 3, 4, "?"]], list("abcdefg"))
    ordered = pk.parsimony(c, method="exhaustive", model="wagner")
    assert ordered.maximum == max(ordered.distribution["length"]) == 9
    assert pk.parsimony(c, model="fitch").maximum == 4
    for gap, expected in [("missing", 1), ("extra_state", 2)]:
        g = pk.characters([[v] for v in [0, 1, "-", "?"]], list("abcd"), gap=gap)
        assert pk.parsimony(g).length == expected
    c = pk.characters([[v] for v in ["{02}", 1, 0, 2]], list("abcd"), ordered=True)
    fit = pk.parsimony(c, method="exhaustive")
    observed = []
    for partner in (1, 2, 3):
        observed.append(
            min(
                abs(a - b) + abs(a - v) + sum(abs((a if i == partner else b) - s) for i, s in enumerate([1, 0, 2], 1))
                for a, b, v in product(range(3), range(3), [0, 2])
            )
        )
    assert sorted(observed) == np.repeat(fit.distribution["length"], fit.distribution["count"]).tolist()


def test_accelerated_trace_and_split_evidence_have_parentage(tmp_path):
    x = pk.characters([[0, 0], [0, 1], [1, 0], [1, 1]], list("abcd"), names=["a", "b"])
    fit = pk.parsimony(x)
    assert fit.n_trees == 2
    for rule in ("strict", "majority"):
        consensus = pk.consensus(fit, rule=rule)
        assert consensus.accepted == (("b", "c", "d"),)
        assert consensus.record.parents["fit"].id == fit.record.id
    assert list(pk.bremer_support(fit).clades["decay"]) == [0, 0]
    r = pk.ancestral_states(fit)
    assert sum(r.ambiguous["a"]) + sum(r.ambiguous["b"]) > 0
    assert r.steps == fit.best_length == 3
    assert pk.replay(r.save(tmp_path / "recon")).ok
    for event in r.apomorphies:
        assert event.ancestral != event.derived
        assert event.derived in r.possible[event.character][event.child]


def test_resampling_contributes_one_consensus_vote():
    # Two incompatible binary splits: aa and bb get 1/4 each. The two
    # equiprobable mixed draws are exactly tied, voting for neither split.
    x = pk.characters([[0, 0], [0, 1], [1, 0], [1, 1]], list("abcd"))
    n = 1000
    boot = pk.character_bootstrap(x, replicates=n, seed=911)
    assert sum(boot.clades["count"][:-1]) == boot.tree_counts.count(1)
    assert boot.clades["count"][-1] == n
    np.testing.assert_allclose(boot.clades["frequency"][:-1], 0.25, atol=5 * np.sqrt(0.25 * 0.75 / n), rtol=0)


def test_bremer_subtraction_precedes_rounding_the_absolute_lengths():
    # A singleton adds 10^18 to all trees. The first character costs one
    # on ab|cd and two on both remaining topologies.
    x = pk.characters([[0, 0], [0, 1], [1, 1], [1, 1]], list("abcd"), weights=[1.0, 10**18])
    result = pk.bremer_support(pk.parsimony(x))
    assert result.best_length == 10**18 + 1
    assert result.clades["constrained_length"][0] == 10**18 + 2
    assert result.clades["decay"].tolist() == [1.0]


@pytest.mark.parametrize("w", [2**53, 2**63, 10**400, 10**5000], ids=["binary64", "int64", "overflow", "huge"])
def test_consecutive_integer_weights_preserve_topology_and_decay(w, tmp_path):
    rows = [[0, 0], [0, 1], [1, 0], [1, 1]]
    tied = pk.characters(rows, list("abcd"), weights=[w, w])
    x = pk.characters(rows, list("abcd"), weights=[w, w + 1])
    assert x.hash != tied.hash and x.record.id != tied.record.id
    assert pk.parsimony(tied).n_trees == 2
    restored = pk.Characters.from_dict(json.loads(json.dumps(x.to_dict())))
    assert restored.hash == x.hash and restored.weights == (w, w + 1)
    for method in ("exhaustive", "branch_and_bound"):
        fit = pk.parsimony(x, method=method)
        assert fit.n_trees == 1 and fit.best_length == 3 * w + 1
        assert fit.members[0] == ("b", "d")
        if method == "exhaustive":
            assert fit.distribution["length"].tolist() == [3 * w + 1, 3 * w + 2, 4 * w + 2]
        support = pk.bremer_support(fit)
        assert support.clades["decay"].tolist() == [1.0]
        assert support.clades["constrained_length"][0] == 3 * w + 2
        assert "best_length" in fit.summary() and "decay" in support.summary()
    assert pk.replay(pk.save([fit, support, pk.parsimony(restored)], tmp_path / "weights")).ok


def test_mixed_large_and_fractional_scores_round_trip(tmp_path):
    from fractions import Fraction

    w = 10**5000
    x = pk.characters([[0, 0], [0, 1], [1, 0], [1, 1]], list("abcd"), weights=[w, 0.125])
    fit = pk.parsimony(x, method="tbr", replicates=3, seed=91)
    assert fit.replicate_lengths == (Fraction(4 * w + 1, 4),) * 3
    assert "replicate_lengths" in fit.summary()
    boot = pk.character_bootstrap(x, replicates=16, seed=9)
    assert set(boot.replicate_lengths) == {0.25, 2 * w, fit.best_length}
    assert "replicate_lengths" in boot.summary()
    close = pk.characters(x.values, x.taxa, weights=[w, Fraction(8 * w + 1, 8)])
    restored = pk.Characters.from_dict(json.loads(json.dumps(close.to_dict())))
    assert restored.weights == close.weights
    support = pk.bremer_support(pk.parsimony(close))
    assert support.clades["decay"].tolist() == [0.125]
    assert pk.replay(pk.save([fit, boot, support], tmp_path / "mixed")).ok


@pytest.mark.parametrize("bad", [float(2**53 + 1), np.float32(2**24), np.inf, np.nan, -1, True])
def test_unsafe_weights_refused_before_scoring(bad):
    with pytest.raises(pk.PalaeoError) as exc:
        pk.characters([[0], [0], [1]], list("abc"), weights=[bad])
    assert exc.value.code == "invalid_weights"


def test_wagner_disjoint_states_and_degenerate_scores():
    x = pk.characters([["{02}"], [1], [1], [1]], list("abcd"), ordered=True)
    fit = pk.parsimony(x, method="exhaustive")
    assert fit.n_trees == 3 and fit.length == fit.minimum == fit.maximum == 1
    assert fit.ri is fit.rc is fit.ci_informative is fit.g1 is None
    assert pk.ancestral_states(fit).possible["1"][0] == ("0", "2")
    for cell in ("?", "-", 0):
        fit = pk.parsimony(pk.characters([[cell]] * 4, list("abcd")), method="exhaustive")
        assert fit.length == 0 and fit.n_trees == 3
        assert fit.ci is fit.ri is fit.rc is fit.g1 is None
        assert pk.bremer_support(fit).clades["decay"].tolist() == [0, 0, 0]


def test_congruence_ties_and_fixed_root():
    tree = pk.read_newick("(a,((b,c),(d,e)));", rooted=True)
    fit = pk.stratigraphic_congruence(tree, dict(zip("abcde", [50, 40, 30, 20, 10])))
    assert fit.sci == 2 / 3 and fit.mig == 50
    ladder = pk.read_newick("(a,(b,(c,(d,e))));", rooted=True)
    assert pk.stratigraphic_congruence(ladder, dict(zip("abcde", [50, 40, 30, 20, 10]))).sci == 1
    assert pk.stratigraphic_congruence(ladder, dict(zip("abcde", [10, 20, 30, 40, 50]))).sci == 0
    assert pk.stratigraphic_congruence(tree, dict(zip("abcde", [50, 40, 30, 40, 10]))).sci == 1
    tied = pk.stratigraphic_congruence(tree, dict.fromkeys("abcde", 20))
    assert tied.sci == 1 and tied.mig == tied.gmin == tied.gmax == 0
    assert tied.ger is tied.msm_star is None
    assert {d.code for d in tied.diagnostics} == {"degenerate_ages"}
    with pytest.raises(pk.PalaeoError) as exc:
        pk.stratigraphic_congruence(pk.read_newick("(a,b,c);", rooted=True), dict.fromkeys("abc", 1))
    assert exc.value.code == "unresolved_tree"


def test_exact_budget_exhaustion_never_returns_an_optimum():
    c = pk.characters([[0], [0], [1], [1]], list("abcd"))
    fit = pk.parsimony(c)
    original = pk.limits()
    try:
        pk.limits(search_nodes=1)
        for target in [
            lambda: pk.parsimony(c, method="exhaustive"),
            lambda: pk.parsimony(c),
            lambda: pk.bremer_support(fit),
            lambda: pk.character_bootstrap(c, replicates=2),
        ]:
            with pytest.raises(pk.PalaeoError) as exc:
                target()
            assert exc.value.code == "resource_limit"
        pk.limits(search_nodes=1000, retained_trees=1)
        with pytest.raises(pk.PalaeoError) as exc:
            pk.parsimony(pk.characters([[0]] * 5, list("abcde")))
        assert exc.value.code == "resource_limit"
    finally:
        pk.limits(**original)


@pytest.mark.parametrize("method", HEURISTIC)
def test_heuristic_recovers_multistate_optimum_and_replays(method, tmp_path):
    x = pk.characters(
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 2, 1], [1, 2, 1]],
        list("abcdef"),
        ordered=[False, True, False],
        weights=[0.5, 2, 1],
    )
    opt = pk.parsimony(x, method="exhaustive")
    fit = pk.parsimony(x, method=method, replicates=3, seed=846)
    assert fit.best_length == opt.best_length and not fit.exact and not fit.truncated
    assert fit.record.rng["seed"] == 846
    assert pk.replay(fit.save(tmp_path / "fit")).ok


def test_age_test_direction_and_random_schedule(tmp_path):
    t = pk.read_newick("(a,(b,(c,d)));")
    x = dict(a=10, b=9, c=8, d=7)
    good = pk.stratigraphic_congruence(t, x, permutations=24)
    assert good.exact and good.ger == good.msm_star == good.sci == 1
    bad = pk.stratigraphic_congruence(t, dict(a=7, b=8, c=9, d=10), permutations=12, seed=64)
    assert not bad.exact and bad.ger == bad.sci == 0
    assert good.p_value < bad.p_value == 1
    assert pk.replay(bad.save(tmp_path / "test")).ok


def test_ghost_permutations_are_distinct_assignments_even_for_tied_ages():
    tree = pk.read_newick("(a,(b,(c,d)));")
    for unit in [1.0, 1e-10]:
        assignments = set(permutations([8, 8, 4, 1]))

        def total(a, b, c, d):
            return abs(a - max(b, c, d)) + abs(b - max(c, d)) + abs(c - d)

        null = sorted(total(*ages) for ages in assignments)
        for values in assignments:
            first = {k: v * unit for k, v in zip("abcd", values)}
            result = pk.stratigraphic_congruence(tree, first, permutations=12)
            assert result.exact and result.permutations == len(assignments)
            np.testing.assert_allclose(np.sort(result.null_mig) / unit, null, rtol=1e-14)
            assert result.p_value == sum(s <= total(*values) for s in null) / len(null)


def test_clade_plots_keep_the_frozen_tree_structure():
    plt = pytest.importorskip("matplotlib.pyplot")
    x = pk.characters([[0], [0], [1], [1]], list("abcd"))
    fit = pk.parsimony(x)
    for result in (fit, pk.consensus(fit), pk.bremer_support(fit), pk.character_bootstrap(x, replicates=4, seed=99)):
        fig, ax = result.plot()
        assert ax.texts and fit.tree.hash == result.tree.hash
        plt.close(fig)


def test_interleaved_state_case_and_declared_dimensions():
    text = """#NEXUS
BEGIN TAXA;
 DIMENSIONS NTAX=2;
 TAXLABELS 'Sp A' spB;
END;
BEGIN CHARACTERS;
 DIMENSIONS NCHAR=4;
 FORMAT DATATYPE=STANDARD MISSING=N GAP=~ SYMBOLS="a b" INTERLEAVE;
 CHARLABELS A B C D;
 MATRIX
 'Sp A' an
 spB ~{Ab}

 AB
 ba
 ;
END;"""
    c = pk.read_characters(text)
    assert c.taxa == ("Sp A", "spB")
    assert c.values == (("A", "?", "A", "B"), ("-", "{A,B}", "B", "A"))
    assert c.alphabets == (("A", "B"),) * 4
    case = text.replace('SYMBOLS="a b"', 'RESPECTCASE SYMBOLS="a b A B n"')
    assert pk.read_characters(case).values[0] == ("a", "n", "A", "B")
    for extra in [text.replace("NCHAR=4", "NTAX=3 NCHAR=4"), text.replace("MATRIX", "MATRIX a 0; MATRIX")]:
        with pytest.raises(pk.PalaeoError) as exc:
            pk.read_characters(extra)
        assert exc.value.code == "invalid_character_file"
    with pytest.raises(pk.PalaeoError) as exc:
        pk.read_characters("xread 1 1\nA 0;\nxread 1 1\nB 1;", format="tnt")
    assert exc.value.code == "invalid_character_file"
