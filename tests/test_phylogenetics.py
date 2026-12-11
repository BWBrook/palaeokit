"""Tree transformations, comparative models and native-bundle round trips."""

import json

import numpy as np
import pytest

import palaeokit as pk


def test_newick_annotations_quotes_orientation_and_missing_lengths():
    tree = pk.read_newick(b"[&ROOTED](('a''s':0,B_c:1.25e-1)inner[example],D:2)root:1;")
    assert tree.rooted and tree.tip_labels == ("B_c", "D", "a's")
    assert tree.stem_length == 1 and sorted(dict(tree.node_labels).values()) == ["inner", "root"]
    assert None in [edge[2] for edge in tree.edges] and 0.0 in [edge[2] for edge in tree.edges]
    for data in (b"('abc);",b"A:;",b"((A,B);",b"(A,B);(C,D);",b"(A,B,);",b"(A,B)[unfinished;"):
        with pytest.raises(pk.PalaeoError) as raised:
            pk.read_newick(data)
        assert raised.value.code in ("invalid_branch_length","invalid_newick")
    with pytest.raises(pk.PalaeoError, match="rooting"):
        pk.read_newick(b"[&U](A,B);", rooted=True)
    assert pk.read_newick(b"[&U](B:1,(A:1,D:1):2,C:1);").hash == pk.read_newick(
        b"((D:1,A:1):1,(B:1,C:1):1);", rooted=False).hash


def test_tree_bundle_for_both_produced_and_external_trees(tmp_path):
    source = tmp_path / "tree.nwk"
    source.write_text("[&R]((D:1,C:1):1,(B:1,A:1):1);\n")
    t = pk.read_newick(source)
    traits = pk.measurements({"x": [2,0,1,3], "y": [1,0,2,5]},samples=list("CABD"))
    out = pk.pgls(t,traits)
    folder = tmp_path / "lineage"
    pk.save([t, out], folder)
    source.unlink()
    assert pk.replay(folder).ok and out.record.parents["tree"].id == t.record.id
    leaf = pk.Tree.from_dict(t.to_dict())
    folder = tmp_path / "leaf"
    pk.pic(leaf,traits).save(folder)
    archive = json.loads((folder/"inputs"/(leaf.hash+".json")).read_text())
    assert archive["type"] == "tree" and pk.replay(folder).ok


def test_exact_ids_zero_variance_and_resource_guards():
    star = pk.read_newick(b"[&R](a:1,b:2,c:3);")
    wrong = pk.measurements({"x":[1,2,3], "y":[2,1,3]},samples=["a","b","C"])
    with pytest.raises(pk.PalaeoError) as raised:
        pk.pgls(star, wrong)
    assert raised.value.code == "tip_mismatch" and raised.value.details == {"missing":["c"],"extra":["C"]}
    traits = pk.measurements({"x":[1,2,3],"y":[2,1,3]},samples=["a","b","c"])
    with pytest.raises(pk.PalaeoError) as raised:
        pk.pic(pk.read_newick(b"[&R]((a:0,b:0):1,c:1);"), traits)
    assert raised.value.code == "zero_contrast_variance"
    before = pk.limits()
    d = pk.as_distance([[0,1,2],[1,0,1],[2,1,0]])
    try:
        pk.limits(matrix_bytes=8)
        for func, args in [(pk.pgls,(star,traits)),(pk.kmedoids,(d,2)),(pk.neighbor_joining,(d,))]:
            with pytest.raises(pk.PalaeoError) as raised:
                func(*args)
            assert raised.value.code == "resource_limit"
    finally:
        pk.limits(**before)


def test_non_ultrametric_independence_is_weighted_least_squares():
    t = pk.read_newick(b"[&R](a:1,b:2,c:3,d:4);")
    x = np.array([1,2,4,6])
    y = np.array([2,1,3,8])
    m = pk.measurements({"x":x,"y":y},samples=list("abcd"))
    result = pk.pgls(t,m,lambda_=0)
    d = np.column_stack((np.ones(4),x)) / np.sqrt(np.arange(1,5))[:,None]
    b = np.linalg.lstsq(d,y/np.sqrt(np.arange(1,5)),rcond=None)[0]
    np.testing.assert_allclose([result.intercept,result.slope], b, rtol=1e-12)
    assert result.lambda_estimates.residual is None


def test_tree_plot_uses_topology_axis_for_missing_lengths():
    plt = pytest.importorskip("matplotlib.pyplot")
    tree = pk.read_newick(b"[&U](a,b,c);")
    fig, ax = tree.plot()
    assert len(ax.get_yticklabels()) == 3 and "Edges" in ax.get_xlabel()
    plt.close(fig)


def test_negative_final_limb_is_transferred_to_the_joined_sister():
    d = pk.as_distance([[0,10,2],[10,0,2],[2,2,0]],samples=list("ABC"))
    tree = pk.neighbor_joining(d)
    assert tree.edges == ((3,0,2.),(3,1,5.),(3,2,0.))
    assert tree.diagnostics[0].code == "negative_limbs_clamped"
