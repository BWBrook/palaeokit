"""The immutable topology and its tagged provenance representation."""

import json
import pickle

import pytest

from palaeokit import PalaeoError, Tree
from palaeokit._provenance import _decode, _encode
from palaeokit._result import Record


def test_rooted_identity_survives_tip_internal_and_edge_reordering():
    first = Tree(["c", "a", "b"], [(17, 2, None), (12, 0, 2), (12, 17, 3), (17, 1, 0)],
                 rooted=True, node_labels={12: "crown", 17: "ab"})
    second = Tree(["a", "b", "c"], [(8, 0, -0.0), (8, 1, None), (7, 8, 3), (7, 2, 2)],
                  rooted=True, root=7, node_labels={7: "crown", 8: "ab"})
    assert first.hash == second.hash and first.to_dict() == second.to_dict()
    assert first.tip_labels == ("a", "b", "c")
    assert first.root == 3 and first.node_labels == ((3, "crown"), (4, "ab"))
    assert first.edges == ((3, 4, 3.0), (4, 0, 0.0), (4, 1, None), (3, 2, 2.0))
    changed = first.to_dict()
    changed["edges"][2][2] = 0.0
    assert Tree.from_dict(changed).hash != first.hash
    assert first.edges[2][2] is None


def test_unrooted_identity_is_independent_of_direction_with_a_distinct_rooted_state():
    tips = ["z", "x", "a", "y"]
    edges = [(9, 0, 1), (9, 8, 5), (8, 1, 3), (8, 2, 2), (9, 3, 4)]
    left = Tree(tips, edges, rooted=False)
    right = Tree(["a", "x", "y", "z"], [(0, 17, 2), (17, 22, 5), (22, 2, 4), (1, 17, 3),
                                         (3, 22, 1)], rooted=False)
    assert left.hash == right.hash
    assert left.hash != Tree(tips, edges, rooted=True).hash
    assert Tree(["b", "a"], [(0, 1, None)], rooted=False).edges == ((0, 1, None),)
    single = Tree(["a"], [], rooted=True)
    assert single.root == 0 and single.edges == ()


@pytest.mark.parametrize(("tips", "edges", "options", "code"), [
    ([], [], {}, "invalid_tree"),
    (["A", "A"], [], {}, "duplicate_tip"),
    (["A", "  "], [], {}, "invalid_tree_label"),
    (["A", "B"], [(2, 0, 1), (2, 1, -0.1)], {}, "invalid_branch_length"),
    (["A", "B"], [(2, 0, 1), (2, 1, float("nan"))], {}, "invalid_branch_length"),
    (["A"], [(1, 0, float("inf"))], {}, "invalid_branch_length"),
    (["A"], [(1, 0, True)], {}, "invalid_branch_length"),
    (["A", "B"], [(2, 0, 1)], {}, "invalid_tree"),
    (["A", "B"], [(2, 0, 1), (2, 1, 1), (0, 2, 1)], {}, "invalid_tree"),
    (["A", "B"], [(2, 0, 1), (2, 1, 1)], {"root": 1}, "invalid_tree"),
    (["A", "B"], [(0, 1, 1)], {"rooted": False, "root": 0}, "invalid_tree"),
    (["A", "B"], [(2, 0, 1), (2, 1, 1)], {"node_labels": {0: "tip"}}, "invalid_tree"),
    (["A"], [(1, 0, 1)], {"node_labels": [(1, "p"), (1, "q")]}, "invalid_tree"),
])
def test_refuses_invalid_topology_or_lengths(tips, edges, options, code):
    with pytest.raises(PalaeoError) as raised:
        Tree(tips, edges, **{"rooted": True, **options})
    assert raised.value.code == code


def test_deep_immutability_codec_and_pickle_with_provenance():
    tips = ["a", "b"]
    edges = [[2, 0, 2.0], [2, 1, None]]
    values = [7]
    note = {"code": "example", "message": "Example", "details": {"values": values}}
    tree = Tree(tips, edges, rooted=True, stem_length=1.5, diagnostics=[note])
    record = Record.build("example", "verified", {}, (), {}, None, {}, {})
    recorded = tree._with_record(record)
    tips.append("c")
    edges[0][2] = 5
    values.append(4)
    assert tree.diagnostics[0].details["values"] == (7,)
    with pytest.raises(TypeError):
        tree.root = 0
    with pytest.raises(TypeError):
        del tree.root
    data = json.loads(json.dumps(_encode(tree), allow_nan=False))
    assert data["type"] == "tree"
    assert _decode(data).hash == tree.hash == recorded.hash
    assert tree.operation is None and tree.record is None
    loaded = pickle.loads(pickle.dumps(recorded))
    assert loaded.record.id == record.id and loaded.operation == "example" and loaded.hash == tree.hash
    data["state"]["root"] = 0
    with pytest.raises(PalaeoError):
        _decode(data)
