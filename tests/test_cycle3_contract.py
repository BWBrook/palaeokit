"""Contracts added with the Cycle 3 inventory."""

import json
from pathlib import Path
import pickle
import platform

import pytest

import palaeokit as pk
from palaeokit._data import Container
from palaeokit._provenance import _encode, _decode
from palaeokit._registry import maturity_of

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("name", ["tree-pgls", "landmarks-3d", "spectral-redfit", "file-lineage-glm"])
def test_replay_released_cycle_two(name):
    import scipy

    bundle = FIXTURES / "v1.1.0-bundles" / name
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["package"] == "palaeokit 1.1.0"
    assert pk.inspect_bundle(bundle).intact
    recorded_platform = manifest["environment"].get("platform", "")
    same_arch = (
        platform.system() == "Darwin"
        and platform.machine().lower() in ("arm64", "aarch64")
        and recorded_platform.startswith("macOS-")
        and "arm64" in recorded_platform
        and scipy.__version__ == manifest["environment"].get("scipy")
    )
    # Derivative-free 1-D Brent optimization (minimize_scalar) has a ~sqrt(eps) (~1.5e-8)
    # stopping floor under 1-ULP cross-BLAS / cross-libm differences: pgls joint lambda shifts
    # ~1.5e-8 and redfit segment rho shifts ~4.4e-9 (propagating ~1.2e-7 into bias/power).
    # Keep same-platform and non-Brent bundles at the strict default 1e-9 replay tolerance.
    cross_arch_rtol = {"tree-pgls": 1e-7, "spectral-redfit": 1e-6}
    rtol = 1e-9 if same_arch else cross_arch_rtol.get(name, 1e-9)
    result = pk.replay(bundle, rtol=rtol)
    assert result.ok, result.differences
    assert set(result.step_ids) == set(manifest["steps"])
    assert all(previous != actual for previous, actual in result.step_ids.items())
    assert all(item["problem"] == "added" for item in result.added)


def test_shared_definition_is_not_an_independent_comparator():
    hutcheson = next(row for row in pk.describe("diversity_test").variants if row.options.method == "hutcheson")
    assert set(hutcheson.evidence) == {"exact", "definition"}
    assert hutcheson.maturity == maturity_of("diversity_test", hutcheson.options) == "cross-checked"


def test_cycle_three_comparator_scope():
    for name in ("matching_pursuit", "eigenshapes", "fit_spiral", "unitary_associations", "rasc"):
        entry = pk.describe(name)
        assert set(entry.evidence) == {"definition", "exact", "edge"}
        assert entry.maturity == "cross-checked"
        assert all(row.maturity == "cross-checked" for row in entry.variants)
    for name in ("wwz", "two_block_pls", "imbrie_kipp", "cabfac"):
        entry = pk.describe(name)
        assert set(entry.evidence) == {"definition", "exact", "r", "edge"}
        assert entry.maturity == "verified"
    for name in ("stratigraphic_congruence", "mantel_correlogram", "character_bootstrap", "slide_semilandmarks"):
        assert {"r", "exact", "edge"} <= set(pk.describe(name).evidence)
        assert pk.describe(name).maturity == "verified"


def test_character_state_identity_and_input_isolation():
    raw = [["?", "-", "{10}", "(10)"], [0, 0, 1, 1]]
    c = pk.Characters(raw, ["a", "b"], outgroup="a", ordered=[False, True, True, False])
    raw[0][0] = 0
    assert c.values[0] == ("?", "-", "{0,1}", "(0,1)")
    assert c.hash != pk.Characters(raw, ["a", "b"]).hash
    assert c.hash == pk.Characters.from_dict(c.to_dict()).hash
    for change in [dict(weights=[1, 1, 1, 2]), dict(gap="extra_state"), dict(outgroup="b")]:
        assert pk.Characters.from_dict(c.to_dict() | change).hash != c.hash


def test_section_direction_and_absent_endpoints():
    x = pk.Sections([[1], [0], [1]], ["x", "x", "y"], ["a"], direction="top_down")
    assert list(x.blocks()) == [("x", (1, 0)), ("y", (2,))]
    assert x.levels == (1.0, 0.0, 0.0)
    ev = pk.Sections([[None, None], [0, 0]], ["x", "y"], ["a"], layout="events", direction="bottom_up")
    assert ev.values[0] != ev.values[1]
    assert ev.hash != pk.Sections.from_dict(ev.to_dict() | {"values": [[0.0, 0.0], [0.0, 0.0]]}).hash


@pytest.mark.parametrize(
    "obj", [pk.Characters([[0], [1]], ["x", "y"]), pk.Sections([[1]], ["x"], ["t"], direction="top_down")]
)
def test_frozen_specialist_leaf(obj):
    assert not isinstance(obj, Container)
    assert len(obj.hash) == 64
    for obj2 in (pickle.loads(pickle.dumps(obj)), _decode(json.loads(json.dumps(_encode(obj))))):
        assert obj2.hash == obj.hash and obj2.to_dict() == obj.to_dict()
        with pytest.raises(TypeError):
            obj2.values = []
        with pytest.raises(TypeError):
            del obj2.record
        with pytest.raises(TypeError):
            obj2.values[0][0] = 22
    with pytest.raises(pk.PalaeoError):
        type(obj).from_dict(obj.to_dict() | {"unknown": 42})


def test_cycle_two_discovery_positions_and_new_evidence():
    # Measured on 8ba2fb3. Every other query ranked first.
    exceptions = {
        "homogeneity of slopes": 2,
        "estimate lambda for normality": 3,
        "remove linear trend": 2,
        "morphospace variance and range": 2,
        "Brower Simpson comparison": 2,
        "Poisson log link regression": 3,
        "binomial generalized linear model": 2,
        "multivariate mean difference": 2,
        "isometric log ratio": 3,
        "polynomial regression": 3,
        "fit mixture distributions": 2,
        "paired Wilcoxon Monte Carlo": 2,
        "Pagel lambda regression": 2,
        "phylogenetic reduced major axis": 2,
        "species abundance distribution": 3,
        "Preston lognormal abundance": 2,
        "bootstrap descriptive confidence intervals": 2,
    }
    queries = json.loads((FIXTURES / "discovery" / "cycle2.json").read_text(encoding="utf-8"))
    for name, phrases in queries.items():
        for phrase in phrases:
            assert pk.find(phrase).index.index(name) + 1 == exceptions.get(phrase, 1), phrase
    new = json.loads((FIXTURES / "discovery" / "cycle3.json").read_text(encoding="utf-8"))
    # Measured on 8fcab23, retaining both queries under the new ARMA name.
    for name, phrases in new.items():
        for phrase in phrases:
            assert pk.find(phrase).index.index(name) == int(phrase == "principal axis factoring"), phrase
    assert len(new) == 43 and sum(pk.describe(name).maturity == "verified" for name in new) >= 15
    assert all(len(set(phrases)) >= 2 for phrases in new.values())
    assert all(len(pk.describe(name).variants) <= 15 for name in new)


@pytest.mark.parametrize("method", ["nni", "spr", "tbr"])
def test_random_additions_and_consensus_votes_are_bitwise_repeatable(method, tmp_path):
    x = pk.characters([[0, 0], [0, 1], [1, 0], [1, 1], [1, 1]], list("abcde"))
    options = dict(replicates=8, method=method, seed=704)
    for call in (pk.parsimony, pk.character_bootstrap):
        first = call(x, **options)
        again = call(x, **options)
        assert first.record.rng["seed"] == 704
        assert first.record.id == again.record.id
        assert first.to_dict() == again.to_dict()
        assert pk.replay(pk.save(first, tmp_path / first.operation)).ok


@pytest.mark.parametrize("noise", ["inferred", "fixed"])
def test_sampler_trace_and_draws_repeat_and_replay(noise, tmp_path):
    options = dict(max_changes=2, chains=2, steps=200, burn=50, noise=noise, seed=551)
    sample = [[0, 1], [0, 2], [-1, 1], [2, -1], [3, 0], [1, -1]]
    first = pk.changepoints(sample, **options)
    again = pk.changepoints(sample, **options)
    assert first.record.rng["seed"] == 551
    assert first.to_dict() == again.to_dict()
    assert pk.replay(pk.save(first, tmp_path / "sample")).ok


@pytest.mark.parametrize("method", ["level", "event", "interval"])
def test_annealing_paths_repeat_and_replay(method, tmp_path):
    x = pk.sections(
        [[0, 1, 5, 12, 8, 12], [4, 9, 0, 1, 5, 7], [0, 3, 2, 4, 8, 9]],
        list("abc"),
        list("xyz"),
        direction="bottom_up",
        layout="events",
    )
    options = dict(steps=10, trials=30, penalty=method, seed=187)
    first = pk.conop(x, **options)
    again = pk.conop(x, **options)
    assert first.record.rng["seed"] == 187
    assert first.to_dict() == again.to_dict()
    assert pk.replay(pk.save(first, tmp_path / "anneal")).ok


@pytest.mark.parametrize("target", ["two_block_pls", "stratigraphic_congruence"])
def test_small_monte_carlo_tails_against_full_label_space(target, tmp_path):
    # Seven distinct labels. There are 7! = 5040 exact permutations.
    if target == "two_block_pls":
        args = ([[i] for i in range(7)], [[i] for i in (2, 4, 3, 0, 1, 6, 5)])
    else:
        tree = pk.read_newick("(a,(b,(c,(d,(e,(f,g))))));")
        args = (tree, dict(zip("abcdefg", [7, 2, 1, 5, 3, 6, 4])))
    call = getattr(pk, target)
    truth = call(*args, permutations=5040)
    assert truth.exact and truth.permutations == 5040 and truth.record.rng is None
    sample = call(*args, permutations=3999, seed=87)
    assert not sample.exact and sample.record.rng["seed"] == 87
    assert sample.to_dict() == call(*args, permutations=3999, seed=87).to_dict()
    # Five binomial standard errors plus the single Monte Carlo pseudocount.
    se = (truth.p_value * (1 - truth.p_value) / 3999) ** 0.5
    assert abs(sample.p_value - truth.p_value) <= 5 * se + 1 / 4000
    assert pk.replay(pk.save(sample, tmp_path / target)).ok


def test_all_specialist_file_arguments_obey_the_session_root(tmp_path):
    from palaeokit.mcp_server import Session

    root = tmp_path / "session"
    root.mkdir()
    (tmp_path / "elsewhere").write_bytes(b"unused")
    (root / "linked").symlink_to(tmp_path / "elsewhere")
    session = Session(root)
    for op, names in {
        "read_nts": ["source"],
        "read_characters": ["source"],
        "read_sections": ["source", "dictionary", "depths", "events", "sites"],
    }.items():
        schema = session.dispatch("describe", {"operation": op})["arguments"]["properties"]
        for name in names:
            assert "$file" in schema[name]["description"]
            for value in ["../elsewhere", "linked", {"$file": "../elsewhere"}, {"$file": "linked"}]:
                response = session.dispatch("call", {"operation": op, "arguments": {name: value}})
                assert response["code"] == "path_outside_root"
    (root / "table.dat").write_text(". a b\n_0_a-2 1 0\n_0_a-1 0 1")
    args = {"source": {"$file": "table.dat"}, "direction": "top_down"}
    table = session.dispatch("call", {"operation": "read_sections", "arguments": args, "name": "beds"})
    assert table["result"]["kind"] == "sections"
    ua = session.dispatch("call", {"operation": "unitary_associations", "arguments": {"x": "@beds"}})
    assert ua["result"]["n_uas"] == 2
    session.dispatch("bundle", {"action": "save", "path": "specialist"})
    (root / "table.dat").unlink()
    assert session.dispatch("bundle", {"action": "replay", "path": "specialist"})["ok"]
