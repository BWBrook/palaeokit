"""Automatic records, opt-in bundles, offline inspection and numerical replay."""

import json
import warnings

import numpy as np
import pytest

import palaeokit as pk


def pipeline():
    table = pk.counts([[9, 1, 0, 2], [5, 5, 1, 0], [0, 2, 8, 3], [1, 1, 8, 4], [3, 0, 2, 9]], samples=list("abcde"))
    return pk.pcoa(pk.distance(pk.relative(table), "bray_curtis"), dimensions=2)


def test_every_result_carries_a_record_without_being_asked():
    result = pipeline()
    record = result.record
    assert [step.operation for step in record.lineage()] == ["counts", "relative", "distance", "pcoa"]
    assert record.package == f"palaeokit {pk.__version__}" and record.maturity == pk.catalog().row("pcoa")["maturity"]
    assert record.args["dimensions"] == 2 and record.conventions
    leaf = record.lineage()[0]
    assert set(leaf.inputs) == {"x"} and len(leaf.inputs["x"]) == 64
    assert json.dumps(record.to_dict())


def test_record_identity_depends_on_inputs_and_arguments():
    assert pipeline().record.id == pipeline().record.id
    table = pk.counts([[9, 1, 0, 2], [5, 5, 1, 0], [0, 2, 8, 3], [1, 1, 8, 4], [3, 0, 2, 9]], samples=list("abcde"))
    relabelled = pk.counts(table.values, samples=list("vwxyz"))
    ids = {pipeline().record.id, pk.pcoa(pk.distance(pk.relative(table), "bray_curtis"), dimensions=1).record.id,
           pk.pcoa(pk.distance(table, "bray_curtis"), dimensions=2).record.id,
           pk.pcoa(pk.distance(pk.relative(relabelled), "bray_curtis"), dimensions=2).record.id}
    assert len(ids) == 4


def test_defaults_are_resolved_in_the_record():
    result = pk.simpson([4, 4, 2])
    assert result.record.args["form"] == "gini_simpson"
    assert any("gini_simpson" in convention for convention in result.record.conventions)


def test_results_are_immutable():
    result = pipeline()
    with pytest.raises(TypeError):
        result.dimensions = 3
    with pytest.raises(TypeError):
        result.fields["dimensions"] = 3
    with pytest.raises(ValueError):
        result.eigenvalues[0] = 0.0


def test_save_inspect_and_replay_round_trip(tmp_path):
    result = pipeline()
    bundle = pk.save(result, tmp_path / "bundle")
    report = pk.inspect_bundle(bundle)
    assert report.intact and report.n_steps == 4 and list(report.steps["operation"]) == ["counts", "relative", "distance", "pcoa"]
    replayed = pk.replay(bundle)
    assert replayed.ok and list(replayed.steps["status"]) == ["rerun", "rerun", "rerun", "matched"]
    assert result.save(tmp_path / "again") and pk.replay(tmp_path / "again").ok


def test_capture_block_writes_every_step_and_needs_no_paths_in_calls(tmp_path):
    with pk.capture(tmp_path / "run") as run:
        table = pk.counts([[9, 1, 0], [5, 5, 1], [0, 2, 8]])
        pk.shannon(table)
        pk.distance(table, "jaccard")
    assert run.written and len(run.results) == 3
    replayed = pk.replay(run.path)
    assert replayed.ok and set(replayed.steps["status"]) == {"matched"}


def test_tampering_is_detected_offline_and_blocks_replay(tmp_path):
    bundle = tmp_path / "bundle"
    pk.save(pipeline(), bundle)
    target = next((bundle / "results").iterdir())
    target.write_text(target.read_text().replace("0.", "1.", 1))
    report = pk.inspect_bundle(bundle)
    assert not report.intact and report.problems[0]["problem"] == "sha256 mismatch"
    with pytest.raises(pk.PalaeoError) as caught:
        pk.replay(bundle)
    assert caught.value.code == "bundle_corrupt"
    (bundle / "extra.txt").write_text("stray")
    assert {"file": "extra.txt", "problem": "not in manifest"} in pk.inspect_bundle(bundle).problems


def test_replay_reports_a_numerical_difference(tmp_path):
    bundle = tmp_path / "bundle"
    pk.save(pk.shannon(pk.counts([[10, 5, 1]])), bundle)
    stored = next((bundle / "results").iterdir())
    body = json.loads(stored.read_text())
    body["values"][0] += 1e-6
    stored.write_text(json.dumps(body))
    manifest = json.loads((bundle / "manifest.json").read_text())
    import hashlib
    manifest["files"][f"results/{stored.name}"] = {"sha256": hashlib.sha256(stored.read_bytes()).hexdigest(),
                                                   "bytes": stored.stat().st_size}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    report = pk.replay(bundle)
    assert not report.ok and report.differences[0]["field"] == "values"


def test_bundles_are_never_overwritten(tmp_path):
    pk.save(pipeline(), tmp_path / "bundle")
    with pytest.raises(pk.PalaeoError) as caught:
        pk.save(pipeline(), tmp_path / "bundle")
    assert caught.value.code == "bundle_exists"


def test_mutating_an_input_array_after_the_call_is_refused_at_save(tmp_path):
    data = np.arange(60).reshape(6, 10) + 1
    result = pk.shannon(data)
    data[0, 0] = 999
    with pytest.raises(pk.PalaeoError) as caught:
        pk.save(result, tmp_path / "bundle")
    assert caught.value.code == "input_changed"
    assert list((tmp_path / "bundle").iterdir()) == []
    assert pk.replay(pk.save(pk.shannon(data), tmp_path / "bundle")).ok


def test_file_inputs_are_copied_into_the_bundle_and_replay_without_the_source(tmp_path):
    source = tmp_path / "tiny.dat"
    source.write_text(".\tx\ty\tz\na\t3\t0\t1\nb\t2\t2\t4\n")
    result = pk.richness(pk.read_past(source, kind="counts"))
    pk.save(result, tmp_path / "bundle")
    source.unlink()
    assert pk.replay(tmp_path / "bundle").ok


def test_stochastic_calls_draw_and_record_a_seed_and_replay_exactly(tmp_path):
    table = pk.counts([[9, 1, 0, 2], [8, 2, 1, 1], [7, 1, 0, 3], [0, 2, 8, 3], [1, 1, 8, 4], [0, 3, 9, 2]])
    distance = pk.distance(table, "bray_curtis")
    groups = ["a", "a", "a", "b", "b", "b"]
    first = pk.permanova(distance, groups, permutations=9)
    assert first.record.rng["seed_drawn"] is True and isinstance(first.record.rng["seed"], int)
    again = pk.permanova(distance, groups, permutations=9, seed=first.record.rng["seed"])
    assert again.record.rng["seed_drawn"] is False and again.record.id == first.record.id
    assert again.p_value == first.p_value
    pk.save(first, tmp_path / "bundle")
    assert pk.replay(tmp_path / "bundle").ok
    with pytest.raises(pk.PalaeoError) as caught:
        pk.permanova(distance, groups, permutations=9, seed=-1)
    assert caught.value.code == "invalid_seed"


def test_summary_and_to_dict_are_plain_and_complete():
    result = pipeline()
    text = result.summary()
    assert text.startswith("pcoa") and "Record(counts -> relative -> distance -> pcoa" in text
    body = result.to_dict()
    assert json.loads(json.dumps(body))["operation"] == "pcoa" and body["record"]["id"] == result.record.id


def test_unknown_names_point_to_discovery():
    with pytest.raises(AttributeError, match="catalog"):
        pk.no_such_operation
    with pytest.raises(pk.PalaeoError) as caught:
        pk.describe("permanovaa")
    assert caught.value.code == "unknown_operation" and "permanova" in caught.value.hint
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert pk.find("compare groups of samples").index


def test_non_finite_arguments_round_trip_through_a_bundle(tmp_path):
    result = pk.hill(pk.counts([[10, 5, 1]]), q=float("inf"))
    assert result.record.to_dict()["args"]["q"] == {"$float": "inf"}
    assert pk.replay(pk.save(result, tmp_path / "bundle")).ok


@pytest.mark.parametrize("large", [False, True])
def test_ordered_mapping_inputs_keep_distinct_ids_and_replay(tmp_path, large):
    length = 22 if large else 2
    cols = {"a": list(range(length)), "b": list(range(1, length + 1))}
    first = pk.counts(cols)
    second = pk.counts(dict(reversed(cols.items())))
    assert first.hash != second.hash and first.record.inputs["x"] != second.record.inputs["x"]
    assert first.record.id != second.record.id
    assert pk.replay(pk.save([first, second], tmp_path / "ordered")).ok


def test_comparator_requires_exact_integers_and_key_sets():
    from palaeokit._provenance import _compare
    for expected, actual in [([10**12], [10**12 + 1]), ([2**62], [2**62 + 1]),
                             ([float(10**12)], [10**12 + 1]), ([1], [True]),
                             ({"a": 1}, {"a": 1, "b": 2}), ({"a": 1, "b": 2}, {"a": 1})]:
        differences = []
        _compare(expected, actual, [], 1e-9, 1e-12, differences)
        assert differences


def test_deterministic_paths_do_not_draw_entropy(monkeypatch):
    from palaeokit import _registry
    monkeypatch.setattr(_registry, "draw_seed", lambda: pytest.fail("deterministic path drew a seed"))
    x = pk.counts([[4, 1], [2, 3], [1, 4], [4, 2]])
    d = pk.distance(x, "bray_curtis")
    for fn in (lambda: pk.permanova(d, list("aabb"), permutations=24),
               lambda: pk.wa(x, [1, 2, 3, 4], validation="loo"), lambda: pk.accumulation(x)):
        a, b = fn(), fn()
        assert a.record.id == b.record.id and a.record.rng is None and a.record.args["seed"] is None


def test_overlapping_capture_contexts_are_isolated(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    barrier = Barrier(2)

    def worker(i):
        with pk.capture(tmp_path / str(i)) as run:
            barrier.wait(timeout=10)
            result = pk.counts([i, i + 1])
            barrier.wait(timeout=10)
        assert run.results == (result,)
        assert pk.inspect_bundle(run.path).n_steps == 1

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker, [0, 1]))


@pytest.mark.parametrize("defect", ["missing_output", "invalid_input_id", "unknown_input", "external_source",
                                    "record_link", "invalid_member", "manifest_link", "record_digest"])
def test_bundle_declares_and_confines_every_member(tmp_path, defect):
    import hashlib
    from pathlib import Path

    root = Path(pk.save(pk.read_table(b"id,a\nx,2\n", kind="counts"), tmp_path / "bundle"))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    records_path = root / "records.json"
    records = json.loads(records_path.read_bytes())
    if defect == "missing_output":
        name = "results/" + manifest["outputs"][0] + ".json"
        (root / name).unlink()
        del manifest["files"][name]
    elif defect in {"invalid_input_id", "unknown_input", "external_source", "record_digest"}:
        if defect == "record_digest":
            records[0]["maturity"] = "tampered"
        else:
            ref = {"invalid_input_id": {"$input": "not-a-digest"}, "unknown_input": {"$input": "a"*64},
                   "external_source": str(tmp_path / "unsaved.csv")}[defect]
            records[0]["args"]["source"] = ref
        records_path.write_text(json.dumps(records))
        data = records_path.read_bytes()
        manifest["files"]["records.json"] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    elif defect == "record_link":
        dst = tmp_path / "records-copy.json"
        records_path.rename(dst)
        records_path.symlink_to(dst)
    elif defect == "invalid_member":
        manifest["files"]["../unlisted"] = manifest["files"]["records.json"]
    manifest_path.write_text(json.dumps(manifest))
    if defect == "manifest_link":
        dst = tmp_path / "manifest-copy.json"
        manifest_path.rename(dst)
        manifest_path.symlink_to(dst)
        with pytest.raises(pk.PalaeoError, match="manifest"):
            pk.inspect_bundle(root)
    else:
        assert not pk.inspect_bundle(root).intact
    with pytest.raises(pk.PalaeoError) as exc:
        pk.replay(root)
    assert exc.value.code in {"bundle_corrupt", "invalid_bundle"}


@pytest.mark.parametrize("x", [[np.int32(4), np.int32(2)], [np.array([4, 2], dtype=np.int32),
                                                             np.array([3, 9], dtype=np.int32)]])
def test_numpy_scalars_and_rows_in_sequences_replay(tmp_path, x):
    assert pk.replay(pk.save(pk.counts(x), tmp_path / "bundle")).ok


@pytest.mark.parametrize("x", [np.array([[4, 2]], dtype=np.int32), np.array([[1.25]], dtype=np.float32),
                               {"$float": [1.0, None]}, {"$mapping": [1.0, np.nan]}])
def test_small_matrices_and_literal_taxon_names_replay(tmp_path, x):
    assert pk.replay(pk.save(pk.measurements(x, missing="nan"), tmp_path / "bundle")).ok


def test_rational_quantities_keep_their_exact_snapshot(tmp_path):
    from fractions import Fraction
    x = [[Fraction(1, 10**300), Fraction(2, 3)]]
    assert pk.replay(pk.save(pk.abundance(x, basis="quantity"), tmp_path / "bundle")).ok


def test_removing_a_terminal_result_and_its_declarations_is_detected(tmp_path):
    root = tmp_path / "bundle"
    pk.save([pk.counts([1, 2]), pk.counts([3, 4])], root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    name = f"results/{manifest['outputs'].pop()}.json"
    del manifest["files"][name]
    (root / name).unlink()
    (root / "manifest.json").write_text(json.dumps(manifest))
    assert not pk.inspect_bundle(root).intact
    with pytest.raises(pk.PalaeoError, match="refusing to replay"):
        pk.replay(root)


def test_pcoa_replay_tolerates_axis_sign_flip_while_enforcing_gram(tmp_path):
    import hashlib
    bundle = tmp_path / "bundle"
    pk.save(pipeline(), bundle)
    stored = next((bundle / "results").iterdir())
    body = json.loads(stored.read_text(encoding="utf-8"))
    body["scores"]["columns"]["PCo2"] = [-v for v in body["scores"]["columns"]["PCo2"]]
    stored.write_text(json.dumps(body), encoding="utf-8")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"][f"results/{stored.name}"] = {
        "sha256": hashlib.sha256(stored.read_bytes()).hexdigest(),
        "bytes": stored.stat().st_size,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert pk.replay(bundle).ok

    body["scores"]["columns"]["PCo2"][0] += 0.1
    stored.write_text(json.dumps(body), encoding="utf-8")
    manifest["files"][f"results/{stored.name}"] = {
        "sha256": hashlib.sha256(stored.read_bytes()).hexdigest(),
        "bytes": stored.stat().st_size,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = pk.replay(bundle)
    assert not report.ok and report.differences[0]["field"] == "scores.columns.PCo2"
