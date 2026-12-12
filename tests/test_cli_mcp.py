"""The thin CLI, the generated MCP surface, root confinement and import hygiene."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

import palaeokit as pk
from palaeokit.cli import main
from palaeokit.mcp_server import Session, tool_definitions

STEPS = [{"id": "c", "op": "counts", "args": {"x": [[9, 1, 0], [5, 5, 1], [0, 2, 8]], "samples": ["a", "b", "c"]}},
         {"id": "d", "op": "distance", "args": {"x": "@c", "method": "bray_curtis"}},
         {"id": "h", "op": "shannon", "args": {"x": "@c"}}]


def test_cli_discovery(capsys):
    assert main(["catalog", "--domain", "diversity"]) == 0 and "shannon" in capsys.readouterr().out
    assert main(["find", "dissimilarity", "between", "samples"]) == 0 and "distance" in capsys.readouterr().out
    assert main(["describe", "distance"]) == 0
    out = capsys.readouterr().out
    assert "distance(x, method" in out and "Conventions:" in out
    assert main(["guide"]) == 0 and "palaeokit" in capsys.readouterr().out
    assert main(["--json", "catalog"]) == 0 and "index" in json.loads(capsys.readouterr().out)


def test_cli_run_save_inspect_replay(tmp_path, capsys):
    steps = tmp_path / "steps.json"
    steps.write_text(json.dumps(STEPS))
    assert main(["--json", "run", str(steps), "--save", str(tmp_path / "bundle")]) == 0
    assert json.loads(capsys.readouterr().out)["operation"] == "shannon"
    assert main(["inspect", str(tmp_path / "bundle")]) == 0 and "intact: True" in capsys.readouterr().out
    assert main(["replay", str(tmp_path / "bundle")]) == 0 and "ok: True" in capsys.readouterr().out
    results = sorted((tmp_path / "bundle" / "results").iterdir())
    results[0].write_text("{}")
    assert main(["inspect", str(tmp_path / "bundle")]) == 1


def test_cli_refusals_are_coded(tmp_path, capsys):
    steps = tmp_path / "steps.json"
    steps.write_text(json.dumps([{"op": "counts", "args": {"x": [[0.5, 0.5]]}}]))
    assert main(["run", str(steps)]) == 2
    assert "error [invalid_count]" in capsys.readouterr().err
    assert main(["describe", "nothing_like_this"]) == 2


def test_mcp_tools_are_few_and_generated_from_the_registry():
    tools = {tool["name"]: tool for tool in tool_definitions()}
    assert sorted(tools) == ["bundle", "call", "catalog", "describe", "find", "get", "guide"]
    assert tools["call"]["inputSchema"]["properties"]["operation"]["enum"] == sorted(pk.catalog().index)


def test_mcp_describe_schema_comes_from_the_typed_signature(tmp_path):
    described = Session(tmp_path).dispatch("describe", {"operation": "distance"})
    schema = described["arguments"]
    assert schema["required"] == ["x", "method"] and "bray_curtis" in schema["properties"]["method"]["enum"]
    assert described["maturity"] == pk.catalog().row("distance")["maturity"] and described["conventions"]
    clr = Session(tmp_path).dispatch("describe", {"operation": "clr"})["arguments"]["properties"]
    assert clr["zeros"] == {"enum": ["error", "pseudocount", "multiplicative"], "default": "error"}


def test_mcp_call_chain_get_and_bundle(tmp_path):
    session = Session(tmp_path)
    table = session.dispatch("call", {"operation": "counts", "arguments": STEPS[0]["args"], "name": "c"})
    assert table["handle"] == "c" and table["result"]["kind"] == "counts"
    distance = session.dispatch("call", {"operation": "distance", "arguments": {"x": "@c", "method": "bray_curtis"}})
    assert distance["handle"] == "r2" and "bray_curtis" in distance["summary"]
    row = session.dispatch("get", {"handle": "r2", "field": "values.0"})
    assert row["length"] == 3 and row["items"][0] == 0.0
    saved = session.dispatch("bundle", {"action": "save", "path": "out/bundle"})
    assert saved == {"bundle": "out/bundle"}
    assert session.dispatch("bundle", {"action": "inspect", "path": "out/bundle"})["intact"] is True
    assert session.dispatch("bundle", {"action": "replay", "path": "out/bundle"})["ok"] is True


def test_mcp_refusals_and_root_confinement(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.dat").write_text(".\tx\ns\t1\n")
    (root / "escape").symlink_to(outside, target_is_directory=True)
    (root / "ok.dat").write_text(".\tx\ty\ns1\t1\t2\ns2\t3\t4\n")
    session = Session(root)
    read = lambda path: session.dispatch("call", {"operation": "read_past", "arguments": {"source": {"$file": path}, "kind": "counts"}})
    assert read("ok.dat")["result"]["samples"] == ["s1", "s2"]
    for path in (str(outside / "secret.dat"), "escape/secret.dat", "../outside/secret.dat"):
        assert read(path)["code"] == "path_outside_root"
    assert session.dispatch("bundle", {"action": "save", "path": "../elsewhere"})["code"] == "path_outside_root"
    assert session.dispatch("bundle", {"action": "inspect", "path": "escape"})["code"] == "path_outside_root"
    assert session.dispatch("call", {"operation": "counts", "arguments": {"x": [[0.5]]}})["code"] == "invalid_count"
    assert session.dispatch("call", {"operation": "shannon", "arguments": {"x": {"$file": "ok.dat"}}})["code"] == "invalid_argument"
    assert session.dispatch("call", {"operation": "distance", "arguments": {"x": "@nope", "method": "jaccard"}})["code"] == "unknown_reference"
    assert session.dispatch("call", {"operation": "not_an_operation"})["code"] == "unknown_operation"
    assert session.dispatch("launch", {})["code"] == "unknown_tool"
    assert session.dispatch("find", {})["code"] == "invalid_call"
    assert session.dispatch("bundle", {"action": "delete", "path": "x"})["code"] == "invalid_call"
    assert session.dispatch("call", {"operation": "counts", "arguments": {"x": {"$array": [["a"]]}}})["code"] == "invalid_argument"
    assert session.dispatch("call", {"operation": "read_table", "arguments": {"source": ["x"], "kind": "counts"}})["code"] == "invalid_argument"


def test_mcp_stdio_round_trip(tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp import Client, StdioServerParameters

    async def scenario():
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "palaeokit.mcp_server", "--root", str(tmp_path)])
        async with Client(parameters) as session:
            tools = await session.list_tools()
            assert len(tools.tools) == 7
            made = await session.call_tool("call", {"operation": "counts", "arguments": {"x": [[4, 1, 0], [0, 2, 6]]}, "name": "c"})
            assert made.structured_content["handle"] == "c"
            index = await session.call_tool("call", {"operation": "shannon", "arguments": {"x": "@c"}})
            assert len(index.structured_content["result"]["values"]) == 2
            refused = await session.call_tool("call", {"operation": "counts", "arguments": {"x": [[0.5]]}})
            assert refused.is_error and refused.structured_content["code"] == "invalid_count"

    asyncio.run(scenario())


def test_import_is_lazy_and_core_use_needs_no_optional_dependency():
    code = ("import sys, palaeokit as pk\n"
            "early = sorted(m for m in ('numpy', 'scipy', 'matplotlib', 'pandas', 'pydantic', 'mcp') if m in sys.modules)\n"
            "c = pk.counts([[9, 1, 0], [5, 5, 1], [0, 2, 8]])\n"
            "pk.pcoa(pk.distance(pk.hellinger(c), 'euclidean'), dimensions=1); pk.shannon(c); pk.catalog(); pk.find('zonation')\n"
            "late = sorted(m for m in ('matplotlib', 'pandas', 'pydantic', 'mcp') if m in sys.modules)\n"
            "print(early, late)")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[] []", out


def test_all_file_argument_forms_respect_the_session_root(tmp_path):
    from palaeokit._pipeline import call
    from palaeokit.mcp_server import Session

    root = tmp_path / "root"
    root.mkdir()
    local = root / "local.csv"
    local.write_text("id,a\nx,2\n")
    other = tmp_path / "other.csv"
    other.write_bytes(local.read_bytes())
    (root / "linked.csv").symlink_to(other)
    session = Session(root)
    for value in ("local.csv", {"$file": "local.csv"}, local):
        assert call("read_table", {"source": value, "kind": "counts"}, {}, root).totals.tolist() == [2]
    for value in (str(other), other, "../other.csv", "linked.csv", {"$file": "../other.csv"}, {"$file": "linked.csv"}):
        response = session.dispatch("call", {"operation": "read_table", "arguments": {"source": value, "kind": "counts"}})
        assert response["code"] == "path_outside_root"


def test_missing_measurements_are_json_null_on_both_transports(tmp_path, capsys):
    import json
    from palaeokit.cli import main
    from palaeokit.mcp_server import Session

    args = {"x": [[1, None], [2, 3]]}
    steps = tmp_path / "steps.json"
    steps.write_text(json.dumps([{"op": "measurements", "args": args}]))
    assert main(["--json", "run", str(steps)]) == 0
    strict = lambda token: pytest.fail(f"non-JSON token {token}")
    assert json.loads(capsys.readouterr().out, parse_constant=strict)["values"][0][1] is None
    session = Session(tmp_path)
    response = session.dispatch("call", {"operation": "measurements", "arguments": args})
    assert json.loads(json.dumps(response, allow_nan=False))["result"]["values"][0][1] is None
    body = session.dispatch("get", {"handle": response["handle"], "field": "values"})
    assert json.loads(json.dumps(body, allow_nan=False))["items"][0][1] is None
