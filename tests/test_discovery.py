"""Natural-language discovery: the question a scientist would type must surface the operation in the top three."""

import json
import re
from pathlib import Path

import pytest

import palaeokit as pk

ROOT = Path(__file__).resolve().parents[1]
QUERIES = sorted({(operation, query) for path in sorted((ROOT / "tests/fixtures/discovery").glob("*.json"))
                  for operation, queries in json.loads(path.read_text(encoding="utf-8")).items() for query in queries})


def released_in_cycle_1():
    block = re.search(r"```inventory\n(.*?)```", (ROOT / "docs/cycle-1-plan.md").read_text(encoding="utf-8"), re.S).group(1)
    return {name for line in block.strip().splitlines() for name in line.split(":")[1].split()}


@pytest.mark.parametrize("operation,query", QUERIES, ids=[f"{operation}: {query}" for operation, query in QUERIES])
def test_query_ranks_the_operation_in_the_top_three(operation, query):
    found = list(pk.find(query).index[:3])
    assert operation in found, f"find({query!r}) returned {found}"


def test_every_operation_added_in_cycle_2_has_two_discovery_queries():
    added = set(pk.catalog().index) - released_in_cycle_1()
    counts = {name: sum(operation == name for operation, _ in QUERIES) for name in added}
    assert not sorted(name for name, count in counts.items() if count < 2), "operations with fewer than two queries"
    assert {operation for operation, _ in QUERIES} <= set(pk.catalog().index), "queries name unknown operations"


def test_kaplan_meier_log_rank_is_first():
    assert pk.find("kaplan meier log rank").index[0] == "survival"
