"""Every declarative oracle case must pass; maturity tiers are derived from these files."""

import pytest

from oracle_runner import MissingData, all_cases, run_case

CASES = list(all_cases())


@pytest.mark.parametrize("path,spec,case", CASES, ids=[f"{path}::{case['id']}" for path, _, case in CASES])
def test_oracle_case(path, spec, case):
    assert spec["class"] in {"r", "past", "exact", "published", "edge", "regression"}
    assert spec.get("source"), "every oracle file states where its expected values come from"
    try:
        run_case(case)
    except MissingData as exc:
        pytest.skip(f"dataset not fetched: {exc}")
