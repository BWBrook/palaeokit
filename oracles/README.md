# Oracle cases

Every file here is data for one generic runner (`tests/oracle_runner.py`, run by
`tests/test_oracles.py`). An operation's maturity tier is derived from these files by
`scripts/build_index.py`; nothing is declared by hand.

```json
{
  "class": "r",                      // r | past | exact | published | edge | regression
  "source": {"generator": "references/r/data_oracles.R", "R": "...", "packages": {"vegan": "2.7.6"}},
  "operation": "distance",           // default for every case; a case may override it
  "cases": [{
    "id": "vegan-bray_curtis",
    "steps": [                       // a chain of palaeokit calls; "@name" refers to an earlier step
      {"id": "c", "op": "counts", "args": {"x": [[12, 0], [4, 9]]}},
      {"id": "d", "op": "distance", "args": {"x": "@c", "method": "bray_curtis"}}
    ],
    "expect": [{"path": "d.values", "value": [[0, 0.68], [0.68, 0]], "rtol": 1e-12, "atol": 0,
                "reason": "double-precision arithmetic"}]
  }]
}
```

- **Classes.** `r`: values written by an R script that was run (versions recorded). `past`: PAST 5.4
  captures. `exact`: closed forms, exact enumeration or hand truth tables. `published`: numbers
  printed in a cited primary source. `edge`: adversarial inputs and the refusal each must produce.
  Hand-coded restatements of a published formula carry `"evidence": "shared-definition"`
  and qualify a tuple as cross-checked. Only distinct independent classes count towards verification.
  `regression` retains numerical quadratures and historical PRNG-stream expectations without adding maturity evidence.
  Mark a case that checks only metamorphic invariance with `"evidence": "invariant"`. It still runs in pytest.
- **Arguments.** `"@c"` is an earlier step; `"@r.scores"` follows a path. `{"$file": "path",
  "sha256": "..."}` passes file bytes (the case is skipped when an unfetched dataset is absent).
  `{"$array": [...]}` passes a float array (use `"nan"`/`"inf"` strings); `{"$tuple": [...]}` a tuple.
- **Expectations.** `path` is dotted (`r.table.shannon`, `r.zones.0.label`, `d.values`). `compare`
  is `close` (default; `rtol` and `atol` are mandatory, with a `reason`), `exact`, `abs`,
  `column_sign` (each column up to sign), `gram` (X Xᵀ), `sorted`, `less`, `codes` or
  `contains_code` (warning/diagnostic codes). `"scale": "max"` scales `rtol` by the largest expected
  magnitude. `"raises": "code"` expects a `PalaeoError` with that code instead.
  A `reference_multiplier` converts a frozen value to the convention under test. For the
  three Blackman–Harris dplR cases, the generator integrates each taper's half-segment
  overlap and converts only the degrees of freedom and their chi-square critical levels.
- **Variants.** If an operation declares variant parameters (for example `distance(method=...)`),
  the runner credits only the selected options of an asserted result. An emitted tier of `verified` requires
  two independent classes for the same combination, an edge battery and a closed discrepancy ledger.
  The catalog gives the default tier. A verified default certifies that at least two independent
  classes cover that tuple. Consult each case's `expect` list for the fields actually compared.
  Auxiliary fields can have different coverage. When a choice is required the catalog reports the lowest applicable tier.
  A combination without a direct reference case receives `experimental` and emits a maturity warning.
- **Bespoke evidence.** Kernel tests that need more than this format (permutation schedules, exact
  rational arithmetic, the blind archives) are listed with `"pytest": ["tests/x.py::test_name"]`
  and, where relevant, `"variants": {"param": ["value", ...]}`.
- **Honesty rules.** Expected values come only from the stated source, never from palaeokit output.
  Tolerances are stated with their reason and are never tuned to make a comparator agree; a real
  disagreement is recorded in `docs/conventions.md` and blocks `verified` via
  `"open_discrepancy": true`.
